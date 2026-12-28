"""The HTTP API: auth, admission, error envelope, idempotency, stream, run store, readiness.

Most tests run the REAL SeekDriver with fake LLMs and fake sources (from test_driver);
`ScriptedDriver` wraps it to gate, count or fail a run where a test needs that.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.seek.test_driver import HAPPY, FakeFactory, LLMs

from pinq_service.api import create_app
from pinq_service.api import routes as routes_mod
from pinq_service.api.errors import classify
from pinq_service.driver import NoUsableSources, SeekDriver, UpstreamUnavailable
from pinq_service.events import Event
from pinq_service.metrics import SeekMetrics
from pinq_service.models import SeekResponse
from pinq_service.probe import ProbeResult
from pinq_service.runstore import FileRunStore, valid_run_id
from pinq_service.settings import Settings
from pinq_service.tenants import TenantRegistry

KEY = "acme-key-" + "a" * 32
OTHER_KEY = "other-key-" + "b" * 32
AUTH = {"Authorization": f"Bearer {KEY}"}
OTHER = {"Authorization": f"Bearer {OTHER_KEY}"}
SECRET_HEADER = "Bearer caller-sekrit-9137"  # pragma: allowlist secret
CONTEXT = "CONFIDENTIAL-CALLER-CONTEXT about the acquisition"


def body(**kw: Any) -> dict[str, Any]:
    b: dict[str, Any] = {
        "need": "Who founded the company that makes the Model S?",
        "sources": [{"type": "hosted", "collection": "wiki"}],
    }
    b.update(kw)
    return b


def write_tenants(path: Path, *, rpm: int = 1000) -> Path:
    def sha(k: str) -> str:
        return hashlib.sha256(k.encode()).hexdigest()

    path.write_text(
        json.dumps(
            {
                "tenants": [
                    {"id": "acme", "key_sha256": sha(KEY), "collections": ["wiki"], "rpm": rpm},
                    {"id": "other", "key_sha256": sha(OTHER_KEY), "collections": ["wiki"]},
                ]
            }
        )
    )
    return path


def cfg(tmp_path: Path, **kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        runstore_dir=tmp_path / "runs",
        tenants_file=tmp_path / "tenants.json",
        collections_dir=tmp_path / "collections",
    )
    base.update(kw)
    return Settings(**base)


class ScriptedDriver:
    """The real SeekDriver, optionally gated, counted, or replaced by an exception."""

    def __init__(
        self,
        settings: Settings,
        *,
        script: Any = HAPPY,
        gate: threading.Event | None = None,
        raises: BaseException | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.inner = SeekDriver(settings, source_factory=FakeFactory(), llm_factory=LLMs(script))
        self.gate, self.raises, self.delay_s = gate, raises, delay_s
        self.calls = 0
        self.entered = threading.Event()
        self.done = threading.Event()  # set when an execute returns or raises
        self._lock = threading.Lock()

    def execute(self, req: Any, *, tenant: Any, run_id: str, sink: Any) -> Any:
        with self._lock:
            self.calls += 1
        self.entered.set()
        try:
            if self.gate is not None:
                assert self.gate.wait(10)
            if self.delay_s:
                time.sleep(self.delay_s)
            if self.raises is not None:
                sink(Event("started", {"run_id": run_id}))
                raise self.raises
            return self.inner.execute(req, tenant=tenant, run_id=run_id, sink=sink)
        finally:
            self.done.set()


def wait_ready(c: TestClient) -> None:
    for _ in range(200):
        if c.get("/readyz").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("never ready")


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[Any]:
    opened: list[TestClient] = []

    def make(
        driver: Any = None,
        *,
        settings: Settings | None = None,
        probe: ProbeResult | None = ProbeResult(True, "ok"),
        rpm: int = 1000,
        ready: bool = True,
        **kw: Any,
    ) -> TestClient:
        s = settings or cfg(tmp_path)
        write_tenants(s.tenants_file, rpm=rpm)
        app = create_app(
            s,
            driver=driver if driver is not None else ScriptedDriver(s),
            probe=(lambda: probe) if probe is not None else None,
            **kw,
        )
        c = TestClient(app)
        c.__enter__()
        opened.append(c)
        if ready:
            wait_ready(c)
        return c

    yield make
    for c in opened:
        c.__exit__(None, None, None)


def sse(text: str) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """(events as (kind, data)), comment lines) of an SSE body."""
    events, comments = [], []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        kind, data = "message", []
        for line in block.split("\n"):
            if line.startswith(":"):
                comments.append(line)
            elif line.startswith("event:"):
                kind = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            events.append((kind, json.loads("\n".join(data))))
    return events, comments


# ----------------------------------------------------------------- auth


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer nope"},
        {"Authorization": f"Basic {KEY}"},
        {"Authorization": ""},
    ],
)
def test_seek_requires_a_valid_bearer_key(make_client: Any, headers: dict[str, str]) -> None:
    c = make_client()
    r = c.post("/v1/seek", json=body(), headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "unauthorized"
    assert c.get("/v1/runs/run_" + "0" * 32, headers=headers).status_code == 401


def test_a_collection_not_enabled_for_the_tenant_is_403(make_client: Any) -> None:
    c = make_client()
    r = c.post(
        "/v1/seek", json=body(sources=[{"type": "hosted", "collection": "hr"}]), headers=AUTH
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"


# ----------------------------------------------------------------- the happy path


def test_happy_path_runs_the_real_driver_and_stores_the_run(
    make_client: Any, tmp_path: Path
) -> None:
    c = make_client()
    r = c.post("/v1/seek", json=body(), headers=AUTH)
    assert r.status_code == 200, r.text
    resp = SeekResponse.model_validate(r.json())
    assert valid_run_id(resp.run_id)
    assert resp.stop_reason == "done" and len(resp.trail) == 2 and resp.answer.produced
    assert set(resp.answer.citations) <= {e.id for e in resp.evidence} and resp.answer.citations
    got = c.get(f"/v1/runs/{resp.run_id}", headers=AUTH)
    assert got.status_code == 200 and got.json() == r.json()
    stored = FileRunStore(tmp_path / "runs").get("acme", resp.run_id)
    assert stored is not None and stored["seek_stop_cause"] == "done"
    assert stored["trajectory"]["turns"]  # research-format trajectory


def test_include_evidence_false_returns_none_but_the_stored_run_has_it(make_client: Any) -> None:
    c = make_client()
    r = c.post("/v1/seek", json=body(want={"include_evidence": False}), headers=AUTH).json()
    assert r["evidence"] == [] and r["evidence_omitted"] is True and r["answer"]["citations"]
    full = c.get(f"/v1/runs/{r['run_id']}", headers=AUTH).json()
    assert full["evidence_omitted"] is False
    assert set(r["answer"]["citations"]) <= {e["id"] for e in full["evidence"]}


def test_runs_are_tenant_scoped_and_ids_are_validated(make_client: Any) -> None:
    c = make_client()
    rid = c.post("/v1/seek", json=body(), headers=AUTH).json()["run_id"]
    other = c.get(f"/v1/runs/{rid}", headers=OTHER)
    assert other.status_code == 404 and other.json()["error"]["code"] == "not_found"
    for bad in ("..%2F..%2Ftenants", "run_x", "x" * 300):
        assert c.get(f"/v1/runs/{bad}", headers=AUTH).status_code == 404


def test_the_stored_request_is_redacted_and_nothing_sensitive_is_logged(
    make_client: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    c = make_client()
    sources = [
        {"type": "hosted", "collection": "wiki"},
        {
            "type": "http",
            "url": "https://search.example/s",
            "headers": {"Authorization": SECRET_HEADER},
        },
    ]
    r = c.post("/v1/seek", json=body(sources=sources, context=CONTEXT), headers=AUTH)
    assert r.status_code == 200, r.text
    text = next((tmp_path / "runs").rglob("run.json")).read_text()
    assert SECRET_HEADER not in text and '"***"' in text
    assert CONTEXT in text  # the context IS stored (per tenant), only never logged
    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert SECRET_HEADER not in logged and CONTEXT not in logged and KEY not in logged


# ----------------------------------------------------------------- the error envelope


def test_a_bad_body_is_422_and_never_echoes_its_input(make_client: Any) -> None:
    c = make_client()
    bad = body(
        sources=[
            {
                "type": "http",
                "url": "https://s.example",
                "headers": {"Authorization": SECRET_HEADER},
            }
        ],
        limits={"max_questions": 99},
    )
    r = c.post("/v1/seek", json=bad, headers=AUTH)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation" and err["errors"]
    assert all(set(e) == {"loc", "msg", "type"} for e in err["errors"])
    assert "caller-sekrit" not in r.text
    junk = c.post("/v1/seek", content=b"{not json", headers=AUTH)
    assert junk.status_code == 422 and junk.json()["error"]["code"] == "validation"
    extra = c.post("/v1/seek", json=body(surprise=SECRET_HEADER), headers=AUTH)
    assert extra.status_code == 422 and "caller-sekrit" not in extra.text


def test_request_validation_errors_are_rendered_without_input() -> None:
    from fastapi.exceptions import RequestValidationError

    exc = RequestValidationError(
        [{"type": "missing", "loc": ("body", "x"), "msg": "required", "input": SECRET_HEADER}]
    )
    status, inner, _ = classify(exc)
    assert status == 422 and SECRET_HEADER not in json.dumps(inner)


def test_a_deadline_under_the_floor_is_422_limits(make_client: Any) -> None:
    c = make_client()
    r = c.post("/v1/seek", json=body(limits={"deadline_ms": 5000}), headers=AUTH)
    assert r.status_code == 422 and r.json()["error"]["code"] == "limits"


def test_no_usable_sources_is_422_with_its_warnings_and_the_run_id(
    make_client: Any, tmp_path: Path
) -> None:
    s = cfg(tmp_path)
    exc = NoUsableSources("no source offered a usable tool", ["source x failed to open: boom"])
    c = make_client(ScriptedDriver(s, raises=exc), settings=s)
    r = c.post("/v1/seek", json=body(), headers=AUTH)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "no_usable_sources" and err["warnings"] == list(exc.warnings)
    assert valid_run_id(err["run_id"])


def test_upstream_unavailable_is_503_naming_only_the_stage(
    make_client: Any, tmp_path: Path
) -> None:
    s = cfg(tmp_path)
    c = make_client(
        ScriptedDriver(s, raises=UpstreamUnavailable("questioner", "APIError")), settings=s
    )
    r = c.post("/v1/seek", json=body(), headers=AUTH)
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "upstream_unavailable" and err["stage"] == "questioner"
    assert set(err) == {"code", "stage", "message", "run_id"}


def test_anything_else_is_500_with_no_exception_text(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path)
    boom = RuntimeError("https://user:pw@internal/x?api_key=sk-livekey000000000000")
    c = make_client(ScriptedDriver(s, raises=boom), settings=s)
    r = c.post("/v1/seek", json=body(), headers=AUTH)
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["code"] == "internal" and "pw" not in r.text and "sk-" not in r.text
    assert valid_run_id(err["run_id"])
    assert c.get(f"/v1/runs/{err['run_id']}", headers=AUTH).status_code == 404  # not stored


def test_unknown_routes_use_the_envelope(make_client: Any) -> None:
    r = make_client().get("/v2/nothing")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


# ----------------------------------------------------------------- admission limits


def test_rate_limit_is_429_with_retry_after(make_client: Any) -> None:
    c = make_client(rpm=2)
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 200
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 200
    r = c.post("/v1/seek", json=body(), headers=AUTH)
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"
    assert int(r.headers["retry-after"]) >= 1
    assert c.post("/v1/seek", json=body(), headers=OTHER).status_code == 200  # its own bucket


def test_a_body_over_the_cap_is_413_before_parsing(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path, max_body_bytes=2048)
    c = make_client(settings=s)
    big = body(context="x" * 4000)
    r = c.post("/v1/seek", json=big, headers=AUTH)
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"

    def chunks() -> Iterator[bytes]:  # no Content-Length: counted while reading
        data = json.dumps(big).encode()
        for i in range(0, len(data), 512):
            yield data[i : i + 512]

    r = c.post("/v1/seek", content=chunks(), headers=AUTH)
    assert r.status_code == 413


def test_not_ready_until_the_probe_passes(make_client: Any) -> None:
    c = make_client(
        probe=ProbeResult(False, "the questioner route does not serve 'q'"), ready=False
    )
    time.sleep(0.05)
    r = c.get("/readyz")
    assert r.status_code == 503 and "does not serve" in r.json()["reason"]
    assert c.get("/healthz").status_code == 200
    s = c.post("/v1/seek", json=body(), headers=AUTH)
    assert s.status_code == 503 and s.json()["error"]["code"] == "not_ready"


def test_readyz_names_the_profile(make_client: Any, tmp_path: Path) -> None:
    c = make_client(settings=cfg(tmp_path, profile="gateway"))
    r = c.get("/readyz")
    assert r.status_code == 200 and r.json()["profile"] == "gateway"
    down = make_client(probe=ProbeResult(False, "x"), ready=False)
    time.sleep(0.05)
    assert down.get("/readyz").json()["profile"] == "custom"


def test_a_saturated_pool_stays_ready_and_refuses_with_busy(
    make_client: Any, tmp_path: Path
) -> None:
    s = cfg(tmp_path, pool_size=1)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    c = make_client(drv, settings=s)
    results: list[int] = []
    t = threading.Thread(
        target=lambda: results.append(c.post("/v1/seek", json=body(), headers=AUTH).status_code)
    )
    t.start()
    assert drv.entered.wait(5)
    try:
        # Readiness is the probe's only. A saturated replica pulled from the load
        # balancer would flap; busy is the request's 503, not the replica's.
        assert c.get("/readyz").status_code == 200
        busy = c.post("/v1/seek", json=body(), headers=AUTH)
        assert busy.status_code == 503 and busy.json()["error"]["code"] == "busy"
        assert busy.headers["retry-after"] == "1"
        assert busy.json()["error"]["retry_after_s"] == 1
        streamed = c.post("/v1/seek/stream", json=body(), headers=AUTH)
        assert streamed.status_code == 200  # the stream was open before the refusal
        (refused,) = [x[6:] for x in streamed.text.splitlines() if x.startswith("data: ")]
        assert json.loads(refused)["code"] == "busy" and json.loads(refused)["retry_after_s"] == 1
    finally:
        gate.set()
        t.join(10)
    assert results == [200] and drv.calls == 1
    assert c.get("/readyz").status_code == 200
    m = c.get("/metrics").text
    assert 'seek_busy_refusals_total{stage="admission"} 2.0' in m


# ----------------------------------------------------------------- idempotency


def test_same_key_same_body_returns_the_stored_run_without_running_again(
    make_client: Any, tmp_path: Path
) -> None:
    s = cfg(tmp_path)
    drv = ScriptedDriver(s)
    c = make_client(drv, settings=s)
    b = body(idempotency_key="order-42")
    first = c.post("/v1/seek", json=b, headers=AUTH)
    second = c.post("/v1/seek", json=b, headers=AUTH)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() and drv.calls == 1


def test_same_key_other_body_is_409(make_client: Any) -> None:
    c = make_client()
    assert c.post("/v1/seek", json=body(idempotency_key="k1"), headers=AUTH).status_code == 200
    r = c.post("/v1/seek", json=body(idempotency_key="k1", need="Something else?"), headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_conflict"


def test_bodies_differing_only_in_a_header_value_are_different_bodies(make_client: Any) -> None:
    """The fingerprint is of the raw bytes: a model dump would read both headers as '***'."""
    c = make_client()

    def with_header(v: str) -> dict[str, Any]:
        src = {"type": "http", "url": "https://s.example/s", "headers": {"X-Key": v}}
        return body(idempotency_key="k2", sources=[{"type": "hosted", "collection": "wiki"}, src])

    assert c.post("/v1/seek", json=with_header("one"), headers=AUTH).status_code == 200
    assert c.post("/v1/seek", json=with_header("two"), headers=AUTH).status_code == 409


def test_keys_are_per_tenant(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path)
    drv = ScriptedDriver(s)
    c = make_client(drv, settings=s)
    a = c.post("/v1/seek", json=body(idempotency_key="shared"), headers=AUTH).json()
    b = c.post("/v1/seek", json=body(idempotency_key="shared"), headers=OTHER).json()
    assert a["run_id"] != b["run_id"] and drv.calls == 2


def test_concurrent_duplicates_run_once(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    c = make_client(drv, settings=s)
    b = body(idempotency_key="dup")
    out: list[Any] = []
    threads = [
        threading.Thread(target=lambda: out.append(c.post("/v1/seek", json=b, headers=AUTH)))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    assert drv.entered.wait(5)
    time.sleep(0.3)  # the duplicates are waiting on the claim
    gate.set()
    for t in threads:
        t.join(10)
    assert drv.calls == 1
    assert [r.status_code for r in out] == [200, 200, 200]
    assert len({r.json()["run_id"] for r in out}) == 1


def test_the_lock_of_a_stopped_process_stops_only_the_calls_that_need_it(
    make_client: Any, tmp_path: Path
) -> None:
    """A process that is frozen while it decides a claim keeps one of the store's lock files, now on
    every node. The calls that need that file must not take the threads that every other call
    needs too (authentication, reads, claims), and are answered when the file is free."""
    s = cfg(tmp_path, io_threads=4)
    c = make_client(settings=s)
    other = FileRunStore(s.runstore_dir)  # its own open files: another process, for the locks
    stripes = [int(other._index("acme", f"http:{k}").stem[:8], 16) % 64 for k in ("stuck", "free")]
    assert stripes[0] != stripes[1]
    held = other._locked(other._index("acme", "http:stuck"))
    with ThreadPoolExecutor(12) as pool:
        held.__enter__()
        try:
            stuck = [
                pool.submit(c.post, "/v1/seek", json=body(idempotency_key="stuck"), headers=AUTH)
                for _ in range(8)
            ]
            time.sleep(1.0)
            free = pool.submit(c.post, "/v1/seek", json=body(idempotency_key="free"), headers=AUTH)
            assert free.result(8).status_code == 200
            assert not any(x.done() for x in stuck)
        finally:
            held.__exit__(None, None, None)
        answers = [x.result(30) for x in stuck]
    assert [r.status_code for r in answers] == [200] * 8
    assert len({r.json()["run_id"] for r in answers}) == 1


def test_a_key_whose_lock_file_stays_held_is_refused_in_the_end_and_nothing_runs(
    make_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = cfg(tmp_path)
    drv = ScriptedDriver(s)
    c = make_client(drv, settings=s)
    monkeypatch.setattr(c.app.state.service, "join_wait_s", lambda req: 1.5)
    other = FileRunStore(s.runstore_dir)
    with other._locked(other._index("acme", "http:stuck")):
        r = c.post("/v1/seek", json=body(idempotency_key="stuck"), headers=AUTH)
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    assert r.json()["error"]["code"] == "store_unavailable" and drv.calls == 0
    again = c.post("/v1/seek", json=body(idempotency_key="stuck"), headers=AUTH)
    assert again.status_code == 200 and drv.calls == 1


def test_a_failed_run_releases_its_key(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path)
    drv = ScriptedDriver(s, raises=UpstreamUnavailable("drafter", "Timeout"))
    c = make_client(drv, settings=s)
    b = body(idempotency_key="retry-me")
    assert c.post("/v1/seek", json=b, headers=AUTH).status_code == 503
    drv.raises = None
    r = c.post("/v1/seek", json=b, headers=AUTH)
    assert r.status_code == 200 and drv.calls == 2


def test_a_replay_respects_include_evidence(make_client: Any) -> None:
    c = make_client()
    b = body(idempotency_key="no-ev", want={"include_evidence": False})
    first = c.post("/v1/seek", json=b, headers=AUTH).json()
    again = c.post("/v1/seek", json=b, headers=AUTH).json()
    assert first == again and again["evidence"] == [] and again["evidence_omitted"] is True


# ----------------------------------------------------------------- the stream


def test_the_stream_carries_the_drivers_events_in_order(make_client: Any) -> None:
    c = make_client()
    r = c.post("/v1/seek/stream", json=body(), headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events, _ = sse(r.text)
    kinds = [k for k, _ in events]
    assert kinds == [
        "started",
        "question",
        "evidence",
        "draft",
        "question",
        "evidence",
        "draft",
        "stopped",
        "answer",
    ]
    run_id = events[0][1]["run_id"]
    answer = events[-1][1]
    assert answer["run_id"] == run_id and events[-2][1] == {"reason": "done"}
    assert [d["index"] for k, d in events if k == "question"] == [0, 1]
    assert c.get(f"/v1/runs/{run_id}", headers=AUTH).json() == answer  # stored before answer


def test_a_failure_after_the_stream_opened_is_one_error_event(
    make_client: Any, tmp_path: Path
) -> None:
    s = cfg(tmp_path)
    exc = NoUsableSources("no source offered a usable tool", ["w1"])
    c = make_client(ScriptedDriver(s, raises=exc), settings=s)
    events, _ = sse(c.post("/v1/seek/stream", json=body(), headers=AUTH).text)
    assert [k for k, _ in events] == ["started", "error"]
    err = events[1][1]
    assert err["code"] == "no_usable_sources" and err["warnings"] == ["w1"]
    assert err["run_id"] == events[0][1]["run_id"]


def test_admission_errors_on_the_stream_are_plain_http_errors(make_client: Any) -> None:
    c = make_client()
    assert c.post("/v1/seek/stream", json=body()).status_code == 401
    r = c.post("/v1/seek/stream", json=body(limits={"deadline_ms": 3000}), headers=AUTH)
    assert r.status_code == 422 and r.json()["error"]["code"] == "limits"


def test_the_stream_sends_heartbeats(
    make_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes_mod, "HEARTBEAT_S", 0.05)
    s = cfg(tmp_path)
    c = make_client(ScriptedDriver(s, delay_s=0.4), settings=s)
    events, comments = sse(c.post("/v1/seek/stream", json=body(), headers=AUTH).text)
    assert any("ping" in line for line in comments)
    assert events[-1][0] == "answer"
    assert routes_mod.HEARTBEAT_S == 0.05 and pytest.approx(10) == 10  # default stays 10 s


def test_the_default_heartbeat_is_ten_seconds() -> None:
    import importlib

    assert importlib.reload(routes_mod).HEARTBEAT_S == 10


def asgi_scope(path: str, data: bytes) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"authorization", AUTH["Authorization"].encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(data)).encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }


async def asgi_stream(
    app: Any, data: bytes, on_send: Any, gone: Any = None
) -> list[dict[str, Any]]:
    """POST /v1/seek/stream straight into the ASGI app (the TestClient finishes the app
    before it returns a streamed response, so it can neither leave mid-stream nor see
    when each event was sent). `on_send(message)` runs as each message is sent; the client
    disconnects once `gone` is set."""
    import asyncio

    gone = gone or asyncio.Event()
    sent: list[dict[str, Any]] = []
    requested = False

    async def receive() -> dict[str, Any]:
        nonlocal requested
        if not requested:
            requested = True
            return {"type": "http.request", "body": data, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)
        on_send(message)

    await asyncio.wait_for(app(asgi_scope("/v1/seek/stream", data), receive, send), 5)
    return sent


async def until_ready(app: Any) -> None:
    import asyncio

    while not app.state.service.ready:
        await asyncio.sleep(0.01)


def test_a_client_that_disconnects_does_not_cancel_the_run(tmp_path: Path) -> None:
    import asyncio

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            gone = asyncio.Event()

            def on_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    gone.set()  # the stream opened; the client leaves at once

            sent = await asgi_stream(app, json.dumps(body()).encode(), on_send, gone)
            assert await asyncio.to_thread(drv.entered.wait, 5)  # the run goes on alone
            assert not any(b"answer" in m.get("body", b"") for m in sent)
            gate.set()  # only now may the run proceed, with nobody listening
            for _ in range(300):
                if list((tmp_path / "runs").rglob("run.json")):
                    break
                await asyncio.sleep(0.02)

    asyncio.run(scenario())
    (path,) = list((tmp_path / "runs").rglob("run.json"))
    stored = FileRunStore(tmp_path / "runs").get("acme", path.parent.name)
    assert stored is not None and stored["response"]["stop_reason"] == "done"


def test_the_answer_event_is_sent_only_once_the_run_is_stored(tmp_path: Path) -> None:
    import asyncio

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, "ok"))
    store = FileRunStore(tmp_path / "runs")
    checked: list[bool] = []

    def on_send(message: dict[str, Any]) -> None:
        chunk = message.get("body", b"").decode()
        if "event: answer" in chunk:
            run_id = json.loads(chunk.split("data:", 1)[1].strip())["run_id"]
            checked.append(store.get("acme", run_id) is not None)

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            await asgi_stream(app, json.dumps(body()).encode(), on_send)

    asyncio.run(scenario())
    assert checked == [True]


# ----------------------------------------------------------------- metrics, boot


def test_metrics_count_runs_by_tenant_and_stop_reason(make_client: Any) -> None:
    c = make_client()
    c.post("/v1/seek", json=body(), headers=AUTH)
    c.post("/v1/seek", json=body(), headers={"Authorization": "Bearer wrong"})
    m = c.get("/metrics")
    assert m.status_code == 200
    assert 'seek_requests_total{stop_reason="done",tenant="acme"} 1.0' in m.text
    assert 'seek_errors_total{code="unauthorized"} 1.0' in m.text
    assert "seek_inflight 0.0" in m.text


def test_the_real_driver_path_builds_one_driver_and_one_source_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pinq_service import driver as driver_mod

    built: list[Any] = []
    real = driver_mod.DefaultSourceFactory.from_settings.__func__  # type: ignore[attr-defined]

    def counting(cls: Any, settings: Settings) -> Any:
        f = real(cls, settings)
        built.append(f)
        return f

    monkeypatch.setattr(driver_mod.DefaultSourceFactory, "from_settings", classmethod(counting))
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    app = create_app(s, llm_factory=LLMs(HAPPY), probe=lambda: ProbeResult(True, "ok"))
    with TestClient(app) as c:
        wait_ready(c)
        svc = app.state.service
        assert isinstance(svc.driver, SeekDriver) and len(built) == 1
        assert svc.driver._factory is built[0]
        for _ in range(2):
            c.post(
                "/v1/seek",
                json=body(sources=[{"type": "hosted", "collection": "wiki"}]),
                headers=AUTH,
            )
        assert len(built) == 1 and app.state.service.driver is svc.driver


def test_boot_refuses_a_non_production_configuration(tmp_path: Path) -> None:
    from pinq_service.settings import SettingsError

    s = cfg(tmp_path)  # no questioner model, the development nonce secret
    write_tenants(s.tenants_file)
    with pytest.raises(SettingsError):
        with TestClient(create_app(s)):
            pass


def test_boot_refuses_a_missing_tenants_file(tmp_path: Path) -> None:
    from pinq_service.tenants import TenantsError

    s = cfg(tmp_path)
    with pytest.raises(TenantsError):
        with TestClient(
            create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, ""))
        ):
            pass


def test_injected_parts_are_used(tmp_path: Path) -> None:
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    metrics, store = SeekMetrics(), FileRunStore(tmp_path / "elsewhere")
    app = create_app(
        s,
        driver=ScriptedDriver(s),
        probe=lambda: ProbeResult(True, ""),
        metrics=metrics,
        store=store,
        tenants=TenantRegistry(s.tenants_file),
    )
    with TestClient(app) as c:
        wait_ready(c)
        rid = c.post("/v1/seek", json=body(), headers=AUTH).json()["run_id"]
    assert store.get("acme", rid) is not None
    assert (
        metrics.registry.get_sample_value(
            "seek_requests_total", {"tenant": "acme", "stop_reason": "done"}
        )
        == 1
    )


def test_a_duplicate_waits_a_bounded_time_for_a_run_in_progress(
    make_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim whose run does not finish (another process, still alive, holds it) is not waited
    on forever: 409 idempotency_in_progress with Retry-After. When that process ends, the next
    repeat runs, at once."""
    from pinq_service.api.service import SeekService

    monkeypatch.setattr(SeekService, "join_wait_s", lambda self, req: 0.3)
    s = cfg(tmp_path)
    drv = ScriptedDriver(s)
    c = make_client(drv, settings=s)
    b = body(idempotency_key="held")
    fp = c.app.state.service.fingerprint(json.dumps(b).encode())  # type: ignore[attr-defined]
    # Keys are scoped to their transport in the store ("http:<key>").
    other = FileRunStore(tmp_path / "runs")
    other.claim("acme", "http:held", fp, "run_" + "f" * 32)
    t0 = time.monotonic()
    r = c.post("/v1/seek", content=json.dumps(b).encode(), headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_in_progress"
    assert int(r.headers["retry-after"]) >= 1 and time.monotonic() - t0 < 3
    assert drv.calls == 0
    other.close()  # as the system does for a process that ends, however it ends
    r = c.post("/v1/seek", content=json.dumps(b).encode(), headers=AUTH)
    assert r.status_code == 200 and drv.calls == 1


def test_the_join_wait_covers_the_longest_run_of_the_request(tmp_path: Path) -> None:
    from pinq_service.api.service import JOIN_SLACK_S, SeekService
    from pinq_service.models import SeekRequest

    s = cfg(tmp_path)
    svc = SeekService.__new__(SeekService)
    svc.settings = s
    req = SeekRequest.model_validate(body(limits={"deadline_ms": 40000}))
    assert svc.join_wait_s(req) == 40 + s.answer_grace_s + JOIN_SLACK_S


def test_the_app_runs_the_retention_sweeper_with_the_configured_ttls(tmp_path: Path) -> None:
    from pinq_service.runstore import Sweeper

    s = cfg(tmp_path, run_ttl_s=123.0, idempotency_ttl_s=45.0)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, ""))
    with TestClient(app):
        sweeper = app.state.sweeper
        store = app.state.service.store
        assert isinstance(sweeper, Sweeper) and sweeper.is_alive()
        assert store._run_ttl_s == 123.0 and store._idempotency_ttl_s == 45.0
        assert [name for name, _ in sweeper._tasks] == ["superseded collection docs"]
    assert not sweeper.is_alive()


def test_the_sweeper_collects_superseded_collection_docs_after_the_grace(
    tmp_path: Path,
) -> None:
    from pinq_service.sources.hosted import CollectionRegistry

    s = cfg(tmp_path, hosted_gc_grace_s=0.0, sweep_interval_s=0.05)
    write_tenants(s.tenants_file)
    reg = CollectionRegistry(s.collections_dir)
    reg.register("acme", "wiki", [{"id": "1", "text": "old"}])
    reg.register("acme", "wiki", [{"id": "1", "text": "new"}])
    d = s.collections_dir / "acme" / "wiki"
    assert len(list(d.glob("docs-*.jsonl"))) == 2
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, ""))
    with TestClient(app):
        for _ in range(200):
            if len(list(d.glob("docs-*.jsonl"))) == 1:
                break
            time.sleep(0.01)
    assert [p.name for p in d.glob("docs-*.jsonl")] == [reg.get("acme", "wiki").manifest["docs"]]


# ----------------------------------------------------------------- readiness


def probe_states(results: list[bool], n: int = 3) -> list[bool]:
    from pinq_service.api.service import Readiness

    r = Readiness(failures_to_unready=n)
    out = []
    for ok in results:
        r.record(ProbeResult(ok, "ok" if ok else "down"))
        out.append(r.ready)
    return out


def test_readiness_is_strict_at_boot_then_needs_consecutive_failures() -> None:
    assert probe_states([False, False, True]) == [False, False, True]
    assert probe_states([True, False, False, True, False, False, False]) == [
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert probe_states([True, False, False, False, True]) == [True, True, True, False, True]
    assert probe_states([True, False], n=1) == [True, False]


def test_the_probe_loop_applies_the_hysteresis(tmp_path: Path) -> None:
    script = iter([True] + [False] * 50)
    s = cfg(
        tmp_path,
        probe_interval_s=0.01,
        probe_completion_interval_s=0.01,
        probe_failures_to_unready=3,
    )
    write_tenants(s.tenants_file)
    seen: list[int] = []

    def probe() -> ProbeResult:
        ok = next(script, False)
        seen.append(int(ok))
        return ProbeResult(ok, "ok" if ok else "questioner down")

    app = create_app(s, driver=ScriptedDriver(s), probe=probe)
    with TestClient(app) as c:
        wait_ready(c)
        for _ in range(500):
            if c.get("/readyz").status_code == 503:
                break
            time.sleep(0.01)
        r = c.get("/readyz")
        assert r.status_code == 503 and "questioner down" in r.json()["reason"]
    assert seen[:4] == [1, 0, 0, 0]


def test_an_unwritable_store_at_boot_is_not_ready(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    s.runstore_dir.mkdir(parents=True)
    s.runstore_dir.chmod(0o500)
    try:
        app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, "ok"))
        with TestClient(app) as c:
            time.sleep(0.1)
            r = c.get("/readyz")
            assert r.status_code == 503 and "run store" in r.json()["reason"]
            assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 503
        assert any(
            r.levelno == logging.ERROR and "not writable" in r.getMessage() for r in caplog.records
        )  # said loudly at boot
    finally:
        s.runstore_dir.chmod(0o700)


def test_a_store_that_fails_mid_life_fails_the_request_before_any_llm_spend(
    make_client: Any, tmp_path: Path
) -> None:
    s = cfg(tmp_path)
    drv = ScriptedDriver(s)
    c = make_client(drv, settings=s)
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 200
    runs = tmp_path / "runs" / "acme" / "runs"
    runs.chmod(0o500)
    try:
        r = c.post("/v1/seek", json=body(), headers=AUTH)
        assert r.status_code == 503 and r.json()["error"]["code"] == "store_unavailable"
        assert drv.calls == 1  # the second run never reached the driver
    finally:
        runs.chmod(0o700)


def test_a_running_run_is_202_with_a_pending_marker(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    c = make_client(drv, settings=s)
    out: list[Any] = []
    t = threading.Thread(target=lambda: out.append(c.post("/v1/seek", json=body(), headers=AUTH)))
    t.start()
    try:
        assert drv.entered.wait(5)
        (marker,) = list((tmp_path / "runs").rglob("pending.json"))
        run_id = marker.parent.name
        r = c.get(f"/v1/runs/{run_id}", headers=AUTH)
        assert r.status_code == 202 and r.json() == {"run_id": run_id, "status": "running"}
        assert c.get(f"/v1/runs/{run_id}", headers=OTHER).status_code == 404
    finally:
        gate.set()
        t.join(10)
    assert out[0].status_code == 200
    assert not list((tmp_path / "runs").rglob("pending.json"))
    assert c.get(f"/v1/runs/{run_id}", headers=AUTH).status_code == 200


def test_a_failed_run_leaves_no_pending_marker(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path)
    c = make_client(ScriptedDriver(s, raises=UpstreamUnavailable("questioner", "X")), settings=s)
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 503
    assert not list((tmp_path / "runs").rglob("pending.json"))


def test_one_tenant_at_its_run_cap_does_not_block_another(make_client: Any, tmp_path: Path) -> None:
    s = cfg(tmp_path, pool_size=4, max_runs_per_tenant=1)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    c = make_client(drv, settings=s)
    first: list[int] = []
    t = threading.Thread(
        target=lambda: first.append(c.post("/v1/seek", json=body(), headers=AUTH).status_code)
    )
    t.start()
    assert drv.entered.wait(5)
    try:
        again = c.post("/v1/seek", json=body(), headers=AUTH)
        assert again.status_code == 503 and again.json()["error"]["code"] == "busy"
        assert again.headers["retry-after"] == "1" and "tenant" in again.json()["error"]["message"]
        other: list[int] = []
        t2 = threading.Thread(
            target=lambda: other.append(c.post("/v1/seek", json=body(), headers=OTHER).status_code)
        )
        t2.start()
        for _ in range(500):
            if drv.calls == 2:
                break
            time.sleep(0.01)
        assert drv.calls == 2  # the other tenant's run was admitted while acme's was held
    finally:
        gate.set()
        t.join(10)
        t2.join(10)
    assert first == [200] and other == [200]
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 200  # slot freed


# ----------------------------------------------------------------- edge bounds


def slow_body_status(app: Any, path: str, delay_s: float) -> int:
    """POST `path` with a body whose second chunk arrives after `delay_s`; the status sent."""
    import asyncio

    status: list[int] = []

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            n = 0

            async def receive() -> dict[str, Any]:
                nonlocal n
                n += 1
                if n == 1:
                    return {"type": "http.request", "body": b'{"need": "x"', "more_body": True}
                await asyncio.sleep(delay_s)
                return {"type": "http.request", "body": b"}", "more_body": False}

            async def send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    status.append(message["status"])

            scope = asgi_scope(path, b"")
            scope["headers"] = [h for h in scope["headers"] if h[0] != b"content-length"]
            scope["headers"].append((b"accept", b"application/json, text/event-stream"))
            await asyncio.wait_for(app(scope, receive, send), 5)

    asyncio.run(scenario())
    return status[0]


@pytest.mark.parametrize("path", ["/v1/seek", "/v1/seek/stream", "/mcp"])
def test_a_body_that_trickles_in_is_408_after_the_read_timeout(tmp_path: Path, path: str) -> None:
    s = cfg(tmp_path, body_read_timeout_s=0.2)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, "ok"))
    assert slow_body_status(app, path, 1.0) == 408


def test_a_body_within_the_read_timeout_is_read(tmp_path: Path) -> None:
    s = cfg(tmp_path, body_read_timeout_s=2.0)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, "ok"))
    assert slow_body_status(app, "/v1/seek", 0.05) == 422  # read whole, then validated


# ----------------------------------------------------------------- design decisions

METRICS_TOKEN = "metrics-token-" + "m" * 24  # pragma: allowlist secret


def test_metrics_need_the_metrics_token_when_one_is_set(make_client: Any, tmp_path: Path) -> None:
    c = make_client(settings=cfg(tmp_path, metrics_token=METRICS_TOKEN))
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers=AUTH).status_code == 401  # a tenant key is not it
    ok = c.get("/metrics", headers={"Authorization": f"Bearer {METRICS_TOKEN}"})
    assert ok.status_code == 200 and "seek_inflight" in ok.text


def test_metrics_are_open_without_a_token(make_client: Any) -> None:
    assert make_client().get("/metrics").status_code == 200


def test_reading_runs_takes_a_fifth_of_a_token(make_client: Any) -> None:
    c = make_client(rpm=1)
    codes = [c.get("/v1/runs/run_" + "0" * 32, headers=AUTH).status_code for _ in range(6)]
    assert codes == [404] * 5 + [429]
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 429  # same bucket


def test_idempotency_keys_are_per_transport(tmp_path: Path) -> None:
    """The fingerprint is of each transport's own bytes (an HTTP body, MCP arguments), so a
    key is scoped to its transport: the same key over HTTP and MCP is two runs, never a
    false 409."""

    from tests.seek.test_mcp_server import TOOL_NAME as _TOOL
    from tests.seek.test_mcp_server import session

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    drv = ScriptedDriver(s)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))
    b = body(idempotency_key="both")
    with TestClient(app) as c:
        wait_ready(c)
        first = c.post("/v1/seek", json=b, headers=AUTH)
        assert first.status_code == 200

        async def over_mcp() -> Any:
            async with session(app, AUTH) as mcp:
                return await mcp.call_tool(_TOOL, b)

        result = c.portal.call(over_mcp)  # type: ignore[union-attr]
        assert result.isError is False
        again = c.post("/v1/seek", json=b, headers=AUTH)
    assert drv.calls == 2 and again.json() == first.json()


# ----------------------------------------------------------------- review minors: waits, shutdown


async def asgi_post(
    app: Any, path: str, payload: dict[str, Any], headers: dict[str, str] = AUTH
) -> tuple[int, bytes]:
    """POST straight into the ASGI app; (status, body) once the app returns."""
    data = json.dumps(payload).encode()
    scope = asgi_scope(path, data)
    scope["headers"] = [h for h in scope["headers"] if h[0] != b"authorization"] + [
        (k.lower().encode(), v.encode()) for k, v in headers.items()
    ]
    sent: list[dict[str, Any]] = []
    requested = False

    async def receive() -> dict[str, Any]:
        nonlocal requested
        if not requested:
            requested = True
            return {"type": "http.request", "body": data, "more_body": False}
        await asyncio.Event().wait()  # never disconnects
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


def test_a_stream_waiting_on_a_claim_is_open_and_heartbeating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes_mod, "HEARTBEAT_S", 0.05)
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))
    b = body(idempotency_key="wait-stream")
    seen: list[str] = []

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            first = asyncio.create_task(asgi_post(app, "/v1/seek/stream", b))
            await asyncio.to_thread(drv.entered.wait, 5)

            def on_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    seen.append(f"start:{gate.is_set()}")
                chunk = message.get("body", b"")
                if chunk.startswith(b":") and not gate.is_set():
                    seen.append("ping")
                if b"event: answer" in chunk:
                    seen.append("answer")

            asyncio.get_running_loop().call_later(0.4, gate.set)
            await asgi_stream(app, json.dumps(b).encode(), on_send)
            await first

    asyncio.run(scenario())
    assert seen[0] == "start:False"  # the response opened while the first run was held
    assert "ping" in seen and seen[-1] == "answer" and drv.calls == 1


def test_a_waiter_whose_key_is_revoked_stops_waiting(tmp_path: Path) -> None:
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))
    b = body(idempotency_key="revoked")

    async def scenario() -> tuple[int, bytes]:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            first = asyncio.create_task(asgi_post(app, "/v1/seek", b))
            await asyncio.to_thread(drv.entered.wait, 5)
            waiter = asyncio.create_task(asgi_post(app, "/v1/seek", b))
            await asyncio.sleep(0.3)
            raw = json.loads(s.tenants_file.read_text())
            raw["tenants"] = [t for t in raw["tenants"] if t["id"] != "acme"]
            s.tenants_file.write_text(json.dumps(raw))
            result = await asyncio.wait_for(waiter, 5)  # within the reload interval + a poll
            gate.set()
            await first
            return result

    status, payload = asyncio.run(scenario())
    assert status == 401 and json.loads(payload)["error"]["code"] == "unauthorized"


def test_revocation_takes_effect_at_the_api(make_client: Any, tmp_path: Path) -> None:
    c = make_client()
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 200
    raw = json.loads((tmp_path / "tenants.json").read_text())
    raw["tenants"] = [t for t in raw["tenants"] if t["id"] != "acme"]
    (tmp_path / "tenants.json").write_text(json.dumps(raw))
    t0 = time.monotonic()
    while c.get("/v1/runs/run_" + "0" * 32, headers=AUTH).status_code != 401:
        assert time.monotonic() - t0 < 3
        time.sleep(0.05)
    assert c.post("/v1/seek", json=body(), headers=AUTH).status_code == 401
    assert c.post("/v1/seek", json=body(), headers=OTHER).status_code == 200


def test_shutdown_drains_runs_in_flight(tmp_path: Path) -> None:
    s = cfg(tmp_path, shutdown_grace_s=10.0)
    write_tenants(s.tenants_file)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))
    out: dict[str, Any] = {}

    async def scenario() -> None:
        ctx = app.router.lifespan_context(app)
        await ctx.__aenter__()
        await until_ready(app)
        run = asyncio.create_task(asgi_post(app, "/v1/seek", body()))
        await asyncio.to_thread(drv.entered.wait, 5)
        closing = asyncio.create_task(ctx.__aexit__(None, None, None))
        await asyncio.sleep(0.1)
        out["late"] = await asgi_post(app, "/v1/seek", body())  # while draining
        assert not closing.done()  # waiting for the run
        gate.set()
        out["run"] = await run
        await asyncio.wait_for(closing, 5)

    asyncio.run(scenario())
    status, payload = out["late"]
    assert status == 503 and json.loads(payload)["error"]["code"] == "shutting_down"
    assert out["run"][0] == 200
    rid = json.loads(out["run"][1])["run_id"]
    assert FileRunStore(tmp_path / "runs").get("acme", rid) is not None


def test_shutdown_after_its_grace_releases_the_claims_of_unfinished_runs(tmp_path: Path) -> None:
    s = cfg(tmp_path, shutdown_grace_s=0.3)
    write_tenants(s.tenants_file)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))
    b = body(idempotency_key="unfinished")

    async def scenario() -> float:
        ctx = app.router.lifespan_context(app)
        await ctx.__aenter__()
        await until_ready(app)
        run = asyncio.create_task(asgi_post(app, "/v1/seek", b))
        await asyncio.to_thread(drv.entered.wait, 5)
        t0 = time.monotonic()
        await asyncio.wait_for(ctx.__aexit__(None, None, None), 5)
        took = time.monotonic() - t0
        run.cancel()
        return took

    took = asyncio.run(scenario())
    try:
        assert 0.25 <= took < 3
        claim = FileRunStore(tmp_path / "runs").claim("acme", "http:unfinished", "fp", "run_x")
        assert claim.owner  # released: a retry elsewhere need not wait for it to go stale
    finally:
        gate.set()
        # The released run still finishes on its worker thread: wait for it here, or its
        # model-call threads start during the NEXT test (and are blamed on it).
        assert drv.done.wait(10)


def test_shutdown_grace_default(tmp_path: Path) -> None:
    assert cfg(tmp_path).shutdown_grace_s == 330.0


def test_an_unhandled_exception_is_answered_and_logged_redacted_never_reraised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Starlette's ServerErrorMiddleware re-raises after its handler, and uvicorn then logs
    the exception's text. The app answers 500 itself and logs one redacted line."""
    caplog.set_level(logging.DEBUG)
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, "ok"))

    async def boom(request: Any) -> None:  # a plain Starlette endpoint
        raise RuntimeError(request.headers["x-data"])  # request data in the message

    app.router.add_route("/_boom", boom)
    data = "secret-in-text https://u:pw@h/x?api_key=sk-zzzzzzzzzzzzzzzzzzzz"  # pragma: allowlist secret
    with TestClient(app, raise_server_exceptions=True) as c:  # a re-raise would raise here
        r = c.get("/_boom", headers={"x-data": data})
    assert r.status_code == 500 and r.json() == {
        "error": {"code": "internal", "message": "internal error"}
    }
    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "RuntimeError" in logged
    assert "secret-in-text" not in logged and "sk-zzzz" not in logged and "pw@" not in logged


def test_authentication_runs_off_the_event_loop(
    make_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tenants file is stat'ed and re-read on change: file IO, so never on the loop."""
    c = make_client()
    svc = c.app.state.service  # type: ignore[attr-defined]
    threads: list[str] = []
    real = svc.tenants.authenticate

    def spy(token: Any) -> Any:
        threads.append(threading.current_thread().name)
        return real(token)

    monkeypatch.setattr(svc.tenants, "authenticate", spy)
    loop_thread = c.portal.call(lambda: threading.current_thread().name)  # type: ignore[union-attr]
    c.post("/v1/seek", json=body(), headers=AUTH)
    c.get("/v1/runs/run_" + "0" * 32, headers=AUTH)
    c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers=AUTH)
    assert threads and loop_thread not in threads


# ----------------------------------------------------------------- claims and threads


def test_a_run_whose_process_died_is_run_lost(make_client: Any, tmp_path: Path) -> None:
    c = make_client()
    rid = "run_" + "c" * 32
    d = tmp_path / "runs" / "acme" / "runs" / rid
    d.mkdir(parents=True)
    old = time.time() - 7200
    (d / "pending.json").write_text(json.dumps({"started_at": old}))
    os.utime(d / "pending.json", (old, old))
    r = c.get(f"/v1/runs/{rid}", headers=AUTH)
    assert r.status_code == 404 and r.json()["error"]["code"] == "run_lost"


class SlowClaimStore(FileRunStore):
    """A store whose claim takes a while (a slow disk, an NFS flock)."""

    def claim(self, *a: Any, **k: Any) -> Any:
        c = super().claim(*a, **k)
        time.sleep(0.4)
        return c


def _idem_state(tmp_path: Path) -> tuple[list[str], list[str]]:
    idem = tmp_path / "runs" / "acme" / "idem"
    claims = (
        [json.loads(p.read_text())["run_id"] for p in idem.glob("*.json")] if idem.is_dir() else []
    )
    runs_dir = tmp_path / "runs" / "acme" / "runs"
    stored = [p.parent.name for p in runs_dir.glob("*/run.json")] if runs_dir.is_dir() else []
    return claims, stored


def test_a_client_leaving_the_stream_mid_claim_leaves_no_orphaned_claim(tmp_path: Path) -> None:
    """The stream opens before the claim; a client that leaves while the claim call is in
    its thread must not leave an owner claim with no run behind it (a retry would wait for
    it to go stale)."""
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    drv = ScriptedDriver(s)
    store = SlowClaimStore(s.runstore_dir)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"), store=store)
    b = body(idempotency_key="leave-early")
    out: dict[str, Any] = {}

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            gone = asyncio.Event()

            def on_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    asyncio.get_running_loop().call_later(0.1, gone.set)  # mid-claim

            await asgi_stream(app, json.dumps(b).encode(), on_send, gone)
            for _ in range(200):
                claims, stored = _idem_state(tmp_path)
                if not claims or set(claims) <= set(stored):
                    break
                await asyncio.sleep(0.05)
            out["state"] = _idem_state(tmp_path)
            t0 = time.monotonic()
            out["retry"] = await asyncio.wait_for(asgi_post(app, "/v1/seek", b), 10)
            out["retry_s"] = time.monotonic() - t0

    asyncio.run(scenario())
    claims, stored = out["state"]
    assert set(claims) <= set(stored)  # no claim without its run
    assert out["retry"][0] == 200 and out["retry_s"] < 3  # the retry proceeds at once


def test_an_mcp_client_leaving_mid_claim_leaves_no_orphaned_claim(tmp_path: Path) -> None:
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    drv = ScriptedDriver(s)
    store = SlowClaimStore(s.runstore_dir)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"), store=store)
    args = body(idempotency_key="mcp-leave")
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "seek_information", "arguments": args},
    }
    out: dict[str, Any] = {}

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            data = json.dumps(call).encode()
            scope = asgi_scope("/mcp", data)
            scope["headers"].append((b"accept", b"application/json, text/event-stream"))
            phase = 0

            async def receive() -> dict[str, Any]:
                nonlocal phase
                phase += 1
                if phase == 1:
                    return {"type": "http.request", "body": data, "more_body": False}
                await asyncio.sleep(0.1)  # the claim call is in its thread now
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                pass

            await asyncio.wait_for(app(scope, receive, send), 5)
            for _ in range(200):
                claims, stored = _idem_state(tmp_path)
                if not claims or set(claims) <= set(stored):
                    break
                await asyncio.sleep(0.05)
            out["state"] = _idem_state(tmp_path)
            out["claim_seen"] = bool(claims)

    asyncio.run(scenario())
    claims, stored = out["state"]
    assert set(claims) <= set(stored)


def test_store_and_tenants_io_run_on_their_own_bounded_executor(
    make_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slow storage must not stall the default executor (probe, validation) or the loop."""
    s = cfg(tmp_path, io_threads=3)
    c = make_client(settings=s)
    svc = c.app.state.service  # type: ignore[attr-defined]
    assert svc.io_pool._max_workers == 3
    names: dict[str, set[str]] = {}

    def spy(label: str, fn: Any) -> Any:
        def wrapped(*a: Any, **k: Any) -> Any:
            names.setdefault(label, set()).add(threading.current_thread().name)
            return fn(*a, **k)

        return wrapped

    monkeypatch.setattr(svc.tenants, "authenticate", spy("auth", svc.tenants.authenticate))
    monkeypatch.setattr(svc.store, "claim", spy("claim", svc.store.claim))
    monkeypatch.setattr(svc.store, "get", spy("get", svc.store.get))
    monkeypatch.setattr(svc.store, "check_writable", spy("check", svc.store.check_writable))
    c.post("/v1/seek", json=body(idempotency_key="io"), headers=AUTH)
    c.post("/v1/seek", json=body(idempotency_key="io"), headers=AUTH)  # replay: a store read
    c.get("/v1/runs/run_" + "0" * 32, headers=AUTH)
    c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers=AUTH)
    c.portal.call(lambda: asyncio.sleep(0))  # type: ignore[union-attr]
    for label in ("auth", "claim", "get"):
        assert names[label] and all(n.startswith("seek-io") for n in names[label]), (label, names)


def test_the_io_executor_default(tmp_path: Path) -> None:
    assert cfg(tmp_path).io_threads == 16


def test_the_app_prewarms_registered_collections(tmp_path: Path) -> None:
    from tests.seek.test_driver import LLMs as _LLMs

    from pinq_service.sources.hosted import CollectionRegistry

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    CollectionRegistry(s.collections_dir).register("acme", "wiki", [{"id": "1", "text": "t"}])
    app = create_app(s, llm_factory=_LLMs(HAPPY), probe=lambda: ProbeResult(True, ""))
    with TestClient(app):
        registry = app.state.source_factory.registry
        for _ in range(300):  # no request, no get: only the prewarm can load it
            if registry._cache:
                break
            time.sleep(0.01)
        assert [k[:2] for k in registry._cache] == [("acme", "wiki")]
