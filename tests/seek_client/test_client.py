"""SeekClient over `httpx.MockTransport`: requests, results, errors, the key, timeouts, retries.

No sleep is real: `pinq_seek_client._retry.sleep` is replaced by a recorder, and the clock
advances by what it records.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

import httpx
import pytest
from pinq_seek_client import (
    USER_AGENT,
    AuthError,
    BadRequest,
    Busy,
    ClientTimeout,
    Forbidden,
    FormatRefused,
    GatewayError,
    IdempotencyConflict,
    IdempotencyInProgress,
    InvalidResponse,
    Limits,
    LimitsRefused,
    MethodNotAllowed,
    NotReady,
    NoUsableSources,
    PayloadTooLarge,
    RateLimited,
    Readiness,
    RequestTimeout,
    RetryPolicy,
    RunInProgress,
    RunLost,
    RunNotFound,
    SeekClient,
    SeekError,
    SeekResult,
    ServerError,
    ServiceUnavailable,
    ShuttingDown,
    StoreUnavailable,
    TransportError,
    UnknownError,
    UpstreamUnavailable,
    ValidationFailed,
    Want,
    _retry,
)
from pinq_seek_client._secret import Secret
from tests.seek_client._helpers import BASE, KEY, KEY_PATTERN, Recorder, err, ok
from tests.seek_client._samples import CITING
from tests.seek_client.conftest import Clock


def client(recorder: Recorder, **kw: Any) -> SeekClient:
    return SeekClient(BASE, KEY, transport=httpx.MockTransport(recorder), **kw)


# ----------------------------------------------------------------------------- requests


def test_seek_posts_the_request_and_parses_the_result() -> None:
    rec = Recorder(ok())
    with client(rec) as c:
        result = c.seek("Who founded Tesla?")
    assert isinstance(result, SeekResult) and result.run_id == CITING["run_id"]
    (req,) = rec.requests
    assert req.method == "POST" and req.url == f"{BASE}/v1/seek"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert req.headers["user-agent"] == USER_AGENT
    assert req.headers["content-type"] == "application/json"
    (body,) = rec.bodies()
    assert set(body) == {"need", "idempotency_key"}  # context "" and the unset parts left out
    assert body["need"] == "Who founded Tesla?"


def test_seek_sends_exactly_what_the_caller_set() -> None:
    rec = Recorder(ok())
    source = {"type": "hosted", "collection": "wiki"}
    with client(rec) as c:
        c.seek(
            "need",
            context="what I know",
            want=Want(max_words=40, include_evidence=False),
            sources=[source],
            limits=Limits(deadline_ms=45000),
            idempotency_key="history-ch3-q7",
        )
        c.seek("need", want={"answer_style": "list"}, limits={"max_questions": 3})
    first, second = rec.bodies()
    assert first == {
        "need": "need",
        "context": "what I know",
        "want": {"max_words": 40, "include_evidence": False},
        "sources": [source],
        "limits": {"deadline_ms": 45000},
        "idempotency_key": "history-ch3-q7",
    }
    assert second["want"] == {"answer_style": "list"} and second["limits"] == {"max_questions": 3}


def test_the_body_is_canonical_so_the_same_request_replays_under_its_key() -> None:
    """The service fingerprints the raw bytes: the same logical request must give the same
    bytes, whatever order the caller's dicts were written in."""
    rec = Recorder(ok())
    with client(rec) as c:
        c.seek("n", want={"max_words": 5, "answer_style": "list"}, idempotency_key="k-1")
        c.seek("n", want={"answer_style": "list", "max_words": 5}, idempotency_key="k-1")
    assert rec.requests[0].content == rec.requests[1].content


def test_a_generated_idempotency_key_matches_the_service_pattern_and_is_new_per_call() -> None:
    rec = Recorder(ok())
    with client(rec) as c:
        c.seek("a")
        c.seek("a")
    keys = [b["idempotency_key"] for b in rec.bodies()]
    assert all(KEY_PATTERN.fullmatch(k) for k in keys) and keys[0] != keys[1]


@pytest.mark.parametrize("key", ["", "has space", "a/b", "x" * 129, "ключ"])
def test_an_invalid_idempotency_key_is_refused_before_any_request(key: str) -> None:
    rec = Recorder(ok())
    with client(rec) as c, pytest.raises(ValueError, match="idempotency_key"):
        c.seek("a", idempotency_key=key)
    assert rec.requests == []


def test_get_run_reads_a_stored_run_a_running_one_and_a_missing_one() -> None:
    running = httpx.Response(202, json={"run_id": "run_x", "status": "running"})
    rec = Recorder(ok(), running, err(404, "not_found"), err(404, "run_lost"))
    with client(rec) as c:
        assert c.get_run("run_x").run_id == CITING["run_id"]
        progress = c.get_run("run_x")
        assert isinstance(progress, RunInProgress) and progress.run_id == "run_x"
        with pytest.raises(RunNotFound) as missing:
            c.get_run("run_x")
        assert not isinstance(missing.value, RunLost)
        with pytest.raises(RunLost):
            c.get_run("run_x")
    assert [r.method for r in rec.requests] == ["GET"] * 4
    assert rec.requests[0].url == f"{BASE}/v1/runs/run_x"


def test_get_run_quotes_the_run_id_into_one_path_segment() -> None:
    rec = Recorder(err(404, "not_found"))
    with client(rec) as c, pytest.raises(RunNotFound):
        c.get_run("../healthz")
    assert rec.requests[0].url.raw_path == b"/v1/runs/..%2Fhealthz"


def test_health_and_ready_send_no_key() -> None:
    rec = Recorder(
        httpx.Response(200, json={"status": "ok"}),
        httpx.Response(200, json={"ready": True, "detail": "probe ok", "profile": "gateway"}),
        httpx.Response(503, json={"ready": False, "reason": "probe failed", "profile": None}),
        httpx.Response(503, text="Service Unavailable"),
    )
    with client(rec) as c:
        assert c.health() == {"status": "ok"}
        assert c.ready() == Readiness(ready=True, detail="probe ok", profile="gateway")
        assert c.ready() == Readiness(ready=False, detail="probe failed", profile=None)
        with pytest.raises(ServiceUnavailable):
            c.ready()
    assert [r.url.path for r in rec.requests] == ["/healthz", "/readyz", "/readyz", "/readyz"]
    assert all("authorization" not in r.headers for r in rec.requests)


def test_a_base_url_with_a_path_prefix_keeps_it() -> None:
    rec = Recorder(ok())
    with SeekClient(f"{BASE}/seek/", KEY, transport=httpx.MockTransport(rec)) as c:
        c.seek("n")
    assert rec.requests[0].url == f"{BASE}/seek/v1/seek"


# ----------------------------------------------------------------------------- errors

ERRORS = [
    (400, "bad_request", BadRequest),
    (401, "unauthorized", AuthError),
    (403, "forbidden", Forbidden),
    (404, "not_found", RunNotFound),
    (404, "run_lost", RunLost),
    (405, "method_not_allowed", MethodNotAllowed),
    (408, "request_timeout", RequestTimeout),
    (409, "idempotency_conflict", IdempotencyConflict),
    (409, "idempotency_in_progress", IdempotencyInProgress),
    (413, "too_large", PayloadTooLarge),
    (422, "validation", ValidationFailed),
    (422, "limits", LimitsRefused),
    (422, "format", FormatRefused),
    (422, "no_usable_sources", NoUsableSources),
    (429, "rate_limited", RateLimited),
    (500, "internal", ServerError),
    (503, "not_ready", NotReady),
    (503, "busy", Busy),
    (503, "store_unavailable", StoreUnavailable),
    (503, "shutting_down", ShuttingDown),
    (503, "upstream_unavailable", UpstreamUnavailable),
]


@pytest.mark.parametrize(("status", "code", "cls"), ERRORS)
def test_each_error_code_raises_its_class(status: int, code: str, cls: type[SeekError]) -> None:
    rec = Recorder(err(status, code, run_id="run_e"))
    with client(rec, retry=RetryPolicy(max_attempts=1)) as c, pytest.raises(cls) as info:
        c.seek("n", idempotency_key="key-1")
    e = info.value
    assert type(e) is cls
    assert (e.code, e.status, e.run_id, e.message) == (code, status, "run_e", f"{code} message")
    assert e.idempotency_key == "key-1"
    assert e.body == {"code": code, "message": f"{code} message", "run_id": "run_e"}
    assert json.loads(e.tool_text()) == {"error": e.body}


def test_error_details_validation_warnings_stage() -> None:
    details = [{"loc": ["need"], "msg": "Field required", "type": "missing"}]
    rec = Recorder(
        err(422, "validation", errors=details),
        err(422, "no_usable_sources", warnings=["source kb failed to open: x"]),
        httpx.Response(
            503,
            json={"error": {"code": "upstream_unavailable", "stage": "questioner", "message": "m"}},
        ),
    )
    with client(rec, retry=RetryPolicy(max_attempts=1)) as c:
        with pytest.raises(ValidationFailed) as v:
            c.seek("n")
        with pytest.raises(NoUsableSources) as n:
            c.seek("n")
        with pytest.raises(UpstreamUnavailable) as u:
            c.seek("n")
    assert v.value.errors == tuple(details)
    assert n.value.warnings == ("source kb failed to open: x",)
    assert u.value.stage == "questioner"


def test_a_non_json_502_from_a_proxy_is_a_typed_error_not_a_decode_crash() -> None:
    html = "<html><body><h1>502 Bad Gateway</h1></body></html>"
    rec = Recorder(httpx.Response(502, text=html, headers={"content-type": "text/html"}))
    with client(rec, retry=RetryPolicy(max_attempts=1)) as c, pytest.raises(GatewayError) as info:
        c.seek("n")
    e = info.value
    assert (e.status, e.code, e.body) == (502, None, html)
    assert json.loads(e.tool_text())["error"]["code"] == "http_error"
    assert json.loads(e.tool_text())["error"]["status"] == 502


@pytest.mark.parametrize(
    ("status", "body", "cls"),
    [
        (400, "Invalid HTTP request received.", BadRequest),  # uvicorn's own 400: no JSON
        (418, "teapot", UnknownError),
        (404, "<html>not here</html>", UnknownError),  # no Seek object: not a run's 404
        (503, '{"error": "not an object"}', ServiceUnavailable),
        (429, '{"error": {"code": "quota", "message": "m"}}', RateLimited),  # unknown code
    ],
)
def test_bodies_without_a_known_error_object_fall_back_to_the_status(
    status: int, body: str, cls: type[SeekError]
) -> None:
    rec = Recorder(httpx.Response(status, text=body))
    with client(rec, retry=RetryPolicy(max_attempts=1)) as c, pytest.raises(cls) as info:
        c.seek("n")
    assert type(info.value) is cls and info.value.status == status


def test_a_success_status_without_a_seek_response_is_an_invalid_response() -> None:
    rec = Recorder(
        httpx.Response(200, text="<html>login</html>"), httpx.Response(200, json={"x": 1})
    )
    with client(rec) as c:
        for _ in range(2):
            with pytest.raises(InvalidResponse):
                c.seek("n")
    assert len(rec.requests) == 2  # never retried


# ----------------------------------------------------------------------------- the key


def test_secret_masks_its_value() -> None:
    s = Secret(KEY)
    assert KEY not in repr(s) and KEY not in str(s) and s.reveal() == KEY
    assert not hasattr(s, "__dict__")
    for bad in ("", "a\nb", "a\rb", " lead"):
        with pytest.raises(ValueError):
            Secret(bad)


def test_the_key_is_in_no_repr_str_vars_error_or_log(caplog: pytest.LogCaptureFixture) -> None:
    echo = f"<html>proxy saw Authorization: Bearer {KEY}</html>"
    lost = httpx.ReadTimeout("timed out")
    rec = Recorder(lost, httpx.Response(503, text=echo), lost, lost)
    caplog.set_level(logging.DEBUG)
    c = client(rec, retry=RetryPolicy(max_attempts=2))
    with pytest.raises(ServiceUnavailable) as first:
        c.seek("n")  # a lost response, retried, then a proxy page that echoes the key
    with pytest.raises(ClientTimeout) as second:
        c.seek("n")  # two lost responses
    seen = [repr(c), str(c), repr(vars(c)), caplog.text]
    for e in (first.value, second.value):
        seen += [str(e), repr(e), e.tool_text(), repr(e.body), repr(vars(e))]
        assert e.__cause__ is None and e.__suppress_context__  # no httpx request attached
    assert any("retry" in r.getMessage() for r in caplog.records), "retries were not logged"
    for text in seen:
        assert KEY not in text, text
    assert "Bearer ***" in first.value.body  # the echoed key was removed from the page
    c.close()


# ----------------------------------------------------------------------------- timeouts


def _read_timeout(request: httpx.Request) -> float:
    return request.extensions["timeout"]["read"]


def test_the_seek_timeout_is_the_deadline_plus_the_grace() -> None:
    rec = Recorder(ok())
    with client(rec) as c:
        c.seek("n")  # the service's default deadline, 60 s
        c.seek("n", limits=Limits(deadline_ms=120000))
        c.seek("n", limits={"deadline_ms": 300000})
        c.get_run("run_x")
    assert [_read_timeout(r) for r in rec.requests] == [95.0, 155.0, 335.0, 30.0]


def test_the_default_deadline_and_the_grace_are_settable() -> None:
    rec = Recorder(ok())
    with client(rec, default_deadline_ms=90000, deadline_grace_s=10, timeout=5) as c:
        c.seek("n")
        c.health()
    assert [_read_timeout(r) for r in rec.requests] == [100.0, 5.0]


def test_a_timeout_with_no_response_is_a_client_timeout_carrying_the_key() -> None:
    rec = Recorder(httpx.ReadTimeout("timed out"))
    with client(rec, retry=RetryPolicy(max_attempts=2)) as c, pytest.raises(ClientTimeout) as info:
        c.seek("n", idempotency_key="lost-1")
    assert info.value.idempotency_key == "lost-1" and info.value.code == "client_timeout"
    assert len(rec.requests) == 2


def test_a_refused_connection_is_a_transport_error() -> None:
    rec = Recorder(httpx.ConnectError("connection refused"))
    with client(rec, retry=RetryPolicy(max_attempts=3)) as c, pytest.raises(TransportError) as info:
        c.seek("n")
    assert not isinstance(info.value, ClientTimeout) and info.value.code == "transport_error"
    assert len(rec.requests) == 3


# ----------------------------------------------------------------------------- retries


@pytest.mark.parametrize(
    "first",
    [
        httpx.ReadTimeout("lost"),
        httpx.ReadError("reset"),
        httpx.RemoteProtocolError("closed"),
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("slow"),
    ],
)
def test_a_retry_after_a_lost_response_reuses_the_key_and_the_bytes(first: Exception) -> None:
    rec = Recorder(first, ok())
    with client(rec) as c:
        assert c.seek("n", context="c").run_id == CITING["run_id"]
    a, b = rec.requests
    assert a.content == b.content and json.loads(a.content)["idempotency_key"]


RETRIED = [
    err(408, "request_timeout"),
    err(429, "rate_limited", headers={"Retry-After": "1"}),
    httpx.Response(502, text="bad gateway"),
    err(503, "not_ready", headers={"Retry-After": "5"}),
    err(503, "busy", headers={"Retry-After": "1"}),
    err(503, "store_unavailable", headers={"Retry-After": "5"}),
    err(503, "shutting_down", headers={"Retry-After": "1"}),
    err(503, "upstream_unavailable", stage="drafter"),
    httpx.Response(504, text="gateway timeout"),
    err(409, "idempotency_in_progress", headers={"Retry-After": "5"}),
]


@pytest.mark.parametrize("refusal", RETRIED, ids=lambda r: f"{r.status_code}")
def test_what_is_safe_to_retry_is_retried(refusal: httpx.Response) -> None:
    rec = Recorder(refusal, ok())
    with client(rec) as c:
        c.seek("n")
    assert len(rec.requests) == 2 and rec.requests[0].content == rec.requests[1].content


NOT_RETRIED = [
    (err(400, "bad_request"), BadRequest),
    (err(401, "unauthorized"), AuthError),
    (err(403, "forbidden"), Forbidden),
    (err(404, "not_found"), RunNotFound),
    (err(409, "idempotency_conflict"), IdempotencyConflict),
    (err(413, "too_large"), PayloadTooLarge),
    (err(422, "validation", errors=[]), ValidationFailed),
    (err(422, "limits"), LimitsRefused),
    (err(500, "internal"), ServerError),
]


@pytest.mark.parametrize(("refusal", "cls"), NOT_RETRIED, ids=lambda x: str(x))
def test_what_is_not_safe_to_retry_is_raised_at_once(
    refusal: httpx.Response, cls: type[SeekError], clock: Clock
) -> None:
    rec = Recorder(refusal, ok())
    with client(rec) as c, pytest.raises(cls):
        c.seek("n")
    assert len(rec.requests) == 1 and clock.slept == []


def test_retry_after_is_honoured(clock: Clock) -> None:
    rec = Recorder(err(429, "rate_limited", headers={"Retry-After": "7"}), ok())
    with client(rec) as c:
        c.seek("n")
    assert len(clock.slept) == 1 and clock.slept[0] >= 7


def test_a_retry_after_date_is_honoured(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    from pinq_seek_client import errors

    monkeypatch.setattr(errors, "wall_clock", lambda: 1_700_000_000.0)
    date = "Tue, 14 Nov 2023 22:13:30 GMT"  # 10 s after the frozen wall clock
    rec = Recorder(err(503, "busy", headers={"Retry-After": date}), ok())
    with client(rec) as c:
        c.seek("n")
    assert len(clock.slept) == 1 and 10 <= clock.slept[0] < 11


def test_a_hostile_retry_after_is_not_waited_for(clock: Clock) -> None:
    """Even with a time budget that would allow it: the cap alone refuses the wait."""
    rec = Recorder(err(429, "rate_limited", headers={"Retry-After": "86400"}), ok())
    policy = RetryPolicy(total_timeout=10**7)
    with client(rec, retry=policy) as c, pytest.raises(RateLimited) as info:
        c.seek("n")
    assert info.value.retry_after == 86400 and clock.slept == [] and len(rec.requests) == 1


def test_the_retry_after_cap_is_the_policys(clock: Clock) -> None:
    rec = Recorder(err(429, "rate_limited", headers={"Retry-After": "20"}), ok())
    with client(rec, retry=RetryPolicy(max_retry_after=10)) as c, pytest.raises(RateLimited):
        c.seek("n")
    rec = Recorder(err(429, "rate_limited", headers={"Retry-After": "20"}), ok())
    with client(rec, retry=RetryPolicy(max_retry_after=30)) as c:
        c.seek("n")
    assert clock.slept and clock.slept[-1] >= 20


def test_attempts_are_bounded(clock: Clock) -> None:
    rec = Recorder(err(503, "busy", headers={"Retry-After": "1"}))
    with client(rec, retry=RetryPolicy(max_attempts=5)) as c, pytest.raises(Busy):
        c.seek("n")
    assert len(rec.requests) == 5 and len(clock.slept) == 4


def test_the_total_time_budget_bounds_the_retries(clock: Clock) -> None:
    rec = Recorder(err(503, "busy", headers={"Retry-After": "2"}))
    policy = RetryPolicy(max_attempts=100, total_timeout=7)
    with client(rec, retry=policy) as c, pytest.raises(Busy):
        c.seek("n")
    assert sum(clock.slept) <= 7 and len(rec.requests) < 100


def test_an_attempt_never_outlives_the_budget(clock: Clock) -> None:
    rec = Recorder(err(503, "busy", headers={"Retry-After": "1"}), ok())
    with client(rec, retry=RetryPolicy(total_timeout=40)) as c:
        c.seek("n")  # the attempt timeout would be 95 s; 39 s of the budget is left
    assert _read_timeout(rec.requests[1]) <= 40 - clock.slept[0]


def test_backoff_is_full_jitter_under_a_doubling_cap(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    highs: list[float] = []

    def uniform(low: float, high: float) -> float:
        highs.append(high)
        return high

    monkeypatch.setattr(_retry, "uniform", uniform)
    rec = Recorder(httpx.Response(502, text="x"))
    policy = RetryPolicy(max_attempts=7, initial_backoff=0.5, max_backoff=4.0)
    with client(rec, retry=policy) as c, pytest.raises(GatewayError):
        c.seek("n")
    assert highs == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0] and clock.slept == highs


def test_get_run_is_retried_too_and_health_is_not() -> None:
    rec = Recorder(err(503, "busy"), ok())
    with client(rec) as c:
        c.get_run("run_x")
    assert len(rec.requests) == 2
    rec = Recorder(httpx.ConnectError("refused"), httpx.Response(200, json={"status": "ok"}))
    with client(rec) as c, pytest.raises(TransportError):
        c.health()
    assert len(rec.requests) == 1


# ----------------------------------------------------------------------------- the pool


def test_one_client_serves_many_threads() -> None:
    seen: list[str] = []
    lock = threading.Lock()

    def answer(request: httpx.Request) -> httpx.Response:
        key = json.loads(request.content)["idempotency_key"]
        with lock:
            seen.append(key)
        return httpx.Response(200, json=dict(CITING, run_id=f"run_{key}"))

    rec = Recorder(answer)
    results: dict[int, list[str]] = {}
    with client(rec) as c:

        def work(i: int) -> None:
            results[i] = [c.seek(f"need {i}").run_id for _ in range(5)]

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
    assert sorted(results) == list(range(8))
    assert len(seen) == len(set(seen)) == 40
    assert {r for runs in results.values() for r in runs} == {f"run_{k}" for k in seen}


def test_a_closed_client_refuses_to_send() -> None:
    rec = Recorder(ok())
    with client(rec) as c:
        pass
    with pytest.raises(RuntimeError):
        c.seek("n")
