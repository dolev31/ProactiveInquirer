"""scripts/seek/load.py: the gate 4 load client (fresh tasks, the cache-bypassing nonce)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from scripts.seek import load

TASKS = [{"task_id": f"t{i}", "question": f"Question {i}?"} for i in range(6)]


def write_tasks(path: Path, tasks: list[dict[str, str]] = TASKS) -> Path:
    path.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    return path


def write_keys(d: Path, n: int = 2) -> Path:
    d.mkdir()
    for i in range(1, n + 1):
        (d / f"t{i}.key").write_text(f"key-{i}\n")
    return d


class Service:
    """A fake /v1/seek: records each request, answers 200 with a minimal response."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"auth": request.headers["authorization"], "body": body})
        n = len(self.requests)
        return httpx.Response(
            200,
            json={
                "run_id": f"run_{n}",
                "stop_reason": "done",
                "usage": {
                    "questions": 2,
                    "tool_calls": 2,
                    "latency_ms_by_stage": {"total": 1000},
                    "cost_usd": 0.001,
                    "cut_calls_by_role": {},
                    "cost_unknown_calls": 0,
                },
                "answer": {"produced": True, "hedged": False, "citation_map": {"E1": "u"}},
                "evidence": [{"id": "u"}],
                "warnings": [],
            },
        )


def run_main(tmp_path: Path, *extra: str, service: Service | None = None) -> tuple[int, Service]:
    svc = service or Service()
    keys = tmp_path / "keys"
    if not keys.exists():
        write_keys(keys)
    argv = [
        "--keys",
        str(keys),
        "--tasks",
        str(write_tasks(tmp_path / "tasks.jsonl")),
        "--out",
        str(tmp_path / "load.jsonl"),
        "--n",
        "3",
        *extra,
    ]
    return load.main(argv, transport=httpx.MockTransport(svc)), svc


def rows(tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (tmp_path / "load.jsonl").read_text().splitlines()]


# ----------------------------------------------------------------- task selection


def test_fresh_tasks_skip_every_task_an_earlier_stage_sent(tmp_path: Path) -> None:
    gate_root = tmp_path / "gate"
    gate_root.mkdir()
    (gate_root / "_gate1_units.musique.json").write_text(
        json.dumps([{"task_id": "t0", "seed": 0}, {"task_id": "t0", "seed": 1}])
    )
    prior = tmp_path / "prior_load.jsonl"
    prior.write_text(json.dumps({"config": {}, "task_id": "t2"}) + "\n")
    used = load.used_task_ids([gate_root, prior])
    assert used == {"t0", "t2"}
    picked = load.select_tasks(TASKS, 3, exclude=used)
    assert [t["task_id"] for t in picked] == ["t1", "t3", "t4"]  # file order
    assert [t["task_id"] for t in load.select_tasks(TASKS, 2)] == ["t0", "t1"]


def test_too_few_fresh_tasks_is_refused(tmp_path: Path) -> None:
    with pytest.raises(load.LoadError, match="only 2 unused"):
        load.select_tasks(TASKS, 3, exclude={"t0", "t1", "t2", "t3"})


def test_a_used_directory_must_be_a_gate_root(tmp_path: Path) -> None:
    with pytest.raises(load.LoadError):
        load.used_task_ids([tmp_path])
    with pytest.raises(load.LoadError):
        load.used_task_ids([tmp_path / "missing"])


# ----------------------------------------------------------------- the nonce


def test_without_no_cache_the_need_is_the_question_exactly() -> None:
    body = load.request_body(TASKS[1], {"concurrency": 4, "deadline_ms": 60000}, collection="c")
    assert body == {
        "need": "Question 1?",
        "sources": [{"type": "hosted", "collection": "c"}],
        "limits": {"deadline_ms": 60000},
    }


def test_nonces_differ_per_request_per_config_and_per_invocation() -> None:
    c16 = {"concurrency": 16, "deadline_ms": 60000}
    c4 = {"concurrency": 4, "deadline_ms": 60000}
    seen = {load.nonce_for("salt-a", c16, i) for i in range(50)}
    assert len(seen) == 50
    assert load.nonce_for("salt-a", c16, 0) != load.nonce_for("salt-a", c4, 0)
    assert load.nonce_for("salt-a", c16, 0) != load.nonce_for("salt-b", c16, 0)
    assert load.nonce_for("salt-a", c16, 0) == load.nonce_for("salt-a", c16, 0)
    body = load.request_body(TASKS[0], c16, collection="c", nonce="abc123")
    assert body["need"] == "Question 0?\n(load-test reference abc123)"


# ----------------------------------------------------------------- a run


def test_a_run_sends_each_task_per_config_round_robin_and_records_rows(tmp_path: Path) -> None:
    rc, svc = run_main(tmp_path, "--concurrency", "2", "--deadlines", "30000", "60000")
    assert rc == 0
    assert len(svc.requests) == 6  # 3 tasks x 2 configs
    assert sorted(r["body"]["need"] for r in svc.requests) == sorted(
        2 * [t["question"] for t in TASKS[:3]]
    )
    got = rows(tmp_path)
    assert len(got) == 6 and all(r["status"] == 200 for r in got)
    by_i = {(r["config"]["deadline_ms"], r["i"]): r for r in got}
    assert by_i[(30000, 0)]["tenant"] == "t1" and by_i[(30000, 1)]["tenant"] == "t2"
    assert by_i[(30000, 2)]["tenant"] == "t1"
    assert all("nonce" not in r for r in got)
    assert {r["body"]["limits"]["deadline_ms"] for r in svc.requests} == {30000, 60000}
    meta = json.loads((tmp_path / "load.jsonl.meta.json").read_text())
    assert meta["no_cache"] is False and meta["n"] == 3 and meta["tenants"] == ["t1", "t2"]
    assert "key-1" not in json.dumps(meta) and "127.0.0.1" not in json.dumps(meta)


def test_no_cache_makes_every_request_unique_and_records_the_nonce(tmp_path: Path) -> None:
    rc, svc = run_main(
        tmp_path, "--concurrency", "2", "--deadlines", "30000", "60000", "--no-cache"
    )
    assert rc == 0
    needs = [r["body"]["need"] for r in svc.requests]
    assert len(set(needs)) == 6  # the same 3 tasks twice, no two requests alike
    assert all("\n(load-test reference " in n for n in needs)
    meta = json.loads((tmp_path / "load.jsonl.meta.json").read_text())
    assert meta["no_cache"] is True and len(meta["nonce_salt"]) == 16
    got = rows(tmp_path)
    for r in got:
        assert r["nonce"] == load.nonce_for(meta["nonce_salt"], r["config"], r["i"])


def test_two_invocations_draw_different_salts(tmp_path: Path) -> None:
    salts = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        assert run_main(d, "--concurrency", "1", "--deadlines", "60000", "--no-cache")[0] == 0
        salts.append(json.loads((d / "load.jsonl.meta.json").read_text())["nonce_salt"])
    assert salts[0] != salts[1]


def test_fresh_tasks_for_one_config_and_refusals(tmp_path: Path) -> None:
    prior = tmp_path / "prior.jsonl"
    prior.write_text("".join(json.dumps({"task_id": f"t{i}"}) + "\n" for i in range(3)))
    one = ["--concurrency", "16", "--deadlines", "60000", "--fresh-tasks", "--used", str(prior)]
    rc, svc = run_main(tmp_path, *one)
    assert rc == 0
    assert {r["body"]["need"] for r in svc.requests} == {
        "Question 3?",
        "Question 4?",
        "Question 5?",
    }
    meta = json.loads((tmp_path / "load.jsonl.meta.json").read_text())
    assert meta["fresh_tasks"] is True and meta["excluded_task_ids"] == 3
    # several configurations resend the same tasks: refused without --no-cache
    many = [
        "--concurrency",
        "4",
        "16",
        "--deadlines",
        "60000",
        "--fresh-tasks",
        "--used",
        str(prior),
    ]
    assert run_main(tmp_path, *many)[0] == 2
    assert run_main(tmp_path, *many, "--no-cache")[0] == 0
    assert run_main(tmp_path, "--fresh-tasks")[0] == 2  # nothing says what was used
    assert run_main(tmp_path, "--used", str(prior))[0] == 2  # --used without --fresh-tasks
    four = ["--concurrency", "1", "--deadlines", "60000", "--fresh-tasks", "--used", str(prior)]
    assert run_main(tmp_path, *four, "--n", "4")[0] == 2  # 3 unused left


def test_an_error_response_and_a_transport_failure_are_rows(tmp_path: Path) -> None:
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"code": "busy", "message": "busy"}})
        raise httpx.ConnectError("refused")

    keys = write_keys(tmp_path / "keys")
    out = tmp_path / "load.jsonl"
    with httpx.Client(base_url="http://svc", transport=httpx.MockTransport(flaky)) as client:
        got = load.run_load(
            client,
            TASKS[:2],
            keys=load.read_keys(keys),
            concurrency=[1],
            deadlines=[60000],
            out=out,
        )
    assert [r["status"] for r in got] == [503, "exception:ConnectError"]
    assert got[0]["error_code"] == "busy"


def test_a_non_json_error_body_keeps_its_http_status(tmp_path: Path) -> None:
    """A fronting proxy answers 502 in HTML: the row keeps the 502, never an exception."""

    def proxy(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    keys = write_keys(tmp_path / "keys")
    with httpx.Client(base_url="http://svc", transport=httpx.MockTransport(proxy)) as client:
        (row,) = load.run_load(
            client,
            TASKS[:1],
            keys=load.read_keys(keys),
            concurrency=[1],
            deadlines=[60000],
            out=tmp_path / "load.jsonl",
        )
    assert row["status"] == 502 and row["error_code"] == "non_json_body"


# ----------------------------------------------------------------- formats


def test_a_dossier_run_sends_the_situation_and_records_what_was_left_undone(tmp_path: Path) -> None:
    """The dossier's failure under load is not an error status: a step refused or cut is a line in
    `not_done`, so a load run that recorded only the status would call it healthy."""
    tasks = [{"task_id": f"t{i}", "question": f"Q{i}?", "context": f"I am {i}."} for i in range(3)]
    dossier = {
        "status": "ok",
        "complete": False,
        "not_done": ["30 of 90 passages were not read: they were not sorted (refused)"],
        "passages_found": 90,
        "passages_screened": 40,
        "passages_judged": 21,
    }

    class Dossiers(Service):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            r = super().__call__(request)
            return httpx.Response(200, json=json.loads(r.content) | {"dossier": dossier})

    write_tasks(tmp_path / "with_context.jsonl", tasks)
    argv = ("--format", "dossier", "--concurrency", "2", "--deadlines", "60000")
    code, svc = run_main(
        tmp_path, "--tasks", str(tmp_path / "with_context.jsonl"), *argv, service=Dossiers()
    )
    assert code == 0
    sent = {r["body"]["context"]: r["body"] for r in svc.requests}
    assert set(sent) == {"I am 0.", "I am 1.", "I am 2."}
    assert all(b["want"] == {"format": "dossier"} for b in sent.values())
    assert [r["dossier"] for r in rows(tmp_path)] == [dossier] * 3
    meta = json.loads((tmp_path / "load.jsonl.meta.json").read_text())
    assert meta["format"] == "dossier"


def test_without_a_format_the_request_is_what_it_was(tmp_path: Path) -> None:
    code, svc = run_main(tmp_path, "--concurrency", "1", "--deadlines", "60000")
    assert code == 0
    assert all(set(r["body"]) == {"need", "sources", "limits"} for r in svc.requests)
    assert all("dossier" not in r for r in rows(tmp_path))
