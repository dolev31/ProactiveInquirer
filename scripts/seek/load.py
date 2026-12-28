"""Gate 4 load client: POST /v1/seek at fixed concurrency and deadline, one JSON line per request.

    python scripts/seek/load.py --base http://127.0.0.1:8090 --keys SECRETS_DIR \
        --tasks musique_test_tasks.jsonl --out load.jsonl [--runstore VAR/runs] \
        [--n 100] [--concurrency 4 16] [--deadlines 30000 60000 120000] \
        [--fresh-tasks --used PRIOR ...] [--no-cache]

Each (concurrency, deadline) configuration sends the same `--n` tasks (`--tasks`: JSONL of
{task_id, question} and optionally context, in file order) through a thread pool of that size, the tenants (one
`<tenant>.key` file each in `--keys`, sorted by name) taken round-robin so a per-tenant cap
does not bind first. A row records the configuration, the task, the tenant, the HTTP status
and, for a 200, the run's stop reason, questions, tool calls, latency by stage, cost, cut
calls, answer flags (produced, hedged, markers) and warnings; never the answer or evidence
text. With `--runstore` the stored run's `seek_cut` and `seek_stop_cause` are added.
`<out>.meta.json` records how the run was configured (never a key, the base URL only as its
sha256).

WHY --fresh-tasks AND --no-cache. A gateway may answer a
repeated identical drafter or answerer request from a response cache: hundreds of completion
tokens in a fraction of a second, priced as normal, `cache_hit: false` in the service's ledger
(its own memo is per run). Sending the same tasks at temperature 0 in several configurations, or
tasks earlier stages already sent, then measures the cache, not the service. Two ways out, for load measurement only:

- `--fresh-tasks --used PRIOR ...`: only tasks no earlier stage sent. PRIOR is a gate runs
  root (its `_gate1_units.*.json`), a JSONL with `task_id` fields (an earlier load.jsonl, a
  task list) or a JSON list of such rows. The first `--n` remaining tasks in file order are
  sent; fewer than `--n` left is refused. Clean for ONE configuration only: a second
  configuration resends the same tasks, so with several configurations `--no-cache` is
  required too (refused otherwise).
- `--no-cache`: each request's `need` ends with a per-request reference,
  "\\n(load-test reference <12 hex>)", from a salt drawn per invocation (recorded in the
  meta file) and the request's (configuration, index). Every prompt renders the need, so
  every gateway request is new to the cache. The cost: the Questioner, the Drafter and the
  answerer see that short suffix, so a `--no-cache` run is a LATENCY measurement, never a
  quality one, and is compared only with other `--no-cache` runs. The nonce is added here,
  by this client: no production path adds one, and the service has no cache-bypass switch.

`--format NAME` asks for that result format, and a task's optional `context` (the caller's
situation) is sent with it. A dossier's row keeps the response's `dossier` counts and its
`not_done` lines: under load that format loses steps, not requests, so a status of 200 alone says
little. With `scripts/seek/fake_gateway.py --delay-s 5` as the service's gateway a run costs
nothing and measures the service itself.

Nothing here reads PINQ_SEEK_* (that prefix is the server's).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import secrets
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

NONCE_LABEL = "load-test reference"
DEFAULT_COLLECTION = "musique-test"
# of a dossier, never its text
DOSSIER_FIELDS = (
    "status",
    "complete",
    "not_done",
    "passages_found",
    "passages_screened",
    "passages_judged",
)


class LoadError(RuntimeError):
    """A configuration this client refuses (exit 2)."""


# --------------------------------------------------------------------------- tasks


def read_tasks(path: Path) -> list[dict[str, str]]:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    for r in rows:
        if not isinstance(r, dict) or not r.get("task_id") or not r.get("question"):
            raise LoadError(f"{path}: every line is {{task_id, question}}")
    return [{k: str(r[k]) for k in ("task_id", "question", "context") if r.get(k)} for r in rows]


def _ids_in(rows: Iterable[Any]) -> set[str]:
    return {str(r["task_id"]) for r in rows if isinstance(r, dict) and r.get("task_id")}


def used_task_ids(paths: Sequence[Path]) -> set[str]:
    """Task ids earlier stages sent: a gate runs root (its `_gate1_units.*.json`), a JSONL
    with task_id fields, or a JSON list of such rows."""
    used: set[str] = set()
    for p in map(Path, paths):
        if p.is_dir():
            index = sorted(p.glob("_gate1_units.*.json"))
            if not index:
                raise LoadError(f"--used {p}: a directory must be a gate root (_gate1_units)")
            for f in index:
                used |= _ids_in(json.loads(f.read_text()))
        elif p.is_file():
            text = p.read_text()
            try:
                data = json.loads(text)
                used |= _ids_in(data if isinstance(data, list) else [data])
            except json.JSONDecodeError:
                used |= _ids_in(json.loads(x) for x in text.splitlines() if x.strip())
        else:
            raise LoadError(f"--used {p}: no such file or directory")
    return used


def select_tasks(
    tasks: Sequence[Mapping[str, str]], n: int, *, exclude: set[str] | None = None
) -> list[Mapping[str, str]]:
    """The first `n` tasks in file order, skipping `exclude` (--fresh-tasks)."""
    pool = [t for t in tasks if exclude is None or t["task_id"] not in exclude]
    if len(pool) < n:
        what = "unused " if exclude is not None else ""
        raise LoadError(f"only {len(pool)} {what}task(s) left for --n {n}")
    return list(pool[:n])


# --------------------------------------------------------------------------- requests


def nonce_for(salt: str, config: Mapping[str, int], i: int) -> str:
    key = f"{salt}:{config['concurrency']}:{config['deadline_ms']}:{i}"
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def request_body(
    task: Mapping[str, str],
    config: Mapping[str, int],
    *,
    collection: str,
    nonce: str = "",
    want: str = "",
) -> dict[str, Any]:
    need = task["question"] + (f"\n({NONCE_LABEL} {nonce})" if nonce else "")
    body: dict[str, Any] = {
        "need": need,
        "sources": [{"type": "hosted", "collection": collection}],
        "limits": {"deadline_ms": config["deadline_ms"]},
    }
    if task.get("context"):
        body["context"] = task["context"]
    if want:
        body["want"] = {"format": want}
    return body


def read_keys(keys_dir: Path) -> list[tuple[str, str]]:
    """(tenant, key) from every `<tenant>.key` in the directory, sorted by tenant."""
    out = [(p.stem, p.read_text().strip()) for p in sorted(Path(keys_dir).glob("*.key"))]
    if not out or not all(k for _, k in out):
        raise LoadError(f"--keys {keys_dir}: no non-empty <tenant>.key file")
    return out


def one(
    client: httpx.Client,
    config: Mapping[str, int],
    i: int,
    task: Mapping[str, str],
    *,
    keys: Sequence[tuple[str, str]],
    collection: str,
    nonce: str,
    runstore: Path | None,
    want: str = "",
) -> dict[str, Any]:
    tenant, key = keys[i % len(keys)]
    body = request_body(task, config, collection=collection, nonce=nonce, want=want)
    rec: dict[str, Any] = {
        "config": dict(config),
        "i": i,
        "task_id": task["task_id"],
        "tenant": tenant,
        "t_start": time.time(),
    }
    if nonce:
        rec["nonce"] = nonce
    t0 = time.monotonic()
    try:
        r = client.post("/v1/seek", json=body, headers={"Authorization": f"Bearer {key}"})
        rec["status"] = r.status_code
        try:
            d = r.json()
        except ValueError:  # a proxy's HTML error page: the status is the record
            d = None
        if d is None:
            rec["error_code"] = "non_json_body"
        elif r.status_code == 200:
            u = d["usage"]
            rec |= {
                "run_id": d["run_id"],
                "stop_reason": d["stop_reason"],
                "questions": u["questions"],
                "tool_calls": u["tool_calls"],
                "latency_ms": u["latency_ms_by_stage"],
                "cost_usd": u["cost_usd"],
                "cut_calls_by_role": u.get("cut_calls_by_role"),
                "cost_unknown_calls": u.get("cost_unknown_calls"),
                "produced": d["answer"]["produced"],
                "hedged": d["answer"]["hedged"],
                "n_markers": len(d["answer"].get("citation_map") or {}),
                "n_evidence": len(d["evidence"]),
                "warnings": list(d["warnings"]),
            }
            if d.get("dossier"):
                rec["dossier"] = {k: d["dossier"].get(k) for k in DOSSIER_FIELDS}
            if runstore is not None:
                path = runstore / tenant / "runs" / d["run_id"] / "run.json"
                try:
                    s = json.loads(path.read_text())
                    rec |= {
                        "seek_cut": s.get("seek_cut"),
                        "seek_stop_cause": s.get("seek_stop_cause"),
                    }
                except (OSError, json.JSONDecodeError) as e:
                    rec["runstore_error"] = type(e).__name__
        else:
            rec["error_code"] = (d.get("error") or {}).get("code") if isinstance(d, dict) else None
    except Exception as e:  # a transport failure is a row, never a crash
        rec["status"] = f"exception:{type(e).__name__}"
    rec["client_wall_ms"] = round((time.monotonic() - t0) * 1000)
    return rec


def run_load(
    client: httpx.Client,
    tasks: Sequence[Mapping[str, str]],
    *,
    keys: Sequence[tuple[str, str]],
    concurrency: Sequence[int],
    deadlines: Sequence[int],
    out: Path,
    collection: str = DEFAULT_COLLECTION,
    no_cache: bool = False,
    salt: str = "",
    runstore: Path | None = None,
    want: str = "",
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Every configuration in turn, its tasks through a pool of its concurrency."""
    if no_cache and not salt:
        raise LoadError("--no-cache needs a salt")
    lock = threading.Lock()
    rows: list[dict[str, Any]] = []
    for c in concurrency:
        for dl in deadlines:
            config = {"concurrency": c, "deadline_ms": dl}
            t0 = time.monotonic()

            def send(
                item: tuple[int, Mapping[str, str]], config: Mapping[str, int] = config
            ) -> dict[str, Any]:
                i, task = item
                nonce = nonce_for(salt, config, i) if no_cache else ""
                rec = one(
                    client,
                    config,
                    i,
                    task,
                    keys=keys,
                    collection=collection,
                    nonce=nonce,
                    runstore=runstore,
                    want=want,
                )
                with lock, open(out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                return rec

            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
                res = list(pool.map(send, enumerate(tasks)))
            rows += res
            if progress is not None:
                ok = sum(1 for r in res if r.get("status") == 200)
                wall = round(time.monotonic() - t0, 1)
                progress(json.dumps({"config": config, "n": len(res), "ok": ok, "wall_s": wall}))
    return rows


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="load.py", description=__doc__.splitlines()[0])
    p.add_argument("--base", default="http://127.0.0.1:8090")
    p.add_argument("--keys", required=True, help="a directory of <tenant>.key files")
    p.add_argument(
        "--tasks", required=True, help="JSONL of {task_id, question}, and optionally context"
    )
    p.add_argument("--out", required=True, help="load.jsonl (appended); <out>.meta.json too")
    p.add_argument("--runstore", default=None, help="the service's RUNSTORE_DIR (optional)")
    p.add_argument("--collection", default=DEFAULT_COLLECTION)
    p.add_argument("--format", default="", help="the result format to ask for, e.g. dossier")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--concurrency", type=int, nargs="+", default=[4, 16])
    p.add_argument("--deadlines", type=int, nargs="+", default=[30000, 60000, 120000])
    p.add_argument(
        "--fresh-tasks",
        action="store_true",
        help="send only tasks no earlier stage sent (--used); see the module docstring",
    )
    p.add_argument(
        "--used",
        nargs="+",
        default=[],
        help="what earlier stages sent: gate roots, load.jsonl files, task lists",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="a per-request reference in the need, so the gateway response cache cannot "
        "answer (latency measurement only; see the module docstring)",
    )
    p.add_argument("--timeout-s", type=float, default=400.0, help="per HTTP request")
    return p


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        n_configs = len(a.concurrency) * len(a.deadlines)
        if a.used and not a.fresh_tasks:
            raise LoadError("--used is read only with --fresh-tasks")
        if a.fresh_tasks and not a.used:
            raise LoadError("--fresh-tasks needs --used: what the earlier stages sent")
        if a.fresh_tasks and n_configs > 1 and not a.no_cache:
            raise LoadError(
                f"--fresh-tasks is clean for one configuration only; {n_configs} configurations "
                "resend the same tasks: add --no-cache, or run one configuration per invocation"
            )
        all_tasks = read_tasks(Path(a.tasks))
        exclude = used_task_ids([Path(u) for u in a.used]) if a.fresh_tasks else None
        tasks = select_tasks(all_tasks, a.n, exclude=exclude)
        keys = read_keys(Path(a.keys))
        salt = secrets.token_hex(8) if a.no_cache else ""
        out = Path(a.out)
        meta = {
            "base_url_sha256": hashlib.sha256(a.base.encode()).hexdigest(),
            "tasks_file_sha256": hashlib.sha256(Path(a.tasks).read_bytes()).hexdigest(),
            "n": len(tasks),
            "task_ids_sha256": hashlib.sha256(
                "\n".join(t["task_id"] for t in tasks).encode()
            ).hexdigest(),
            "first_task_id": tasks[0]["task_id"] if tasks else "",
            "fresh_tasks": bool(a.fresh_tasks),
            "used": [str(u) for u in a.used],
            "excluded_task_ids": len(exclude) if exclude is not None else 0,
            "no_cache": bool(a.no_cache),
            "nonce_salt": salt,
            "tenants": [t for t, _ in keys],
            "collection": a.collection,
            "format": a.format,
            "concurrency": a.concurrency,
            "deadlines": a.deadlines,
            "started_at": time.time(),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
        limits = httpx.Limits(max_connections=max(64, max(a.concurrency)))
        with httpx.Client(
            base_url=a.base, timeout=a.timeout_s, limits=limits, transport=transport
        ) as client:
            run_load(
                client,
                tasks,
                keys=keys,
                concurrency=a.concurrency,
                deadlines=a.deadlines,
                out=out,
                collection=a.collection,
                no_cache=a.no_cache,
                salt=salt,
                runstore=Path(a.runstore) if a.runstore else None,
                want=a.format,
                progress=lambda line: print(line, flush=True),
            )
    except LoadError as e:
        print(f"load.py: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
