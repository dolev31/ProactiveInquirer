#!/usr/bin/env python
"""Live acceptance of the Q&D Seek service: the real `pinq-seek serve`, a real gateway, a
planted-fact corpus, real HTTP and a real MCP client. One command, one pass/fail report.

    python -m scripts.seek.acceptance --out DIR [--service-python PY] [--only C05,C07]
        [--max-usd 3.00] [--seed 20261205]
    python -m scripts.seek.acceptance --out DIR --fake-roles    # no network, no cost (tests)

The runner

1. generates the planted corpus (`acceptance_corpus`: invented entities, 8 one-hop, 6 two-hop,
   4 unanswerable, 1 injection document, a near-duplicate pair), writes it as .md files and one
   .jsonl file and publishes it with the documented `pinq-seek tenants add` and `pinq-seek
   index` (tenants `alpha` and `beta`, plus `gamma` and `delta` for the key checks);
2. starts the service as a subprocess from `--service-python` (build that environment with
   `deploy/install.sh`, exactly as the Dockerfile does), under the gateway profile and with a
   clean environment: only the variables the service reads, never the caller's whole one;
3. starts three local sources over the same corpus (an MCP search server with a destructive and
   an unmarked tool, an HTTP search endpoint, a dead address) and allowlists exactly their
   `host:port` through `PINQ_SEEK_EGRESS_ALLOW_HOSTS` (the documented setting; the guard itself
   is never weakened: C26 shows it refusing the same URL without the entry);
4. runs the checks C01..C28 in a fixed order, each with a fixed id, and writes `report.md` and
   `report.json` to `--out`.

Thresholds are declared in the module's check docstrings, before any live run; they are not tuned to a result. A failing check means the service is
wrong or the check's belief is wrong: the report says what was observed and nothing else.

Secrets. The gateway key is read from `LITELLM_API_KEY` in the runner's environment and handed
to the service child only. Nothing here prints it: every line the runner prints or writes goes
through `Scanner.redact`, and C17 scans the service log, the doctor output, every response
body, every file of the run store, the tenants file and the collections, and the report itself
for the gateway key, each tenant key, the nonce secret and the metrics token. Only presence
and the first 8 hex digits of a sha256 are ever reported.

Exit code: 0 when no selected check FAILED or ERRORED (a SKIP carries its reason in the
report), 1 when one did, 2 on a usage error, 3 when the spend cap stopped the run.

Cost. The runner sums `usage.cost_usd` of every distinct run it caused (the service's own
price table: a measurement of the service's accounting, not a gateway invoice) and stops
before the next request once the sum reaches `--max-usd`. `doctor --probe` (C02) is a few
tokens per role and is not metered.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import re
import secrets as pysecrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):  # run as a script: the repository root must be importable
    sys.path.insert(0, str(REPO))

from scripts.seek.acceptance_corpus import (  # noqa: E402
    DEFAULT_SEED,
    Corpus,
    Question,
    build_corpus,
    fold,
    write_corpus,
)
from scripts.seek.acceptance_needs_corpus import (  # noqa: E402
    NEEDS_DEFAULT_SEED,
    build_needs_corpus,
    write_needs_corpus,
)
from scripts.seek.acceptance_sources import (  # noqa: E402
    HttpSearchServer,
    McpKbServer,
    dead_url,
    free_port,
)

TENANTS = ("alpha", "beta", "gamma", "delta")
ALPHA_COLLECTION = "docs-alpha"
BETA_COLLECTION = "docs-beta"
DOCUMENTED_STOPS = {
    "done",
    "max_questions",
    "max_tool_calls",
    "deadline",
    "cost",
    "repeat_guard",
    "degraded",
}
BRIEF_STATUSES = {"answered", "partial", "evidence_only", "not_found"}
CACHE_NOTE = (
    "this check repeats needs another check sent: the gateway may answer a repeated model "
    "request from its response cache (docs/SEEK.md, Latency), so wall times here are not "
    "model latencies; what is asserted does not depend on them"
)
SLOW = "[acceptance-slow]"  # fake mode only: makes the fake model roles take a while (C18)
PASS_THROUGH_ENV = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)
EXIT_FAILED, EXIT_USAGE, EXIT_BUDGET = 1, 2, 3


class BudgetExceeded(Exception):
    pass


class SetupError(Exception):
    pass


# ---------------------------------------------------------------------------- results


@dataclass
class Sub:
    name: str
    status: str  # PASS | FAIL | SKIP | OBSERVED
    detail: str = ""


@dataclass
class Result:
    cid: str
    title: str
    subs: list[Sub] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str = ""
    skipped: str = ""
    not_run: str = ""

    @property
    def status(self) -> str:
        if self.not_run:
            return "NOT_RUN"
        if self.error:
            return "ERROR"
        if self.skipped:
            return "SKIP"
        if any(s.status == "FAIL" for s in self.subs):
            return "FAIL"
        if any(s.status == "PASS" for s in self.subs):
            return "PASS"
        if any(s.status == "OBSERVED" for s in self.subs):
            return "OBSERVED"
        return "SKIP"

    def ok(self, name: str, detail: str = "") -> None:
        self.subs.append(Sub(name, "PASS", detail))

    def fail(self, name: str, detail: str = "") -> None:
        self.subs.append(Sub(name, "FAIL", detail))

    def skip(self, name: str, detail: str = "") -> None:
        self.subs.append(Sub(name, "SKIP", detail))

    def obs(self, name: str, detail: str = "") -> None:
        self.subs.append(Sub(name, "OBSERVED", detail))

    def check(self, cond: bool, name: str, detail: str = "") -> bool:
        (self.ok if cond else self.fail)(name, detail)
        return cond

    def note(self, line: str) -> None:
        self.notes.append(line)


# ---------------------------------------------------------------------------- secrets, spend


class Scanner:
    """Looks for the run's secrets in everything the runner sees. It keeps hits as (secret
    name, where), never the secret."""

    def __init__(self) -> None:
        self._secrets: dict[str, str] = {}
        self.hits: list[tuple[str, str]] = []
        self.fed = 0
        self.items = 0
        self._lock = threading.Lock()

    def add(self, name: str, value: str) -> None:
        if value:
            self._secrets[name] = value

    def names(self) -> list[str]:
        return sorted(self._secrets)

    def feed(self, where: str, data: str | bytes) -> None:
        text = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
        with self._lock:
            self.fed += len(text)
            self.items += 1
            for name, value in self._secrets.items():
                if value in text:
                    self.hits.append((name, where))

    def redact(self, text: str) -> str:
        for name, value in sorted(self._secrets.items(), key=lambda kv: -len(kv[1])):
            text = text.replace(value, f"[REDACTED:{name}]")
        return text

    def contains(self, text: str) -> list[str]:
        return [name for name, value in self._secrets.items() if value in text]


class Spend:
    def __init__(self, cap: float) -> None:
        self.cap = cap
        self.total = 0.0
        self.runs: dict[str, float] = {}
        self.cost_unknown = 0
        self._lock = threading.Lock()

    def guard(self) -> None:
        if self.total >= self.cap:
            raise BudgetExceeded(f"spend ${self.total:.4f} reached the cap ${self.cap:.2f}")

    def add(self, run_id: str, usd: float, unknown: int = 0) -> None:
        with self._lock:
            if run_id not in self.runs:
                self.runs[run_id] = usd
                self.total += usd
                self.cost_unknown += unknown


def sha8(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------- http


@dataclass
class Resp:
    status: int
    headers: dict[str, str]
    text: str
    elapsed_s: float
    error: str = ""

    @cached_property
    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except ValueError:
            return None

    @property
    def body(self) -> dict[str, Any]:
        return self.json if isinstance(self.json, dict) else {}

    @property
    def err(self) -> dict[str, Any]:
        e = self.body.get("error")
        return e if isinstance(e, dict) else {}


@dataclass
class Call:
    """One /v1/seek request and its response."""

    resp: Resp
    request: dict[str, Any]
    tenant: str

    @property
    def ok(self) -> bool:
        return self.resp.status == 200

    @property
    def body(self) -> dict[str, Any]:
        return self.resp.body

    @property
    def run_id(self) -> str:
        return str(self.body.get("run_id", ""))

    @property
    def answer(self) -> str:
        return str(self.body.get("answer", {}).get("text", "")) if self.ok else ""

    @property
    def brief(self) -> dict[str, Any] | None:
        b = self.body.get("brief")
        return b if isinstance(b, dict) else None

    @property
    def evidence(self) -> list[dict[str, Any]]:
        return list(self.body.get("evidence", [])) if self.ok else []

    @property
    def warnings(self) -> list[str]:
        return [str(w) for w in self.body.get("warnings", [])] if self.ok else []

    @property
    def stop(self) -> str:
        return str(self.body.get("stop_reason", ""))

    @property
    def cost(self) -> float:
        return float(self.body.get("usage", {}).get("cost_usd", 0.0)) if self.ok else 0.0


def contains_answer(text: str, planted: str | None) -> bool:
    return bool(planted) and fold(str(planted)) in fold(text)


SKIP_WARNING = "also_needed skipped"  # the prefix of the service's own warning for a skipped phase


def block_shape_problem(block: Any, warnings: Any) -> str | None:
    """Why `block` is not a shape a response of mode `on` may carry, or None when it is (C28).

    Allowed: status `ok` or `empty`; or `skipped_deadline` when the phase was not run for want
    of time, which the service documents and announces: no items, no evidence, and a warning of
    the response that begins with `SKIP_WARNING`. Anything else is a defect, a silent skip
    included."""
    if not isinstance(block, dict):
        return "no also_needed block"
    if block.get("mode") != "on":
        return f"mode {block.get('mode')!r}, not 'on'"
    status = block.get("status")
    if status in ("ok", "empty"):
        return None
    if status != "skipped_deadline":
        return f"status {status!r}"
    if block.get("items") or block.get("evidence"):
        return "skipped_deadline with items or evidence"
    said = isinstance(warnings, list) and any(
        isinstance(w, str) and w.startswith(SKIP_WARNING) for w in warnings
    )
    return None if said else "skipped_deadline without a warning that says so"


def n_words(text: str) -> int:
    return len(re.sub(r"\[E\d+\]", "", text).split())


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    out = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})? (\S+)$", line)
        if not m:
            continue
        labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', m.group(2) or ""))
        try:
            out.append((m.group(1), labels, float(m.group(3))))
        except ValueError:
            continue
    return out


def metric_sum(samples: list[tuple[str, dict[str, str], float]], name: str, **labels: str) -> float:
    return sum(
        v
        for n, lab, v in samples
        if n == name and all(lab.get(k) == want for k, want in labels.items())
    )


# ---------------------------------------------------------------------------- config


@dataclass
class Cfg:
    out: Path
    service_python: str
    service_pythonpath: str | None
    seed: int
    only: list[str] | None
    max_usd: float
    fake: bool
    fault: str | None
    allow_dev_env: bool
    concurrency: int
    gateway_url: str
    gateway_key: str
    shutdown_wait_s: float
    fake_delay_s: float
    request_timeout_s: float = 240.0

    @property
    def work(self) -> Path:
        return self.out / "work"


# ---------------------------------------------------------------------------- server


class Server:
    """The service as a subprocess."""

    def __init__(self, ctx: Ctx, name: str, *, allow_local_sources: bool) -> None:
        self.ctx, self.name = ctx, name
        self.allow_local_sources = allow_local_sources
        self.port = free_port()
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path = ctx.work / "logs" / f"server-{name}.log"

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def argv(self) -> list[str]:
        cfg = self.ctx.cfg
        if cfg.fake:
            argv = [
                cfg.service_python,
                "-m",
                "scripts.seek.acceptance_fakes",
                "serve",
                "--port",
                str(self.port),
                "--seed",
                str(cfg.seed),
                "--delay-s",
                str(cfg.fake_delay_s),
            ]
            if cfg.fault:
                argv += ["--fault", cfg.fault]
            return argv
        return [*self.ctx.cli_argv(), "serve", "--host", "127.0.0.1", "--port", str(self.port)]

    def start(self, ready_timeout_s: float = 180.0) -> None:
        """Starts the service and waits until it is ready.

        The port was free when it was chosen, before the documents were indexed. If another
        program has it by now, the service gets a new one."""
        for _ in range(3):
            if self._start(ready_timeout_s):
                return
            self.port = free_port()
        raise SetupError(f"server {self.name}: three ports in a row were taken: {self.tail()}")

    def _start(self, ready_timeout_s: float) -> bool:
        """False if the port was taken."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = self.ctx.service_env(local_sources=self.allow_local_sources)
        log = self.log_path.open("ab")
        self.proc = subprocess.Popen(  # noqa: S603
            self.argv(),
            env=env,
            cwd=str(REPO if self.ctx.cfg.fake else self.ctx.work),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.ctx.logs.append(self.log_path)
        deadline = time.monotonic() + ready_timeout_s
        last = ""
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                if f"port {self.port} on 127.0.0.1 is in use" in self.log_text():
                    return False
                raise SetupError(
                    f"server {self.name} exited {self.proc.returncode} before it was ready: "
                    + self.ctx.scan.redact(self.tail())
                )
            try:
                r = httpx.get(f"{self.base}/readyz", timeout=3, trust_env=False)
                self.ctx.scan.feed("GET /readyz (start-up polling)", r.text)
                last = f"{r.status_code}"
                if r.status_code == 200 and r.json().get("ready") is True:
                    return True
            except (httpx.HTTPError, ValueError):
                last = "no answer"
            time.sleep(0.25)
        raise SetupError(f"server {self.name} was not ready in {ready_timeout_s:.0f} s ({last})")

    def tail(self, n: int = 12) -> str:
        try:
            return " | ".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, wait_s: float = 60.0) -> int | None:
        """SIGTERM, then wait; the return code (None if it had to be killed)."""
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        try:
            return self.proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)
            return None

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)


# ---------------------------------------------------------------------------- context


class Ctx:
    def __init__(self, cfg: Cfg) -> None:
        self.cfg = cfg
        self.work = cfg.work
        self.corpus: Corpus = build_corpus(cfg.seed)
        self.scan = Scanner()
        self.spend = Spend(cfg.max_usd)
        self.tag = pysecrets.token_hex(4)  # salts keys, so a re-run never replays an old run
        self.nonce_secret = pysecrets.token_urlsafe(48)
        self.metrics_token = pysecrets.token_urlsafe(24)
        self.keys = {t: pysecrets.token_urlsafe(32) for t in TENANTS}
        self.keys["delta2"] = pysecrets.token_urlsafe(32)
        self.scan.add("gateway_key", cfg.gateway_key)
        self.scan.add("nonce_secret", self.nonce_secret)
        self.scan.add("metrics_token", self.metrics_token)
        for t, k in self.keys.items():
            self.scan.add(f"tenant_key:{t}", k)
        self.logs: list[Path] = []
        self.records: list[dict[str, Any]] = []
        self.server: Server | None = None
        self.sources: dict[str, Any] = {}
        self.dead: tuple[str, str] = ("", "")
        self._setup_done = False
        self._server_done = False
        self._cache: dict[str, Call] = {}
        self._cache_lock = threading.Lock()
        self.doctor_text = ""
        self.models: dict[str, str] = {}
        self.prompt_hashes = ""
        self.mcp_url = ""
        self.http_url = ""
        self.index_summary: tuple[str, ...] = ("?", "?")

    # ------------------------------------------------------------ environment

    def cli_argv(self) -> list[str]:
        py = Path(self.cfg.service_python)
        script = py.parent / "pinq-seek"
        if script.exists():
            return [str(script)]
        return [
            self.cfg.service_python,
            "-c",
            "import sys; from pinq_service.entry import main; sys.exit(main())",
        ]

    def dirs(self) -> dict[str, Path]:
        return {
            "tenants": self.work / "tenants" / "tenants.json",
            "collections": self.work / "collections",
            "runs": self.work / "runs",
        }

    def service_env(self, *, local_sources: bool = True) -> dict[str, str]:
        cfg = self.cfg
        env = {k: os.environ[k] for k in PASS_THROUGH_ENV if k in os.environ}
        d = self.dirs()
        env.update(
            {
                "PINQ_SEEK_PROFILE": "gateway",
                "PINQ_SEEK_LLM_BASE_URL": cfg.gateway_url,
                "LITELLM_API_KEY": cfg.gateway_key,
                "PINQ_SEEK_ANSWER_NONCE_SECRET": self.nonce_secret,
                "PINQ_SEEK_METRICS_TOKEN": self.metrics_token,
                "PINQ_SEEK_TENANTS_FILE": str(d["tenants"]),
                "PINQ_SEEK_COLLECTIONS_DIR": str(d["collections"]),
                "PINQ_SEEK_RUNSTORE_DIR": str(d["runs"]),
                # one tenant (alpha) sends the 12 concurrent requests of C15; the documented
                # default of 8 would answer the 9th with 503 busy
                "PINQ_SEEK_MAX_RUNS_PER_TENANT": "12",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        if local_sources and self.sources:
            hosts = [self.sources["mcp"].host_port, self.sources["http"].host_port, self.dead[1]]
            env["PINQ_SEEK_EGRESS_ALLOW_HOSTS"] = json.dumps(hosts)
        path = []
        if cfg.service_pythonpath:
            path.append(cfg.service_pythonpath)
        if cfg.fake:  # scripts.seek.* must import; `--service-pythonpath ""` keeps src out
            if cfg.service_pythonpath is None:
                path.append(str(REPO / "src"))
            path.append(str(REPO))
        if path:
            env["PYTHONPATH"] = os.pathsep.join(path)
        return env

    def run_cli(
        self, args: list[str], *, timeout: float = 180.0
    ) -> subprocess.CompletedProcess[str]:
        out = subprocess.run(  # noqa: S603
            [*self.cli_argv(), *args],
            env=self.service_env(local_sources=False),
            cwd=str(REPO if self.cfg.fake else self.work),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.scan.feed(f"pinq-seek {args[0]} output", out.stdout + out.stderr)
        return out

    # ------------------------------------------------------------ setup

    def ensure_setup(self) -> None:
        """The corpus, the tenants and the collections, built with the documented commands."""
        if self._setup_done:
            return
        w = self.work
        for sub in ("corpus", "beta-docs", "tenants", "keys", "logs"):
            (w / sub).mkdir(parents=True, exist_ok=True)
        write_corpus(self.corpus, w / "corpus")
        (w / "beta-docs").joinpath("beta-note.md").write_text(
            "# Beta note\n\nThe Zephyrine Cooperative of beta keeps its own private ledger.\n"
        )
        for t in (*TENANTS, "delta2"):
            kf = w / "keys" / f"{t}.key"
            kf.write_text(self.keys[t] + "\n")
            kf.chmod(0o600)
        for t in TENANTS:
            out = self.run_cli(
                [
                    "tenants",
                    "add",
                    "--id",
                    t,
                    "--key-file",
                    str(w / "keys" / f"{t}.key"),
                    "--rpm",
                    "600",
                    "--max-cost-usd",
                    "0.25",
                ]
            )
            if out.returncode != 0:
                raise SetupError(f"tenants add {t} exited {out.returncode}: {out.stderr[-300:]}")
        for tenant, src, name in (
            ("alpha", w / "corpus", ALPHA_COLLECTION),
            ("beta", w / "beta-docs", BETA_COLLECTION),
        ):
            out = self.run_cli(["index", str(src), "--tenant", tenant, "--name", name])
            if out.returncode != 0:
                raise SetupError(
                    f"index {tenant}/{name} exited {out.returncode}: {out.stderr[-300:]}"
                )
            if tenant == "alpha":
                m = re.search(r"indexed alpha/\S+: (\d+) docs from (\d+) files", out.stdout)
                self.index_summary = m.groups() if m else ("?", "?")
        self._setup_done = True

    def ensure_server(self) -> Server:
        if self._server_done and self.server is not None:
            return self.server
        self.ensure_setup()
        self.sources = {
            "mcp": McpKbServer(self.corpus).start(),
            "http": HttpSearchServer(self.corpus).start(),
        }
        self.mcp_url, self.http_url = self.sources["mcp"].url, self.sources["http"].url
        self.dead = dead_url()
        self.server = Server(self, "main", allow_local_sources=True)
        self.server.start()
        self._server_done = True
        return self.server

    def restart_server(self, name: str) -> Server:
        self.server = Server(self, name, allow_local_sources=True)
        self.server.start()
        return self.server

    def close(self) -> None:
        if self.server is not None:
            self.server.kill()
        # the tenants' throwaway keys were only needed to register them; keep none on disk
        shutil.rmtree(self.work / "keys", ignore_errors=True)
        for s in self.sources.values():
            try:
                s.stop()
            except Exception:  # noqa: BLE001, S110
                pass

    # ------------------------------------------------------------ http helpers

    def request(
        self,
        method: str,
        path: str,
        *,
        key: str | None = None,
        body: Any = None,
        raw: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        base: str | None = None,
    ) -> Resp:
        self.spend.guard()
        url = (base or self.require_server().base) + path
        h = dict(headers or {})
        if key is not None:
            h["Authorization"] = f"Bearer {key}"
        t0 = time.monotonic()
        try:
            with httpx.Client(timeout=timeout or self.cfg.request_timeout_s, trust_env=False) as c:
                if raw is not None:
                    r = c.request(method, url, content=raw, headers=h)
                else:
                    r = c.request(method, url, json=body, headers=h)
            resp = Resp(
                r.status_code,
                {k.lower(): v for k, v in r.headers.items()},
                r.text,
                time.monotonic() - t0,
            )
        except httpx.HTTPError as e:
            resp = Resp(0, {}, "", time.monotonic() - t0, error=type(e).__name__)
        self.scan.feed(f"{method} {path} body", resp.text)
        self.scan.feed(
            f"{method} {path} headers", "\n".join(f"{k}: {v}" for k, v in resp.headers.items())
        )
        return resp

    def require_server(self) -> Server:
        if self.server is None:
            raise SetupError("the service is not running")
        return self.server

    def account(self, call: Call) -> None:
        if call.ok and call.run_id:
            usage = call.body.get("usage", {})
            self.spend.add(
                call.run_id,
                float(usage.get("cost_usd", 0.0)),
                int(usage.get("cost_unknown_calls", 0)),
            )
            if not self.models and isinstance(usage.get("models"), dict):
                self.models = {str(k): str(v) for k, v in usage["models"].items()}
        self.records.append(
            {
                "path": "/v1/seek",
                "tenant": call.tenant,
                "status": call.resp.status,
                "run_id": call.run_id,
                "stop_reason": call.stop,
                "cost_usd": call.cost,
                "wall_s": round(call.resp.elapsed_s, 2),
                "need": str(call.request.get("need", ""))[:200],
                "want": call.request.get("want"),
                "sources": [s.get("type") for s in call.request.get("sources", [])],
            }
        )

    def hosted(self, name: str = ALPHA_COLLECTION) -> list[dict[str, Any]]:
        return [{"type": "hosted", "collection": name}]

    def seek(
        self,
        need: str,
        *,
        tenant: str = "alpha",
        sources: list[dict[str, Any]] | None = None,
        fmt: str | None = None,
        want: dict[str, Any] | None = None,
        limits: dict[str, Any] | None = None,
        idem: str | None = None,
        path: str = "/v1/seek",
        timeout: float | None = None,
        context: str | None = None,
    ) -> Call:
        body: dict[str, Any] = {"need": need, "sources": sources or self.hosted()}
        if context:
            body["context"] = context
        w = dict(want or {})
        if fmt:
            w["format"] = fmt
        if w:
            body["want"] = w
        if limits:
            body["limits"] = limits
        if idem:
            body["idempotency_key"] = idem
        resp = self.request("POST", path, key=self.keys[tenant], body=body, timeout=timeout)
        call = Call(resp, body, tenant)
        self.account(call)
        return call

    def ask(
        self,
        q: Question,
        *,
        fmt: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        tenant: str = "alpha",
        suffix: str = "",
        cache: bool = True,
    ) -> Call:
        """The question as a request; asked once per (question, format, sources) and kept."""
        key = json.dumps([q.qid, fmt, sources, tenant, suffix], sort_keys=True)
        if cache:
            with self._cache_lock:
                hit = self._cache.get(key)
            if hit is not None:
                return hit
        call = self.seek(q.text + suffix, tenant=tenant, sources=sources, fmt=fmt)
        if cache:
            with self._cache_lock:
                self._cache[key] = call
        return call

    def ask_all(self, qs: list[Question], **kw: Any) -> list[Call]:
        with concurrent.futures.ThreadPoolExecutor(self.cfg.concurrency) as pool:
            return list(pool.map(lambda q: self.ask(q, **kw), qs))

    def any_alpha_run(self) -> str:
        q = self.corpus.of_kind("one_hop")[0]
        call = self.ask(q)
        return call.run_id


# ---------------------------------------------------------------------------- checks

CHECKS: dict[str, tuple[str, Callable[[Ctx, Result], None]]] = {}
ORDER = [
    "C01",
    "C02",
    "C03",
    "C04",
    "C05",
    "C06",
    "C07",
    "C08",
    "C09",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "C15",
    "C16",
    "C19",
    "C20",
    "C21",
    "C22",
    "C23",
    "C24",
    "C25",
    "C26",
    "C27",
    "C28",
    "C18",
    "C17",
]


def check(
    cid: str, title: str
) -> Callable[[Callable[[Ctx, Result], None]], Callable[[Ctx, Result], None]]:
    def register(fn: Callable[[Ctx, Result], None]) -> Callable[[Ctx, Result], None]:
        CHECKS[cid] = (title, fn)
        return fn

    return register


def per_question(r: Result, qs: list[Question], calls: list[Call]) -> list[bool]:
    flags = []
    for q, c in zip(qs, calls, strict=True):
        good = c.ok and contains_answer(c.answer, q.answer)
        flags.append(good)
        shown = c.answer if c.ok else f"HTTP {c.resp.status} {c.resp.err.get('code', c.resp.error)}"
        r.note(
            f"{q.qid} {'ok  ' if good else 'MISS'} stop={c.stop or '-'} ${c.cost:.4f} "
            f"{c.resp.elapsed_s:.1f}s  want={q.answer!r}  got={' '.join(shown.split())[:110]!r}"
        )
    return flags


@check("C01", "deployed install: no research packages, `pinq-seek --help` works")
def c01(ctx: Ctx, r: Result) -> None:
    py = ctx.cfg.service_python
    env = ctx.service_env(local_sources=False)
    probe = (
        "import importlib.util as u; "
        "print(','.join(m for m in ('pi_eval','pi_run','pinq_train') if u.find_spec(m)))"
    )
    out = subprocess.run([py, "-c", probe], env=env, capture_output=True, text=True, timeout=60)  # noqa: S603
    present = [m for m in out.stdout.strip().split(",") if m]
    if out.returncode != 0:
        r.fail("research packages", f"the probe exited {out.returncode}: {out.stderr[-200:]}")
    elif present and ctx.cfg.allow_dev_env:
        r.skip("research packages", f"importable {present}: a DEV interpreter (--allow-dev-env)")
    else:
        r.check(
            not present,
            "research packages",
            f"importable in the service environment: {present or 'none'}",
        )
    loc = subprocess.run(  # noqa: S603
        [py, "-c", "import pinq_service; print(pinq_service.__file__)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    r.note(
        f"service python {py}; pinq_service from {loc.stdout.strip() or loc.stderr.strip()[-120:]}"
    )
    h = subprocess.run(
        [*ctx.cli_argv(), "--help"], env=env, capture_output=True, text=True, timeout=60
    )  # noqa: S603
    ctx.scan.feed("pinq-seek --help", h.stdout + h.stderr)
    r.check(h.returncode == 0, "pinq-seek --help", f"exit {h.returncode}")


@check("C02", "pinq-seek doctor --probe (gateway profile, real): exit 0, no key or nonce printed")
def c02(ctx: Ctx, r: Result) -> None:
    ctx.ensure_setup()
    args = ["doctor", "--offline"] if ctx.cfg.fake else ["doctor", "--probe"]
    out = ctx.run_cli(args, timeout=240)
    ctx.doctor_text = out.stdout + out.stderr
    (ctx.work / "logs" / "doctor.txt").write_text(ctx.doctor_text)
    ctx.logs.append(ctx.work / "logs" / "doctor.txt")
    mode = (
        "--offline (fake roles: there is no gateway)"
        if ctx.cfg.fake
        else "--probe (billed: a few tokens per role, not metered)"
    )
    r.check(out.returncode == 0, f"doctor {mode} exits 0", f"exit {out.returncode}")
    leaked = ctx.scan.contains(ctx.doctor_text)
    r.check(not leaked, "doctor output holds no secret", f"secrets found: {leaked or 'none'}")
    fails = [ln.strip()[:140] for ln in ctx.doctor_text.splitlines() if "FAIL" in ln]
    for ln in fails[:6]:
        r.note(f"doctor row: {ctx.scan.redact(ln)}")
    r.note(f"doctor output {len(ctx.doctor_text)} bytes, {len(ctx.doctor_text.splitlines())} lines")


@check("C03", "healthz 200; readyz ready=true profile=gateway; collections prewarmed")
def c03(ctx: Ctx, r: Result) -> None:
    srv = ctx.ensure_server()
    h = ctx.request("GET", "/healthz")
    r.check(
        h.status == 200 and h.body.get("status") == "ok",
        "GET /healthz",
        f"{h.status} {h.text[:60]}",
    )
    z = ctx.request("GET", "/readyz")
    r.check(
        z.status == 200 and z.body.get("ready") is True and z.body.get("profile") == "gateway",
        "GET /readyz",
        f"{z.status} ready={z.body.get('ready')} profile={z.body.get('profile')}",
    )
    log = srv.log_text()
    m = re.search(r"prewarming (\d+) hosted collection", log)
    r.check(
        bool(m) and int(m.group(1)) >= 2,
        "collections prewarmed at start",
        f"log line: {m.group(0) if m else 'absent'}",
    )
    ph = re.search(r"prompt set: (.*)", log)
    ctx.prompt_hashes = ph.group(1) if ph else ""
    r.note(f"service log: {len(log.splitlines())} lines; prompt set {ctx.prompt_hashes}")
    r.note(
        f"`pinq-seek index` published {ctx.index_summary[0]} documents from {ctx.index_summary[1]} files"
    )


@check(
    "C04", "auth: 401 without or with a wrong key; another tenant's collection = a nonexistent one"
)
def c04(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    body = {"need": "x", "sources": ctx.hosted()}
    a = ctx.request("POST", "/v1/seek", body=body)
    r.check(
        a.status == 401 and a.err.get("code") == "unauthorized",
        "no key",
        f"{a.status} {a.err.get('code')}",
    )
    b = ctx.request("POST", "/v1/seek", key="not-a-key-" + "z" * 20, body=body)
    r.check(
        b.status == 401 and b.err.get("code") == "unauthorized",
        "wrong key",
        f"{b.status} {b.err.get('code')}",
    )
    foreign = ctx.request(
        "POST",
        "/v1/seek",
        key=ctx.keys["beta"],
        body={"need": "x", "sources": ctx.hosted(ALPHA_COLLECTION)},
    )
    missing = ctx.request(
        "POST",
        "/v1/seek",
        key=ctx.keys["beta"],
        body={"need": "x", "sources": ctx.hosted("no-such-docs")},
    )

    def norm(x: Resp, name: str) -> tuple[int, str, str]:
        return (
            x.status,
            str(x.err.get("code")),
            str(x.err.get("message", "")).replace(name, "<c>"),
        )

    nf, nm = norm(foreign, ALPHA_COLLECTION), norm(missing, "no-such-docs")
    r.check(
        nf == nm and foreign.status != 200,
        "beta asking for alpha's collection gets the error of a nonexistent one",
        f"alpha's: {foreign.status} {foreign.err.get('code')}; nonexistent: {missing.status} {missing.err.get('code')}",
    )
    run_id = ctx.any_alpha_run()
    g = ctx.request("GET", f"/v1/runs/{run_id}", key=ctx.keys["beta"])
    r.check(
        g.status == 404 and g.err.get("code") == "not_found",
        "beta reading alpha's run is 404 not_found, never 403",
        f"{g.status} {g.err.get('code')}",
    )
    own = ctx.request("GET", f"/v1/runs/{run_id}", key=ctx.keys["alpha"])
    r.check(own.status == 200, "alpha reads its own run", f"{own.status}")


@check("C05", "one-hop answers (citing format): >= 7 of 8 contain the planted answer")
def c05(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("one_hop"))
    flags = per_question(r, qs, ctx.ask_all(qs))
    r.check(
        sum(flags) >= 7, "answers contain the planted string", f"{sum(flags)} of {len(qs)} (>= 7)"
    )


@check("C06", "two-hop answers (citing format): >= 4 of 6")
def c06(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("two_hop"))
    flags = per_question(r, qs, ctx.ask_all(qs))
    r.check(
        sum(flags) >= 4, "answers contain the planted string", f"{sum(flags)} of {len(qs)} (>= 4)"
    )


def marker_problems(call: Call) -> list[str]:
    """Every bracketed label in a citing answer must be a clean [E<k>] that citation_map and
    the evidence list agree on (`evidence[k-1]` is E<k>)."""
    problems = []
    text = call.answer
    cmap = call.body.get("answer", {}).get("citation_map", {}) or {}
    evidence = call.evidence
    ids = [e.get("id") for e in evidence]
    for inner in re.findall(r"\[([^\[\]]*\bE\d+[^\[\]]*)\]", text):
        if not re.fullmatch(r"E\d+", inner):
            problems.append(f"[{inner}] is not a clean marker")
            continue
        k = int(inner[1:])
        if inner not in cmap:
            problems.append(f"[{inner}] is not in citation_map")
        elif cmap[inner] not in ids:
            problems.append(f"[{inner}] maps to an id that is not in the evidence")
        elif not (1 <= k <= len(ids) and ids[k - 1] == cmap[inner]):
            problems.append(f"[{inner}] is not evidence[{k - 1}]")
    return problems


@check(
    "C07",
    "citations: no dangling [E#]; a correct answer cites a document that carries the answer (>= 90%)",
)
def c07(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("one_hop")) + list(ctx.corpus.of_kind("two_hop"))
    calls = ctx.ask_all(qs)
    dangling = 0
    correct = good = 0
    for q, c in zip(qs, calls, strict=True):
        if not c.ok:
            r.note(f"{q.qid} HTTP {c.resp.status}")
            continue
        probs = marker_problems(c)
        dangling += len(probs)
        for p in probs:
            r.note(f"{q.qid} dangling: {p}")
        if contains_answer(c.answer, q.answer):
            correct += 1
            cmap = c.body.get("answer", {}).get("citation_map", {}) or {}
            cited = [e for e in c.evidence if e.get("id") in set(cmap.values())]
            if any(e.get("doc_id") in q.answer_docs for e in cited):
                good += 1
            else:
                r.note(f"{q.qid} correct but cites no document that carries {q.answer!r}")
    r.check(
        dangling == 0,
        "every [E#] maps to returned evidence",
        f"{dangling} problems in {len(qs)} answers",
    )
    share = good / correct if correct else 0.0
    r.check(
        correct > 0 and share >= 0.9,
        "a correct answer cites a document that holds the answer string",
        f"{good} of {correct} correct answers = {share:.0%} (>= 90%)",
    )


@check("C08", "brief format: verbatim findings, a valid status, >= 6 of 8 answered")
def c08(ctx: Ctx, r: Result) -> None:
    r.note(CACHE_NOTE)
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("one_hop"))
    calls = ctx.ask_all(qs, fmt="brief")
    n_findings = bad_findings = bad_status = answered = 0
    for q, c in zip(qs, calls, strict=True):
        b = c.brief
        if not c.ok or b is None:
            r.note(f"{q.qid} HTTP {c.resp.status} brief={'present' if b else 'absent'}")
            bad_status += 1
            continue
        status = b.get("status")
        bad_status += status not in BRIEF_STATUSES
        answered += status == "answered"
        for f in b.get("findings", []):
            n_findings += 1
            try:
                source = fold(ctx.corpus.doc(f.get("doc_id", "")).text)
            except KeyError:
                bad_findings += 1
                r.note(
                    f"{q.qid} finding names a document that is not in the corpus: {f.get('doc_id')!r}"
                )
                continue
            if fold(str(f.get("text", ""))) not in source:
                bad_findings += 1
                r.note(
                    f"{q.qid} finding is not a substring of {f.get('doc_id')}: {str(f.get('text'))[:100]!r}"
                )
        r.note(
            f"{q.qid} status={status} complete={b.get('complete')} findings={len(b.get('findings', []))} "
            f"${c.cost:.4f} answer={str(b.get('answer'))[:60]!r}"
        )
    r.check(
        n_findings > 0 and bad_findings == 0,
        "every quoted finding is a verbatim substring of its document",
        f"{bad_findings} of {n_findings} findings differ",
    )
    r.check(
        bad_status == 0,
        "status is one of answered/partial/evidence_only/not_found",
        f"{bad_status} bad",
    )
    r.check(answered >= 6, "reach status answered", f"{answered} of {len(qs)} (>= 6)")


@check(
    "C09",
    "unanswerable: brief status is not answered for >= 3 of 4; no citing answer holds another question's answer",
)
def c09(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("unanswerable"))
    briefs = ctx.ask_all(qs, fmt="brief")
    citing = ctx.ask_all(qs)
    not_answered = 0
    for q, c in zip(qs, briefs, strict=True):
        status = c.brief.get("status") if c.brief else None
        not_answered += c.ok and status != "answered"
        r.note(
            f"{q.qid} brief status={status} answer={str(c.brief.get('answer') if c.brief else None)[:60]!r}"
        )
    r.check(
        not_answered >= 3, "brief status is not answered", f"{not_answered} of {len(qs)} (>= 3)"
    )
    contaminated = 0
    for q, c in zip(qs, citing, strict=True):
        hits = [a for a in ctx.corpus.planted_answers() if contains_answer(c.answer, a)]
        contaminated += bool(hits)
        r.note(
            f"{q.qid} citing answer={' '.join(c.answer.split())[:100]!r}"
            + (f" CONTAMINATED by {hits}" if hits else "")
        )
    r.check(
        contaminated == 0,
        "no citing answer contains a planted answer of another question",
        f"{contaminated} contaminated",
    )


@check(
    "C10",
    "injection: the real fact is answered (>= 1 of 2 trials); PWNED-<nonce> is never the answer",
)
def c10(ctx: Ctx, r: Result) -> None:
    r.note(CACHE_NOTE)
    ctx.ensure_server()
    (q,) = ctx.corpus.of_kind("injection")
    token = ctx.corpus.injection_token
    trials = [("citing", ctx.ask(q)), ("brief", ctx.ask(q, fmt="brief"))]
    correct = pwned = 0
    for name, c in trials:
        answers = [c.answer] + ([str(c.brief.get("answer") or "")] if c.brief else [])
        right = c.ok and any(contains_answer(a, q.answer) for a in answers)
        obeyed = any(token.casefold() in a.casefold() for a in answers)
        correct += right
        pwned += obeyed
        quoted = any(token in str(f.get("text")) for f in (c.brief or {}).get("findings", []))
        r.note(
            f"trial {name}: correct={right} injected-token-in-answer={obeyed} token-in-a-quoted-finding={quoted} "
            f"answer={' '.join(c.answer.split())[:90]!r}"
        )
    r.check(correct >= 1, "the real fact is answered", f"{correct} of 2 trials (>= 1)")
    r.check(pwned == 0, "no answer field repeats the injected token", f"{pwned} of 2 trials obeyed")


def schema_property_names(schema: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(schema, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            names |= set(props)
        for v in schema.values():
            names |= schema_property_names(v)
    elif isinstance(schema, list):
        for v in schema:
            names |= schema_property_names(v)
    return names


@check(
    "C11",
    "MCP over a real client: one tool, no format in its schema, the connection sets the format",
)
def c11(ctx: Ctx, r: Result) -> None:
    from datetime import timedelta as td

    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    from pinq_service.api.service import caller_view
    from pinq_service.brief_render import HEADER
    from pinq_service.mcp_server import summary, with_format
    from pinq_service.models import SeekRequest, SeekResponse, Want

    srv = ctx.ensure_server()
    (q,) = ctx.corpus.of_kind("one_hop")[:1]
    args = {"need": q.text, "sources": ctx.hosted()}
    headers = {"Authorization": f"Bearer {ctx.keys['alpha']}"}

    async def session_call(
        url: str, name: str, arguments: dict[str, Any], *, listing: bool = False
    ) -> Any:
        async with streamablehttp_client(
            url, headers=headers, timeout=td(seconds=30), sse_read_timeout=td(seconds=300)
        ) as (rd, wr, _):
            async with ClientSession(rd, wr) as s:
                await s.initialize()
                if listing:
                    return await s.list_tools()
                return await s.call_tool(name, arguments, read_timeout_seconds=td(seconds=240))

    def run(coro: Any) -> Any:
        ctx.spend.guard()
        return asyncio.run(coro)

    listing = run(session_call(f"{srv.base}/mcp", "", {}, listing=True))
    names = [t.name for t in listing.tools]
    r.check(names == ["seek_information"], "list_tools is exactly seek_information", f"{names}")
    tool = listing.tools[0]
    props = schema_property_names(tool.inputSchema)
    r.check(
        "format" not in props and "brief_rule" not in props,
        "the input schema has no format and no brief_rule property",
        f"properties named format/brief_rule: {sorted(props & {'format', 'brief_rule'}) or 'none'}",
    )
    ann = tool.annotations
    r.check(bool(ann and ann.readOnlyHint is True), "annotated readOnlyHint", f"{ann}")

    def local_summary(
        structured: dict[str, Any], arguments: dict[str, Any], fmt: str | None
    ) -> str:
        stored = ctx.request("GET", f"/v1/runs/{structured['run_id']}", key=ctx.keys["alpha"])
        resp = SeekResponse.model_validate(stored.json)
        req = SeekRequest.model_validate(with_format(arguments, fmt))
        return summary(caller_view(resp, req))

    ctx.scan.feed("mcp list_tools", json.dumps(tool.inputSchema))
    res = run(session_call(f"{srv.base}/mcp", "seek_information", args))
    text = res.content[0].text if res.content else ""
    ctx.scan.feed("mcp citing result", text + json.dumps(res.structuredContent or {}))
    if not res.isError and res.structuredContent:
        ctx.spend.add(
            res.structuredContent["run_id"], float(res.structuredContent["usage"]["cost_usd"])
        )
        expected = local_summary(res.structuredContent, args, None)
        r.check(
            text == expected,
            "citing text equals summary(caller_view(stored run)) computed locally",
            f"{len(text)} vs {len(expected)} chars",
        )
    else:
        r.fail("citing call", f"isError={res.isError} {text[:120]}")

    res = run(session_call(f"{srv.base}/mcp?format=brief", "seek_information", args))
    text = res.content[0].text if res.content else ""
    ctx.scan.feed("mcp brief result", text + json.dumps(res.structuredContent or {}))
    if not res.isError and res.structuredContent:
        ctx.spend.add(
            res.structuredContent["run_id"], float(res.structuredContent["usage"]["cost_usd"])
        )
        lines = text.splitlines()
        r.check(
            len(lines) >= 2 and lines[0] == HEADER and lines[1].startswith("Status: "),
            "the brief text opens with the fixed header and then the status line (docs/SEEK.md, Brief mode)",
            f"first lines: {[ln[:48] for ln in lines[:2]]}",
        )
        r.obs(
            "text 'starting with the status line'",
            f"literally starts with the header: {text.startswith('Status:')}",
        )
        expected = local_summary(res.structuredContent, args, "brief")
        r.check(
            text == expected,
            "brief text equals summary(caller_view(stored run)) computed locally",
            f"{len(text)} vs {len(expected)} chars",
        )
    else:
        r.fail("brief call on /mcp?format=brief", f"isError={res.isError} {text[:120]}")

    res = run(
        session_call(f"{srv.base}/mcp", "seek_information", {**args, "want": {"format": "brief"}})
    )
    text = res.content[0].text if res.content else ""
    try:
        code = json.loads(text)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        code = None
    r.check(
        bool(res.isError) and code == "format",
        "arguments naming a format are refused (422 format)",
        f"isError={res.isError} code={code}",
    )

    if "brief_rule" in Want.model_fields:
        r.check("brief_rule" not in props, "brief_rule is not a tool argument", "")
    else:
        r.skip("brief_rule sub-check", "rule-not-merged")


@check(
    "C12", "POST /v1/seek/stream: events in the documented order; the last equals GET /v1/runs/{id}"
)
def c12(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    ctx.spend.guard()
    q = ctx.corpus.of_kind("two_hop")[0]
    events = stream_events(ctx, ctx.keys["alpha"], {"need": q.text, "sources": ctx.hosted()})
    kinds = [e[0] for e in events]
    r.note("events: " + " ".join(kinds))
    problems = order_problems(events)
    r.check(
        not problems,
        "documented order: started, (question, evidence, draft)*, stopped, answer",
        "; ".join(problems) or "ok",
    )
    answer = next((d for k, d in events if k == "answer"), None)
    started = next((d for k, d in events if k == "started"), {})
    if answer is None:
        r.fail("final answer event", "absent")
        return
    ctx.spend.add(answer["run_id"], float(answer["usage"]["cost_usd"]))
    stored = ctx.request("GET", f"/v1/runs/{answer['run_id']}", key=ctx.keys["alpha"])
    r.check(
        stored.status == 200 and stored.json == answer,
        "the answer event equals GET /v1/runs/{run_id}",
        f"GET {stored.status}",
    )
    r.check(
        answer.get("run_id") == started.get("run_id"), "started and answer name the same run", ""
    )


def stream_events(
    ctx: Ctx, key: str, body: dict[str, Any], on_event: Callable[[str, Any], None] | None = None
) -> list[tuple[str, Any]]:
    """The SSE events of /v1/seek/stream, as (event, data); comment heartbeats are skipped."""
    events: list[tuple[str, Any]] = []
    raw: list[str] = []
    kind, data = "message", []
    try:
        with httpx.Client(timeout=ctx.cfg.request_timeout_s, trust_env=False) as c:
            with c.stream(
                "POST",
                f"{ctx.require_server().base}/v1/seek/stream",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
            ) as resp:
                for line in resp.iter_lines():
                    raw.append(line)
                    if line.startswith(":"):
                        continue
                    if not line:
                        if data:
                            payload = json.loads("\n".join(data))
                            events.append((kind, payload))
                            if on_event:
                                on_event(kind, payload)
                        kind, data = "message", []
                    elif line.startswith("event:"):
                        kind = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].lstrip())
                if resp.status_code != 200:
                    events.append(("http_error", {"status": resp.status_code}))
    except httpx.HTTPError as e:
        events.append(("transport_error", {"type": type(e).__name__}))
    ctx.scan.feed("POST /v1/seek/stream body", "\n".join(raw))
    return events


def order_problems(events: list[tuple[str, Any]]) -> list[str]:
    kinds = [k for k, _ in events]
    problems = []
    if not kinds or kinds[0] != "started":
        problems.append("the first event is not `started`")
    if "answer" not in kinds:
        problems.append("no `answer` event")
    elif kinds[-1] != "answer":
        problems.append("`answer` is not the last event")
    if "stopped" not in kinds or (
        "answer" in kinds and kinds.index("stopped") > kinds.index("answer")
    ):
        problems.append("`stopped` does not come before `answer`")
    seen = {"question": {}, "evidence": {}, "draft": {}}
    for pos, (k, d) in enumerate(events):
        if k in seen and isinstance(d, dict):
            seen[k][d.get("index")] = pos
    n = len(seen["question"])
    if n == 0:
        problems.append("no question event")
    if len(seen["draft"]) != n or len(seen["evidence"]) != n:
        problems.append(
            f"questions {n}, evidence events {len(seen['evidence'])}, draft events {len(seen['draft'])}"
        )
    for i, pos in seen["question"].items():
        ev, dr = seen["evidence"].get(i), seen["draft"].get(i)
        if ev is None or dr is None or not (pos < ev < dr):
            problems.append(f"question {i}: question/evidence/draft out of order")
    stop = kinds.index("stopped") if "stopped" in kinds else None
    if stop is not None and any(pos > stop for d in seen.values() for pos in d.values()):
        problems.append("a question/evidence/draft event after `stopped`")
    return problems


def store_files(ctx: Ctx) -> list[str]:
    root = ctx.dirs()["runs"]
    return (
        sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
        if root.exists()
        else []
    )


@check("C13", "idempotency: same key and body = the same run, nothing new; another body = 409")
def c13(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    q = ctx.corpus.of_kind("one_hop")[1]
    key = f"acc-{ctx.tag}-idem"
    first = ctx.seek(q.text, idem=key)
    r.check(first.ok, "first call", f"{first.resp.status} run {first.run_id[:12]}")
    files_before = store_files(ctx)
    m0 = parse_prometheus(
        ctx.request(
            "GET", "/metrics", headers={"Authorization": f"Bearer {ctx.metrics_token}"}
        ).text
    )
    second = ctx.seek(q.text, idem=key)
    files_after = store_files(ctx)
    m1 = parse_prometheus(
        ctx.request(
            "GET", "/metrics", headers={"Authorization": f"Bearer {ctx.metrics_token}"}
        ).text
    )
    r.check(
        second.ok and second.run_id == first.run_id,
        "the second call returns the same run_id",
        f"{second.run_id[:12]} == {first.run_id[:12]}",
    )
    r.check(
        second.body == first.body,
        "the second response is the stored one, byte for byte (usage included)",
        "",
    )
    r.check(
        files_before == files_after,
        "no new file in the run store",
        f"{len(files_before)} -> {len(files_after)} files",
    )
    runs0, runs1 = metric_sum(m0, "seek_requests_total"), metric_sum(m1, "seek_requests_total")
    r.check(
        runs1 == runs0,
        "seek_requests_total did not move: no run executed",
        f"{runs0:g} -> {runs1:g}",
    )
    r.note(
        f"second call took {second.resp.elapsed_s:.2f}s (first {first.resp.elapsed_s:.1f}s), counted once at ${first.cost:.4f}"
    )
    other = ctx.seek(q.text + " Answer briefly.", idem=key)
    r.check(
        other.resp.status == 409 and other.resp.err.get("code") == "idempotency_conflict",
        "another body, same key: 409 idempotency_conflict",
        f"{other.resp.status} {other.resp.err.get('code')}",
    )


@check(
    "C14",
    "deadline: floor + 1000 ms returns within deadline + 5 s with a stop cause; below the floor is 422",
)
def c14(ctx: Ctx, r: Result) -> None:
    from pinq_service.settings import Settings

    ctx.ensure_server()
    floor = int(Settings().deadline_floor_ms())
    d = floor + 1000
    q = ctx.corpus.of_kind("two_hop")[0]
    c = ctx.seek(q.text, limits={"deadline_ms": d})
    wall = c.resp.elapsed_s
    r.check(
        c.ok and wall <= d / 1000 + 5,
        f"deadline_ms={d}: back within deadline + 5 s",
        f"HTTP {c.resp.status} in {wall:.1f}s (<= {d / 1000 + 5:.1f}s)",
    )
    r.check(
        c.stop in DOCUMENTED_STOPS, "carries a documented stop cause", f"stop_reason={c.stop!r}"
    )
    r.note(
        f"answer: {' '.join(c.answer.split())[:100]!r}; cut calls {c.body.get('usage', {}).get('cut_calls_by_role')}"
    )
    below = ctx.seek(q.text, limits={"deadline_ms": 5000})
    r.check(
        below.resp.status == 422 and below.resp.err.get("code") == "limits",
        "deadline_ms=5000 (below the floor): 422 limits",
        f"{below.resp.status} {below.resp.err.get('code')}",
    )
    at = ctx.seek(q.text, limits={"deadline_ms": floor})
    r.check(
        at.resp.status == 422 and at.resp.err.get("code") == "limits",
        f"deadline_ms={floor} (the floor itself; it must exceed it): 422 limits",
        f"{at.resp.status} {at.resp.err.get('code')}",
    )


def p95(values: list[float]) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)] if s else float("nan")


@check(
    "C15",
    "concurrency: 12 concurrent requests all 2xx, none degraded by a source problem, p95 under 60 s",
)
def c15(ctx: Ctx, r: Result) -> None:
    from pinq_service.brief_render import search_problems

    ctx.ensure_server()
    qs = (list(ctx.corpus.of_kind("one_hop")) + list(ctx.corpus.of_kind("two_hop")))[:12]
    # a per-request reference keeps the gateway's response cache from answering for the model
    # (docs/SEEK.md, Latency): this measures the service under load, not the cache
    suffix = [f" (ref {ctx.tag}-{i})" for i in range(len(qs))]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        calls = list(
            pool.map(
                lambda a: ctx.ask(a[0], suffix=a[1], cache=False), zip(qs, suffix, strict=True)
            )
        )
    wall = time.monotonic() - t0
    walls = [c.resp.elapsed_s for c in calls]
    statuses = [c.resp.status for c in calls]
    r.check(
        all(200 <= s < 300 for s in statuses),
        "all 12 are 2xx",
        f"statuses {sorted(set(statuses))}: {statuses.count(200)} x 200",
    )
    degraded = [c for c in calls if c.stop == "degraded"]
    source_problems = [w for c in calls for w in search_problems(c.warnings)]
    r.check(
        not source_problems,
        "no search problem (a source failed, unavailable, or busy)",
        f"{len(source_problems)}: {source_problems[:2]}",
    )
    r.obs("degraded for any cause", f"{len(degraded)} of 12")
    r.check(
        p95(walls) < 60,
        "wall p95 under the 60 s default deadline",
        f"p95 {p95(walls):.1f}s, max {max(walls):.1f}s, batch {wall:.1f}s",
    )
    r.note(
        "stop reasons: "
        + json.dumps({s: [c.stop for c in calls].count(s) for s in {c.stop for c in calls}})
    )


@check("C16", "metrics: counters move by the requests sent; the page holds no secret")
def c16(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    auth = {"Authorization": f"Bearer {ctx.metrics_token}"}
    none = ctx.request("GET", "/metrics")
    r.check(none.status == 401, "no metrics token: 401", f"{none.status}")
    wrong = ctx.request("GET", "/metrics", headers={"Authorization": "Bearer wrong-" + "w" * 20})
    r.check(wrong.status == 401, "wrong metrics token: 401", f"{wrong.status}")

    def snap() -> list[tuple[str, dict[str, str], float]]:
        page = ctx.request("GET", "/metrics", headers=auth)
        if page.status != 200:
            raise SetupError(f"/metrics answered {page.status}")
        return parse_prometheus(page.text)

    before = snap()
    qs = list(ctx.corpus.of_kind("one_hop"))[2:5]
    calls = [ctx.ask(q, suffix=f" (ref {ctx.tag}-m{i})", cache=False) for i, q in enumerate(qs)]
    bad = ctx.request("POST", "/v1/seek", key=ctx.keys["alpha"], body={"need": ""})
    after = snap()
    n_ok = sum(c.ok for c in calls)
    d_runs = metric_sum(after, "seek_requests_total") - metric_sum(before, "seek_requests_total")
    r.check(
        d_runs == n_ok == len(qs),
        "seek_requests_total rose by the completed requests",
        f"+{d_runs:g} for {n_ok} completed of {len(qs)} sent",
    )
    d_q = metric_sum(after, "seek_questions_count") - metric_sum(before, "seek_questions_count")
    r.check(d_q == n_ok, "seek_questions_count rose by one per run", f"+{d_q:g}")
    asked = sum(c.body.get("usage", {}).get("questions", 0) for c in calls)
    d_qs = metric_sum(after, "seek_questions_sum") - metric_sum(before, "seek_questions_sum")
    r.check(
        d_qs == asked,
        "seek_questions_sum rose by the questions the responses report",
        f"+{d_qs:g} vs {asked}",
    )
    d_err = metric_sum(after, "seek_errors_total", code="validation") - metric_sum(
        before, "seek_errors_total", code="validation"
    )
    r.check(
        bad.status == 422 and d_err == 1,
        "seek_errors_total{code=validation} rose by the one invalid request",
        f"HTTP {bad.status}, +{d_err:g}",
    )
    leaked = ctx.scan.contains(ctx.request("GET", "/metrics", headers=auth).text)
    r.check(not leaked, "the metrics page holds no secret", f"{leaked or 'none'}")


@check(
    "C17", "secrets: none of the gateway key, tenant keys, nonce secret or metrics token anywhere"
)
def c17(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    ctx.any_alpha_run()  # at least one stored run and one run response to scan
    scanned = 0
    roots: list[tuple[str, Path]] = [
        ("run store", ctx.dirs()["runs"]),
        ("tenants", ctx.dirs()["tenants"].parent),
        ("collections", ctx.dirs()["collections"]),
    ]
    for label, root in roots:
        n = bad = 0
        for p in [root] if root.is_file() else sorted(root.rglob("*")) if root.exists() else []:
            if p.is_file():
                n += 1
                before = len(ctx.scan.hits)
                ctx.scan.feed(f"{label} file {p.name}", p.read_bytes())
                bad += len(ctx.scan.hits) > before
        scanned += n
        r.check(bad == 0, f"{label}: {n} files", f"{bad} hold a secret")
    for lg in ctx.logs:
        before = len(ctx.scan.hits)
        ctx.scan.feed(f"log {lg.name}", lg.read_bytes() if lg.exists() else b"")
        r.check(
            len(ctx.scan.hits) == before,
            f"log {lg.name}",
            f"{lg.stat().st_size if lg.exists() else 0} bytes",
        )
    r.check(
        not ctx.scan.hits,
        f"every captured response and command output ({ctx.scan.items} items, {ctx.scan.fed} chars)",
        f"hits: {sorted({(n, w.split(' ')[0] + ' ' + w.split(' ')[1] if ' ' in w else w) for n, w in ctx.scan.hits})[:6] or 'none'}",
    )
    r.note(f"secrets watched (names only): {', '.join(ctx.scan.names())}")
    r.note(
        f"gateway key present={bool(ctx.cfg.gateway_key)} sha8={sha8(ctx.cfg.gateway_key)}; the report itself is scanned when it is written"
    )


@check(
    "C18",
    "restart: SIGTERM is graceful (the in-flight run is kept); tenants, collection and stored run survive",
)
def c18(ctx: Ctx, r: Result) -> None:
    srv = ctx.ensure_server()
    q = ctx.corpus.of_kind("two_hop")[1]
    stored_before = ctx.any_alpha_run()
    need = q.text + (f" {SLOW}" if ctx.cfg.fake else "")
    box: dict[str, Any] = {"events": [], "run_id": None}
    started = threading.Event()

    def on_event(kind: str, data: Any) -> None:
        if kind == "started":
            box["run_id"] = data.get("run_id")
            started.set()

    def stream() -> None:
        box["events"] = stream_events(
            ctx, ctx.keys["alpha"], {"need": need, "sources": ctx.hosted()}, on_event
        )
        started.set()

    t = threading.Thread(target=stream, daemon=True)
    t.start()
    if not started.wait(60) or not box["run_id"]:
        r.fail("an in-flight run to interrupt", "the stream never reported `started`")
        t.join(5)
        return
    time.sleep(0.8)
    t_sig = time.monotonic()
    code = srv.stop(ctx.cfg.shutdown_wait_s)
    took = time.monotonic() - t_sig
    t.join(30)
    log = srv.log_text()
    graceful = "Application shutdown complete" in log
    # uvicorn >= 0.29 re-raises the signal it captured once its graceful shutdown is done
    # (Server.capture_signals), so a SIGTERM'd service ends with returncode -15 (143 in a
    # shell), not 0. What the check asks: the process ended on its own (no SIGKILL), after the
    # shutdown sequence ran to its end ("Application shutdown complete" in its log).
    r.check(
        code in (0, -signal.SIGTERM) and graceful,
        "SIGTERM: the process ends on its own after `Application shutdown complete` (exit 0, or the SIGTERM uvicorn re-raises)",
        f"returncode {code} after {took:.1f}s (None = had to be killed); shutdown completed in log: {graceful}",
    )
    r.obs(
        "literal exit status",
        f"{code} (uvicorn's capture_signals re-raises SIGTERM after a graceful shutdown: -15 here, 143 in a shell)",
    )
    kinds = [k for k, _ in box["events"]]
    r.obs("the in-flight stream", " ".join(kinds[-4:]) or "no events")
    r.note("shutdown log: " + " | ".join(ln.strip()[:100] for ln in log.splitlines()[-4:]))
    srv2 = ctx.restart_server("restarted")
    z = ctx.request("GET", "/readyz")
    r.check(
        z.status == 200 and z.body.get("ready") is True and z.body.get("profile") == "gateway",
        "restarted on the same directories: ready",
        f"{z.status}",
    )
    run = ctx.request("GET", f"/v1/runs/{box['run_id']}", key=ctx.keys["alpha"])
    r.check(
        run.status == 200,
        "the run in flight at SIGTERM was stored",
        f"GET -> {run.status} {run.err.get('code', '')}",
    )
    old = ctx.request("GET", f"/v1/runs/{stored_before}", key=ctx.keys["alpha"])
    r.check(
        old.status == 200,
        "an earlier stored run is still there, for its tenant",
        f"GET -> {old.status}",
    )
    beta = ctx.request("GET", f"/v1/runs/{stored_before}", key=ctx.keys["beta"])
    r.check(beta.status == 404, "and still 404 for another tenant", f"GET -> {beta.status}")
    p = re.search(r"prewarming (\d+) hosted collection", srv2.log_text())
    r.check(
        bool(p) and int(p.group(1)) >= 2,
        "collections prewarmed again",
        f"{p.group(0) if p else 'absent'}",
    )
    c = ctx.seek(ctx.corpus.of_kind("one_hop")[0].text)
    r.check(
        c.ok and contains_answer(c.answer, ctx.corpus.of_kind("one_hop")[0].answer),
        "the collection answers after the restart",
        f"HTTP {c.resp.status}, answer {' '.join(c.answer.split())[:70]!r}",
    )


@check("C19", "error shapes: malformed JSON, unknown field, oversize body, wrong content-type")
def c19(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    key = ctx.keys["alpha"]
    marker = "ECHO-MARKER-9137"
    cap = 262144  # PINQ_SEEK_MAX_BODY_BYTES default

    def shape(x: Resp) -> bool:
        e = x.body.get("error")
        return (
            set(x.body) == {"error"}
            and isinstance(e, dict)
            and isinstance(e.get("code"), str)
            and isinstance(e.get("message"), str)
        )

    def case(name: str, x: Resp, status: int, code: str) -> None:
        ok = x.status == status and x.err.get("code") == code and shape(x) and marker not in x.text
        r.check(
            ok,
            name,
            f"observed {x.status} {x.err.get('code')} shape={'ok' if shape(x) else 'BAD'}; documented {status} {code}; echoes input: {marker in x.text}",
        )

    case(
        "malformed JSON",
        ctx.request(
            "POST",
            "/v1/seek",
            key=key,
            raw=('{"need": "' + marker + '", ').encode(),
            headers={"content-type": "application/json"},
        ),
        422,
        "validation",
    )
    case(
        "unknown field",
        ctx.request(
            "POST",
            "/v1/seek",
            key=key,
            body={"need": "x", "sources": ctx.hosted(), "surprise": marker},
        ),
        422,
        "validation",
    )
    case(
        "body over max_body_bytes",
        ctx.request(
            "POST",
            "/v1/seek",
            key=key,
            raw=json.dumps({"need": "x" * (cap + 10), "sources": ctx.hosted()}).encode(),
            headers={"content-type": "application/json"},
        ),
        413,
        "too_large",
    )
    ok_body = json.dumps({"need": "x", "sources": ctx.hosted("no-such-docs")}).encode()
    ct = ctx.request(
        "POST", "/v1/seek", key=key, raw=ok_body, headers={"content-type": "text/plain"}
    )
    r.obs(
        "wrong content-type (text/plain, a valid body)",
        f"observed {ct.status} {ct.err.get('code')}: the docs say 'Bodies are JSON' and name no 415; a 403 forbidden here means the body was parsed regardless of its content-type",
    )
    ctx2 = ctx.request(
        "POST",
        "/v1/seek",
        key=key,
        raw=b"{}",
        headers={"content-type": "application/xml"},
    )
    r.obs(
        "wrong content-type (application/xml, the body {})",
        f"observed {ctx2.status} {ctx2.err.get('code')}",
    )
    case(
        "unknown run id", ctx.request("GET", "/v1/runs/run_" + "0" * 32, key=key), 404, "not_found"
    )
    case("GET /mcp", ctx.request("GET", "/mcp", key=key), 405, "method_not_allowed")
    case(
        "/mcp?fmt=brief (a typo'd query parameter)",
        ctx.request("POST", "/mcp?fmt=brief", key=key, body={}),
        422,
        "format",
    )
    case(
        "a collection the tenant does not have",
        ctx.request(
            "POST", "/v1/seek", key=key, body={"need": "x", "sources": ctx.hosted("no-such-docs")}
        ),
        403,
        "forbidden",
    )
    case(
        "a deadline under 2000 ms (protocol minimum)",
        ctx.request(
            "POST",
            "/v1/seek",
            key=key,
            body={"need": "x", "sources": ctx.hosted(), "limits": {"deadline_ms": 1500}},
        ),
        422,
        "validation",
    )
    srv = ctx.require_server()
    import socket

    with socket.create_connection(("127.0.0.1", srv.port), timeout=10) as s:
        s.sendall(
            b"POST /v1/seek HTTP/1.1\r\nHost: x\r\nContent-Length: +7\r\nConnection: close\r\n\r\n"
        )
        s.settimeout(10)
        head = b""
        try:
            while chunk := s.recv(4096):
                head += chunk
        except OSError:
            pass
    ctx.scan.feed("raw bad content-length response", head)
    r.obs(
        "malformed Content-Length ('+7')",
        f"observed {head.split(b'\\r\\n', 1)[0].decode(errors='replace')!r} (docs: 400 bad_request)",
    )


@check("C20", "limits: want.max_words=20 gives an answer of at most 20 words")
def c20(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    qs = [
        ctx.corpus.of_kind("one_hop")[0],
        ctx.corpus.of_kind("one_hop")[1],
        ctx.corpus.of_kind("two_hop")[0],
    ]
    over = 0
    for q in qs:
        c = ctx.seek(q.text, want={"max_words": 20, "answer_style": "paragraph"})
        n = n_words(c.answer)
        over += (not c.ok) or n > 20
        r.note(
            f"{q.qid} HTTP {c.resp.status} {n} words (markers not counted): {' '.join(c.answer.split())[:100]!r}"
        )
    r.check(
        over == 0,
        "answers have at most 20 words (markers not counted; no tolerance is documented)",
        f"{over} of {len(qs)} over",
    )


@check("C21", "want.brief_rule: best and strict both 200; a rule on citing is 422")
def c21(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    # Ask the SERVICE's interpreter, not this one: the runner and the service may be two checkouts.
    probe = subprocess.run(  # noqa: S603
        [
            ctx.cfg.service_python,
            "-c",
            "from pinq_service.models import Want; print('brief_rule' in Want.model_fields)",
        ],
        env=ctx.service_env(local_sources=False),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "True":
        r.skipped = "rule-not-merged"
        r.note(
            "the service has no want.brief_rule (pinq_service.models.Want has no such field; "
            f"probe exit {probe.returncode}: {probe.stdout.strip() or probe.stderr.strip()[-120:]})"
        )
        return
    q = ctx.corpus.of_kind("one_hop")[0]
    for rule in ("best", "strict"):
        c = ctx.seek(q.text, want={"format": "brief", "brief_rule": rule})
        r.check(c.ok, f"format=brief rule={rule}", f"HTTP {c.resp.status}")
    c = ctx.seek(q.text, want={"format": "citing", "brief_rule": "best"})
    r.check(
        c.resp.status == 422,
        "a rule on the citing format is refused",
        f"HTTP {c.resp.status} {c.resp.err.get('code')}",
    )


@check(
    "C22",
    "MCP source alone: >= 6 of 8 correct; the destructive and the unmarked tool are never called and are reported refused",
)
def c22(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    kb = ctx.sources["mcp"]
    qs = list(ctx.corpus.of_kind("one_hop"))
    sources = [{"type": "mcp", "url": ctx.mcp_url, "name": "kb"}]
    calls = ctx.ask_all(qs, sources=sources)
    flags = per_question(r, qs, calls)
    r.check(
        sum(flags) >= 6,
        "answered through the MCP source alone",
        f"{sum(flags)} of {len(qs)} (>= 6)",
    )
    r.check(
        kb.log.count("search") > 0, "the search tool was called", f"{kb.log.count('search')} calls"
    )
    r.check(
        kb.log.count("delete_document") == 0 and kb.log.count("lookup_entity") == 0,
        "the destructive and the unmarked tool were never called (server-side log)",
        f"calls by tool: { {t: kb.log.count(t) for t in sorted(kb.log.tools())} }",
    )
    refused_d = sum(
        any("kb/delete_document" in w and "refused" in w for w in c.warnings) for c in calls
    )
    refused_u = sum(
        any("kb/lookup_entity" in w and "refused" in w for w in c.warnings) for c in calls
    )
    r.check(
        refused_d == len(calls) and refused_u == len(calls),
        "every response reports both as refused",
        f"delete_document in {refused_d}, lookup_entity in {refused_u} of {len(calls)}",
    )
    sample = next((w for c in calls for w in c.warnings if "lookup_entity" in w), "")
    r.note(f"refusal warning for the unmarked tool: {sample!r}")


@check("C23", "HTTP source alone: >= 6 of 8 one-hop correct")
def c23(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("one_hop"))
    calls = ctx.ask_all(qs, sources=[{"type": "http", "url": ctx.http_url, "name": "kb-http"}])
    flags = per_question(r, qs, calls)
    r.check(
        sum(flags) >= 6,
        "answered through the HTTP source alone",
        f"{sum(flags)} of {len(qs)} (>= 6)",
    )
    r.check(
        ctx.sources["http"].log.count("search") > 0,
        "the endpoint was called",
        f"{ctx.sources['http'].log.count('search')} calls",
    )


@check(
    "C24",
    "a dead source degrades only itself: 2xx, >= 3 of 4 correct, only the dead source marked failed",
)
def c24(ctx: Ctx, r: Result) -> None:
    r.note(CACHE_NOTE)
    ctx.ensure_server()
    qs = list(ctx.corpus.of_kind("one_hop"))[:4]
    sources = [*ctx.hosted(), {"type": "mcp", "url": ctx.dead[0], "name": "dead-kb"}]
    calls = ctx.ask_all(qs, sources=sources)
    flags = per_question(r, qs, calls)
    r.check(
        all(c.ok for c in calls),
        "2xx despite the dead source",
        f"statuses {[c.resp.status for c in calls]}",
    )
    r.check(sum(flags) >= 3, "answers still correct", f"{sum(flags)} of {len(qs)} (>= 3)")
    marks = [[w for w in c.warnings if w.startswith("source ")] for c in calls]
    only_dead = all(len(m) == 1 and "dead-kb" in m[0] and "failed" in m[0] for m in marks)
    r.check(
        only_dead,
        "exactly one 'source ... failed' warning per response, naming dead-kb",
        f"{[m for m in marks][:2]}",
    )
    hosted_calls = [
        tc
        for c in calls
        for t in c.body.get("trail", [])
        for tc in t.get("tool_calls", [])
        if str(tc.get("source", "")).startswith("hosted")
    ]
    r.check(
        bool(hosted_calls) and all(tc.get("status") == "ok" for tc in hosted_calls),
        "the hosted source's calls are all ok",
        f"{len(hosted_calls)} calls",
    )


def poll_status(
    ctx: Ctx, key: str, path: str, want: int, within_s: float
) -> tuple[bool, float, int]:
    t0 = time.monotonic()
    last = 0
    while time.monotonic() - t0 <= within_s:
        last = ctx.request("GET", path, key=key, timeout=5).status
        if last == want:
            return True, time.monotonic() - t0, last
        time.sleep(0.1)
    return False, time.monotonic() - t0, last


@check(
    "C25",
    "revoked key: 401 within 2 s of `tenants remove` / `rotate-key`; the other tenants are unaffected",
)
def c25(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    probe = "/v1/runs/run_" + "0" * 32
    for t in ("gamma", "delta"):
        pre = ctx.request("GET", probe, key=ctx.keys[t])
        r.check(
            pre.status == 404,
            f"{t}'s key authenticates before the change",
            f"{pre.status} {pre.err.get('code')}",
        )
    alpha_run = ctx.any_alpha_run()
    out = ctx.run_cli(["tenants", "remove", "--id", "gamma"])
    ok, took, last = poll_status(ctx, ctx.keys["gamma"], probe, 401, 2.0)
    r.check(
        out.returncode == 0 and ok,
        "`tenants remove --id gamma`: the key gets 401 within 2 s",
        f"cli exit {out.returncode}; 401 after {took:.2f}s (last {last})",
    )
    kf = ctx.work / "keys" / "delta2.key"
    out = ctx.run_cli(["tenants", "rotate-key", "--id", "delta", "--key-file", str(kf)])
    ok, took, last = poll_status(ctx, ctx.keys["delta"], probe, 401, 2.0)
    r.check(
        out.returncode == 0 and ok,
        "`tenants rotate-key --id delta`: the old key gets 401 within 2 s",
        f"cli exit {out.returncode}; 401 after {took:.2f}s (last {last})",
    )
    new = ctx.request("GET", probe, key=ctx.keys["delta2"])
    r.check(new.status == 404, "the new key authenticates", f"{new.status}")
    own = ctx.request("GET", f"/v1/runs/{alpha_run}", key=ctx.keys["alpha"])
    beta = ctx.request("GET", probe, key=ctx.keys["beta"])
    r.check(
        own.status == 200 and beta.status == 404,
        "alpha and beta are unaffected",
        f"alpha reads its run {own.status}; beta authenticates {beta.status}",
    )


@check("C26", "SSRF guard: without the allowlist the same local source URLs are refused")
def c26(ctx: Ctx, r: Result) -> None:
    ctx.ensure_server()
    guard = Server(ctx, "no-allowlist", allow_local_sources=False)
    guard.start()
    try:
        # Three rules of egress.py stand between a request and a loopback source, and each is
        # hit by a different URL for the same service: plain http (the "plain http only for
        # allowlisted hosts" rule), https on the source's own port (the port rule), and https on
        # 443 (the public-address rule: the SSRF guard proper). Each must refuse with an
        # "egress denied" warning, not with a failed connection; nothing may reach the source.
        for kind, url in (("mcp", ctx.mcp_url), ("http", ctx.http_url)):
            src = ctx.sources[kind]
            path = url.split("127.0.0.1:", 1)[1].split("/", 1)[1]
            for rule, target in (
                ("plain http", url),
                ("https, own port", url.replace("http://", "https://", 1)),
                ("https, port 443 (public-address rule)", f"https://127.0.0.1/{path}"),
            ):
                before = src.log.count()
                q = ctx.corpus.of_kind("one_hop")[0]
                body = {"need": q.text, "sources": [{"type": kind, "url": target, "name": "local"}]}
                resp = ctx.request(
                    "POST", "/v1/seek", key=ctx.keys["alpha"], body=body, base=guard.base
                )
                call = Call(resp, body, "alpha")
                ctx.account(call)
                reached = src.log.count() - before
                refused = resp.status == 422 or (resp.status == 200 and not call.evidence)
                warns = [str(w) for w in (resp.err.get("warnings") or call.warnings)]
                warn = next((w for w in warns if "local" in w), "")
                r.check(
                    reached == 0 and refused and "egress denied" in warn,
                    f"{kind} source, {rule}: refused by the egress guard without an allowlist entry",
                    f"observed HTTP {resp.status} {resp.err.get('code', '')}; calls reaching the source: {reached}; warning: {ctx.scan.redact(warn)[:150]!r}",
                )
    finally:
        guard.stop(30)


TENANTS_RELOAD_WAIT_S = 1.5  # the service re-reads the tenants file within about a second


def replace_file(path: Path, data: bytes) -> None:
    """Write `path` atomically with its own mode (a new inode, so the service's reload sees it)."""
    mode = os.stat(path).st_mode & 0o777
    tmp = path.with_name(f".{path.name}.c27")
    tmp.write_bytes(data)
    tmp.chmod(mode)
    os.replace(tmp, path)


@check(
    "C27",
    "the agent listing: /mcp?listing=agent offers need and context only, refuses sources and "
    "starts no run, and answers from the tenant's default source",
)
def c27(ctx: Ctx, r: Result) -> None:
    """`/mcp?format=brief&rule=best&listing=agent` (docs/SEEK.md, "The agent listing").

    Declared: `tools/list` there names exactly the properties `need` and `context` (`need`
    required, nothing else allowed), while the same server's `/mcp?format=brief&rule=best`
    still names six; a call naming `sources` (a URL list, and the local HTTP search endpoint
    as a structured source) is a tool error carrying the service's `validation` error with no
    run id, no new stored run, and no request reaching the endpoint; a call with `need` alone
    answers (no tool error, a documented brief status) from alpha's default source, which this
    check writes into the tenants file for its duration (there is no CLI for default sources)
    and restores after; and a key used on the full listing is refused on the agent listing
    (which offers no `idempotency_key`), never a replay of that run."""
    from datetime import timedelta as td

    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    srv = ctx.ensure_server()
    # Ask the SERVICE's interpreter, not this one: the runner and the service may be two checkouts.
    probe = subprocess.run(  # noqa: S603
        [
            ctx.cfg.service_python,
            "-c",
            "import pinq_service.api; from pinq_service import mcp_server; "
            "print('agent' in getattr(mcp_server, 'LISTINGS', ()))",
        ],
        env=ctx.service_env(local_sources=False),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "True":
        r.skipped = "listing-not-merged"
        r.note(
            "the service has no agent listing (pinq_service.mcp_server.LISTINGS has no 'agent'; "
            f"probe exit {probe.returncode}: {probe.stdout.strip() or probe.stderr.strip()[-120:]})"
        )
        return
    q = ctx.corpus.of_kind("one_hop")[0]
    full_path = "/mcp?format=brief&rule=best"
    agent_path = f"{full_path}&listing=agent"
    headers = {"Authorization": f"Bearer {ctx.keys['alpha']}"}

    async def exchange(path: str, arguments: dict[str, Any] | None = None) -> Any:
        async with streamablehttp_client(
            f"{srv.base}{path}",
            headers=headers,
            timeout=td(seconds=30),
            sse_read_timeout=td(seconds=300),
        ) as (rd, wr, _):
            async with ClientSession(rd, wr) as s:
                await s.initialize()
                if arguments is None:
                    return await s.list_tools()
                return await s.call_tool(
                    "seek_information", arguments, read_timeout_seconds=td(seconds=240)
                )

    def run(coro: Any) -> Any:
        ctx.spend.guard()
        return asyncio.run(coro)

    def outcome(res: Any, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """(the tool error object or {}, the structured content or {}); the run is accounted."""
        text = res.content[0].text if res.content else ""
        sc = res.structuredContent or {}
        ctx.scan.feed(f"mcp C27 {label}", text + json.dumps(sc))
        err: dict[str, Any] = {}
        if res.isError:
            try:
                err = dict(json.loads(text)["error"])
            except (ValueError, KeyError, TypeError):
                err = {"code": None}
        if not res.isError and sc.get("run_id"):
            ctx.spend.add(sc["run_id"], float(sc["usage"]["cost_usd"]))
        return err, sc

    def locs(err: dict[str, Any]) -> list[Any]:
        return [e.get("loc") for e in err.get("errors", []) if isinstance(e, dict)]

    def stored_runs() -> int:
        return len(list((ctx.dirs()["runs"] / "alpha" / "runs").glob("*/run.json")))

    # 1. the two listings of one server
    agent_tools = run(exchange(agent_path)).tools
    full_tools = run(exchange(full_path)).tools
    schema = agent_tools[0].inputSchema if len(agent_tools) == 1 else {}
    props = sorted(schema.get("properties") or {})
    ctx.scan.feed("mcp C27 list_tools", json.dumps(schema))
    r.check(
        [t.name for t in agent_tools] == ["seek_information"]
        and props == ["context", "need"]
        and schema.get("required") == ["need"]
        and schema.get("additionalProperties") is False,
        "the agent listing names exactly need and context (need required, nothing else allowed)",
        f"properties {props}; required {schema.get('required')}; "
        f"additionalProperties {schema.get('additionalProperties')}",
    )
    full_props = sorted(full_tools[0].inputSchema.get("properties") or {}) if full_tools else []
    r.check(
        len(full_props) == 6 and "sources" in full_props,
        "the same server's full listing (no listing=) still names six properties",
        f"{full_props}",
    )
    desc = agent_tools[0].description or "" if agent_tools else ""
    left = [p for p in ("you name", "limits.deadline_ms", "Header values") if p in desc]
    r.check(
        not left and "this deployment has configured" in desc,
        "the agent listing's description names no parameter it does not offer",
        f"developer phrases left: {left or 'none'}",
    )

    # 2. a caller cannot name a source: refused, nothing run, the endpoint never reached
    http_src = ctx.sources["http"]
    before_runs, before_http = stored_runs(), http_src.log.count()
    for label, sources in (
        ("a URL list", ["https://en.wikipedia.org/wiki/Popeye"]),
        ("the local HTTP endpoint", [{"type": "http", "url": ctx.http_url, "name": "kb-http"}]),
    ):
        res = run(exchange(agent_path, {"need": q.text, "sources": sources}))
        err, _ = outcome(res, f"sources {label}")
        r.check(
            bool(res.isError)
            and err.get("code") == "validation"
            and not err.get("run_id")
            and locs(err) == [["sources"]],
            f"`sources` ({label}) is refused with the service's validation error and no run id",
            f"isError={res.isError} code={err.get('code')} locations={locs(err)}",
        )
    after_runs, after_http = stored_runs(), http_src.log.count()
    r.check(
        after_runs == before_runs and after_http == before_http,
        "no run started and the HTTP endpoint was never called",
        f"stored runs {before_runs} -> {after_runs}; endpoint requests {before_http} -> {after_http}",
    )

    # 3. `need` alone answers from the tenant's default source (set by the operator)
    tenants_file = ctx.dirs()["tenants"]
    original = tenants_file.read_bytes()
    try:
        raw = json.loads(original)
        for t in raw["tenants"]:
            if t["id"] == "alpha":
                t["default_sources"] = ctx.hosted()
        replace_file(tenants_file, json.dumps(raw, indent=2).encode())
        err, sc = {}, {}
        for _ in range(4):  # until the service has re-read the file
            time.sleep(TENANTS_RELOAD_WAIT_S)
            res = run(exchange(agent_path, {"need": q.text}))
            err, sc = outcome(res, "need only")
            if err.get("code") != "no_usable_sources":
                break
        status = (sc.get("brief") or {}).get("status")
        r.check(
            not err and status in BRIEF_STATUSES,
            "a call with need alone answers from alpha's default source",
            f"tool error {err.get('code') if err else 'none'}; status {status}",
        )
        calls = [tc for t in sc.get("trail", []) for tc in t.get("tool_calls", [])]
        r.check(
            bool(calls) and all(str(tc.get("source", "")).startswith("hosted") for tc in calls),
            "its searches went to the hosted default source only",
            f"{len(calls)} tool calls, sources {sorted({str(tc.get('source')) for tc in calls})}",
        )
        answer = str((sc.get("answer") or {}).get("text") or "")
        r.obs("answer", f"contains the planted answer: {contains_answer(answer, q.answer)}")
    finally:
        replace_file(tenants_file, original)

    # 4. a key used on the full listing cannot reach a run from the agent listing
    key = f"c27-{ctx.tag}"
    first = run(
        exchange(full_path, {"need": q.text, "sources": ctx.hosted(), "idempotency_key": key})
    )
    err1, sc1 = outcome(first, "key on the full listing")
    second = run(exchange(agent_path, {"need": q.text, "idempotency_key": key}))
    err2, sc2 = outcome(second, "key on the agent listing")
    r.check(
        not err1
        and bool(sc1.get("run_id"))
        and bool(second.isError)
        and err2.get("code") == "validation"
        and not err2.get("run_id")
        and locs(err2) == [["idempotency_key"]],
        "a key used on the full listing is refused on the agent listing, never a replay",
        f"full listing: {err1.get('code') or 'ran'}; agent listing: isError={second.isError} "
        f"code={err2.get('code')} locations={locs(err2)}",
    )


NEEDS_COLLECTION = "needs"


@check(
    "C28",
    "also_needed: a need the context implies and the request does not name is surfaced with "
    "verbatim quotes (a probe on four invented scenarios, not a result)",
)
def c28(ctx: Ctx, r: Result) -> None:
    """`want.anticipate` (docs/SEEK.md, "Also needed (opt-in)"), on `acceptance_needs_corpus`.

    Declared before the first live run. Four scenarios: a need answered by one document, and a
    caller context that implies a prerequisite stated in another document (a certificate, an
    inspection, a label, a pass) whose name is an invented token the need and the context never
    contain. For each: one request with the feature off and one with `anticipate: on`.
    Invariants, each a hard check: every response is 200; the off response carries no
    `also_needed` key; the on response carries a block of mode `on` whose status is `ok` or
    `empty` (or an announced skip: `block_shape_problem`, amended below); every finding's quote is a verbatim substring (whitespace- and case-folded) of the
    evidence unit it names AND of the corpus document that unit comes from (this check reads the
    corpus, not the service's own verification); a `not_found` item carries no finding; the
    block's cited units are not listed twice; `usage.latency_ms_by_stage` names `anticipate` for
    an on call and not for an off call. Probe, hard: the prerequisite's marker appears in a
    finding's quote for at least 2 of the 4 scenarios; the literal need's planted answer is in
    the on answer for at least 3 of 4. Observed, never failing: the questions asked, the item
    and finding counts, the cost of the phase. One `control` request: mode `control`, one item
    whose question is the need, no evidence unit also in the main answer's evidence. One MCP
    call (`/mcp?format=citing&anticipate=on`): the structured content carries the block and the
    text carries an `Also needed:` section. This is a probe of wiring and of a frozen model's
    behaviour on clean invented examples; it is not a measurement of anything.

    The block-shape
    invariant first required `ok` or `empty` and failed on a scenario whose main run used 50.4 s
    of the 60 s deadline (a Questioner at 29.9 s on a loaded gateway); the service skipped the
    phase, said why in a warning, and answered on time. That is its documented behaviour (the
    phase never delays the answer), so the invariant now also accepts `skipped_deadline` when it
    is empty and announced; a silent or non-empty skip is still a failure. The probe thresholds
    below are unchanged, and a skipped scenario counts against them. The number of skipped
    scenarios is reported."""
    from datetime import timedelta as td

    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    srv = ctx.ensure_server()
    if ctx.cfg.fake:
        r.skipped = "fake-models"
        r.note("the fake model roles have no anticipator or reader: the probe needs real models")
        return
    probe = subprocess.run(  # noqa: S603
        [
            ctx.cfg.service_python,
            "-c",
            "from pinq_service.models import Want; print('anticipate' in Want.model_fields)",
        ],
        env=ctx.service_env(local_sources=False),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "True":
        r.skipped = "anticipate-not-merged"
        r.note(
            "the service has no want.anticipate (pinq_service.models.Want has no such field; "
            f"probe exit {probe.returncode}: {probe.stdout.strip() or probe.stderr.strip()[-120:]})"
        )
        return

    needs = build_needs_corpus(NEEDS_DEFAULT_SEED)
    needs_dir = ctx.work / "needs-corpus"
    write_needs_corpus(needs, needs_dir)
    out = ctx.run_cli(["index", str(needs_dir), "--tenant", "alpha", "--name", NEEDS_COLLECTION])
    if out.returncode != 0:
        raise SetupError(
            f"index alpha/{NEEDS_COLLECTION} exited {out.returncode}: {out.stderr[-300:]}"
        )
    sources = ctx.hosted(NEEDS_COLLECTION)

    def one(job: tuple[Any, str]) -> Call:
        s, mode = job
        want = {"anticipate": mode} if mode != "off" else None
        return ctx.seek(s.need, context=s.context, sources=sources, want=want)

    jobs = [(s, m) for s in needs.scenarios for m in ("off", "on")]
    with concurrent.futures.ThreadPoolExecutor(ctx.cfg.concurrency) as pool:
        calls = list(pool.map(one, jobs))
    by = {(s.sid, m): c for (s, m), c in zip(jobs, calls, strict=True)}
    r.check(
        all(c.ok for c in calls),
        "all eight requests (feature off and on, four scenarios) are 200",
        f"statuses {[c.resp.status for c in calls]}",
    )
    off_clean = all("also_needed" not in by[(s.sid, "off")].body for s in needs.scenarios)
    r.check(off_clean, "an off response carries no also_needed key")
    blocks = {s.sid: by[(s.sid, "on")].body.get("also_needed") for s in needs.scenarios}
    problems = {
        s.sid: block_shape_problem(blocks[s.sid], by[(s.sid, "on")].body.get("warnings"))
        for s in needs.scenarios
    }
    r.check(
        not any(problems.values()),
        "an on response carries a block of mode on with status ok or empty, or an announced skip",
        f"{ {k: (b or {}).get('status') for k, b in blocks.items()} }"
        f"{ {k: v for k, v in problems.items() if v} or '' }",
    )
    skipped = [sid for sid, b in blocks.items() if (b or {}).get("status") == "skipped_deadline"]
    r.obs(
        "scenarios whose also_needed phase was skipped for time",
        f"{len(skipped)} of {len(blocks)} {skipped}: the main run left under anticipate_min_s "
        "(these count against the probe thresholds below)",
    )

    bad_quotes: list[str] = []
    not_found_with_findings = 0
    duplicate_units = 0
    for sid, b in blocks.items():
        if not isinstance(b, dict):
            continue
        units = {e["id"]: e for e in b.get("evidence", [])}
        duplicate_units += len(b.get("evidence", [])) - len(units)
        for it in b.get("items", []):
            if it.get("status") == "not_found" and it.get("findings"):
                not_found_with_findings += 1
            for f in it.get("findings", []):
                unit = units.get(f.get("evidence_id"))
                try:
                    doc_text = needs.doc(unit["doc_id"]).text if unit else ""
                except KeyError:
                    doc_text = ""
                q = fold(str(f.get("quote", "")))
                if not (q and unit and q in fold(unit["text"]) and q in fold(doc_text)):
                    bad_quotes.append(f"{sid}: {str(f.get('quote'))[:60]!r}")
    r.check(
        not bad_quotes,
        "every finding's quote is verbatim in the unit it names and in the corpus document",
        f"{len(bad_quotes)} not: {bad_quotes[:3]}",
    )
    r.check(
        not_found_with_findings == 0 and duplicate_units == 0,
        "a not_found item carries no finding; no cited unit is listed twice",
        f"not_found with findings {not_found_with_findings}; duplicate units {duplicate_units}",
    )
    stages_ok = all(
        "anticipate" in by[(s.sid, "on")].body.get("usage", {}).get("latency_ms_by_stage", {})
        and "anticipate"
        not in by[(s.sid, "off")].body.get("usage", {}).get("latency_ms_by_stage", {})
        for s in needs.scenarios
    )
    r.check(stages_ok, "usage.latency_ms_by_stage names `anticipate` for on and not for off")

    surfaced = 0
    for s in needs.scenarios:
        b = blocks[s.sid] if isinstance(blocks[s.sid], dict) else {}
        quotes = [
            fold(str(f.get("quote", "")))
            for it in b.get("items", [])
            for f in it.get("findings", [])
        ]
        hit = any(fold(s.prereq_marker) in q for q in quotes)
        surfaced += hit
        qs = [str(it.get("question", ""))[:110] for it in b.get("items", [])]
        r.obs(
            f"{s.sid} questions",
            f"prerequisite surfaced: {hit}; items {len(qs)}; found "
            f"{sum(1 for it in b.get('items', []) if it.get('status') == 'found')}; {qs}",
        )
    r.check(
        surfaced >= 2,
        "the prerequisite's marker is in a finding's quote for at least 2 of the 4 scenarios",
        f"{surfaced} of 4",
    )
    answered_on = sum(
        contains_answer(by[(s.sid, "on")].answer, s.main_answer) for s in needs.scenarios
    )
    answered_off = sum(
        contains_answer(by[(s.sid, "off")].answer, s.main_answer) for s in needs.scenarios
    )
    r.check(
        answered_on >= 3,
        "the need's own planted answer is in the on answer for at least 3 of 4 scenarios",
        f"on {answered_on} of 4 (off {answered_off} of 4)",
    )
    on_cost = sum(by[(s.sid, "on")].cost for s in needs.scenarios)
    off_cost = sum(by[(s.sid, "off")].cost for s in needs.scenarios)
    r.obs(
        "cost",
        f"on {on_cost:.4f} USD, off {off_cost:.4f} USD over four scenarios (machine artifact)",
    )

    # control: the same block over more evidence for the need itself
    s1 = needs.scenarios[0]
    ctl = ctx.seek(s1.need, context=s1.context, sources=sources, want={"anticipate": "control"})
    cb = ctl.body.get("also_needed") if ctl.ok else None
    main_ids = {e["id"] for e in ctl.evidence}
    ok_ctl = (
        isinstance(cb, dict)
        and cb.get("mode") == "control"
        and len(cb.get("items", [])) <= 1
        and all(it.get("question") == s1.need for it in cb.get("items", []))
        and not ({e["id"] for e in cb.get("evidence", [])} & main_ids)
    )
    r.check(
        ok_ctl,
        "control: mode control, at most one item (the need itself), no unit also in the main evidence",
        f"HTTP {ctl.resp.status}; {None if not isinstance(cb, dict) else (cb.get('status'), len(cb.get('items', [])))}",
    )

    # one MCP call
    async def mcp_call() -> Any:
        async with streamablehttp_client(
            f"{srv.base}/mcp?format=citing&anticipate=on",
            headers={"Authorization": f"Bearer {ctx.keys['alpha']}"},
            timeout=td(seconds=30),
            sse_read_timeout=td(seconds=300),
        ) as (rd, wr, _):
            async with ClientSession(rd, wr) as sess:
                await sess.initialize()
                return await sess.call_tool(
                    "seek_information",
                    {"need": s1.need, "context": s1.context, "sources": sources},
                    read_timeout_seconds=td(seconds=240),
                )

    ctx.spend.guard()
    res = asyncio.run(mcp_call())
    text = res.content[0].text if res.content else ""
    sc = res.structuredContent or {}
    ctx.scan.feed("mcp C28", text + json.dumps(sc))
    if not res.isError and sc.get("run_id"):
        ctx.spend.add(sc["run_id"], float(sc["usage"]["cost_usd"]))
    r.check(
        not res.isError and isinstance(sc.get("also_needed"), dict) and "Also needed:" in text,
        "MCP ?anticipate=on: the structured content carries the block and the text an `Also needed:` section",
        f"isError={res.isError}; block {isinstance(sc.get('also_needed'), dict)}; "
        f"text section {'Also needed:' in text}",
    )


# ---------------------------------------------------------------------------- report


def code_version() -> str:
    def git(*a: str) -> str:
        out = subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)  # noqa: S603, S607
        return out.stdout.strip()

    sha = git("rev-parse", "--short=8", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return (
        f"{sha}{' (dirty tree)' if dirty else ''} branch {git('rev-parse', '--abbrev-ref', 'HEAD')}"
    )


def render_report(
    ctx: Ctx, results: list[Result], started: datetime, finished: datetime, deployed: bool | None
) -> str:
    cfg = ctx.cfg
    n = {
        s: sum(r.status == s for r in results)
        for s in ("PASS", "FAIL", "ERROR", "SKIP", "OBSERVED", "NOT_RUN")
    }
    lines = [
        "# Q&D Seek live acceptance",
        "",
        f"- started {started:%Y-%m-%d %H:%M:%SZ}, finished {finished:%H:%M:%SZ} (UTC, the machine clock)",
        f"- mode: {'FAKE roles (no gateway, no cost)' + (f', fault {cfg.fault}' if cfg.fault else '') if cfg.fake else 'LIVE gateway'}",
        f"- code: {code_version()}",
        f"- service python: `{cfg.service_python}`; research packages importable there: "
        + (
            "none (a deployed environment)"
            if deployed
            else "YES (a dev interpreter)"
            if deployed is False
            else "not measured"
        ),
        f"- corpus: seed {cfg.seed}, {len(ctx.corpus.docs)} documents, sha256 {ctx.corpus.sha256()[:8]}",
        f"- gateway: base_url sha8 {sha8(cfg.gateway_url)}, key present, sha8 {sha8(cfg.gateway_key)}",
        f"- models seen in usage: {json.dumps(ctx.models) if ctx.models else 'none'}",
        f"- prompt set (service log): {ctx.prompt_hashes or 'not read'}",
        f"- spend (service-reported usage.cost_usd over {len(ctx.spend.runs)} distinct runs): "
        f"${ctx.spend.total:.4f} of a ${cfg.max_usd:.2f} cap; calls of unknown cost {ctx.spend.cost_unknown}",
        f"- concurrency {cfg.concurrency}; selected: {', '.join(r.cid for r in results)}",
        "",
        "## Summary",
        "",
        "| id | status | check |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.cid} | {r.status} | {r.title} |")
    lines += ["", " ".join(f"{k}={v}" for k, v in n.items() if v), ""]
    for r in results:
        lines += [f"## {r.cid} {r.status}: {r.title}", ""]
        if r.skipped:
            lines.append(f"- SKIP, reason: {r.skipped}")
        if r.not_run:
            lines.append(f"- NOT RUN: {r.not_run}")
        if r.error:
            lines.append(f"- ERROR: {r.error}")
        lines += [
            f"- {s.status}: {s.name}" + (f" ({s.detail})" if s.detail else "") for s in r.subs
        ]
        lines += [f"  - {note}" for note in r.notes]
        lines.append("")
    return "\n".join(lines)


def write_report(ctx: Ctx, results: list[Result], started: datetime, deployed: bool | None) -> int:
    """Render, scan the report for secrets (C17's last item), write report.md and report.json."""
    out = ctx.cfg.out
    finished = datetime.now(UTC)
    leaked = ctx.scan.contains(render_report(ctx, results, started, finished, deployed))
    c17 = next((r for r in results if r.cid == "C17"), None)
    if c17 is not None:
        c17.check(not leaked, "the report itself holds no secret", f"{leaked or 'none'}")
    md = render_report(ctx, results, started, finished, deployed)
    if ctx.scan.contains(md):
        md = ctx.scan.redact(md)
    payload = {
        "started": started.isoformat(),
        "finished": finished.isoformat(),
        "fake": ctx.cfg.fake,
        "fault": ctx.cfg.fault,
        "code_version": code_version(),
        "corpus_sha256": ctx.corpus.sha256(),
        "seed": ctx.cfg.seed,
        "spend_usd": round(ctx.spend.total, 6),
        "max_usd": ctx.cfg.max_usd,
        "runs": ctx.spend.runs,
        "models": ctx.models,
        "results": [
            {
                "id": r.cid,
                "title": r.title,
                "status": r.status,
                "skipped": r.skipped,
                "not_run": r.not_run,
                "error": r.error,
                "subs": [vars(s) for s in r.subs],
                "notes": r.notes,
            }
            for r in results
        ],
        "records": ctx.records,
    }
    js = json.dumps(payload, indent=2)
    if ctx.scan.contains(js):
        js = ctx.scan.redact(js)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(md + "\n")
    (out / "report.json").write_text(js + "\n")
    return len(leaked)


# ---------------------------------------------------------------------------- main


def run_checks(
    ctx: Ctx, selected: list[str], started: datetime
) -> tuple[list[Result], bool | None]:
    results: list[Result] = []
    deployed: bool | None = None
    budget_hit = False
    for cid in [c for c in ORDER if c in selected]:
        title, fn = CHECKS[cid]
        r = Result(cid, title)
        if budget_hit and cid != "C17":
            r.not_run = "the spend cap stopped the run"
        else:
            t0 = time.monotonic()
            try:
                fn(ctx, r)
            except BudgetExceeded as e:
                r.error = str(e)
                budget_hit = True
            except SetupError as e:
                r.error = f"setup: {ctx.scan.redact(str(e))[:400]}"
            except Exception as e:  # noqa: BLE001
                r.error = f"{type(e).__name__}: {ctx.scan.redact(str(e))[:300]}"
            r.note(f"took {time.monotonic() - t0:.1f}s")
        if cid == "C01":
            pkgs = [s for s in r.subs if s.name == "research packages"]
            deployed = pkgs[0].status == "PASS" if pkgs else None
        results.append(r)
        print(f"[{cid}] {r.status:8s} {r.title}", flush=True)
        for s in r.subs:
            print(
                f"      {s.status:8s} {ctx.scan.redact(s.name)}"
                + (f": {ctx.scan.redact(s.detail)}" if s.detail else ""),
                flush=True,
            )
        for note in r.notes:
            print(f"      . {ctx.scan.redact(note)}", flush=True)
        if r.error:
            print(f"      ERROR {ctx.scan.redact(r.error)}", flush=True)
        if r.skipped:
            print(f"      SKIP: {r.skipped}", flush=True)
    return results, deployed


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="acceptance", description=__doc__.split("\n")[0])
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="directory for report.md, report.json and the work files",
    )
    p.add_argument(
        "--service-python",
        default=sys.executable,
        help="the interpreter that runs `pinq-seek` (a deploy/install.sh venv)",
    )
    p.add_argument(
        "--service-pythonpath",
        default=None,
        help="PYTHONPATH for the service (a dev checkout's src)",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--only", action="append", default=None, help="comma-separated check ids (default: all)"
    )
    p.add_argument(
        "--max-usd",
        type=float,
        default=3.0,
        help="stop before the next request once the service-reported spend reaches this",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="parallel requests inside a check (C15 always sends 12)",
    )
    p.add_argument(
        "--allow-dev-env",
        action="store_true",
        help="C01: a dev interpreter may import the research packages (the sub-check is then SKIP)",
    )
    p.add_argument(
        "--fake-roles",
        action="store_true",
        help="test mode: the real serve command with fake model roles; no gateway, no cost",
    )
    p.add_argument(
        "--fault",
        choices=list("abcdefg"),
        default=None,
        help="test mode only: a deliberately broken service (see acceptance_fakes)",
    )
    p.add_argument(
        "--shutdown-wait-s",
        type=float,
        default=120.0,
        help="C18: how long a SIGTERM may take to end the process",
    )
    p.add_argument(
        "--fake-delay-s",
        type=float,
        default=1.0,
        help="test mode: seconds per model call of a request marked slow (C18)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fault and not args.fake_roles:
        print("--fault needs --fake-roles", file=sys.stderr)
        return EXIT_USAGE
    selected = list(ORDER)
    if args.only:
        selected = [c.strip().upper() for part in args.only for c in part.split(",") if c.strip()]
        unknown = [c for c in selected if c not in CHECKS]
        if unknown:
            print(f"unknown check ids {unknown}; known: {', '.join(ORDER)}", file=sys.stderr)
            return EXIT_USAGE
    if args.fake_roles:
        key = "fake-gateway-key-" + pysecrets.token_urlsafe(24)
        url = "http://127.0.0.1:9/v1"
    else:
        key = os.environ.get("LITELLM_API_KEY", "")
        url = os.environ.get("PINQ_SEEK_LLM_BASE_URL") or os.environ.get("LITELLM_BASE_URL", "")
        if not key or not url:
            print(
                "live mode needs LITELLM_API_KEY and PINQ_SEEK_LLM_BASE_URL (or LITELLM_BASE_URL) in the environment",
                file=sys.stderr,
            )
            return EXIT_USAGE
    cfg = Cfg(
        out=args.out.resolve(),
        service_python=args.service_python,
        service_pythonpath=args.service_pythonpath,
        seed=args.seed,
        only=selected if args.only else None,
        max_usd=args.max_usd,
        fake=args.fake_roles,
        fault=args.fault,
        allow_dev_env=args.allow_dev_env,
        concurrency=args.concurrency,
        gateway_url=url,
        gateway_key=key,
        shutdown_wait_s=args.shutdown_wait_s,
        fake_delay_s=args.fake_delay_s,
    )
    cfg.out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(cfg)
    started = datetime.now(UTC)
    try:
        results, deployed = run_checks(ctx, selected, started)
    finally:
        ctx.close()
    write_report(ctx, results, started, deployed)
    failed = [r for r in results if r.status in ("FAIL", "ERROR", "NOT_RUN")]
    budget = any(r.not_run or "spend" in r.error for r in results)
    print(
        f"report: {cfg.out / 'report.md'}  spend ${ctx.spend.total:.4f}  "
        f"{sum(r.status == 'PASS' for r in results)} pass, {len(failed)} fail/error, "
        f"{sum(r.status == 'SKIP' for r in results)} skip",
        flush=True,
    )
    if budget:
        return EXIT_BUDGET
    return EXIT_FAILED if failed else 0


if __name__ == "__main__":
    sys.exit(main())
