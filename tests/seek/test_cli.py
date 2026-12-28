"""`pinq-seek`: serve (fd budget, fail-fast config, redacting logs), probe, collections,
tenants."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import logging.config
import os
import resource
from pathlib import Path
from typing import Any

import pytest

from pinq_service import cli
from pinq_service.probe import ProbeResult
from pinq_service.redaction import RedactingFormatter
from pinq_service.sources.hosted import CollectionRegistry
from pinq_service.tenants import TenantRegistry

KEY = "cli-key-" + "k" * 40


@pytest.fixture(autouse=True)
def seek_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("PINQ_SEEK_TENANTS_FILE", str(tmp_path / "tenants.json"))
    monkeypatch.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", str(tmp_path / "runs"))
    return tmp_path


def production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_MODEL", "hosted_vllm/qwen3-8b-qd")
    # priced: `serve` refuses an unpriced model before it listens, as the app always did at boot
    monkeypatch.setenv("PINQ_SEEK_MODEL_PRICES", '{"hosted_vllm/qwen3-8b-qd": "free"}')
    monkeypatch.setenv("PINQ_SEEK_ANSWER_NONCE_SECRET", "a-deployment-secret-value")
    monkeypatch.setenv("PINQ_SEEK_LLM_BASE_URL", "https://gateway.example/v1")


def key_file(tmp_path: Path, key: str = KEY) -> Path:
    p = tmp_path / "key.txt"
    p.write_text(key + "\n")
    return p


# ----------------------------------------------------------------- tenants


def test_tenants_add_stores_only_the_hash(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        ["tenants", "add", "--id", "acme", "--key-file", str(key_file(seek_env)), "--rpm", "30"]
    )
    out = capsys.readouterr()
    assert code == 0
    text = (seek_env / "tenants.json").read_text()
    assert KEY not in text and hashlib.sha256(KEY.encode()).hexdigest() in text
    assert KEY not in out.out + out.err
    t = TenantRegistry(seek_env / "tenants.json").authenticate(KEY)
    assert t is not None and t.id == "acme" and t.rpm == 30


def test_tenants_add_refuses_a_short_key(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        ["tenants", "add", "--id", "acme", "--key-file", str(key_file(seek_env, "short"))]
    )
    assert code != 0 and "at least" in capsys.readouterr().err
    assert not (seek_env / "tenants.json").exists()


# ----------------------------------------------------------------- collections


def test_collections_register_publishes_and_enables_the_collection(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key_file(seek_env))])
    docs = seek_env / "docs.jsonl"
    docs.write_text(
        "\n".join(json.dumps({"id": f"d{i}", "text": f"document {i}"}) for i in range(3)) + "\n\n"
    )
    code = cli.main(
        ["collections", "register", "--tenant", "acme", "--name", "wiki", "--file", str(docs)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "wiki" in out and "3 docs" in out
    coll = CollectionRegistry(seek_env / "collections").get("acme", "wiki")
    assert coll.manifest["n_docs"] == 3
    t = TenantRegistry(seek_env / "tenants.json").authenticate(KEY)
    assert t is not None and t.collections == ("wiki",)


def test_collections_register_reports_the_bad_line(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key_file(seek_env))])
    docs = seek_env / "docs.jsonl"
    docs.write_text('{"id": "a", "text": "ok"}\n{broken\n')
    code = cli.main(
        ["collections", "register", "--tenant", "acme", "--name", "wiki", "--file", str(docs)]
    )
    assert code != 0 and "line 2" in capsys.readouterr().err


def test_collections_register_needs_a_known_tenant(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key_file(seek_env))])
    docs = seek_env / "docs.jsonl"
    docs.write_text('{"id": "a", "text": "ok"}\n')
    code = cli.main(
        ["collections", "register", "--tenant", "nobody", "--name", "wiki", "--file", str(docs)]
    )
    assert code != 0 and "unknown tenant" in capsys.readouterr().err
    assert not (seek_env / "collections" / "nobody").exists()  # nothing published


# ----------------------------------------------------------------- probe


def test_probe_prints_the_result_and_exits_by_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    production(monkeypatch)
    monkeypatch.setattr(cli, "make_llm_factory", lambda settings: "factory")
    monkeypatch.setattr(cli, "run_probe", lambda settings, f: ProbeResult(True, "questioner ok"))
    assert cli.main(["probe"]) == 0 and "questioner ok" in capsys.readouterr().out
    monkeypatch.setattr(cli, "run_probe", lambda settings, f: ProbeResult(False, "thinking on"))
    assert cli.main(["probe"]) == 1 and "thinking on" in capsys.readouterr().out


# ----------------------------------------------------------------- serve


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def __call__(self, app: Any, **kw: Any) -> None:
        self.calls.append((app, kw))


def limits(monkeypatch: pytest.MonkeyPatch, soft: int, hard: int) -> list[tuple[int, int]]:
    set_to: list[tuple[int, int]] = []
    monkeypatch.setattr(resource, "getrlimit", lambda which: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda which, v: set_to.append(v))
    return set_to


def test_serve_refuses_too_few_file_descriptors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    production(monkeypatch)
    run = Recorder()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    limits(monkeypatch, 256, 256)
    code = cli.main(["serve"])
    err = capsys.readouterr().err
    assert code != 0 and run.calls == []
    need = cli.required_fds(cli.Settings())
    assert str(need) in err and "ulimit -n" in err and "MAX_MCP_SESSIONS" in err


def test_serve_raises_the_soft_limit_when_the_hard_one_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production(monkeypatch)
    run = Recorder()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    set_to = limits(monkeypatch, 256, 1 << 20)
    applied: list[Any] = []
    monkeypatch.setattr(cli.logging.config, "dictConfig", applied.append)
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9090"]) == 0
    need = cli.required_fds(cli.Settings())
    assert set_to == [(need, 1 << 20)]
    ((app, kw),) = run.calls
    assert kw["host"] == "0.0.0.0" and kw["port"] == 9090 and kw["workers"] == 1
    s = cli.Settings()
    assert s.max_connections is None and kw["limit_concurrency"] == cli.DEFAULT_MAX_CONNECTIONS
    assert kw["timeout_keep_alive"] == s.keep_alive_timeout_s
    assert kw["h11_max_incomplete_event_size"] == s.max_header_bytes
    # A request in flight at a stop gets its answer (tests/seek/test_shutdown.py): the server
    # waits for it as long as a run may take; the drain that follows gives no run more than that.
    assert kw["timeout_graceful_shutdown"] == s.shutdown_grace_s > 300  # the longest deadline
    assert kw["log_config"] == cli.logging_config("info") == applied[0]


def test_serve_refuses_a_non_production_configuration_before_listening(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = Recorder()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    limits(monkeypatch, 1 << 20, 1 << 20)
    code = cli.main(["serve"])
    assert code != 0 and run.calls == []
    assert "QUESTIONER_MODEL" in capsys.readouterr().err


LEAKY = (
    "upstream failed: https://u:pw@gw/v1?key=sk-abcdefghijklmnopqrstu "  # pragma: allowlist secret
    "Authorization: Bearer tok123"
)


def test_every_log_handler_redacts(monkeypatch: pytest.MonkeyPatch) -> None:
    config = cli.logging_config("debug")
    assert config["formatters"]
    for f in config["formatters"].values():
        assert f["()"] is RedactingFormatter
    stream = io.StringIO()
    config["handlers"]["default"]["stream"] = stream
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = logging.root.handlers[:], logging.root.level
    saved_named = {
        n: (logging.getLogger(n).handlers[:], logging.getLogger(n).propagate) for n in names
    }
    try:
        logging.config.dictConfig(config)
        for name in ("pinq_service.driver", "uvicorn.error", "uvicorn.access", "mcp", "httpx"):
            logging.getLogger(name).error(LEAKY)
    finally:
        logging.root.handlers[:], level = saved
        logging.root.setLevel(level)
        for n, (handlers, propagate) in saved_named.items():
            logging.getLogger(n).handlers[:] = handlers
            logging.getLogger(n).propagate = propagate
    out = stream.getvalue()
    assert out.count("upstream failed") == 5
    assert "pw" not in out and "sk-abcdefghijklmnopqrstu" not in out and "tok123" not in out


# ----------------------------------------------------------------- fds and connections


def test_fd_plan_lowers_derived_connections_to_fit_the_hard_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = cli.Settings()
    hard = cli.fd_overhead(s) + 200
    set_to = limits(monkeypatch, 256, hard)
    assert cli.plan_connections(s) == 200
    assert set_to == [(hard, hard)]


def test_fd_plan_refuses_when_even_the_minimum_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = cli.Settings()
    limits(monkeypatch, 256, cli.fd_overhead(s) + cli.MIN_CONNECTIONS - 1)
    with pytest.raises(cli.CliError, match="ulimit -n"):
        cli.plan_connections(s)


def test_an_explicit_connection_limit_is_not_lowered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_MAX_CONNECTIONS", "500")
    s = cli.Settings()
    limits(monkeypatch, 256, cli.fd_overhead(s) + 499)
    with pytest.raises(cli.CliError, match="500"):
        cli.plan_connections(s)
    limits(monkeypatch, 256, cli.fd_overhead(s) + 500)
    assert cli.plan_connections(s) == 500


def test_macos_open_max_is_a_clear_refusal_not_a_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS reports the hard limit as RLIM_INFINITY yet refuses a soft limit above
    kern.maxfilesperproc with ValueError."""
    s = cli.Settings()

    def refuse(which: int, v: tuple[int, int]) -> None:
        if v[0] > 10240:
            raise ValueError("current limit exceeds maximum limit")

    monkeypatch.setattr(resource, "getrlimit", lambda which: (256, resource.RLIM_INFINITY))
    monkeypatch.setattr(resource, "setrlimit", refuse)
    monkeypatch.setenv("PINQ_SEEK_MAX_MCP_SESSIONS", "1000")  # 17,000 descriptors for sources
    with pytest.raises(cli.CliError, match="ulimit -n"):
        cli.plan_connections(cli.Settings())
    monkeypatch.delenv("PINQ_SEEK_MAX_MCP_SESSIONS")
    assert cli.plan_connections(s) == cli.DEFAULT_MAX_CONNECTIONS


def test_tenants_remove_and_rotate_key(seek_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key_file(seek_env))]) == 0
    new = seek_env / "new.txt"
    new.write_text("r" * 40 + "\n")
    assert cli.main(["tenants", "rotate-key", "--id", "acme", "--key-file", str(new)]) == 0
    reg = TenantRegistry(seek_env / "tenants.json")
    assert reg.authenticate(KEY) is None and reg.authenticate("r" * 40) is not None
    assert "r" * 40 not in capsys.readouterr().out
    assert cli.main(["tenants", "remove", "--id", "acme"]) == 0
    assert TenantRegistry(seek_env / "tenants.json").ids() == ()
    assert cli.main(["tenants", "remove", "--id", "acme"]) == 2
    assert "unknown tenant" in capsys.readouterr().err


# ----------------------------------------------------------------- the fd arithmetic


def test_the_fd_plan_counts_every_kind_of_descriptor() -> None:
    from pinq_service.resolver import MAX_INFLIGHT_CALLS, MAX_WORKERS

    s = cli.Settings()
    plan = cli.fd_plan(s, 1024)
    assert plan == {
        "mcp_sessions": s.max_mcp_sessions * 17,  # 1088
        "tool_calls": MAX_INFLIGHT_CALLS,  # 256 in flight, each may hold a socket
        "http_keepalive": s.pool_size * MAX_WORKERS,  # idle pooled connections per run
        "llm_clients": s.pool_size * cli.N_LLM_ROLES,  # 4 role clients per running run
        "dossier_calls": s.pool_size
        * (5 + 16),  # 5 more roles; 8 judge at once, each with a backup
        "reserve": cli.FD_RESERVE,
        "connections": 1024,
    }
    assert cli.required_fds(s) == sum(plan.values()) == 3488
    assert 3488 == 1088 + 256 + 256 + 128 + 672 + 64 + 1024
    assert cli.fd_overhead(s) == sum(plan.values()) - 1024


def test_serve_logs_the_fd_breakdown(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    production(monkeypatch)
    monkeypatch.setattr(cli.uvicorn, "run", Recorder())
    monkeypatch.setattr(cli.logging.config, "dictConfig", lambda c: None)
    limits(monkeypatch, 1 << 20, 1 << 20)
    caplog.set_level(logging.INFO, logger="pinq_service.cli")
    assert cli.main(["serve"]) == 0
    line = next(r.getMessage() for r in caplog.records if "file descriptors" in r.getMessage())
    for part in (
        "mcp_sessions=1088",
        "tool_calls=256",
        "llm_clients=128",
        "dossier_calls=672",
        "connections=1024",
    ):
        assert part in line
