"""From a folder and an API key to an agent's tool: `pinq-seek up`, a tenant's default source, and
what `serve` says when it cannot start."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pinq_seek_client import mcp_config
from tests.seek._fake_gateway import FakeGateway, fake_gateway
from tests.seek.test_cli import limits, production
from tests.seek.test_doctor import Refuse, by_name, gateway, seek_env

from pinq_service import cli, doctor, up
from pinq_service.tenants import add_tenant, read_tenants

__all__ = ["seek_env"]  # a fixture

REPO = Path(__file__).resolve().parents[2]
GW_KEY = "gateway-key-" + "z" * 30
HOSTED = {"type": "hosted", "collection": "notes"}


def docs(root: Path, name: str = "notes") -> Path:
    d = root / name
    d.mkdir()
    (d / "rota.md").write_text("# Rota\n\nMarit Solberg is on call for the Pelican service.\n")
    return d


def tenant(root: Path) -> Any:
    (t,) = read_tenants(root / "tenants.json")
    return t


def defaults(root: Path) -> list[dict[str, Any]]:
    return [s.model_dump(include={"type", "collection"}) for s in tenant(root).default_sources]


@pytest.fixture
def acme(seek_env: Path) -> Path:
    add_tenant(seek_env / "tenants.json", "acme", "first-use-key-" + "k" * 30)
    return seek_env


# ----------------------------------------------------------------- a default source


def test_index_makes_the_collection_the_default_source_when_asked(
    acme: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = docs(acme)
    assert cli.main(["index", str(d), "--tenant", "acme"]) == 0
    assert defaults(acme) == []  # as before, unless asked for
    assert "collections default --tenant acme --name notes" in capsys.readouterr().out
    for _ in range(2):  # and once only
        assert cli.main(["index", str(d), "--tenant", "acme", "--default"]) == 0
    assert defaults(acme) == [HOSTED]
    assert "default source" in capsys.readouterr().out


def test_index_sync_with_no_change_still_sets_the_default(acme: Path) -> None:
    d = docs(acme)
    assert cli.main(["index", str(d), "--tenant", "acme"]) == 0
    assert cli.main(["index", str(d), "--tenant", "acme", "--sync", "--default"]) == 0
    assert defaults(acme) == [HOSTED]


def test_a_dry_run_sets_no_default(acme: Path) -> None:
    assert cli.main(["index", str(docs(acme)), "--tenant", "acme", "--dry-run", "--default"]) == 0
    assert defaults(acme) == []


def test_collections_default_adds_and_removes(
    acme: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["collections", "default", "--tenant", "acme", "--name", "notes"]
    assert cli.main(command) == 2  # not a collection of this tenant
    assert "pinq-seek index" in capsys.readouterr().err and defaults(acme) == []
    assert cli.main(["index", str(docs(acme)), "--tenant", "acme"]) == 0
    assert cli.main(command) == 0 and defaults(acme) == [HOSTED]
    assert cli.main([*command, "--remove"]) == 0 and defaults(acme) == []


def test_a_default_source_written_by_hand_is_kept_as_it_is(acme: Path) -> None:
    path = acme / "tenants.json"
    raw = json.loads(path.read_text())
    mine = {"type": "http", "url": "https://s.example/q", "headers": {"X-Key": "sekret"}}
    raw["tenants"][0]["default_sources"] = [mine]
    path.write_text(json.dumps(raw))
    assert cli.main(["index", str(docs(acme)), "--tenant", "acme", "--default"]) == 0
    assert json.loads(path.read_text())["tenants"][0]["default_sources"] == [mine, HOSTED]


def test_deleting_a_default_collection_says_that_it_is_still_a_default(
    acme: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["index", str(docs(acme)), "--tenant", "acme", "--default"]) == 0
    capsys.readouterr()
    assert cli.main(["collections", "delete", "--tenant", "acme", "--name", "notes", "--yes"]) == 0
    assert "collections default --tenant acme --name notes --remove" in capsys.readouterr().out


def test_doctor_says_when_an_agents_tool_has_nothing_to_read(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)  # tenant acme with collection notes, no default source
    row = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["default source"]
    assert row.status == "WARN" and "acme" in row.detail
    assert row.fix == "pinq-seek collections default --tenant acme --name notes"
    assert cli.main(shlex.split(row.fix)[1:]) == 0
    assert "default source" not in by_name(doctor.run_doctor(offline=True, transport=Refuse()))


# ----------------------------------------------------------------- a key made for you


def test_tenants_add_can_make_the_key(seek_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = seek_env / "dev.key"
    command = ["tenants", "add", "--id", "dev", "--key-file", str(path), "--generate-key"]
    assert cli.main(command) == 0
    key = path.read_text().strip()
    assert len(key) >= 32 and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert key not in capsys.readouterr().out
    assert cli.main([*command[:3], "other", *command[4:]]) == 2  # never over an existing file
    assert path.read_text().strip() == key


# ----------------------------------------------------------------- serve


def test_a_taken_port_is_named_with_what_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    production(monkeypatch)
    limits(monkeypatch, 1 << 20, 1 << 20)
    monkeypatch.setattr(cli.logging.config, "dictConfig", lambda c: None)

    def failed_to_bind(*a: Any, **kw: Any) -> None:
        sys.exit(1)  # what uvicorn does after logging the errno

    monkeypatch.setattr(cli.uvicorn, "run", failed_to_bind)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert cli.main(["serve", "--port", str(port)]) == 2
    err = capsys.readouterr().err
    assert f"port {port}" in err and "in use" in err and "--port" in err
    with pytest.raises(SystemExit):  # any other failure is uvicorn's own
        cli.main(["serve", "--port", str(port)])


def test_the_model_library_logs_once_and_can_be_quieted(monkeypatch: pytest.MonkeyPatch) -> None:
    names = cli.MODEL_LIBRARY_LOGGERS
    saved = {n: (logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names}
    try:
        for n in names:
            logging.getLogger(n).addHandler(logging.StreamHandler())  # litellm's own, at import
        cli.route_model_library_logs("info")
        for n in names:  # only the root's redacting handler is left
            assert logging.getLogger(n).handlers == []
            assert logging.getLogger(n).isEnabledFor(logging.INFO)
        cli.route_model_library_logs("warning")
        assert not logging.getLogger("LiteLLM").isEnabledFor(logging.INFO)
    finally:
        for n, (handlers, level) in saved.items():
            logging.getLogger(n).handlers[:] = handlers
            logging.getLogger(n).setLevel(level)


def test_a_probe_that_fails_from_the_start_is_logged_with_the_next_step(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from starlette.testclient import TestClient
    from tests.seek.test_api import AUTH, ScriptedDriver, body, cfg, write_tenants

    from pinq_service.api import create_app
    from pinq_service.probe import ProbeResult

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    failed = ProbeResult(False, "the drafter route (m) failed (AuthenticationError, HTTP 401)")
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: failed)
    with TestClient(app) as c:
        for _ in range(200):
            if "HTTP 401" in c.get("/readyz").json()["reason"]:
                break
            time.sleep(0.01)
        message = c.post("/v1/seek", json=body(), headers=AUTH).json()["error"]["message"]
        for _ in range(200):  # the line follows the verdict: the store is checked in between
            if lines := [r.getMessage() for r in caplog.records if "not ready" in r.getMessage()]:
                break
            time.sleep(0.01)
    assert "HTTP 401" in message and "pinq-seek doctor --probe" in message
    assert len(lines) == 1 and "pinq-seek doctor --probe" in lines[0]


# ----------------------------------------------------------------- up


def up_env(root: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    path = os.pathsep.join([str(REPO / "src"), str(REPO / "clients" / "python" / "src")])
    return env | {"PYTHONPATH": path, "MY_KEY": GW_KEY, "HOME": str(root)} | extra


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Up:
    """A `pinq-seek up` process and what it printed."""

    def __init__(self, root: Path, *args: str, **env: str) -> None:
        command = [sys.executable, "-m", "pinq_service.cli", "up", *args]
        self.process = subprocess.Popen(
            command,
            cwd=root,
            env=up_env(root, **env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.lines: list[str] = []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        self.lines += iter(self.process.stdout.readline, "")

    @property
    def text(self) -> str:
        return "".join(self.lines)

    def wait_for(self, what: str, timeout_s: float = 60) -> None:
        end = time.monotonic() + timeout_s
        while what not in self.text:
            assert self.process.poll() is None, self.text
            assert time.monotonic() < end, self.text
            time.sleep(0.05)

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        self.process.wait(30)
        self.reader.join(5)


@pytest.fixture(scope="module")
def running(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Path, Up, FakeGateway, str]]:
    root = tmp_path_factory.mktemp("up")
    docs(root)
    port = free_port()
    with fake_gateway(["my-model"], GW_KEY) as gw:
        up_ = Up(
            root,
            *("notes", "--base-url", gw.url, "--api-key-env", "MY_KEY", "--model", "my-model"),
            *("--price", "unknown", "--port", str(port)),
        )
        try:
            up_.wait_for("Ctrl-C")
            yield root, up_, gw, f"http://127.0.0.1:{port}"
        finally:
            up_.stop()


def agent_env(root: Path, printed: str) -> dict[str, str]:
    """The environment after the two printed `export` lines, run by a shell as they stand."""
    exports = re.findall(r"^\s*(export SEEK_\w+=.*)$", printed, re.MULTILINE)
    assert len(exports) == 2, printed
    script = "\n".join(exports) + '\nprintf \'%s\\n%s\' "$SEEK_URL" "$SEEK_API_KEY"'
    out = subprocess.run(["bash", "-c", script], cwd=root, capture_output=True, text=True)
    url, key = out.stdout.split("\n")
    return up_env(root) | {"SEEK_URL": url, "SEEK_API_KEY": key}


def test_up_goes_from_a_folder_and_a_key_to_an_answer(running: tuple) -> None:
    """The printed curl and Python snippets, as printed, return an answer cited from the folder."""
    root, up_, _, url = running
    env = agent_env(root, up_.text)
    assert env["SEEK_URL"] == url
    (curl,) = re.findall(r"^\s*(curl -s (?:.*\\\n)*.*)$", up_.text, re.MULTILINE)
    out = subprocess.run(["bash", "-c", curl], env=env, capture_output=True, text=True, timeout=60)
    seek = json.loads(out.stdout)
    assert (
        "Marit Solberg" in seek["answer"]["text"] and seek["evidence"][0]["doc_id"] == "rota.md#1"
    )
    assert seek["usage"]["cost_unknown_calls"] > 0  # declared unknown: never a silent zero
    (python,) = re.findall(
        r"^\s*python3? - <<'PY'\n(.*?)^\s*PY$", up_.text, re.MULTILINE | re.DOTALL
    )
    out = subprocess.run(
        [sys.executable, "-c", python], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0 and "Marit Solberg" in out.stdout, out.stderr


def test_the_client_install_line_names_the_python_it_needs(running: tuple) -> None:
    """macOS's own python3 is 3.9: pip refuses the client there, after downloading for it."""
    project = tomllib.loads((REPO / "clients/python/pyproject.toml").read_text())["project"]
    needs = f"Python {project['requires-python'].removeprefix('>=')} or later"
    page = (REPO / "docs/SEEK_QUICKSTART.md").read_text()
    for text in (running[1].text, page):
        (line,) = [x for x in text.splitlines() if "pip install ./clients/python" in x]
        assert needs in line


def test_up_prints_the_clients_own_mcp_configuration(running: tuple) -> None:
    _, up_, _, url = running
    at = up_.text.index('{\n  "mcpServers"')
    printed, _ = json.JSONDecoder().raw_decode(up_.text[at:])
    assert printed == mcp_config(url)
    (add,) = [line for line in up_.text.splitlines() if "claude mcp add" in line]
    words = shlex.split(add)
    assert printed["mcpServers"]["qd-seek"]["url"] in words
    # single quotes: the shell must hand the reference on, not the key
    assert "Authorization: Bearer ${SEEK_API_KEY}" in words


def test_the_printed_mcp_configuration_answers_an_agents_call(running: tuple) -> None:
    """An agent sends `need` alone: the default source is read."""
    root, up_, _, url = running
    key = agent_env(root, up_.text)["SEEK_API_KEY"]
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "seek_information", "arguments": {"need": "Who is on call?"}},
    }
    entry = mcp_config(url)["mcpServers"]["qd-seek"]
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream"}
    r = httpx.post(entry["url"], json=call, headers=headers, timeout=60)
    assert r.status_code == 200 and "Marit Solberg" in r.text and '"isError":true' not in r.text


def test_up_keeps_its_secrets_in_private_files_and_prints_none(running: tuple) -> None:
    root, up_, _, _ = running
    state = root / "var" / "seek"
    secrets = [state / "local.key", state / "nonce.secret"]
    for path in secrets:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.read_text().strip() not in up_.text
    assert GW_KEY not in up_.text
    assert (state / ".gitignore").read_text().strip().endswith("*")
    everything = "".join(p.read_text(errors="replace") for p in state.rglob("*.json"))
    assert GW_KEY not in everything and secrets[0].read_text().strip() not in everything


def test_up_for_the_dossier_makes_its_index_and_every_snippet_asks_for_it(tmp_path: Path) -> None:
    """One command more than `up` alone would need: none. The printed curl, Python and MCP
    configuration, as printed, return a dossier; a second run asks the index's model nothing."""
    docs(tmp_path)
    port = free_port()
    with fake_gateway(["my-model"], GW_KEY) as gw:
        args = ("notes", "--base-url", gw.url, "--api-key-env", "MY_KEY", "--model", "my-model")
        args += ("--price", "unknown", "--port", str(port), "--format", "dossier")
        first = Up(tmp_path, *args)
        try:
            first.wait_for("Ctrl-C")
            assert "the passages' text is sent to my-model at 127.0.0.1" in first.text
            env = agent_env(tmp_path, first.text)
            (curl,) = re.findall(r"^\s*(curl -s (?:.*\\\n)*.*)$", first.text, re.MULTILINE)
            out = subprocess.run(
                ["bash", "-c", curl], env=env, capture_output=True, text=True, timeout=60
            )
            seek = json.loads(out.stdout)
            assert seek["dossier"]["settled"] and "Marit Solberg" in seek["answer"]["text"]
            (python,) = re.findall(
                r"^\s*python3? - <<'PY'\n(.*?)^\s*PY$", first.text, re.MULTILINE | re.DOTALL
            )
            out = subprocess.run(
                [sys.executable, "-c", python], env=env, capture_output=True, text=True, timeout=60
            )
            assert out.stdout.startswith("Answer: Marit Solberg is on call [E1]."), out.stderr
            at = first.text.index('{\n  "mcpServers"')
            printed, _ = json.JSONDecoder().raw_decode(first.text[at:])
            assert printed == mcp_config(f"http://127.0.0.1:{port}", answer_format="dossier")
        finally:
            first.stop()
        again = Up(tmp_path, *args)
        try:
            again.wait_for("Ctrl-C")
            assert "no change: 1 documents" in again.text
            assert "the passages' text is sent" not in again.text
        finally:
            again.stop()


def test_up_again_keeps_the_key_and_the_collection(running: tuple) -> None:
    root, _, gw, _ = running
    key = (root / "var/seek/local.key").read_text()
    again = Up(
        root,
        *("notes", "--base-url", gw.url, "--api-key-env", "MY_KEY", "--model", "my-model"),
        *("--price", "free", "--port", str(free_port())),
    )
    try:
        again.wait_for("Ctrl-C")
    finally:
        again.stop()
    assert "no change" in again.text and (root / "var/seek/local.key").read_text() == key
    assert "free" in again.text


REFUSALS: dict[str, tuple[list[str], dict[str, str], list[str]]] = {
    "no gateway": (["notes"], {}, ["--base-url", "PINQ_SEEK_LLM_BASE_URL"]),
    "no key": (
        ["notes", "--base-url", "{url}", "--model", "my-model"],
        {},
        ["LITELLM_API_KEY", "--api-key-env"],
    ),
    "no folder": (
        ["nope", "--base-url", "{url}"],
        {"LITELLM_API_KEY": GW_KEY},
        ["nope", "not found"],
    ),
    "an empty folder": (
        ["empty", "--base-url", "{url}"],
        {"LITELLM_API_KEY": GW_KEY},
        ["empty", ".pdf"],
    ),
    "a model the gateway lacks": (
        ["notes", "--base-url", "{url}"],
        {"LITELLM_API_KEY": GW_KEY},
        ["--model", "my-model"],
    ),
    "no price": (
        ["notes", "--base-url", "{url}", "--model", "my-model"],
        {"LITELLM_API_KEY": GW_KEY},
        ["--price unknown", "--price free"],
    ),
    "a wrong key": (
        ["notes", "--base-url", "{url}", "--model", "my-model", "--price", "free"],
        {"LITELLM_API_KEY": "wrong-key-0123456789"},  # gitleaks:allow
        ["key rejected", "LITELLM_API_KEY"],
    ),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_up_stops_with_what_to_do_next(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args, env, says = REFUSALS[case]
    docs(tmp_path)
    (tmp_path / "empty").mkdir()
    monkeypatch.chdir(tmp_path)
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_") or k == "LITELLM_API_KEY":
            monkeypatch.delenv(k)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(up, "serve", lambda *a, **kw: pytest.fail("it must not serve"))
    with fake_gateway(["my-model"], GW_KEY) as gw:
        code = cli.main(["up", *(a.replace("{url}", gw.url) for a in args), "--port", "0"])
    shown = capsys.readouterr()
    text = shown.out + shown.err
    assert code != 0 and all(s in text for s in says), text
    assert GW_KEY not in text and "wrong-key" not in text and "Traceback" not in text


def test_up_stops_on_a_taken_port_before_it_writes_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    docs(tmp_path)
    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(k)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert cli.main(["up", "notes", "--port", str(port)]) == 2
    assert f"port {port}" in capsys.readouterr().err and not (tmp_path / "var").exists()


def test_a_flag_fills_only_the_roles_that_are_not_set() -> None:
    env = {"PINQ_SEEK_ANSWERER_MODEL": "mine"}
    got = up.environment(up.Options(docs="d", model="m", base_url="https://g/v1"), env)
    assert got["PINQ_SEEK_PROFILE"] == "gateway" and got["PINQ_SEEK_LLM_BASE_URL"] == "https://g/v1"
    assert got["PINQ_SEEK_QUESTIONER_MODEL"] == got["PINQ_SEEK_DRAFTER_MODEL"] == "m"
    assert "PINQ_SEEK_ANSWERER_MODEL" not in got  # the role's own variable says more


def test_a_gateways_model_names_are_shown_once_not_once_per_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    docs(tmp_path)
    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    with fake_gateway(["the-one-model"], GW_KEY) as gw:
        assert cli.main(["up", "notes", "--base-url", gw.url, "--port", "0"]) == 2
    err = capsys.readouterr().err
    assert err.count("the-one-model") == 1, err


@pytest.mark.parametrize("served", ["Qwen/Qwen3-8B", "openai/gpt-oss-120b"])
def test_up_takes_a_model_name_as_the_provider_lists_it(tmp_path: Path, served: str) -> None:
    """A name with a "/" is read as protocol/name by the model library; the provider's own name
    must still reach it whole."""
    docs(tmp_path)
    port = free_port()
    with fake_gateway([served], GW_KEY) as gw:
        args = ("--model", served, "--price", "free", "--port", str(port))
        up_ = Up(tmp_path, "notes", "--base-url", gw.url, "--api-key-env", "MY_KEY", *args)
        try:
            up_.wait_for("Ctrl-C")
            assert f"openai/{served}" in up_.text  # the name to put in PINQ_SEEK_*_MODEL
        finally:
            up_.stop()


def test_the_cli_run_as_a_module_refuses_in_one_line(tmp_path: Path) -> None:
    """`python -m pinq_service.cli` is a second copy of the module: its CliError is not the one
    `up` raises, and the refusal reached the user as a traceback."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    out = subprocess.run(
        [sys.executable, "-m", "pinq_service.cli", "up", "nope", "--port", "0"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 2 and "--base-url" in out.stderr, out.stderr
    assert "Traceback" not in out.stderr
