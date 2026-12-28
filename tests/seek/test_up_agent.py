"""`pinq-seek up --agent`: the service for an agent that lends its own documents with each request"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.seek._fake_gateway import FakeGateway, fake_gateway
from tests.seek.test_doctor import seek_env
from tests.seek.test_first_use import GW_KEY, Up, docs, free_port

from pinq_service import cli, up
from pinq_service.settings import Settings
from pinq_service.tenants import read_tenants

__all__ = ["seek_env"]  # a fixture

EGRESS = "PINQ_SEEK_EGRESS_ALLOW_HOSTS"
ASSESSOR = "PINQ_SEEK_DOSSIER_ASSESSOR_MODEL"
MODELS = ["my-model", "gpt-oss-120b"]
Run = Callable[..., tuple[int, str]]


@pytest.fixture
def gw() -> Iterator[FakeGateway]:
    with fake_gateway(MODELS, GW_KEY) as gateway:
        yield gateway


@pytest.fixture
def run(
    seek_env: Path,
    gw: FakeGateway,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> Run:
    """`up` in this process: it does everything but listen, and prints what it would when ready."""
    monkeypatch.chdir(seek_env)
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)

    def serve(*a: Any, **kw: Any) -> int:
        for t in threading.enumerate():
            if t.name == "seek-up":
                t.join()
        return 0

    monkeypatch.setattr(up, "serve", serve)
    monkeypatch.setattr(up, "_announce", lambda base, text: print(text))

    def go(*args: str, model: str = "my-model") -> tuple[int, str]:
        flags = ("--base-url", gw.url, "--model", model, "--price", "free", "--port", "0")
        code = cli.main(["up", *args, *flags])
        shown = capsys.readouterr()
        return code, shown.out + shown.err

    return go


def tenants(root: Path) -> dict[str, Any]:
    return {t.id: t for t in read_tenants(root / "tenants.json")}


# ----------------------------------------------------------------- `up DOCS` is as it was

BEFORE = """\
search: by words, enough for 1 passages (--embed fastembed: by meaning too)
indexed: 1 documents from 1 files (collection notes, the default source of tenant local)
models: my-model (price declared free)
starting on http://127.0.0.1:0 ...

Q&D Seek is ready at http://127.0.0.1:0

1. In the shell your agent runs in:

  export SEEK_URL=http://127.0.0.1:0
  export SEEK_API_KEY="$(cat ROOT/local.key)"

2. MCP: save as .mcp.json (safe to commit: the key stays in your environment).

{
  "mcpServers": {
    "qd-seek": {
      "type": "http",
      "url": "http://127.0.0.1:0/mcp?format=citing&listing=agent",
      "headers": {
        "Authorization": "Bearer ${SEEK_API_KEY}"
      },
      "timeout": 120000
    }
  }
}

  Or, for Claude Code, one command that writes the same entry:
  claude mcp add --transport http qd-seek 'http://127.0.0.1:0/mcp?format=citing&listing=agent' --header 'Authorization: Bearer ${SEEK_API_KEY}' --scope project
  export MCP_TOOL_TIMEOUT=120000   # Claude Code stops a call after 60 s otherwise

3. Python: pip install ./clients/python   (in this repository; Python 3.10 or later)

  python3 - <<'PY'
import os
from pinq_seek_client import SeekClient, SeekTool

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    tool = SeekTool(seek)  # tool.spec("openai") or tool.spec("anthropic") is its definition
    print(tool.run({"need": "What do these documents say about ...?"}))
PY

4. Or plain HTTP:

  curl -s "$SEEK_URL/v1/seek" -H "Authorization: Bearer $SEEK_API_KEY" \\
    -H "Content-Type: application/json" -d '{"need": "What do these documents say about ...?"}'

Every control, its default and its cost: docs/SEEK_CONTROLS.md. Stop with Ctrl-C.
"""


def test_up_with_documents_prints_and_does_what_it_did_before(seek_env: Path, run: Run) -> None:
    docs(seek_env)
    code, text = run("notes")
    assert code == 0, text
    assert text.replace(str(seek_env), "ROOT") == BEFORE
    assert EGRESS not in os.environ and Settings().egress_allow_hosts == []
    (t,) = tenants(seek_env).values()
    assert t.id == "local" and t.collections == ("notes",) and len(t.default_sources) == 1


# ----------------------------------------------------------------- `up --agent`


def test_up_agent_allows_one_address_and_publishes_nothing(seek_env: Path, run: Run) -> None:
    code, text = run("--agent")
    assert code == 0, text
    assert json.loads(os.environ[EGRESS]) == ["127.0.0.1:8440"]
    assert Settings().egress_allow_hosts == ["127.0.0.1:8440"]
    assert Settings().egress_allow_private is False and Settings().egress_allow_ports == ()
    assert Settings().dossier_questioner == "directed"
    (t,) = tenants(seek_env).values()
    assert t.id == "agent" and t.collections == () and t.default_sources == ()
    assert not list(seek_env.glob("collections/*/*"))
    assert "indexed" not in text and "documents from" not in text
    assert "may call one address of a caller's: 127.0.0.1:8440" in text
    assert "egress allowlist" not in text and "collections:" not in text  # doctor's notes
    assert "dossier judge" not in text  # my-model is not one our trial shows as weak


def test_up_agent_prints_what_a_cuga_application_needs(seek_env: Path, run: Run) -> None:
    code, text = run("--agent")
    assert code == 0, text
    key = (seek_env / "agent.key").read_text().strip()
    for line in (
        "export SEEK_URL=http://127.0.0.1:0",
        f'export SEEK_API_KEY="$(cat {seek_env}/agent.key)"',
        "export DYNACONF_KNOWLEDGE__ENABLED=true",
        "pip install './clients/python[cuga]'",
        "from pinq_seek_client.adapters.cuga import proactive",
        "agent = proactive(CugaAgent(tools=my_tools, enable_knowledge=True))",
        "result = await agent.invoke(text, thread_id=thread_id)",
    ):
        assert line in text, line
    assert key not in text and GW_KEY not in text
    assert "mcpServers" not in text  # a tool with no documents behind it would find nothing


def test_up_agent_takes_the_agents_address(seek_env: Path, run: Run) -> None:
    code, text = run("--agent", "127.0.0.1:9551")
    assert code == 0, text
    assert Settings().egress_allow_hosts == ["127.0.0.1:9551"]
    assert "answers on 127.0.0.1:9551 while it runs" in text
    assert "The client's default is 127.0.0.1:8440: give it 127.0.0.1:9551" in text


def test_an_egress_setting_of_your_own_wins_and_is_told(
    seek_env: Path, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EGRESS, '["search.internal:9000"]')
    code, text = run("--agent")
    assert code == 0, text
    assert Settings().egress_allow_hosts == ["search.internal:9000"]
    (line,) = [x for x in text.splitlines() if EGRESS in x]
    assert "127.0.0.1:8440" in line and "refuse" in line


def test_an_egress_setting_of_your_own_that_names_the_agent_is_quiet(
    seek_env: Path, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EGRESS, '["127.0.0.1:8440", "127.0.0.1:8441"]')
    code, text = run("--agent")
    assert code == 0 and EGRESS not in text, text
    assert Settings().egress_allow_hosts == ["127.0.0.1:8440", "127.0.0.1:8441"]


def test_up_agent_leaves_an_earlier_folders_caller_alone(seek_env: Path, run: Run) -> None:
    docs(seek_env)
    assert run("notes")[0] == 0
    before = tenants(seek_env)["local"]
    assert run("--agent")[0] == 0
    assert tenants(seek_env)["local"] == before
    assert tenants(seek_env)["agent"].default_sources == ()


def test_up_agent_says_when_the_callers_default_source_is_still_there(
    seek_env: Path, run: Run
) -> None:
    docs(seek_env)
    assert run("notes")[0] == 0
    code, text = run("--agent", "--tenant", "local")
    assert code == 0, text
    assert "tenant local has a default source" in text
    assert len(tenants(seek_env)["local"].default_sources) == 1  # never removed for you


@pytest.mark.parametrize("model", ["gpt-oss-120b", "openai/gpt-oss-120b"])
def test_up_agent_names_a_weak_judge_in_one_line(
    model: str, seek_env: Path, gw: FakeGateway, run: Run
) -> None:
    gw.models.append(model)
    code, text = run("--agent", model=model)
    assert code == 0, text
    (line,) = [x for x in text.splitlines() if "dossier judge" in x]
    assert "8 of 23" in line and f"export {ASSESSOR}=" in line


def test_a_judge_of_your_own_ends_the_line(
    seek_env: Path, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ASSESSOR, "my-model")
    code, text = run("--agent", model="gpt-oss-120b")
    assert code == 0 and "dossier judge" not in text, text


REFUSED: dict[str, tuple[list[str], str]] = {
    "documents too": (["notes", "--agent"], "not both"),
    "neither": ([], "--agent"),
    "no port": (["--agent", "127.0.0.1"], "HOST:PORT"),
    "a folder taken for the address": (["--agent", "./notes"], "HOST:PORT"),
    "a metadata address": (["--agent", "169.254.169.254:80"], "metadata"),
    "another format": (["--agent", "--format", "citing"], "dossier"),
    "a collection name": (["--agent", "--name", "x"], "--name"),
    "an embedder": (["--agent", "--embed", "none"], "--embed"),
    "keep going": (["--agent", "--keep-going"], "--keep-going"),
    "one port for both": (["--agent", "127.0.0.1:8099", "--port", "8099"], "--port"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_up_agent_refuses_what_it_cannot_do(
    case: str, seek_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args, says = REFUSED[case]
    docs(seek_env)
    monkeypatch.chdir(seek_env)
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    monkeypatch.setattr(up, "serve", lambda *a, **kw: pytest.fail("it must not serve"))
    with fake_gateway(MODELS, GW_KEY) as gw:
        flags = ["--base-url", gw.url, "--model", "my-model", "--price", "free"]
        if "--port" not in args:
            flags += ["--port", "0"]
        assert cli.main(["up", *args, *flags]) == 2
    err = capsys.readouterr().err
    assert says in err and "Traceback" not in err, err
    assert not (seek_env / "tenants.json").exists()


# ----------------------------------------------------------------- the running service


@contextmanager
def agents_search(port: int) -> Iterator[list[dict[str, Any]]]:
    """What an agent's process answers on `port`: Seek's search contract. Yields what was asked."""
    asked: list[dict[str, Any]] = []
    piece = {"id": "agent/rota.md", "title": "rota.md"}
    piece["text"] = "Marit Solberg is on call for the Pelican service."

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            raw = json.dumps({"results": [piece]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield asked
    finally:
        server.shutdown()
        server.server_close()


def review(url: str, key: str, port: int) -> httpx.Response:
    source = {"type": "http", "name": "knowledge", "url": f"http://127.0.0.1:{port}/search"}
    body = {
        "need": "Who is on call?",
        "context": "I run the Pelican service tonight.",
        "want": {"format": "dossier"},
        "draft": {"text": "Somebody is on call."},
        "sources": [source],
    }
    headers = {"Authorization": f"Bearer {key}"}
    return httpx.post(f"{url}/v1/seek", json=body, headers=headers, timeout=60, trust_env=False)


def test_the_service_reviews_a_draft_over_the_agents_search_and_no_other(tmp_path: Path) -> None:
    port, agent_port, other_port = free_port(), free_port(), free_port()
    with fake_gateway(["my-model"], GW_KEY) as gw:
        args = ("--agent", f"127.0.0.1:{agent_port}", "--base-url", gw.url, "--port", str(port))
        args += ("--api-key-env", "MY_KEY", "--model", "my-model", "--price", "unknown")
        service = Up(tmp_path, *args)
        try:
            service.wait_for("Ctrl-C")
            key = (tmp_path / "var/seek/agent.key").read_text().strip()
            url = f"http://127.0.0.1:{port}"
            with agents_search(agent_port) as asked, agents_search(other_port) as elsewhere:
                answered = review(url, key, agent_port)
                refused = review(url, key, other_port)
        finally:
            service.stop()
    assert answered.status_code == 200, answered.text
    assert asked and "left_out" in answered.json()["dossier"], answered.text
    assert "Marit Solberg" in answered.json()["answer"]["text"]
    assert not elsewhere and refused.status_code != 200, refused.text
    assert key not in service.text


def test_a_model_of_its_own_for_the_judge_is_named(
    seek_env: Path, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docs/SEEK_DOSSIER.md, "With open models only": whoever sets them sees that they are used."""
    for role in ("PLANNER", "ASSESSOR"):
        monkeypatch.setenv(f"PINQ_SEEK_DOSSIER_{role}_MODEL", MODELS[-1])
    code, shown = run("--agent")
    assert code == 0
    (line,) = [x for x in shown.splitlines() if x.startswith("models: ")]
    assert line.startswith("models: my-model (price declared free) [")
    assert line.endswith(f"; {MODELS[-1]} (price declared free) [planner, assessor]")
