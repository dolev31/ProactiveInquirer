"""docs/SEEK_QUICKSTART.md, executed: every block marked `<!-- check: NAME -->` runs against a
real server on a loopback port.

The server is the real app (HTTP + MCP, auth, run store, the real SeekDriver and readiness
probe) under the gateway profile. Its hosted collection is built by the documented
`pinq-seek tenants add` and `pinq-seek index` lines. Only the model roles are fakes (no model
call, no cost), so this checks the wiring and not answer quality.

The client snippets run as their own processes, as an agent would run them. Two
interpreters are used:
- the test's own interpreter, for HTTP and the `mcp` SDK;
- `SEEK_QUICKSTART_CLIENT_PYTHON`, when set, for the agent SDKs. An agent's environment is
  its own, and the OpenAI Agents SDK and langchain-mcp-adapters need a newer `mcp` than the
  service pins.

The `mcp` SDK renamed its client in version 2, which is what `pip install mcp` gives today and
not what the service pins. The page has a snippet for each; an interpreter runs the one for the
version it has. (The page used to say that the 1.x snippet works with a newer `mcp`: it fails at
import.)

A snippet whose SDK is not importable by its interpreter is skipped, and the reason names
the variable. Those snippets call no model: `Runner.run` and `create_react_agent` are
replaced by a direct call of the loaded `seek_information` tool.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pinq_seek_client import mcp_config
from tests.seek.test_driver import LLMs, ask

from pinq_service import cli
from pinq_service.api import create_app
from pinq_service.models import SeekResponse
from pinq_service.settings import Settings

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "SEEK_QUICKSTART.md"
NEED = "How do I configure the gateway profile?"
CLIENT_PYTHON = os.environ.get("SEEK_QUICKSTART_CLIENT_PYTHON") or sys.executable
STOP = json.dumps({"action": "stop", "rationale": "enough"})


def snippets(page: Path = DOC) -> dict[str, tuple[str, str]]:
    """name -> (fence language, code) for every block marked `<!-- check: name -->`."""
    pattern = re.compile(r"<!-- check: ([\w-]+) -->\n```(\w+)\n(.*?)\n```", re.DOTALL)
    found = {m.group(1): (m.group(2), m.group(3)) for m in pattern.finditer(page.read_text())}
    assert found, f"no checked snippets in {page.name}"
    return found


def answerer(prompt: str) -> str:
    labels = re.findall(r"^<<<(E\d+) n=", prompt, re.MULTILINE)
    return "Set PINQ_SEEK_PROFILE to gateway " + "".join(f"[{x}]" for x in labels) + "."


SCRIPT: dict[str, Any] = {
    "inquirer": [ask("How is the gateway profile configured?"), STOP],
    "drafter": lambda p: "Draft: set PINQ_SEEK_PROFILE.",
    "answerer": answerer,
    "router": lambda p: '{"calls": []}',
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _local_lines() -> list[list[str]]:
    """The command lines of the `setup-local` block, split into words (comments dropped)."""
    lang, code = snippets()["setup-local"]
    assert lang == "bash"
    lines = (shlex.split(line, comments=True) for line in code.splitlines())
    return [words for words in lines if words]


def _setup_commands() -> list[list[str]]:
    """The arguments of every `pinq-seek ...` line of the local setup. The documented lines
    run the executable of the service-only environment (`VENV/bin/pinq-seek`), so the line
    is matched on the executable's name."""
    return [words[1:] for words in _local_lines() if Path(words[0]).name == "pinq-seek"]


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str]]:
    import uvicorn

    root = tmp_path_factory.mktemp("quickstart")
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
            mp.delenv(k)
        mp.chdir(root)
        mp.setenv("PINQ_SEEK_TENANTS_FILE", str(root / "tenants.json"))
        mp.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(root / "collections"))
        mp.setenv("PINQ_SEEK_RUNSTORE_DIR", str(root / "runs"))
        docs = root / "my-docs"
        docs.mkdir()
        (docs / "gateway.md").write_text(
            "# Gateway profile\nSet PINQ_SEEK_PROFILE=gateway and PINQ_SEEK_LLM_BASE_URL to "
            "configure the gateway profile; the key goes in LITELLM_API_KEY.\n"
        )
        (docs / "cooking.txt").write_text("Unrelated: how to bake bread with a sourdough starter.")
        # the documented setup lines, as written (doctor and serve need a gateway: not run)
        for args in _setup_commands():
            if args[0] in ("tenants", "index"):
                assert cli.main(args) == 0, args
        key = (root / "dev.key").read_text().strip()  # made by the documented tenants line
        settings = Settings(profile="gateway")
    app = create_app(settings, llm_factory=LLMs(SCRIPT))
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(500):
        try:
            if httpx.get(f"{base}/readyz", timeout=1).status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(0.02)
    else:
        raise AssertionError("the server never became ready")
    try:
        yield base, key
    finally:
        srv.should_exit = True
        t.join(15)


def client_env(server: tuple[str, str]) -> dict[str, str]:
    base, key = server
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    return env | {"SEEK_URL": base, "SEEK_API_KEY": key}


def run_python(code: str, server: tuple[str, str], python: str = sys.executable) -> str:
    out = subprocess.run(
        [python, "-c", code],
        env=client_env(server),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


def assert_answered(resp: dict[str, Any]) -> None:
    r = SeekResponse.model_validate(resp)
    assert r.stop_reason == "done" and r.answer.produced
    assert r.answer.citations, "nothing was retrieved from the indexed collection"
    assert any(e.doc_id == "gateway.md#1" for e in r.evidence)
    assert "PINQ_SEEK_PROFILE" in r.answer.text


# ----------------------------------------------------------------- setup


def test_every_documented_command_is_a_cli_command() -> None:
    """The setup blocks' `pinq-seek ...` and `docker compose ... api ...` lines parse."""
    commands = _setup_commands()
    _, docker = snippets()["setup-docker"]
    for line in docker.splitlines():
        if line.startswith("docker compose") and " api " in line:
            words = shlex.split(line.split("#", 1)[0].split("<", 1)[0])
            commands.append(words[words.index("api") + 1 :])
    assert {c[0] for c in commands} >= {"tenants", "index", "doctor", "serve"}
    for args in commands:
        cli.parser().parse_args(args)


def test_the_local_path_builds_a_service_only_environment_and_runs_from_it() -> None:
    """`pip install ".[service]"` installs pi_eval (the gold scorer), pi_run and pinq_train as
    well: the wheel holds every package under src/ (pyproject.toml, packages.find). The
    documented path for a service is deploy/install.sh, which deletes them and proves they are
    gone, and every `pinq-seek` line after it must run from the environment it created."""
    _, code = snippets()["setup-local"]
    assert "pip install" not in code, "the service path must not install the research packages"
    lines = _local_lines()
    (at,) = [i for i, w in enumerate(lines) if w[:2] == ["sh", "deploy/install.sh"]]
    assert len(lines[at]) == 4 and lines[at][3] == ".", lines[at]  # sh deploy/install.sh VENV SRC
    assert (REPO / "deploy" / "install.sh").is_file()
    venv = lines[at][2]
    cli = [(i, w[0]) for i, w in enumerate(lines) if Path(w[0]).name == "pinq-seek"]
    assert cli and all(i > at for i, _ in cli), "pinq-seek is run before the environment exists"
    assert {exe for _, exe in cli} == {f"{venv}/bin/pinq-seek"}


def test_the_documented_variables_are_settings() -> None:
    _, code = snippets()["setup-local"]
    names = re.findall(r"^export (PINQ_SEEK_\w+)=", code, re.MULTILINE)
    assert "PINQ_SEEK_PROFILE" in names
    for name in names:
        assert name[len("PINQ_SEEK_") :].lower() in Settings.model_fields, name


def test_readyz_reports_the_gateway_profile(server: tuple[str, str]) -> None:
    ready = httpx.get(f"{server[0]}/readyz").json()
    assert ready["ready"] is True and ready["profile"] == "gateway"


# ----------------------------------------------------------------- HTTP


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is not installed")
def test_curl(server: tuple[str, str]) -> None:
    lang, code = snippets()["curl"]
    assert lang == "bash"
    out = subprocess.run(
        ["bash", "-c", code], env=client_env(server), capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert_answered(json.loads(out.stdout))


def test_the_tenant_key_is_private_and_git_ignores_it() -> None:
    ignored = subprocess.run(
        ["git", "check-ignore", "dev.key", ".venv-seek/bin/python", "var/seek/local.key"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if ignored.returncode == 128:
        pytest.skip("not a git checkout")
    assert len(ignored.stdout.splitlines()) == 3, ignored.stdout
    makes = [c for c in _setup_commands() if c[:2] == ["tenants", "add"]]
    assert makes and all("--generate-key" in c for c in makes)  # written with mode 0600


def test_the_one_command_path_comes_first_and_parses() -> None:
    page = DOC.read_text()
    assert page.index("<!-- check: setup-up -->") < page.index("<!-- check: setup-docker -->")
    assert page.index("<!-- check: setup-up -->") < page.index("\n## 6. What was measured")
    _, code = snippets()["setup-up"]
    lines = [w for line in code.splitlines() if (w := shlex.split(line, comments=True))]
    (up,) = [w for w in lines if Path(w[0]).name == "pinq-seek"]
    args = cli.parser().parse_args(up[1:])
    assert args.command == "up" and args.model and args.base_url
    assert ["sh", "deploy/install.sh", str(Path(up[0]).parents[1]), "."] in lines


def test_the_page_names_the_client_and_the_controls() -> None:
    page = DOC.read_text()
    assert "(SEEK_CLIENT.md" in page and "(SEEK_CONTROLS.md" in page
    readme = (REPO / "README.md").read_text()
    assert "docs/SEEK_QUICKSTART.md" in readme and "docs/SEEK_CLIENT.md" in readme


def test_no_documented_command_writes_the_key_into_a_project_file() -> None:
    """`claude mcp add ... --scope project --header "Authorization: Bearer $SEEK_API_KEY"`: the
    shell expands the variable, and the plain key lands in `.mcp.json`, a file people commit."""
    found = 0
    for path in (*(REPO / "docs").glob("SEEK*.md"), REPO / "clients" / "python" / "README.md"):
        text = path.read_text().replace("\\\n", " ")
        for line in text.splitlines():
            if line.startswith("claude mcp add"):
                found += 1
                assert "'Authorization: Bearer ${SEEK_API_KEY}'" in line, (path.name, line)
    assert found >= 1


def test_the_python_client_snippet(server: tuple[str, str]) -> None:
    lang, code = snippets()["python-client"]
    assert lang == "python"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PYTHONPATH", str(REPO / "clients" / "python" / "src"))
        out = run_python(code, server)
    assert "PINQ_SEEK_PROFILE" in out and "stop_reason: done" in out


INTERPRETERS = sorted({sys.executable, CLIENT_PYTHON})


@pytest.mark.parametrize("python", INTERPRETERS)
def test_python_http(server: tuple[str, str], python: str) -> None:
    lang, code = snippets()["python-http"]
    assert lang == "python"
    out = run_python(code + "\nimport json; print('RESPONSE=' + json.dumps(seek))", server, python)
    assert_answered(json.loads(out.split("RESPONSE=", 1)[1]))


# ----------------------------------------------------------------- MCP


def mcp_major(python: str) -> int:
    out = subprocess.run(
        [python, "-c", "import importlib.metadata as m; print(m.version('mcp').split('.')[0])"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return int(out.stdout) if out.returncode == 0 else 0


@pytest.mark.parametrize("major", [2, 1])
@pytest.mark.parametrize("python", INTERPRETERS)
def test_mcp_python(server: tuple[str, str], python: str, major: int) -> None:
    if (have := mcp_major(python)) != major:
        pytest.skip(f"the snippet for mcp {major}.x; this interpreter has {have or 'none'}")
    lang, code = snippets()[f"mcp-python-{major}"]
    assert lang == "python"
    out = run_python(
        code + "\nimport json; print('RESPONSE=' + json.dumps(answer))", server, python
    )
    assert_answered(json.loads(out.split("RESPONSE=", 1)[1]))


def expand(value: str, env: dict[str, str]) -> str:
    """Claude Code's `${VAR}` / `${VAR:-default}` expansion in .mcp.json values."""
    return re.sub(
        r"\$\{(\w+)(?::-([^}]*))?\}", lambda m: env.get(m.group(1)) or (m.group(2) or ""), value
    )


def test_the_mcp_json_config_connects_and_calls_the_tool(server: tuple[str, str]) -> None:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    lang, code = snippets()["mcp-json"]
    assert lang == "json"
    (entry,) = json.loads(code)["mcpServers"].values()
    assert entry["type"] == "http"
    # longer than a run's default deadline plus the answer grace
    s = Settings()
    assert entry["timeout"] > s.default_deadline_ms + s.answer_grace_s * 1000
    env = client_env(server)
    url = expand(entry["url"], env)
    headers = {k: expand(v, env) for k, v in entry["headers"].items()}
    assert url == f"{server[0]}/mcp?format=citing&listing=agent"
    assert "${" not in json.dumps(headers)
    # the same entry the client's mcp_config and `pinq-seek up` write
    (ours,) = mcp_config("https://s.example")["mcpServers"].values()
    assert {**entry, "url": url} == {**ours, "url": url}

    async def call() -> Any:
        async with streamablehttp_client(url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                assert [t.name for t in tools] == ["seek_information"]
                assert tools[0].annotations and tools[0].annotations.readOnlyHint is True
                assert set(tools[0].inputSchema["properties"]) == {"need", "context"}
                return await session.call_tool("seek_information", {"need": NEED})

    result = asyncio.run(call())
    assert result.isError is False
    assert_answered(result.structuredContent)


# ----------------------------------------------------------------- agent SDKs (no model call)

AGENTS_PRELUDE = """
import agents

async def _run(agent, input, **kw):
    (seek,) = agent.mcp_servers
    tools = await seek.list_tools()
    assert [t.name for t in tools] == ["seek_information"], tools
    result = await seek.call_tool("seek_information", {"need": input})
    assert not result.isError, result
    import json
    print("RESPONSE=" + json.dumps(result.structuredContent))

    class Result:
        final_output = result.structuredContent["answer"]["text"]

    return Result()

agents.Runner.run = staticmethod(_run)
"""

LANGCHAIN_PRELUDE = """
import json
import langgraph.prebuilt

def _create(model, tools):
    (tool,) = [t for t in tools if t.name == "seek_information"]

    class Agent:
        async def ainvoke(self, state):
            need = state["messages"][-1]["content"]
            out = await tool.ainvoke({"need": need})
            text = out if isinstance(out, str) else json.dumps(out, default=str)
            print("TOOL=" + text.replace("\\n", " "))

            class Message:
                content = text

            return {"messages": [Message()]}

    return Agent()

langgraph.prebuilt.create_react_agent = _create
"""


def _importable(python: str, module: str) -> bool:
    out = subprocess.run(
        [python, "-c", f"import {module}"], capture_output=True, text=True, timeout=120
    )
    return out.returncode == 0


def test_openai_agents_sdk(server: tuple[str, str]) -> None:
    if not _importable(CLIENT_PYTHON, "agents"):
        pytest.skip("openai-agents is not importable; set SEEK_QUICKSTART_CLIENT_PYTHON")
    _, code = snippets()["openai-agents"]
    # the SDK's default session timeout (5 s) would cut a real seek; fakes answer at once,
    # so the documented value is checked here rather than by waiting
    (timeout,) = re.findall(r"client_session_timeout_seconds=(\d+)", code)
    s = Settings()
    assert int(timeout) > s.default_deadline_ms / 1000 + s.answer_grace_s
    out = run_python(AGENTS_PRELUDE + code, server, CLIENT_PYTHON)
    resp = json.loads(out.split("RESPONSE=", 1)[1].splitlines()[0])
    assert_answered(resp)
    assert out.rstrip().endswith(resp["answer"]["text"])  # the documented print


def test_langchain_mcp_adapters(server: tuple[str, str]) -> None:
    if not _importable(CLIENT_PYTHON, "langchain_mcp_adapters, langgraph.prebuilt"):
        pytest.skip(
            "langchain-mcp-adapters / langgraph are not importable; "
            "set SEEK_QUICKSTART_CLIENT_PYTHON"
        )
    _, code = snippets()["langchain"]
    out = run_python(LANGCHAIN_PRELUDE + code, server, CLIENT_PYTHON)
    tool_text = out.split("TOOL=", 1)[1].splitlines()[0]
    assert "PINQ_SEEK_PROFILE" in tool_text, tool_text
