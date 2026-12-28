"""Running client code as its own process, against the `live` server (conftest).

An agent's environment is its own: the frameworks are not in this repository's venv, and the
client is meant to be installed, not imported from the source tree. So snippets run with
`SEEK_CLIENT_PYTHON` (an interpreter with pinq-seek-client installed, with its extras), in
isolated mode (`-I`: no PYTHONPATH, no current directory, so the installed package is the
one imported). Without the variable, the test's own interpreter runs them with the client's
source tree on PYTHONPATH, and a snippet whose modules it cannot import (a framework) is
skipped with a reason naming the variable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.seek_client.service.conftest import Live

INSTALLED = os.environ.get("SEEK_CLIENT_PYTHON")
CLIENT_PYTHON = INSTALLED or sys.executable


def _argv() -> list[str]:
    return [CLIENT_PYTHON, "-I"] if INSTALLED else [CLIENT_PYTHON]


def _env() -> dict[str, str]:
    """The environment without the service's or the caller's Seek settings; the source tree
    on PYTHONPATH when the client is not installed."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PINQ_SEEK_", "SEEK_"))}
    env.pop("PYTHONPATH", None)
    if not INSTALLED:
        import pinq_seek_client

        env["PYTHONPATH"] = str(Path(pinq_seek_client.__file__).parents[1])
    return env


@cache
def importable(*modules: str) -> bool:
    code = "import " + ", ".join(modules)
    out = subprocess.run([*_argv(), "-c", code], capture_output=True, env=_env())
    return out.returncode == 0


def require(*modules: str) -> None:
    if not importable("pinq_seek_client", *modules):
        pytest.skip(
            f"{CLIENT_PYTHON} cannot import pinq_seek_client{', ' if modules else ''}"
            f"{', '.join(modules)}: set SEEK_CLIENT_PYTHON to an interpreter with "
            "pinq-seek-client[langchain,openai-agents,llamaindex] installed"
        )


def run_python(code: str, live: Live, **env: str) -> str:
    """`code`'s stdout; the server's URL and key in SEEK_URL and SEEK_API_KEY."""
    out = subprocess.run(
        [*_argv(), "-c", code],
        env=_env() | {"SEEK_URL": live.url, "SEEK_API_KEY": live.key} | env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert live.key not in out.stdout + out.stderr
    return out.stdout


def mcp_tool_text(live: Live, arguments: dict[str, Any], query: str) -> tuple[str, bool]:
    """(text, is_error) of one `tools/call` of `seek_information` on /mcp?`query`."""
    from pinq_seek_client._sse import SSEParser

    r = httpx.post(
        f"{live.url}/mcp?{query}",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "seek_information", "arguments": arguments},
        },
        headers={
            "Authorization": f"Bearer {live.key}",
            "Accept": "application/json, text/event-stream",
        },
        timeout=60,
    )
    assert r.status_code == 200, r.text
    (event,) = [json.loads(d) for name, d in SSEParser().feed(r.text) if name == "message"]
    result = event["result"]
    return result["content"][0]["text"], bool(result.get("isError"))
