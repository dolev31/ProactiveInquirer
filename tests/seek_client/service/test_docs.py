"""clients/python/README.md and docs/SEEK_CLIENT.md, executed.

Every fenced block is preceded by `<!-- check: NAME -->` (run here) or `<!-- not-run: REASON
-->`. A checked Python block runs as its own process with `SEEK_CLIENT_PYTHON` and the
installed client (_client_python), against the real app on a loopback port (`live`), and its
output is checked. Its interpreter may lack a framework; then that block is skipped, naming
the variable. The OpenAI Agents SDK block runs through the SDK's own `Runner.run` with the
model provider replaced by a scripted model (no model call): it asks for `seek_information`
once, then answers with the tool's output.

The error table of SEEK_CLIENT.md is checked against the client's classes and retry rule, and
its statuses against SEEK.md's table.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from pinq_seek_client import mcp_config, tool_spec
from pinq_seek_client._retry import retryable_status
from pinq_seek_client.errors import CODE_CLASSES, STATUS_CLASSES
from tests.seek_client.service._client_python import mcp_tool_text, require, run_python
from tests.seek_client.service.conftest import NEED, Live

REPO = Path(__file__).resolve().parents[3]
DOCS = (REPO / "clients" / "python" / "README.md", REPO / "docs" / "SEEK_CLIENT.md")
AGENT = "format=citing&listing=agent"
RUN_ID = re.compile(r"run_[0-9a-f]{32}")


@dataclass(frozen=True)
class Block:
    doc: str
    kind: str  # "check" or "not-run"
    label: str  # the check's name, or the reason
    lang: str
    code: str


def blocks() -> list[Block]:
    found: list[Block] = []
    for path in DOCS:
        lines = path.read_text().splitlines()
        i = 0
        while i < len(lines):
            fence = re.match(r"^```(\w*)$", lines[i])
            if fence is None:
                i += 1
                continue
            end = lines.index("```", i + 1)
            marker = re.match(r"^<!-- (check|not-run): (.+?) -->$", lines[i - 1] if i else "")
            kind, label = marker.groups() if marker else ("", "")
            found.append(
                Block(path.name, kind, label, fence.group(1), "\n".join(lines[i + 1 : end]))
            )
            i = end + 1
    return found


def checked() -> dict[str, Block]:
    named = [b for b in blocks() if b.kind == "check"]
    by_name = {b.label: b for b in named}
    assert len(by_name) == len(named), "a check name is used twice"
    return by_name


def test_every_block_is_checked_or_says_why_not() -> None:
    found = blocks()
    assert len(found) >= 15
    unmarked = [(b.doc, b.code.splitlines()[0]) for b in found if not b.kind]
    assert not unmarked, f"blocks with neither a check nor a reason: {unmarked}"
    assert all(len(b.label) > 10 for b in found if b.kind == "not-run"), "a reason is required"
    assert set(checked()) == set(CHECKS) | {"mcp-json"}


# ----------------------------------------------------------------------------- the checks


def same_text(ours: str, theirs: str) -> bool:
    return bool(RUN_ID.search(ours)) and RUN_ID.sub("R", ours) == RUN_ID.sub("R", theirs)


def agent_text(live: Live) -> str:
    text, is_error = mcp_tool_text(live, {"need": NEED}, AGENT)
    assert not is_error
    return text


def check_quickstart(out: str, live: Live) -> None:
    lines = out.splitlines()
    assert "Martin Eberhard" in lines[0]
    assert any(line.endswith(" Tesla, Inc.") for line in lines[1:])


def check_stream(out: str, live: Live) -> None:
    lines = out.splitlines()
    assert lines[:2] == ["asked: Which company makes the Model S?", "asked: Who founded Tesla?"]
    assert "Martin Eberhard" in lines[-1]


def check_async(out: str, live: Live) -> None:
    lines = out.splitlines()
    assert len(lines) == 2 and len({line.split()[0] for line in lines}) == 2
    assert all(RUN_ID.fullmatch(line.split()[0]) and "Martin Eberhard" in line for line in lines)


def check_tool_text(out: str, live: Live) -> None:
    assert out.endswith("\n") and same_text(out[:-1], agent_text(live))


def check_tool_spec(out: str, live: Live) -> None:
    name, _, rest = out.partition("\n")
    assert name == "seek_information"
    check_tool_text(rest, live)


def check_errors(out: str, live: Live) -> None:
    assert out.splitlines() == ["validation 422 [['need']]", "unauthorized 401"]


def check_idempotency(out: str, live: Live) -> None:
    assert out == "True\n"


def check_mcp_config(out: str, live: Live) -> None:
    from pinq_seek_client._sse import SSEParser

    config = json.loads(out)
    assert config == mcp_config(live.url)
    (entry,) = config["mcpServers"].values()
    header = entry["headers"]["Authorization"]
    assert live.key not in out and header == "Bearer ${SEEK_API_KEY}"
    expanded = {"Authorization": header.replace("${SEEK_API_KEY}", live.key)}
    r = httpx.post(
        entry["url"],
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        headers=expanded | {"Accept": "application/json, text/event-stream"},
        timeout=30,
    )
    assert r.status_code == 200, r.text
    (event,) = [json.loads(d) for n, d in SSEParser().feed(r.text) if n == "message"]
    (listed,) = event["result"]["tools"]
    assert listed.pop("outputSchema") and listed == tool_spec("mcp")


SCRIPTED_MODEL = """
import json as _json
import agents.models.multi_provider as _multi_provider
from agents import set_tracing_disabled as _no_tracing
from agents.items import ModelResponse as _Response
from agents.models.interface import Model as _Model
from agents.usage import Usage as _Usage
from openai.types.responses import (
    ResponseFunctionToolCall as _Call, ResponseOutputMessage as _Message,
    ResponseOutputText as _Text,
)


class _Scripted(_Model):
    async def get_response(self, system_instructions, input, *args, **kwargs):
        done = [i for i in input if isinstance(i, dict) and i.get("type") == "function_call_output"]
        if not done:
            need = input if isinstance(input, str) else input[0]["content"]
            call = _Call(
                type="function_call", call_id="call_1", name="seek_information",
                arguments=_json.dumps({"need": need}), id="fc_1", status="completed",
            )
            return _Response(output=[call], usage=_Usage(), response_id=None)
        text = _Text(type="output_text", text=done[-1]["output"], annotations=[])
        message = _Message(type="message", id="m_1", role="assistant", status="completed", content=[text])
        return _Response(output=[message], usage=_Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


_multi_provider.MultiProvider.get_model = lambda self, name: _Scripted()
_no_tracing(True)
"""

# name -> (modules the block needs, the code run before it, the check of its output)
CHECKS: dict[str, tuple[tuple[str, ...], str, Any]] = {
    "quickstart": ((), "", check_quickstart),
    "stream": ((), "", check_stream),
    "async": ((), "", check_async),
    "langchain": (("langchain_core",), "", check_tool_text),
    "openai-agents": (("agents",), SCRIPTED_MODEL, check_tool_text),
    "llamaindex": (("llama_index.core",), "", check_tool_text),
    "tool-spec": ((), "", check_tool_spec),
    "errors": ((), "", check_errors),
    "idempotency": ((), "", check_idempotency),
    "mcp-config": ((), "", check_mcp_config),
}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_the_checked_snippet_runs(live: Live, name: str) -> None:
    modules, prelude, check = CHECKS[name]
    block = checked()[name]
    assert block.lang == "python"
    require(*modules)
    out = run_python(prelude + "\n" + block.code, live)
    check(out, live)


def test_the_documented_mcp_json_is_what_mcp_config_writes() -> None:
    block = checked()["mcp-json"]
    assert block.lang == "json"
    expected = mcp_config("https://seek.example.com")
    assert json.loads(block.code) == expected
    assert block.code == json.dumps(expected, indent=2)  # what the mcp-config snippet prints


# ----------------------------------------------------------------------------- the error table


def table(path: Path, marker: str) -> list[list[str]]:
    text = path.read_text()
    start = text.index(marker) + len(marker)
    rows = []
    for line in text[start:].lstrip("\n").splitlines():
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows[2:]  # the header and the rule


def test_the_error_table_is_the_clients_classes_and_retry_rule() -> None:
    rows = table(DOCS[1], "<!-- error-table -->")
    # SEEK.md's table of the service's errors: | status | code | when |
    seek_rows = table(REPO / "docs" / "SEEK.md", "validation errors never echo input.")
    service_status = {row[1].strip("`"): row[0] for row in seek_rows}
    seen = set()
    for code_cell, status_cell, exception_cell, retried_cell in rows:
        code = code_cell.strip("`") if code_cell.startswith("`") else None
        exception = re.match(r"`(\w+)`", exception_cell)
        if code in CODE_CLASSES:
            seen.add(code)
            assert exception and exception.group(1) == CODE_CLASSES[code].__name__, code
            assert status_cell == service_status[code], code
            retried = retryable_status(int(status_cell), code)
            assert retried_cell == ("yes" if retried else "no"), code
        elif code == "http_error":
            assert status_cell == service_status[code] == "4xx" and retried_cell == "by its status"
        elif code is None:  # a proxy's 502 or 504, no code
            assert status_cell == "502, 504" and exception and retried_cell == "yes"
            assert all(STATUS_CLASSES[s].__name__ == exception.group(1) for s in (502, 504))
            assert all(retryable_status(s, None) for s in (502, 504))
        else:  # the client's own codes
            from pinq_seek_client import errors

            classes = {
                errors.TRANSPORT_ERROR: ("TransportError", "yes"),
                errors.CLIENT_TIMEOUT: ("ClientTimeout", "yes"),
                errors.INVALID_RESPONSE: ("InvalidResponse", "no"),
            }
            assert exception and (exception.group(1), retried_cell) == classes[code], code
            seen.add(code)
    assert seen == set(CODE_CLASSES) | {"transport_error", "client_timeout", "invalid_response"}
    # every code SEEK.md lists is in the table
    assert set(service_status) <= seen | {"http_error"}
