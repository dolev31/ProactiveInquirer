"""The per-request answer format (`want.format`). A developer chooses citing or brief per
request (HTTP) or per connection (MCP: `/mcp?format=...`), never the agent model: the MCP
tool's input schema does not offer it. A format chosen per request runs exactly what a server
configured with that format runs: the same answerer, prompts and run identity, the same MCP
text and the same tool description. Results measured with a configured format carry
over to the per-request format only under that, so these tests pin it."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from pydantic import ValidationError
from tests.seek.test_api import AUTH, ScriptedDriver, body
from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import HAPPY, req, run, settings
from tests.seek.test_mcp_server import HDRS, INIT, asgi_client_factory, rpc, served

from pinq_service import api  # noqa: F401  (api first: app imports mcp_server)
from pinq_service.mcp_server import TOOL_NAME, mcp_input_schema, summary, tool_definition
from pinq_service.models import FormatError, SeekRequest, SeekResponse, Want
from pinq_service.settings import Settings

# sha256 of the canonical JSON of tool_definition(settings) before formats
# existed. A server's own listing (no connection format) must stay these bytes.
LISTING_0D7F8258 = {
    "citing": "c6395f92fca98b8d7ffddba207e190c5fcd34fa0709fda64422a7a50ef28010b",  # pragma: allowlist secret
    "brief": "173759d4c9f7e4d82151e78cf60ca450d3b1ace1e6da8cb161cd9cda577b2f7b",  # pragma: allowlist secret
    "brief_best": "0a6a9b5af472a7e619f395b5b6f64efb4afec159416dcf80d9bf42b2c10fc79f",  # pragma: allowlist secret
}
SERVERS = {
    "citing": {},
    "brief": {"answerer_mode": "brief"},
    "brief_best": {"answerer_mode": "brief", "brief_answer_rule": "best"},
}


# Wall-clock fields: machine artifacts, recorded and never compared (CONTRIBUTING.md).
WALL_TIME = frozenset({"latency_ms_by_stage", "wall_ms", "ttft_ms", "rate_limit_stall_ms"})


def without_wall_time(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: without_wall_time(v) for k, v in o.items() if k not in WALL_TIME}
    if isinstance(o, list | tuple):
        return [without_wall_time(v) for v in o]
    return o


def listing_sha(s: Settings, fmt: str | None = None) -> str:
    d = tool_definition(s, fmt).model_dump(mode="json", exclude_none=True)
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------------------ the model


def test_a_request_runs_the_server_format_unless_it_names_one() -> None:
    assert Want().format is None
    assert Want().answer_format(Settings()) == "citing"
    assert Want().answer_format(Settings(answerer_mode="brief")) == "brief"
    assert Want(format="brief").answer_format(Settings()) == "brief"
    assert Want(format="citing").answer_format(Settings(answerer_mode="brief")) == "citing"
    with pytest.raises(ValidationError):
        Want(format="cited")  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_a_research_mode_server_serves_its_own_mode_and_refuses_a_format(mode: str) -> None:
    """frozen and attributed are parity/research configurations: a per-request format would
    silently turn such a server into a production one."""
    s = Settings(answerer_mode=mode)
    assert Want().answer_format(s) == mode
    for fmt in ("citing", "brief"):
        with pytest.raises(FormatError, match=mode):
            Want(format=fmt).answer_format(s)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- the driver


@pytest.mark.parametrize("fmt", ["citing", "brief"])
def test_a_format_named_per_request_runs_what_a_server_of_that_format_runs(fmt: str) -> None:
    script = dict(HAPPY, answerer=brief_reply("Tesla")) if fmt == "brief" else HAPPY
    other = "brief" if fmt == "citing" else "citing"
    configured, _, _ = run(req(), script, cfg=settings(answerer_mode=fmt))
    chosen, _, _ = run(req(want={"format": fmt}), script, cfg=settings(answerer_mode=other))
    assert (chosen.response.brief is not None) is (fmt == "brief")
    assert without_wall_time(chosen.response.model_dump(mode="json")) == without_wall_time(
        configured.response.model_dump(mode="json")
    )
    assert summary(chosen.response) == summary(configured.response)
    assert chosen.prompt_hashes == configured.prompt_hashes
    assert chosen.answer_template == configured.answer_template
    assert dict(chosen.brief) == dict(configured.brief)
    a = without_wall_time(chosen.persistence_record())
    b = without_wall_time(configured.persistence_record())
    assert a["seek_answer_format"] == b["seek_answer_format"] == fmt
    # the servers differ (answerer_mode is a profile override on one of them), nothing else
    a.pop("seek_profile_overrides"), b.pop("seek_profile_overrides")
    assert a == b


def test_a_request_without_a_format_records_the_server_format() -> None:
    out, _, _ = run(req(), HAPPY, cfg=settings())
    assert out.persistence_record()["seek_answer_format"] == "citing"


def test_the_driver_refuses_a_format_on_a_research_server() -> None:
    with pytest.raises(FormatError):
        run(req(want={"format": "brief"}), HAPPY, cfg=settings(answerer_mode="frozen"))


# -------------------------------------------------------------------------------- HTTP


def test_http_runs_the_requested_format(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want={"format": "brief"}))
            plain = await http.post("/v1/seek", json=body())
        assert r.status_code == 200, r.text
        assert SeekResponse.model_validate(r.json()).brief is not None
        assert plain.status_code == 200 and plain.json()["brief"] is None

    served(tmp_path, scenario)


def test_http_refuses_a_format_a_research_server_cannot_serve_before_any_work(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want={"format": "citing"}))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert drv.calls == 0

    served(tmp_path, scenario, answerer_mode="frozen")


def test_http_idempotency_tells_the_formats_apart(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            a = await http.post("/v1/seek", json=body(idempotency_key="k-1"))
            b = await http.post(
                "/v1/seek", json=body(idempotency_key="k-1", want={"format": "brief"})
            )
        assert a.status_code == 200 and b.status_code == 409 and drv.calls == 1
        assert b.json()["error"]["code"] == "idempotency_conflict"

    served(tmp_path, scenario)


# --------------------------------------------------------------------------------- MCP


@pytest.mark.usefixtures("as_written")
@pytest.mark.parametrize("server", sorted(SERVERS))
def test_a_server_s_own_listing_is_unchanged(server: str) -> None:
    assert listing_sha(Settings(**SERVERS[server])) == LISTING_0D7F8258[server]


def test_the_mcp_input_schema_never_offers_the_format() -> None:
    """The agent model fills the tool arguments; the format is the developer's choice."""
    schema = mcp_input_schema()
    assert "format" not in schema["$defs"]["Want"]["properties"]
    assert "format" not in schema["properties"]["want"]["default"]
    assert "format" in SeekRequest.model_json_schema()["$defs"]["Want"]["properties"]
    for s in SERVERS.values():
        for fmt in (None, "citing", "brief"):
            assert tool_definition(Settings(**s), fmt).inputSchema == schema


@pytest.mark.parametrize("server", sorted(SERVERS))
def test_a_connection_format_lists_what_a_server_of_that_format_lists(server: str) -> None:
    s = Settings(**SERVERS[server])
    rule = s.brief_answer_rule
    assert tool_definition(s, "citing") == tool_definition(Settings())
    assert tool_definition(s, "brief") == tool_definition(
        Settings(answerer_mode="brief", brief_answer_rule=rule)
    )
    own = "brief" if s.answerer_mode == "brief" else "citing"
    assert tool_definition(s, own) == tool_definition(s)


@asynccontextmanager
async def session_at(app: Any, path: str) -> AsyncIterator[ClientSession]:
    async with streamablehttp_client(
        f"http://testserver{path}", headers=AUTH, httpx_client_factory=asgi_client_factory(app)
    ) as (read, write, _):
        async with ClientSession(read, write) as s:
            await s.initialize()
            yield s


def test_an_mcp_connection_runs_and_lists_its_format(tmp_path: Path) -> None:
    from pinq_service.brief_render import render_brief

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp?format=brief") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert tool.description == tool_definition(Settings(answerer_mode="brief")).description
        assert result.isError is False
        resp = SeekResponse.model_validate(result.structuredContent)
        assert resp.brief is not None
        (text,) = result.content
        assert text.type == "text" and text.text == render_brief(resp)
        async with session_at(app, "/mcp") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            plain = await mcp.call_tool(TOOL_NAME, body())
        assert tool.description == tool_definition(Settings()).description
        assert SeekResponse.model_validate(plain.structuredContent).brief is None

    served(tmp_path, scenario)


def test_the_agent_cannot_choose_the_format_in_the_tool_arguments(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp") as mcp:
            result = await mcp.call_tool(TOOL_NAME, body(want={"format": "brief"}))
        assert result.isError is True
        error = json.loads(result.content[0].text)["error"]  # type: ignore[union-attr]
        assert error["code"] == "format" and "/mcp?format=" in error["message"]
        assert drv.calls == 0

    served(tmp_path, scenario)


def test_mcp_idempotency_tells_the_connection_formats_apart(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        args = body(idempotency_key="mcp-f")
        async with session_at(app, "/mcp") as mcp:
            a = await mcp.call_tool(TOOL_NAME, args)
        async with session_at(app, "/mcp?format=brief") as mcp:
            b = await mcp.call_tool(TOOL_NAME, args)
        async with session_at(app, "/mcp?format=citing") as mcp:
            c = await mcp.call_tool(TOOL_NAME, args)
        assert a.isError is False and drv.calls == 1  # b ran nothing and replayed nothing
        assert json.loads(b.content[0].text)["error"]["code"] == "idempotency_conflict"  # type: ignore[union-attr]
        # naming the server's own format explicitly is a different request body: a conflict,
        # never a silent replay
        assert c.isError is True

    served(tmp_path, scenario)


@pytest.mark.parametrize(
    "query", ["format=cited", "fmt=brief", "format=brief&format=citing", "format=brief&x=1"]
)
def test_a_bad_mcp_query_is_refused_before_any_mcp_exchange(tmp_path: Path, query: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post(f"/mcp?{query}", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"

    served(tmp_path, scenario)


def test_a_research_server_refuses_an_mcp_format(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post("/mcp?format=citing", json=rpc(1, "initialize", INIT))
            ok = await http.post("/mcp", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert ok.status_code == 200

    served(tmp_path, scenario, answerer_mode="frozen")
