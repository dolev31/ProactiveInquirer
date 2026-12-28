"""The MCP and HTTP surfaces of `linked` (docs/SEEK_LINKED.md, "Surfaces"):
`/mcp?linked=on|off`, the listing, the fingerprint, the text, the research-mode refusal,
`want.linked` over HTTP and the request schema. The follow `test_anticipate_surfaces`.

"Off is identical" is pinned in test_linked_off.py against goldens recorded before `linked`;
here, that a connection without the mode lists, fingerprints and returns what it did.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from tests.seek._anticipate_base import (
    FP_ARGS,
    FP_CASES,
    NEED,
    SERVERS,
    canon,
    fingerprint_bodies,
    sha,
    tool_choices,
    tool_shas,
)
from tests.seek._linked_fixtures import Doc, catalog_source
from tests.seek.test_answer_format import session_at
from tests.seek.test_anticipate_surfaces import (
    BASE_FINGERPRINTS,
    BASE_TOOLS_SHA,
    PHASE,
)
from tests.seek.test_anticipate_surfaces import (
    SENTENCE as ANTICIPATE_SENTENCE,
)
from tests.seek.test_api import AUTH, ScriptedDriver, body, cfg, until_ready, write_tenants
from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import HAPPY, FakeFactory, LLMs
from tests.seek.test_mcp_server import HDRS, INIT, asgi_client_factory, rpc

from pinq_service import mcp_server
from pinq_service.api import create_app
from pinq_service.brief_render import render_brief, render_linked
from pinq_service.driver import SeekDriver
from pinq_service.mcp_server import (
    LINKED_SENTENCE,
    SCOPE_LINKED,
    TOOL_NAME,
    connection_choice,
    connection_options,
    connection_params,
    fingerprint_body,
    fitted,
    mcp_output_schema,
    summary,
    tool_definition,
    with_format,
)
from pinq_service.models import FormatError, SeekResponse
from pinq_service.probe import ProbeResult
from pinq_service.runstore import FileRunStore
from pinq_service.settings import Settings

SENTENCE = (
    "It also returns linked: other documents the evidence names (for example "
    '"subject to the conditions in <Title>"), quoted word for word, or that the sources do not '
    "hold them; it follows named references only."
)
WARRANTY = Doc(
    "war-1",
    "Warranty Policy",
    "Tesla is the company that makes the Model S. Warranty claims are subject to the conditions "
    "in Export Control Procedure.",
)
EXPORT = Doc(
    "exp-1",
    "Export Control Procedure",
    "Exports of vehicles need a licence from Customs. Applications are filed within ten days.",
)


class LinkedDriver(ScriptedDriver):
    """test_api.ScriptedDriver over a document source that finds a document by its title."""

    def __init__(self, settings: Settings, *, script: Any = HAPPY) -> None:
        super().__init__(settings, script=script)
        factory = FakeFactory(**{"hosted:wiki": lambda n: catalog_source(n, [WARRANTY, EXPORT])})
        self.inner = SeekDriver(settings, source_factory=factory, llm_factory=LLMs(script))


def served(
    tmp_path: Any,
    scenario: Callable[[Any, Settings, ScriptedDriver], Awaitable[None]],
    *,
    script: Any = HAPPY,
    **settings_kw: Any,
) -> ScriptedDriver:
    s = cfg(tmp_path, **settings_kw)
    write_tenants(s.tenants_file)
    drv = LinkedDriver(s, script=script)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "probe"))

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            await scenario(app, s, drv)

    asyncio.run(run())
    return drv


# --------------------------------------------------------------------- the listing (off/on)


def test_the_sentence_is_the_notes() -> None:
    assert LINKED_SENTENCE == SENTENCE
    assert "anticipation" not in LINKED_SENTENCE  # it is pointer-following (docs/SEEK_LINKED.md)


@pytest.mark.usefixtures("as_written")
def test_every_listing_without_the_mode_is_byte_identical_to_the_base_commit() -> None:
    assert sha(canon(tool_shas())) == BASE_TOOLS_SHA


@pytest.mark.parametrize("server", sorted(SERVERS))
def test_a_connection_naming_off_lists_the_base_tool(server: str) -> None:
    s = Settings(**SERVERS[server])
    for choice in tool_choices(server):
        assert tool_definition(s, *choice, linked="off") == tool_definition(s, *choice)
        assert tool_definition(s, *choice, linked=None) == tool_definition(s, *choice)


@pytest.mark.parametrize("server", sorted(SERVERS))
def test_on_adds_exactly_the_sentence_and_the_output_field(server: str) -> None:
    s = Settings(**SERVERS[server])
    for choice in tool_choices(server):  # the full and the agent listing, every format/rule
        off, on = tool_definition(s, *choice), tool_definition(s, *choice, linked="on")
        assert on.description == fitted(f"{off.description} {SENTENCE}")
        assert on.inputSchema == off.inputSchema  # want.linked is the connection's
        assert on.outputSchema == mcp_output_schema(linked=True)
        assert (on.name, on.title, on.annotations) == (off.name, off.title, off.annotations)


def test_with_also_needed_too_both_sentences_in_that_order_and_both_schemas() -> None:
    s = Settings()
    both = tool_definition(s, anticipate="on", linked="on")
    base = tool_definition(s)
    assert both.description == fitted(f"{base.description} {ANTICIPATE_SENTENCE} {SENTENCE}")
    assert both.outputSchema == mcp_output_schema(anticipate=True, linked=True)
    assert set(both.outputSchema["properties"]) - set(base.outputSchema["properties"]) == {  # type: ignore[index]
        "also_needed",
        "linked",
    }
    assert tool_definition(s, anticipate="on") == tool_definition(s, anticipate="on", linked="off")


def test_the_linked_output_schema_is_the_base_one_plus_the_block() -> None:
    base = mcp_output_schema()
    assert base == SeekResponse.model_json_schema(mode="serialization")
    on = mcp_output_schema(linked=True)
    assert set(on["properties"]) - set(base["properties"]) == {"linked"}
    assert on["$defs"]["UsageOut"] == base["$defs"]["UsageOut"]  # no usage field: it adds none
    stripped = json.loads(json.dumps(on))
    del stripped["properties"]["linked"]
    for name in ("LinkedOut", "LinkOut"):
        del stripped["$defs"][name]
    assert stripped == base
    both = mcp_output_schema(anticipate=True, linked=True)
    assert {"also_needed", "linked"} <= set(both["properties"])
    assert mcp_output_schema(anticipate=True) != both  # one more property


# ------------------------------------------------------------------------- the fingerprint


def test_a_connection_without_the_mode_fingerprints_the_base_bytes() -> None:
    assert fingerprint_bodies() == BASE_FINGERPRINTS


def test_the_mode_is_in_the_fingerprint_only_when_the_connection_names_it() -> None:
    for fmt, rule in FP_CASES.values():
        for listing, args in ((None, dict(FP_ARGS)), ("agent", {"need": NEED})):
            fps = {
                mode: fingerprint_body(with_format(dict(args), fmt, rule, None, mode), listing)
                for mode in (None, "off", "on")
            }
            assert len(set(fps.values())) == 3
            assert fps[None] == fingerprint_body(with_format(dict(args), fmt, rule), listing)
            for mode in ("off", "on"):
                assert json.loads(fps[mode])["want"]["linked"] == mode
            assert "linked" not in json.loads(fps[None]).get("want", {})


def test_the_arguments_may_not_name_the_mode() -> None:
    with pytest.raises(FormatError, match=r"/mcp\?linked="):
        with_format({"need": NEED, "want": {"linked": "on"}}, None, None, None, None)
    with pytest.raises(FormatError):
        with_format({"need": NEED, "want": {"linked": "off"}}, None, None, None, "on")
    # the other two connection-only fields keep their own refusals
    with pytest.raises(FormatError, match=r"/mcp\?anticipate="):
        with_format({"need": NEED, "want": {"anticipate": "on"}}, None, None, None, None)


# ------------------------------------------------------------------- the connection's query


def test_the_query_names_the_mode_and_the_older_tuples_are_unchanged() -> None:
    s = Settings()
    assert connection_options(b"", s) == (None, None, None, None, None)
    assert connection_options(b"linked=on", s) == (None, None, None, None, "on")
    assert connection_options(b"linked=off", s) == (None, None, None, None, "off")
    assert connection_options(
        b"format=brief&rule=best&listing=agent&anticipate=control&linked=on", s
    ) == ("brief", "best", "agent", "control", "on")
    # connection_choice is still the four-tuple the `also_needed` tests pin
    assert connection_choice(b"linked=on", s) == (None, None, None, None)
    assert connection_choice(b"anticipate=on&linked=on", s) == (None, None, None, "on")
    assert connection_params(b"linked=on", s) == (None, None, None)


@pytest.mark.parametrize(
    "query",
    [
        b"linked=zzqx",
        b"linked=",
        b"linked=on&linked=on",
        b"linked=control",  # control is also_needed's instrument, not a linked mode
        b"linked=ON",
    ],
)
def test_an_unknown_or_repeated_mode_is_refused_without_echoing_it(query: bytes) -> None:
    with pytest.raises(FormatError) as e:
        connection_options(query, Settings())
    assert "zzqx" not in str(e.value) and "linked" in str(e.value)


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
@pytest.mark.parametrize("named", ["on", "off"])
def test_a_research_server_refuses_the_mode(mode: str, named: str) -> None:
    with pytest.raises(FormatError, match=r"a research mode.*/mcp\?linked= is refused"):
        connection_options(f"linked={named}".encode(), Settings(answerer_mode=mode))  # type: ignore[arg-type]


def test_the_connection_mode_reaches_the_scope() -> None:
    assert SCOPE_LINKED == "seek_linked"
    assert mcp_server.SCOPE_ANTICIPATE == "seek_anticipate"  # the pattern it follows


# ------------------------------------------------------------------- end to end over MCP


def test_a_linked_connection_lists_and_returns_the_block(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp?linked=on") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert (tool.description or "").endswith(SENTENCE)
        assert tool.outputSchema == mcp_output_schema(linked=True)
        assert result.isError is False
        data = result.structuredContent or {}
        assert data["linked"]["status"] == "ok" and data["linked"]["found"] == 1
        (link,) = data["linked"]["links"]
        assert (link["status"], link["target_doc_id"]) == ("found", "exp-1")
        assert link["quote"] == EXPORT.text
        resp = SeekResponse.model_validate(data)
        (text,) = result.content
        assert text.type == "text" and text.text == summary(resp)
        assert text.text.endswith(render_linked(resp.linked) or "?")
        assert "\n\nLinked:\n- " in text.text
        stored = FileRunStore(s.runstore_dir).get("acme", resp.run_id)
        assert stored is not None and stored["seek_linked"]["status"] == "ok"
        assert stored["request"]["want"]["linked"] == "on"
        assert EXPORT.text not in json.dumps(stored["seek_linked"])  # the quote is in `response`
        assert stored["response"]["linked"]["links"][0]["quote"] == EXPORT.text

    served(tmp_path, scenario)


def test_a_brief_connection_gets_the_section_after_the_rendered_brief(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp?format=brief&linked=on") as mcp:
            result = await mcp.call_tool(TOOL_NAME, body())
        resp = SeekResponse.model_validate(result.structuredContent)
        assert resp.brief is not None and resp.linked is not None
        text = result.content[0].text  # type: ignore[union-attr]
        head, section = text.split("\n\nLinked:\n", 1)
        assert head == render_brief(resp)
        assert "Linked:\n" + section == render_linked(resp.linked)

    served(tmp_path, scenario, script=dict(HAPPY, answerer=brief_reply("Martin Eberhard")))


def test_both_modes_on_one_connection_give_both_sections_in_order(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp?anticipate=on&linked=on") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert (tool.description or "").endswith(f"{ANTICIPATE_SENTENCE} {SENTENCE}")
        data = result.structuredContent or {}
        assert "also_needed" in data and "linked" in data
        text = result.content[0].text  # type: ignore[union-attr]
        assert text.index("\n\nAlso needed:\n") < text.index("\n\nLinked:\n")

    served(tmp_path, scenario, script=dict(HAPPY, **PHASE))


def test_a_connection_without_it_has_no_block_on_the_same_server(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert SENTENCE not in (tool.description or "")
        assert tool.outputSchema == mcp_output_schema()
        data = result.structuredContent or {}
        assert "linked" not in data
        assert "Linked:" not in result.content[0].text  # type: ignore[union-attr]
        stored = FileRunStore(s.runstore_dir).get("acme", data["run_id"])
        assert stored is not None and "seek_linked" not in stored

    served(tmp_path, scenario)


def test_the_agent_listing_lists_it_and_cannot_set_the_mode(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp?listing=agent&linked=on") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            assert "linked" not in json.dumps(tool.inputSchema)
            assert (tool.description or "").endswith(SENTENCE)
            refused = await mcp.call_tool(TOOL_NAME, {"need": NEED, "want": {"linked": "off"}})
        assert refused.isError is True  # the agent listing offers need and context only

    served(tmp_path, scenario)


def test_the_tool_arguments_cannot_turn_it_on_or_off(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        for path in ("/mcp", "/mcp?linked=on"):
            async with session_at(app, path) as mcp:
                r = await mcp.call_tool(TOOL_NAME, body(want={"linked": "on"}))
            assert r.isError is True
            err = json.loads(r.content[0].text)["error"]  # type: ignore[union-attr]
            assert err["code"] == "format" and "/mcp?linked=" in err["message"]
        assert drv.calls == 0

    served(tmp_path, scenario)


def test_a_key_reused_across_modes_is_a_conflict_not_a_replay(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        args = body(idempotency_key="linked-fp")
        async with session_at(app, "/mcp?linked=on") as mcp:
            a = await mcp.call_tool(TOOL_NAME, args)
            b = await mcp.call_tool(TOOL_NAME, args)
        assert a.structuredContent == b.structuredContent and drv.calls == 1
        for path in ("/mcp", "/mcp?linked=off", "/mcp?anticipate=on&linked=on"):
            async with session_at(app, path) as mcp:
                c = await mcp.call_tool(TOOL_NAME, args)
            assert json.loads(c.content[0].text)["error"]["code"] == "idempotency_conflict"  # type: ignore[union-attr]
        assert drv.calls == 1

    served(tmp_path, scenario)


def test_an_unknown_mode_on_the_wire_is_422_format(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post("/mcp?linked=zzqx", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert "zzqx" not in r.text

    served(tmp_path, scenario)


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_a_research_server_refuses_the_mode_on_the_wire(tmp_path: Any, mode: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post("/mcp?linked=on", json=rpc(1, "initialize", INIT))
            ok = await http.post("/mcp", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert f"answerer_mode '{mode}', a research mode" in r.json()["error"]["message"]
        assert ok.status_code == 200

    served(tmp_path, scenario, answerer_mode=mode)


# ------------------------------------------------------------------------------- HTTP


def test_http_takes_want_linked(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            on = await http.post("/v1/seek", json=body(want={"linked": "on"}))
            off = await http.post("/v1/seek", json=body(want={"linked": "off"}))
            bad = await http.post("/v1/seek", json=body(want={"linked": "control"}))
        assert on.status_code == 200 and on.json()["linked"]["links"][0]["status"] == "found"
        assert off.status_code == 200 and "linked" not in off.json()
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "validation"
        assert "control" not in bad.text

    served(tmp_path, scenario)


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_http_on_a_research_server_is_422_before_any_work(tmp_path: Any, mode: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want={"linked": "on"}))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert "want.linked" in r.json()["error"]["message"]
        assert drv.calls == 0

    served(tmp_path, scenario, answerer_mode=mode)


def test_the_stored_run_of_an_http_call_has_the_block_only_when_asked(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            on = (await http.post("/v1/seek", json=body(want={"linked": "on"}))).json()
            plain = (await http.post("/v1/seek", json=body())).json()
        store = FileRunStore(s.runstore_dir)
        assert "seek_linked" in (store.get("acme", on["run_id"]) or {})
        assert "seek_linked" not in (store.get("acme", plain["run_id"]) or {})

    served(tmp_path, scenario)
