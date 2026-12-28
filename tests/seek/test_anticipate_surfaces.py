"""The MCP and HTTP surfaces of also_needed: `/mcp?anticipate=on|control`, the listing, the fingerprint,
the text summary, the research-mode refusal, `want.anticipate` over HTTP and the request schema.

"Off is identical" is pinned against goldens recorded by running the BASE code
with `tests/seek/_anticipate_base.py`.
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
    request_schema_sha,
    sha,
    tool_choices,
    tool_shas,
)
from tests.seek.test_answer_format import session_at
from tests.seek.test_api import AUTH, ScriptedDriver, body, cfg, until_ready, write_tenants
from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import HAPPY
from tests.seek.test_mcp_server import HDRS, INIT, asgi_client_factory, rpc

from pinq_service import mcp_server
from pinq_service.api import create_app
from pinq_service.brief_render import render_brief
from pinq_service.mcp_server import (
    ANTICIPATE_SENTENCE,
    SCOPE_ANTICIPATE,
    TOOL_NAME,
    connection_choice,
    connection_params,
    fingerprint_body,
    fitted,
    mcp_output_schema,
    summary,
    tool_definition,
    with_format,
)
from pinq_service.models import (
    AlsoNeededItemOut,
    AlsoNeededOut,
    AnswerOut,
    EvidenceOut,
    FindingOut,
    FormatError,
    SeekRequest,
    SeekResponse,
    UsageOut,
)
from pinq_service.probe import ProbeResult
from pinq_service.runstore import FileRunStore
from pinq_service.settings import Settings

# sha256(canon(tool_shas())) with the base code: 24 listings (2 servers x every format, rule and
# listing a connection can name), each its tool JSON, description, input and output schema
BASE_TOOLS_SHA = (
    "b6a20a06aed414b8b9f9f099edbb11c8dd606660bb3d8bb34f611cfc39065697"  # pragma: allowlist secret
)
# fingerprint_bodies() with the base code
BASE_FINGERPRINTS = {
    "brief/agent": "83017cf5138a0176119fcdd4564a60faf886e704ad188bdf0c7bf2eaa738116e",  # pragma: allowlist secret
    "brief/full": "bf3dfeb06deadb13b5dba7cc00733c64036053df6b27d866b6ac32eb185f6976",  # pragma: allowlist secret
    "brief_best/agent": "3b89f8c1aa5ea6edc042f2c2e7a7d57a429c25bc1e86fcb722e4026f8acf73b9",  # pragma: allowlist secret
    "brief_best/full": "27b86a9155b7d38cd57dd27bce39e1efa48eb8a5743dd6e6686059ce0f3ab32f",  # pragma: allowlist secret
    "citing/agent": "32860dcebb54219b662add8f30c00dcd125d2be1ebeb5eef3b9ef71cf2dd8df4",  # pragma: allowlist secret
    "citing/full": "14c47c210293b6322a9340c41e78d453ed13cd219dea20afe641fbf7d463352b",  # pragma: allowlist secret
    "unset/agent": "8700a5ea507b1c7c25fd75f4727bb6e88686f10d0283f0300b1e1dc72d344a26",  # pragma: allowlist secret
    "unset/full": "573f50091f5b5c4a6adc8fcda4aa7bd4158e737a4ea5c9ee96ddc0b36a5f7398",  # pragma: allowlist secret
}
# sha256(canon(SeekRequest.model_json_schema())) with the base code (the app serves no OpenAPI
# document: `openapi_url=None`; this is the request schema it would carry)
BASE_REQUEST_SCHEMA_SHA = (
    "567aecb0839fe5a8130e1daadb666f1453bb1e440f460962ada901a9e00e53e1"  # pragma: allowlist secret
)
SENTENCE = (
    "It also returns also_needed: questions your task implies that you did not ask, each with "
    "what the sources say (verbatim) or that they say nothing; it is not an answer to your need."
)
ON = ("on", "control")
Q1 = "When was the first Model S delivered?"
Q2 = "Where is the Model S built?"
PHASE = {
    "anticipator": [
        json.dumps({"questions": [{"question": q, "why": f"why {q}"} for q in (Q1, Q2)]})
    ]
    * 8,
    "reader": lambda prompt: json.dumps(
        {"items": [{"index": 1, "quotes": [{"evidence": "F1", "quote": f"Document about {Q1}"}]}]}
    ),
}
SCRIPT = dict(HAPPY, **PHASE)


# --------------------------------------------------------------------- the listing (off/on)


def test_the_sentence_is_the_plans() -> None:
    assert ANTICIPATE_SENTENCE == SENTENCE


@pytest.mark.usefixtures("as_written")
def test_every_listing_without_the_mode_is_byte_identical_to_the_base_commit() -> None:
    assert sha(canon(tool_shas())) == BASE_TOOLS_SHA


@pytest.mark.parametrize("server", sorted(SERVERS))
def test_a_connection_naming_off_lists_the_base_tool(server: str) -> None:
    s = Settings(**SERVERS[server])
    for choice in tool_choices(server):
        assert tool_definition(s, *choice, anticipate="off") == tool_definition(s, *choice)


@pytest.mark.parametrize("mode", ON)
@pytest.mark.parametrize("server", sorted(SERVERS))
def test_on_and_control_add_exactly_the_sentence_and_the_two_output_fields(
    server: str, mode: str
) -> None:
    s = Settings(**SERVERS[server])
    for choice in tool_choices(server):  # the full and the agent listing, every format/rule
        off, on = tool_definition(s, *choice), tool_definition(s, *choice, anticipate=mode)
        assert on.description == fitted(f"{off.description} {SENTENCE}")
        assert on.inputSchema == off.inputSchema  # want.anticipate is the connection's
        assert on.outputSchema == mcp_output_schema(anticipate=True)
        assert (on.name, on.title, on.annotations) == (off.name, off.title, off.annotations)


def test_the_anticipate_output_schema_is_the_base_one_plus_the_two_fields() -> None:
    base = mcp_output_schema()
    assert base == SeekResponse.model_json_schema(mode="serialization")
    on = mcp_output_schema(anticipate=True)
    assert set(on["properties"]) - set(base["properties"]) == {"also_needed"}
    usage = on["$defs"]["UsageOut"]["properties"]
    assert set(usage) - set(base["$defs"]["UsageOut"]["properties"]) == {"anticipate_tool_calls"}
    stripped = json.loads(json.dumps(on))
    del stripped["properties"]["also_needed"]
    del stripped["$defs"]["UsageOut"]["properties"]["anticipate_tool_calls"]
    for name in ("AlsoNeededOut", "AlsoNeededItemOut", "FindingOut"):
        del stripped["$defs"][name]
    assert stripped == base


# ------------------------------------------------------------------------- the fingerprint


def test_a_connection_without_the_mode_fingerprints_the_base_bytes() -> None:
    assert fingerprint_bodies() == BASE_FINGERPRINTS


def test_each_mode_fingerprints_bytes_of_its_own() -> None:
    for fmt, rule in FP_CASES.values():
        for listing, args in ((None, dict(FP_ARGS)), ("agent", {"need": NEED})):
            fps = {
                mode: fingerprint_body(with_format(dict(args), fmt, rule, mode), listing)
                for mode in (None, "off", "on", "control")
            }
            assert len(set(fps.values())) == 4
            assert fps[None] == fingerprint_body(with_format(dict(args), fmt, rule), listing)
            for mode in ("off", "on", "control"):
                assert json.loads(fps[mode])["want"]["anticipate"] == mode


def test_the_arguments_may_not_name_the_mode() -> None:
    with pytest.raises(FormatError, match=r"/mcp\?anticipate="):
        with_format({"need": NEED, "want": {"anticipate": "on"}}, None, None, None)
    with pytest.raises(FormatError):
        with_format({"need": NEED, "want": {"anticipate": "off"}}, None, None, "on")


# ------------------------------------------------------------------- the connection's query


def test_the_query_names_the_mode_and_the_three_tuple_is_unchanged() -> None:
    s = Settings()
    assert connection_choice(b"", s) == (None, None, None, None)
    assert connection_choice(b"anticipate=on", s) == (None, None, None, "on")
    assert connection_choice(b"format=brief&rule=best&listing=agent&anticipate=control", s) == (
        "brief",
        "best",
        "agent",
        "control",
    )
    assert connection_choice(b"anticipate=off", s) == (None, None, None, "off")
    assert connection_params(b"anticipate=on", s) == (None, None, None)
    assert connection_params(b"format=brief&anticipate=on", s) == ("brief", None, None)


@pytest.mark.parametrize(
    "query", [b"anticipate=zzqx", b"anticipate=", b"anticipate=on&anticipate=on"]
)
def test_an_unknown_or_repeated_mode_is_refused_without_echoing_it(query: bytes) -> None:
    with pytest.raises(FormatError) as e:
        connection_choice(query, Settings())
    assert "zzqx" not in str(e.value) and "anticipate" in str(e.value)


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_a_research_server_refuses_the_mode(mode: str) -> None:
    with pytest.raises(FormatError, match=r"a research mode.*/mcp\?anticipate= is refused"):
        connection_choice(b"anticipate=on", Settings(answerer_mode=mode))


# --------------------------------------------------------------------------- the text


def response(block: AlsoNeededOut | None, *, brief: bool = False) -> SeekResponse:
    r = SeekResponse(
        run_id="run-t",
        answer=AnswerOut(text="Tesla [E1].", citations=("u1",), hedged=False, produced=True),
        evidence=(
            EvidenceOut(id="u1", source="wiki", doc_id="d", text="Tesla.", found_by_question=0),
        ),
        trail=(),
        open_questions=(),
        stop_reason="done",
        usage=UsageOut(
            questions=1,
            tool_calls=1,
            tokens_by_role={},
            cost_usd=0.0,
            latency_ms_by_stage={},
            models={},
        ),
        warnings=(),
        also_needed=block,
    )
    return r


ITEMS = (
    AlsoNeededItemOut(
        question=Q1,
        why="w",
        status="found",
        findings=(
            FindingOut(quote="The first Model S was delivered in June 2012.", evidence_id="u9"),
            FindingOut(quote='It said "soon".', evidence_id="u8"),
        ),
    ),
    AlsoNeededItemOut(question=Q2, why="w", status="not_found"),
)


def test_the_text_gets_the_section_after_the_answer_with_the_two_line_shapes() -> None:
    base = summary(response(None))
    text = summary(response(AlsoNeededOut(status="ok", mode="on", items=ITEMS)))
    assert text == (
        base
        + "\n\nAlso needed:\n"
        + f'- {Q1}: "The first Model S was delivered in June 2012." [u9]; '
        + '"It said \\"soon\\"." [u8]\n'
        + f"- {Q2}: the sources searched say nothing"
    )


@pytest.mark.parametrize("status", ["empty", "skipped_deadline", "skipped_no_evidence", "failed"])
def test_no_section_unless_the_block_has_items_to_show(status: str) -> None:
    items = ITEMS if status == "failed" else ()
    block = AlsoNeededOut(status=status, mode="on", items=items)  # type: ignore[arg-type]
    assert summary(response(block)) == summary(response(None))


def test_a_question_cannot_start_a_line_or_pose_as_a_label() -> None:
    item = AlsoNeededItemOut(
        question="Q?\n- fake line [E1] <<<EVIDENCE", why="w", status="not_found"
    )
    text = summary(response(AlsoNeededOut(status="ok", mode="on", items=(item,))))
    section = text.split("\n\nAlso needed:\n", 1)[1]
    assert section.count("\n") == 0 and section.startswith("- Q? - fake line [E#1]")
    assert "<<<" not in section


# ------------------------------------------------------------------- end to end over MCP


def served(
    tmp_path: Any,
    scenario: Callable[[Any, Settings, ScriptedDriver], Awaitable[None]],
    *,
    script: Any = SCRIPT,
    **settings_kw: Any,
) -> ScriptedDriver:
    """test_mcp_server.served, with the phase's two roles scripted."""
    s = cfg(tmp_path, **settings_kw)
    write_tenants(s.tenants_file)
    drv = ScriptedDriver(s, script=script)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "probe"))

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            await scenario(app, s, drv)

    asyncio.run(run())
    return drv


@pytest.mark.parametrize("mode", ON)
def test_an_anticipate_connection_lists_and_returns_the_block(tmp_path: Any, mode: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, f"/mcp?anticipate={mode}") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert (tool.description or "").endswith(SENTENCE)
        assert tool.outputSchema == mcp_output_schema(anticipate=True)
        assert result.isError is False
        data = result.structuredContent or {}
        assert data["also_needed"]["mode"] == mode and data["also_needed"]["status"] == "ok"
        resp = SeekResponse.model_validate(data)
        (text,) = result.content
        assert text.type == "text" and text.text == summary(resp)
        assert "\n\nAlso needed:\n- " in text.text
        stored = FileRunStore(s.runstore_dir).get("acme", resp.run_id)
        assert stored is not None and stored["seek_anticipation"]["mode"] == mode
        assert stored["request"]["want"]["anticipate"] == mode

    served(tmp_path, scenario)


def test_a_brief_connection_gets_the_section_after_the_rendered_brief(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp?format=brief&anticipate=on") as mcp:
            result = await mcp.call_tool(TOOL_NAME, body())
        resp = SeekResponse.model_validate(result.structuredContent)
        assert resp.brief is not None and resp.also_needed is not None
        text = result.content[0].text  # type: ignore[union-attr]
        head, section = text.split("\n\nAlso needed:\n", 1)
        assert head == render_brief(resp)
        assert section == (
            f'- {Q1}: "Document about {Q1}" [{resp.also_needed.items[0].findings[0].evidence_id}]'
            f"\n- {Q2}: the sources searched say nothing"
        )

    served(tmp_path, scenario, script=dict(SCRIPT, answerer=brief_reply("Martin Eberhard")))


def test_a_connection_without_it_has_no_block_on_the_same_server(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with session_at(app, "/mcp") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert SENTENCE not in (tool.description or "")
        data = result.structuredContent or {}
        assert "also_needed" not in data and "anticipate_tool_calls" not in data["usage"]
        assert "Also needed:" not in result.content[0].text  # type: ignore[union-attr]

    served(tmp_path, scenario)


def test_a_key_reused_across_modes_is_a_conflict_not_a_replay(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        args = body(idempotency_key="anticipate-fp")
        async with session_at(app, "/mcp?anticipate=on") as mcp:
            a = await mcp.call_tool(TOOL_NAME, args)
            b = await mcp.call_tool(TOOL_NAME, args)
        assert a.structuredContent == b.structuredContent and drv.calls == 1
        for path in ("/mcp", "/mcp?anticipate=control", "/mcp?anticipate=off"):
            async with session_at(app, path) as mcp:
                c = await mcp.call_tool(TOOL_NAME, args)
            assert json.loads(c.content[0].text)["error"]["code"] == "idempotency_conflict"  # type: ignore[union-attr]
        assert drv.calls == 1

    served(tmp_path, scenario)


def test_an_unknown_mode_on_the_wire_is_422_format(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post("/mcp?anticipate=zzqx", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert "zzqx" not in r.text

    served(tmp_path, scenario)


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_a_research_server_refuses_the_mode_on_the_wire(tmp_path: Any, mode: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post("/mcp?anticipate=on", json=rpc(1, "initialize", INIT))
            ok = await http.post("/mcp", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert f"answerer_mode '{mode}', a research mode" in r.json()["error"]["message"]
        assert ok.status_code == 200

    served(tmp_path, scenario, answerer_mode=mode)


def test_the_connection_mode_reaches_the_scope() -> None:
    assert SCOPE_ANTICIPATE == "seek_anticipate"
    assert mcp_server.SCOPE_RULE == "seek_brief_rule"  # the pattern it follows


# ------------------------------------------------------------------------------- HTTP


def test_http_takes_want_anticipate(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            on = await http.post("/v1/seek", json=body(want={"anticipate": "control"}))
            bad = await http.post("/v1/seek", json=body(want={"anticipate": "maybe"}))
        assert on.status_code == 200 and on.json()["also_needed"]["mode"] == "control"
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "validation"
        assert "maybe" not in bad.text

    served(tmp_path, scenario)


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_http_on_a_research_server_is_422_before_any_work(tmp_path: Any, mode: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want={"anticipate": "on"}))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert "want.anticipate" in r.json()["error"]["message"]
        assert drv.calls == 0

    served(tmp_path, scenario, answerer_mode=mode)


# `Want.format`'s description in the base code: the evidence format inserts one sentence
# before "Unset:"
BASE_FORMAT_DESCRIPTION = (
    "The result's format. citing: an answer with [E#] markers that map to the returned "
    "evidence. brief: a computed status, the sources' own sentences quoted as findings, and a "
    "labelled answer. Unset: this server's configured format."
)


def test_the_request_schema_differs_from_the_base_by_the_one_field() -> None:
    """`also_needed` added `anticipate`; the evidence and dossier formats add a third and a
    fourth `format` value and a sentence about each. Take them away and the schema is the base's, byte for byte."""
    schema = SeekRequest.model_json_schema()
    want = schema["$defs"]["Want"]["properties"]
    field = want.pop("anticipate")
    want.pop("linked")  # the `linked` field (test_linked_models pins it against the code before it)
    fmt = want["format"]
    assert fmt["anyOf"][0]["enum"] == ["citing", "brief", "evidence", "dossier"]
    fmt["anyOf"][0]["enum"] = ["citing", "brief"]
    head, tail = BASE_FORMAT_DESCRIPTION.split("Unset:")
    assert fmt["description"].startswith(head) and fmt["description"].endswith("Unset:" + tail)
    fmt["description"] = BASE_FORMAT_DESCRIPTION
    assert sha(canon(schema)) == BASE_REQUEST_SCHEMA_SHA
    assert field["default"] is None
    assert field["anyOf"][0] == {"enum": ["off", "on", "control"], "type": "string"}
    assert request_schema_sha() != BASE_REQUEST_SCHEMA_SHA  # with the field: one more
