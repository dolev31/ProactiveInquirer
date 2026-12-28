"""`linked` with the `evidence` result format (docs/SEEK_LINKED.md, "With the evidence
format"; docs/SEEK_EVIDENCE_FORMAT.md): the two opt-ins together.

Design decision: `linked` scans evidence and needs no
answer, so `want.linked` or `/mcp?linked=on` WITH `format=evidence` is allowed. What these
tests pin:

- the response gains the `linked` block and nothing else; its `retrieval` block, its digest
  (`evidence`), its trail and its usage are those of the same run without `linked`; no answer
  step runs and the phase calls no model;
- the SCAN reads the run's FULL pack, never the digest: with the digest cut to nothing, the
  cues found are those the default bound gives;
- what the caller was SHOWN decides `already_read`: in this format that is the digest, so a
  target the run read but the digest cut is quoted like any unread target, and a link whose
  cue sits in a cut passage says so (`source_shown` false); ordinary formats are unchanged;
- the MCP surface lists both blocks and renders both sections; the refusal of `anticipate` with
  the evidence format stays.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.seek._anticipate_base import HOSTED, NEED
from tests.seek._linked_fixtures import Doc
from tests.seek.test_answer_format import session_at
from tests.seek.test_anticipate_surfaces import SENTENCE as ANTICIPATE_SENTENCE
from tests.seek.test_api import AUTH, body
from tests.seek.test_linked_driver import CONTEXT, EXPORT, WARRANTY, run, without_linked
from tests.seek.test_linked_surfaces import SENTENCE, served
from tests.seek.test_mcp_server import HDRS, INIT, asgi_client_factory, rpc

from pinq_service.brief_render import render_evidence, render_linked
from pinq_service.mcp_server import (
    TOOL_NAME,
    connection_choice,
    connection_options,
    fingerprint_body,
    fitted,
    mcp_output_schema,
    summary,
    tool_definition,
    tool_description,
    with_format,
)
from pinq_service.models import FormatError, SeekRequest, SeekResponse
from pinq_service.settings import Settings

EVID: dict[str, Any] = {"format": "evidence"}
ROLES = {"inquirer", "drafter"}  # the evidence format has no answer step

# The same document as EXPORT, but its text is what the run's own questions find, so the run
# reads it: `linked` then names it `already_read` (it is in the pack).
READ = Doc(
    "exp-1",
    "Export Control Procedure",
    "Tesla is the company that makes the Model S. Exports of vehicles need a licence.",
)


def ids(r: SeekResponse) -> set[str]:
    return {e.id for e in r.evidence}


# ------------------------------------------------------------------------------ the run


def test_linked_with_the_evidence_format_adds_the_block_and_changes_nothing_else() -> None:
    off, _, _ = run(None, want=EVID)
    on, llm, _ = run("on", want=EVID)
    a, b = on.response, off.response
    assert b.retrieval is not None and "linked" not in b.model_dump(mode="json")
    assert without_linked(on) == b.model_dump(mode="json")  # frozen clock: every other byte
    assert a.retrieval == b.retrieval and a.evidence == b.evidence and a.trail == b.trail
    assert a.usage == b.usage and a.warnings == b.warnings and a.stop_reason == b.stop_reason
    assert a.answer == b.answer and a.answer.produced is False and a.answer.text == ""
    assert "answerer" not in a.usage.tokens_by_role and "answerer" not in a.usage.models
    assert set(llm.prompts) == ROLES  # no answer call, and the phase calls no model
    block = a.linked
    assert block is not None and block.status == "ok"
    (link,) = block.links
    assert (link.status, link.target_doc_id, link.quote) == ("found", "exp-1", EXPORT.text)
    assert (link.source_doc_id, block.tool_calls) == ("war-1", 1)
    assert link.source_shown is True and link.source_evidence_id in ids(a)  # the digest has it


def test_the_stored_record_of_such_a_run_gains_seek_linked_only() -> None:
    off, _, _ = run(None, want=EVID)
    on, _, _ = run("on", want=EVID)
    rec, rec_off = on.persistence_record(), off.persistence_record()
    assert set(rec) - set(rec_off) == {"seek_linked"} and set(rec_off) <= set(rec)
    for key in set(rec_off) - {"response"}:
        assert rec[key] == rec_off[key], key
    assert rec["seek_answer_format"] == "evidence" and rec["seek_linked"]["status"] == "ok"
    stored = dict(rec["response"])
    stored.pop("linked")
    assert stored == rec_off["response"]
    assert SeekResponse.model_validate(rec["response"]) == on.response


# ------------------------------------------------------------------- the pack, never the digest


def cues_of(block: Any) -> list[tuple[str, ...]]:
    """What the scan found, whatever the caller was shown: the cue, its place and its target."""
    return [
        (ln.kind, ln.cue, ln.target, ln.source_doc_id, ln.cue_span, ln.target_doc_id or "")
        for ln in block.links
    ]


def test_linked_scans_the_whole_pack_when_the_digest_returns_none_of_it() -> None:
    """`evidence_digest_chars` below one passage leaves the digest empty (docs/SEEK.md); the scan
    still finds what the default bound finds, so the scan did not read the digest. What differs
    is what the caller was shown: the cue sits in a passage the digest cut."""
    plain, _, _ = run("on", want=EVID)
    cut, _, _ = run("on", want=EVID, evidence_digest_chars=10)
    r = cut.response
    assert r.evidence == () and r.retrieval is not None
    assert r.retrieval.items_returned == 0 < r.retrieval.items_available
    assert plain.response.evidence != ()  # the default bound shows passages
    assert r.linked is not None and r.linked.found == 1
    assert cues_of(r.linked) == cues_of(plain.response.linked)
    (link,) = r.linked.links
    assert link.status == "found" and link.source_doc_id == "war-1"
    assert link.source_shown is False and link.source_evidence_id not in ids(r)
    (shown,) = plain.response.linked.links
    assert shown.source_shown is True and shown.source_evidence_id in ids(plain.response)
    # and the retrieval block is what it is without `linked` at the same bound
    off, _, _ = run(None, want=EVID, evidence_digest_chars=10)
    assert r.retrieval == off.response.retrieval and r.trail == off.response.trail


def test_a_target_in_the_pack_but_cut_from_the_digest_is_quoted_not_already_read() -> None:
    """`already_read` is about what the caller was shown. The evidence format shows the digest,
    so a target the run read but the digest cut is an unread target: it carries its quote."""
    cut, _, _ = run("on", docs=[WARRANTY, READ], want=EVID, evidence_digest_chars=10)
    r = cut.response
    assert r.evidence == () and r.retrieval is not None and r.retrieval.items_available >= 2
    assert r.linked is not None
    (link,) = r.linked.links
    assert (link.status, link.resolved, link.target_doc_id) == ("found", True, "exp-1")
    assert (link.quote, link.quote_cut) == (READ.text, False)  # verbatim, the whole passage
    assert link.target_evidence_id not in ids(r)  # a passage of the pack the caller was not shown
    assert link.source_shown is False
    assert "already" not in render_linked(r.linked)  # type: ignore[operator]


def test_a_target_the_digest_shows_is_already_read_and_not_quoted_again() -> None:
    shown, _, _ = run("on", docs=[WARRANTY, READ], want=EVID)
    r = shown.response
    assert r.linked is not None and READ.id in {e.doc_id for e in r.evidence}
    (link,) = r.linked.links
    assert (link.status, link.quote, link.target_doc_id) == ("already_read", "", "exp-1")
    assert link.target_evidence_id in ids(r) and link.source_shown is True
    assert "already in the evidence" in (render_linked(r.linked) or "")


def test_what_the_caller_was_shown_decides_it_at_every_digest_bound() -> None:
    """The scan is the pack's and does not move with the bound; each link's status and
    `source_shown` follow the digest the caller got, whatever its size."""
    sweep = {
        chars: run("on", docs=[WARRANTY, READ], want=EVID, evidence_digest_chars=chars)[0]
        for chars in (1, 10, 79, 80, 100, 130, 199, 6000, 60000)
    }
    scans = {chars: cues_of(o.response.linked) for chars, o in sweep.items()}
    assert len({json.dumps(c) for c in scans.values()}) == 1  # one scan, whatever the bound
    kinds = set()
    for o in sweep.values():
        r = o.response
        shown = ids(r)
        assert r.linked is not None
        for ln in r.linked.links:
            kinds.add((ln.status, ln.source_shown))
            assert ln.source_shown is (ln.source_evidence_id in shown)
            if ln.status == "already_read":
                assert ln.target_evidence_id in shown and ln.quote == ""
            else:
                assert ln.status == "found" and ln.target_evidence_id not in shown
                assert ln.quote == READ.text
    # the sweep crosses the digest's cut: both outcomes of both facts occur
    assert {("found", False), ("already_read", True)} <= kinds


def test_with_nothing_in_the_pack_the_block_says_so_and_the_digest_is_empty_too() -> None:
    on, _, _ = run("on", docs=[], want=EVID)
    r = on.response
    assert r.evidence == () and r.retrieval is not None and r.retrieval.items_available == 0
    assert r.linked is not None and r.linked.status == "skipped_no_evidence"


# ---------------------------------------------------------------------------------- refusals


def test_anticipate_is_still_refused_with_the_evidence_format_linked_or_not() -> None:
    for want in (
        {**EVID, "anticipate": "on"},
        {**EVID, "anticipate": "control"},
        {**EVID, "anticipate": "on", "linked": "on"},
    ):
        request = SeekRequest.model_validate({"need": NEED, "want": want, "sources": [HOSTED]})
        with pytest.raises(FormatError, match="want.anticipate is refused"):
            request.want.anticipate_mode(Settings())
    ok = SeekRequest.model_validate(
        {"need": NEED, "want": {**EVID, "anticipate": "off", "linked": "on"}, "sources": [HOSTED]}
    )
    assert ok.want.anticipate_mode(Settings()) == "off" and ok.want.linked_mode(Settings()) == "on"
    assert ok.want.answer_format(Settings()) == "evidence"


def test_the_evidence_formats_other_refusals_hold_with_linked() -> None:
    both = SeekRequest.model_validate(
        {
            "need": NEED,
            "want": {**EVID, "linked": "on", "include_evidence": False},
            "sources": [HOSTED],
        }
    )
    with pytest.raises(FormatError, match="include_evidence"):
        both.want.answer_format(Settings())
    rule = SeekRequest.model_validate(
        {"need": NEED, "want": {**EVID, "linked": "on", "brief_rule": "best"}}
    )
    with pytest.raises(FormatError, match="brief_rule"):
        rule.want.answer_format(Settings())


# ----------------------------------------------------------------------------------- MCP


def test_the_connection_names_both_and_the_older_tuples_are_unchanged() -> None:
    s = Settings()
    assert connection_options(b"format=evidence&linked=on", s) == (
        "evidence",
        None,
        None,
        None,
        "on",
    )
    assert connection_options(b"format=evidence&listing=agent&linked=on", s)[4] == "on"
    assert connection_options(b"format=evidence&anticipate=off&linked=on", s) == (
        "evidence",
        None,
        None,
        "off",
        "on",
    )
    assert connection_choice(b"format=evidence&linked=on", s) == ("evidence", None, None, None)
    for query in (b"format=evidence&anticipate=on", b"format=evidence&anticipate=on&linked=on"):
        with pytest.raises(FormatError, match="anticipate= is refused with format=evidence"):
            connection_options(query, s)
    with pytest.raises(FormatError, match="rule= is the brief"):
        connection_options(b"format=evidence&rule=best&linked=on", s)


def test_the_listing_has_the_evidence_description_the_sentence_and_both_blocks() -> None:
    s = Settings()
    both = tool_definition(s, "evidence", None, None, None, "on")
    assert both.description == fitted(f"{tool_description(s, 'evidence')} {SENTENCE}")
    assert both.outputSchema == mcp_output_schema(linked=True, retrieval=True)
    props = (both.outputSchema or {})["properties"]
    assert "linked" in props and "retrieval" in props and "also_needed" not in props
    # each alone is what it was: the evidence listing without linked is the other branch's
    plain = tool_definition(s, "evidence")
    assert plain.outputSchema == mcp_output_schema(retrieval=True)
    assert "linked" not in (plain.outputSchema or {})["properties"]
    assert plain == tool_definition(s, "evidence", None, None, None, None)
    assert plain == tool_definition(s, "evidence", None, None, None, "off")
    # the agent listing keeps its own shape
    agent = tool_definition(s, "evidence", None, "agent", None, "on")
    assert (agent.description or "").endswith(SENTENCE) and agent.outputSchema == both.outputSchema
    # also_needed with the evidence format is still not a listing
    with pytest.raises(ValueError, match="no also_needed"):
        tool_definition(s, "evidence", None, None, "on", "on")
    with pytest.raises(ValueError, match="no also_needed"):
        mcp_output_schema(anticipate=True, retrieval=True)
    assert ANTICIPATE_SENTENCE not in (both.description or "")


def test_the_fingerprint_carries_the_mode_only_when_the_connection_names_it() -> None:
    args = {"need": NEED, "context": CONTEXT}
    plain = fingerprint_body(with_format(dict(args), "evidence"), None)
    assert plain == fingerprint_body(with_format(dict(args), "evidence", None, None, None), None)
    on = fingerprint_body(with_format(dict(args), "evidence", None, None, "on"), None)
    assert on != plain
    assert json.loads(on)["want"] == {"format": "evidence", "linked": "on"}


def test_an_mcp_connection_with_both_returns_both_blocks_and_both_sections(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with session_at(app, "/mcp?format=evidence&linked=on") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert (tool.description or "").endswith(SENTENCE)
        assert tool.outputSchema == mcp_output_schema(linked=True, retrieval=True)
        assert result.isError is False
        data = result.structuredContent or {}
        resp = SeekResponse.model_validate(data)
        assert resp.retrieval is not None and resp.retrieval.answer == "not_requested"
        assert resp.answer.produced is False and resp.linked is not None
        assert data["linked"]["status"] == "ok" and "also_needed" not in data
        (link,) = resp.linked.links
        assert (link.status, link.target_doc_id) == ("found", "exp-1")
        text = result.content[0].text  # type: ignore[union-attr]
        assert text == summary(resp)
        assert text == f"{render_evidence(resp)}\n\n{render_linked(resp.linked)}"
        assert text.index("\nEvidence: ") < text.index("\n\nLinked:\n")

    served(tmp_path, scenario)


def test_the_same_connection_without_linked_is_the_evidence_connection_it_was(
    tmp_path: Any,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with session_at(app, "/mcp?format=evidence") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert tool.outputSchema == mcp_output_schema(retrieval=True)
        data = result.structuredContent or {}
        assert "retrieval" in data and "linked" not in data
        resp = SeekResponse.model_validate(data)
        assert result.content[0].text == render_evidence(resp)  # type: ignore[union-attr]

    served(tmp_path, scenario)


def test_the_connection_refuses_anticipate_with_the_evidence_format_on_the_wire(
    tmp_path: Any,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            bad = await http.post(
                "/mcp?format=evidence&anticipate=on&linked=on", json=rpc(1, "initialize", INIT)
            )
            ok = await http.post("/mcp?format=evidence&linked=on", json=rpc(1, "initialize", INIT))
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "format"
        assert "anticipate= is refused with format=evidence" in bad.json()["error"]["message"]
        assert ok.status_code == 200

    served(tmp_path, scenario)


# ----------------------------------------------------------------------------------- HTTP


def test_http_takes_both_and_still_refuses_anticipate(tmp_path: Any) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            ok = await http.post("/v1/seek", json=body(want={**EVID, "linked": "on"}))
            bare = await http.post("/v1/seek", json=body(want=EVID))
            bad = await http.post(
                "/v1/seek", json=body(want={**EVID, "anticipate": "on", "linked": "on"})
            )
        assert ok.status_code == 200
        data = ok.json()
        assert (
            data["retrieval"]["answer"] == "not_requested" and data["answer"]["produced"] is False
        )
        assert data["linked"]["links"][0]["status"] == "found"
        assert bare.status_code == 200 and "linked" not in bare.json()
        assert "retrieval" in bare.json()
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "format"
        assert "want.anticipate is refused" in bad.json()["error"]["message"]

    served(tmp_path, scenario)


def test_a_driver_built_over_the_same_catalog_gives_the_same_block_on_either_format() -> None:
    """The block of an evidence run is the block of the citing run over the same pack, bar the
    one field only the evidence format sets (`source_shown`: the default bound shows it all)."""
    citing, _, _ = run("on")
    evid, _, _ = run("on", want=EVID)
    a, b = citing.response.linked, evid.response.linked
    assert a is not None and b is not None
    assert all(ln.source_shown is None for ln in a.links)
    assert all(ln.source_shown is True for ln in b.links)
    plain = tuple(ln.model_copy(update={"source_shown": None}) for ln in b.links)
    assert a == b.model_copy(update={"links": plain})
    # the digest is a subset of the pack; here the default bound shows all of it
    assert ids(evid.response) == {e.id for e in citing.response.evidence}
