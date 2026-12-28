"""The phase (`linked.run_linked`) over a real `Resolver`, fake sources and a fake
clock; no model anywhere (docs/SEEK_LINKED.md: "Resolution", "Volume", "Deadline").

What the driver does with the result (the response, the record, the gate) is
test_linked_driver.py's.
"""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from tests.seek._linked_fixtures import CUTOFF, Doc, World, catalog_behaviour, failing, units_for

from pinq_service import linked as lk
from pinq_service.models import LinkedOut
from pinq_service.settings import Settings
from pinq_service.sources.base import ToolSpec, search_spec

TRAVEL = Doc(
    "pol-1",
    "Travel Policy",
    "Hotel claims are subject to the conditions in Export Control Procedure. Receipts are required.",
)
EXPORT = Doc(
    "exp-1",
    "Export Control Procedure",
    "Exports of controlled goods need a licence from Customs. Applications are filed within ten days.",
)
CUSTOMS = Doc("cus-1", "Customs Handling Policy", "Customs forms must be signed by two clerks.")
RETENTION = Doc("ret-1", "Data Retention Standard", "Records are kept for seven years.")
VENDOR = Doc("ven-1", "Vendor Onboarding Guide", "Vendors submit a form before any work begins.")
SAFETY = Doc("saf-1", "Safety Training Manual", "Every employee completes safety training yearly.")
CATALOG = [TRAVEL, EXPORT, CUSTOMS, RETENTION, VENDOR, SAFETY]

MANY = Doc(
    "many-1",
    "Claims Handbook",
    "Claims are subject to the conditions in Export Control Procedure. Also see Customs Handling "
    "Policy. In accordance with Data Retention Standard. Described in Vendor Onboarding Guide, "
    "refer to Safety Training Manual.",
)


def run(
    evidence_docs: list[Doc],
    catalog: list[Doc] | None = None,
    *,
    evidence: Any = None,
    world: World | None = None,
    settings: Settings | None = None,
    search: bool = True,
    why_not: str = "",
    **cfg: Any,
) -> tuple[lk.LinkedResult, World]:
    w = world or World(catalog if catalog is not None else CATALOG)
    res = lk.run_linked(
        evidence=units_for(evidence_docs) if evidence is None else evidence,
        resolver=w.resolver,
        settings=settings or Settings(**cfg),
        clock=w.clock,
        search_until=CUTOFF,
        search=search,
        why_not=why_not,
    )
    return res, w


# --------------------------------------------------------------------------- the link


def test_a_named_document_is_found_and_quoted_word_for_word() -> None:
    res, w = run([TRAVEL])
    b = res.block
    assert isinstance(b, LinkedOut) and b.version == "linked-v1" and b.status == "ok"
    assert (b.found, b.shown, b.cut, b.self_references, b.ignored) == (1, 1, 0, 0, 0)
    (link,) = b.links
    assert (link.status, link.resolved, link.reason) == ("found", True, "")
    assert (link.target_doc_id, link.target_title) == ("exp-1", "Export Control Procedure")
    assert link.quote == EXPORT.text and link.quote_cut is False
    assert link.cue == "subject to the conditions in Export Control Procedure"
    assert (link.kind, link.target) == ("subject_to", "Export Control Procedure")
    (u,) = units_for([TRAVEL])
    a, c = (int(x) for x in link.cue_span.split(":"))
    assert u.text[a:c] == link.cue
    assert (link.source_doc_id, link.source_evidence_id) == ("pol-1", u.uid)
    assert link.target_uri == "https://d/exp-1"
    assert b.chars == len(link.cue) + len(link.target_title) + len(link.quote)
    # one lookup, with the designator as the query and linked_k as its depth
    assert res.tool_calls == 1 and len(w.calls) == 1
    assert w.calls[0].arguments == {"query": "Export Control Procedure", "k": 10}


def test_the_lookups_are_kept_apart_in_a_trail_slice() -> None:
    w = World(CATALOG)
    w.resolver.search("an earlier question", 3)  # the run's own question
    res, _ = run([TRAVEL], world=w)
    assert [t.index for t in res.trail] == [1]
    assert [t.question for t in res.trail] == ["Export Control Procedure"]
    assert w.resolver.trail_len == 2  # one more than the run's own


def test_a_reference_to_a_document_the_sources_do_not_hold_says_so() -> None:
    lost = Doc("pol-2", "Leave Policy", "Leave is available. See Nonexistent Handbook Policy now.")
    res, _ = run([lost])
    b = res.block
    assert b.status == "ok" and (b.found, b.shown) == (1, 1)
    (link,) = b.links
    assert (link.status, link.resolved) == ("not_found", False)
    assert "no document with that exact title or id" in link.reason and "top 10" in link.reason
    assert link.quote == "" and link.target_doc_id is None and link.target_evidence_id is None
    assert link.target == "Nonexistent Handbook Policy"


def test_a_closing_quote_after_the_designator_is_not_printed_but_is_kept_in_the_block() -> None:
    """The frozen grammar ends a run at `, ; : . ! ? )` only, so `see Export Control Procedure"`
    names `Export Control Procedure"` as written; resolution compares the normal form (the quote
    stripped), so it is found; and when it is not, the printed line does not carry the quote."""
    from pinq_service.brief_render import render_linked

    note = Doc("q-1", "Margin Note", 'He wrote "see Export Control Procedure" in the margin.')
    found, _ = run([note])
    (hit,) = found.block.links
    assert (hit.status, hit.target) == ("found", 'Export Control Procedure"')
    assert hit.target_title == "Export Control Procedure"

    missing, _ = run([note], catalog=[note])
    (miss,) = missing.block.links
    assert (miss.status, miss.target) == ("not_found", 'Export Control Procedure"')
    text = render_linked(missing.block)
    assert text is not None
    assert '-> "Export Control Procedure": not found:' in text


def test_two_documents_with_one_title_are_ambiguous_and_nothing_is_quoted() -> None:
    twin = Doc("exp-2", "Export Control Procedure", "A different text under the same title.")
    res, _ = run([TRAVEL], [TRAVEL, EXPORT, twin])
    (link,) = res.block.links
    assert (link.status, link.resolved) == ("ambiguous", False)
    assert link.candidates == ("exp-1", "exp-2") and link.quote == ""
    assert link.target_doc_id is None and "2 documents" in link.reason


def test_a_document_that_names_itself_is_not_a_link() -> None:
    me = Doc(
        "rem-1",
        "Remote Work Policy",
        "This is the Remote Work Policy. Details: see Remote Work Policy for updates.",
    )
    res, w = run([me], [me, EXPORT])
    b = res.block
    assert b.links == () and (b.found, b.shown, b.self_references, b.cut) == (1, 0, 1, 0)
    assert "self-reference" in b.note and b.status == "ok"
    assert len(w.calls) == 1  # it had to look to know


def test_a_second_document_naming_the_first_is_a_link_even_if_the_first_names_itself() -> None:
    me = Doc("rem-1", "Remote Work Policy", "See Remote Work Policy for updates.")
    other = Doc("oth-1", "Other Policy", "Pay is subject to the conditions in Remote Work Policy.")
    res, _ = run([me, other], [me, other, EXPORT])
    b = res.block
    assert (b.found, b.shown, b.self_references) == (1, 1, 0)
    (link,) = b.links
    assert link.source_doc_id == "oth-1" and link.status == "already_read"


def test_a_cycle_is_followed_once_and_never_scanned_further() -> None:
    back = Doc(
        "exp-1",
        "Export Control Procedure",
        "Exports need a licence, subject to the conditions in Travel Policy.",
    )
    res, w = run([TRAVEL], [TRAVEL, back])
    (link,) = res.block.links
    assert link.status == "found" and link.target_doc_id == "exp-1"
    assert "Travel Policy" in link.quote  # the target's own text may name the first document
    assert res.block.found == 1 and res.tool_calls == 1 and len(w.calls) == 1


def test_two_evidence_documents_naming_each_other_are_two_links_and_no_loop() -> None:
    back = Doc(
        "exp-1",
        "Export Control Procedure",
        "Exports need a licence, subject to the conditions in Travel Policy.",
    )
    res, w = run([TRAVEL, back], [TRAVEL, back])
    b = res.block
    assert (b.found, b.shown) == (2, 2) and len(w.calls) == 2
    assert {ln.status for ln in b.links} == {"already_read"}
    assert {(ln.source_doc_id, ln.target_doc_id) for ln in b.links} == {
        ("pol-1", "exp-1"),
        ("exp-1", "pol-1"),
    }


def test_an_evidence_document_that_is_a_target_is_named_not_repeated() -> None:
    res, _ = run([TRAVEL, EXPORT])
    (link,) = res.block.links
    assert (link.status, link.resolved, link.quote) == ("already_read", True, "")
    (held,) = (u for u in units_for([EXPORT]))
    assert link.target_evidence_id == held.uid and link.target_doc_id == "exp-1"
    assert res.block.chars == len(link.cue) + len(link.target_title)


def test_the_same_target_named_twice_is_one_link() -> None:
    twice = Doc(
        "tw-1",
        "Twice Policy",
        "See Export Control Procedure. Pay is subject to the conditions in Export Control Procedure.",
    )
    res, w = run([twice], [twice, EXPORT])
    b = res.block
    assert (b.found, b.shown) == (1, 1) and len(w.calls) == 1
    assert b.links[0].kind == "subject_to"  # the strongest cue is the one shown


def test_a_non_ascii_title_resolves() -> None:
    reg = Doc("reg-1", "Règlement Général", "Le règlement s'applique à tous les employés.")
    src = Doc("src-1", "Note", "Voir aussi see “Règlement Général” pour les détails.")
    res, _ = run([src], [src, reg])
    (link,) = res.block.links
    assert (link.status, link.target_doc_id, link.quote) == ("found", "reg-1", reg.text)


def test_a_document_id_resolves_before_a_title() -> None:
    by_id = Doc("POL-104", "Retention Rules", "Retention rules for POL-104 records.")
    src = Doc("src-1", "Memo", "For details refer to POL-104 before filing.")
    res, _ = run([src], [src, by_id])
    (link,) = res.block.links
    assert (link.status, link.target_doc_id) == ("found", "POL-104")


def test_the_quote_is_a_prefix_of_the_targets_text_and_is_cut_with_a_note() -> None:
    long_text = "Exports need a licence. " + "Applications are filed with Customs. " * 40
    res, _ = run([TRAVEL], [TRAVEL, Doc("exp-1", "Export Control Procedure", long_text)])
    (link,) = res.block.links
    assert link.quote_cut is True and len(link.quote) <= 600
    assert long_text.startswith(link.quote) and long_text[len(link.quote)] == " "
    assert "shortened" in res.block.note


# --------------------------------------------------------------------------------- volume


def test_the_link_cap_holds_and_the_rest_is_counted_and_said() -> None:
    res, w = run([MANY])
    b = res.block
    assert (b.max_links, b.shown, b.found, b.cut) == (3, 3, 5, 2)
    # rank: strength, then position: subject_to (3), accordance (2), then the first pointer
    assert [ln.target for ln in b.links] == [
        "Export Control Procedure",
        "Data Retention Standard",
        "Customs Handling Policy",
    ]
    assert "showing 3 of 5 references found" in b.note and "2 not shown" in b.note
    assert "link cap 3" in b.note
    assert b.found == b.shown + b.self_references + b.cut
    assert len(w.calls) == 3 == res.tool_calls  # the cut ones were never looked up


def test_the_character_cap_holds_and_is_said() -> None:
    res, _ = run([MANY], linked_max_links=5, linked_max_chars=250, linked_quote_chars=200)
    b = res.block
    assert b.chars <= 250 == b.max_chars and b.cut >= 1
    assert b.found == b.shown + b.self_references + b.cut
    assert "character cap 250" in b.note and f"showing {b.shown} of {b.found}" in b.note
    for link in b.links:
        assert len(link.quote) <= 200


def test_a_link_that_cannot_keep_a_useful_quote_is_cut_not_squeezed() -> None:
    res, _ = run([MANY], linked_max_links=5, linked_max_chars=250, linked_quote_chars=200)
    for link in res.block.links:
        if link.status == "found":
            assert len(link.quote) >= lk.CUES_V1["limits"]["min_quote_chars"] or not link.quote_cut


@pytest.mark.parametrize(
    ("links", "chars", "quote"),
    [(1, 200, 80), (2, 400, 120), (3, 2000, 600), (5, 500, 100), (10, 20_000, 1200), (4, 300, 80)],
)
def test_the_caps_hold_for_any_setting(links: int, chars: int, quote: int) -> None:
    res, _ = run(
        [MANY],
        linked_max_links=links,
        linked_max_chars=chars,
        linked_quote_chars=quote,
    )
    b = res.block
    assert len(b.links) == b.shown <= links == b.max_links
    assert b.chars <= chars == b.max_chars
    assert sum(len(ln.cue) + len(ln.target_title) + len(ln.quote) for ln in b.links) == b.chars
    assert all(len(ln.quote) <= quote for ln in b.links)
    assert b.found == b.shown + b.self_references + b.cut
    if b.cut or any(ln.quote_cut for ln in b.links):
        assert b.note  # never cut silently


def test_a_cap_is_the_operators_not_the_requests() -> None:
    from pinq_service.models import SeekRequest, Want

    assert not {"max_links", "max_chars", "quote_chars"} & set(Want.model_fields)
    assert not {"max_links", "max_chars"} & set(SeekRequest.model_fields)
    assert {"max_links", "max_chars"} <= set(LinkedOut.model_fields)  # reported, not settable


def test_no_reference_is_an_explicit_empty_block() -> None:
    nothing = Doc("n-1", "Plain", "Nothing here names any other document at all.")
    res, w = run([nothing])
    b = res.block
    assert b.status == "ok" and (b.found, b.shown, b.cut, b.self_references) == (0, 0, 0, 0)
    assert b.links == () and b.note == "" and b.chars == 0
    assert res.tool_calls == 0 and w.calls == [] and w.resolver.trail_len == 0


def test_locators_are_counted_as_ignored_not_looked_up() -> None:
    doc = Doc("n-2", "Plain", "See Table 3 for the numbers and see Annex B as well.")
    res, w = run([doc])
    b = res.block
    assert (b.found, b.shown, b.ignored) == (0, 0, 2) and w.calls == []


def test_a_scan_that_hit_its_limit_says_so() -> None:
    from tests.seek.test_linked_extract import unit

    long = unit("filler words here " * 2000 + " see Export Control Procedure.")  # 36,000 chars
    res, w = run([], evidence=[long])
    b = res.block
    assert b.scan_truncated is True and "scan" in b.note and "more references" in b.note
    assert (b.found, b.shown, b.status) == (0, 0, "ok") and w.calls == []  # the late cue is unseen


# -------------------------------------------------------------------------------- the deadline


def test_without_the_time_to_look_it_still_returns_what_the_evidence_names() -> None:
    res, w = run([MANY], search=False, why_not="3.0 s were left, under linked_min_s (8 s)")
    b = res.block
    assert b.status == "partial" and b.found == 5 and b.shown == 3
    assert {ln.status for ln in b.links} == {"not_searched"}
    assert {ln.reason for ln in b.links} == {"the deadline came first"}
    assert all(not ln.resolved and ln.quote == "" for ln in b.links)
    assert "3.0 s were left, under linked_min_s (8 s)" in b.note
    assert res.tool_calls == 0 and w.calls == [] and w.resolver.trail_len == 0
    assert b.links[0].cue.startswith("subject to the conditions in")


def test_a_lookup_past_the_cutoff_is_not_sent_and_the_rest_are_said_not_searched() -> None:
    w = World(CATALOG)

    def tick(call: Any) -> None:
        w.now[0] = CUTOFF + 1.0  # the first lookup takes the clock past the cutoff

    w.srcs["wiki"].behaviour = catalog_behaviour(CATALOG, tick)
    res, _ = run([MANY], world=w)
    b = res.block
    assert b.status == "partial" and res.tool_calls == 1
    assert [ln.status for ln in b.links] == ["found", "not_searched", "not_searched"]
    assert b.links[1].reason == "the deadline came first" and b.links[1].resolved is False
    assert "2 not searched (the deadline came first)" in b.note


def test_a_clock_already_past_the_cutoff_sends_nothing() -> None:
    w = World(CATALOG)
    w.now[0] = CUTOFF
    res, _ = run([TRAVEL], world=w)
    (link,) = res.block.links
    assert link.status == "not_searched" and res.tool_calls == 0 and w.calls == []


def test_a_source_that_fails_is_not_found_nothing_it_is_not_searched() -> None:
    w = World(CATALOG, behaviour=failing)
    res, _ = run([TRAVEL], world=w)
    b = res.block
    (link,) = b.links
    assert (link.status, link.reason) == ("not_searched", "no source call succeeded")
    assert b.status == "partial" and res.tool_calls == 1


def test_no_search_tool_means_nothing_is_looked_up() -> None:
    generic = ToolSpec(
        source="mcp",
        name="fetch",
        description="d",
        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        kind="generic",
        query_arg=None,
        read_only=True,
    )
    w = World(CATALOG, tools=[generic], sources=("mcp",))
    res, _ = run([TRAVEL], world=w)
    (link,) = res.block.links
    assert (link.status, link.reason) == ("not_searched", "no source offers a search tool")
    assert res.tool_calls == 0 and res.block.status == "partial"


def test_the_search_cap_bounds_the_lookups() -> None:
    names = (
        "Alpha Beta Gamma Delta Epsilon Zeta Theta Iota Kappa Lambda Omega Sigma Omicron".split()
    )
    docs = [
        Doc(f"c-{n}", f"{n} Charter", f"This is the {n} Charter. See {n} Charter for updates.")
        for n in names
    ]
    res, w = run(docs, docs)
    b = res.block
    assert b.found == 13 and b.self_references == 12 and b.shown == 0 and b.cut == 1
    assert res.tool_calls == 12 == lk.CUES_V1["limits"]["search_cap"] == len(w.calls)
    assert "search cap 12" in b.note and b.status == "partial"


# ------------------------------------------------------------------------ no model, no router


def test_the_router_is_never_asked() -> None:
    asked: list[str] = []

    class Router:
        max_calls = 1

        def propose(self, question: str, need: str, tools: Any, *, forbidden_text: str = ""):  # type: ignore[no-untyped-def]
            asked.append(question)
            return [], 0

    generic = ToolSpec(
        source="mcp",
        name="fetch",
        description="d",
        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        kind="generic",
        query_arg=None,
        read_only=True,
    )
    tools = [search_spec("wiki", "fake"), generic]
    w = World(CATALOG, tools=tools, sources=("wiki", "mcp"), router=Router())
    res, _ = run([TRAVEL], world=w)
    assert res.block.links[0].status == "found" and asked == []
    w.resolver.search("a question", 3)  # the control: the same resolver does route a search
    assert asked == ["a question"]


def test_a_spent_tool_budget_does_not_stop_the_lookups() -> None:
    w = World(CATALOG, max_tool_calls=0)
    assert w.resolver.tool_budget_exhausted
    res, _ = run([TRAVEL], world=w)
    assert res.block.links[0].status == "found" and res.tool_calls == 1


# --------------------------------------------------------------------------- determinism


def test_the_block_is_a_function_of_the_evidence_not_of_its_order() -> None:
    docs = [MANY, TRAVEL, Doc("x-1", "Other Note", "See Customs Handling Policy again.")]
    blocks = []
    for seed in range(4):
        order = list(docs)
        random.Random(seed).shuffle(order)
        res, _ = run(order)
        blocks.append(res.block)
    assert all(b == blocks[0] for b in blocks)
    again, _ = run(docs)
    assert again.block == blocks[0]


# ---------------------------------------------------------------------------- the record


def test_the_record_has_counts_ids_and_the_trail_and_no_quote_text() -> None:
    res, _ = run([TRAVEL])
    rec = res.record()
    assert rec["version"] == "linked-v1" and rec["cues_sha"] == lk.CUES_SHA
    assert (rec["status"], rec["found"], rec["shown"], rec["cut"]) == ("ok", 1, 1, 0)
    assert rec["tool_calls"] == 1 and rec["trail"][0]["question"] == "Export Control Procedure"
    (link,) = rec["links"]
    assert (link["status"], link["target_doc_id"], link["source_doc_id"]) == (
        "found",
        "exp-1",
        "pol-1",
    )
    assert EXPORT.text not in json.dumps(rec)
    json.dumps(rec)  # plain JSON
