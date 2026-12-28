"""A document that the need's own passages name is looked up and read by the service itself. A model may miss the reference, fail, or
sort the document out; "subject to the conditions in <title>" is a condition of the answer all the same
(measured: the answer cited a passage that named its conditions, and the reader was told nothing of them)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.seek.test_dossier_run import DOCS, NEED, PLAIN, Run, searches
from tests.seek.test_dossier_screen import judges, keeps, prompts, shown_to
from tests.seek.test_dossier_screen import run as wide_run

from pinq_service import dossier as d
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult

QUIET = Settings(dossier_questioner="auto", dossier_max_questions=0)


def asked(r: Run) -> list[str]:
    return [t.question for t in r.r.trail]


@pytest.mark.usefixtures("auto_order")
def test_a_document_the_need_s_passages_name_is_looked_up_when_the_planner_does_not_ask() -> None:
    r = Run({d.PLANNER_ROLE: [searches()]}, settings=QUIET)
    assert r.r.dossier is not None and r.r.dossier.complete
    assert [c.doc_id for c in r.r.dossier.checks if c.verdict == "applies"] == ["monument", "fees"]
    assert asked(r)[-1] == "Fees Schedule"
    assert not [c for c in r.calls if c.arguments["query"] == "Fees Schedule" and c.arguments.get(APPLIES_ARG)]  # fmt: skip


@pytest.mark.parametrize("reply", [RuntimeError("down"), "not JSON"])
def test_it_is_looked_up_when_the_planner_fails_and_the_result_says_what_was_not_done(
    reply: Any,
) -> None:
    r = Run({d.PLANNER_ROLE: lambda p: _raise(reply)}, settings=QUIET)
    b = r.r.dossier
    assert b is not None and "fees" in [c.doc_id for c in b.checks]
    assert not b.complete and len(b.not_done) == 1
    assert b.not_done[0].startswith("only the documents that the passages name were searched for")


def _raise(reply: Any) -> str:
    if isinstance(reply, Exception):
        raise reply
    return reply


@pytest.mark.usefixtures("auto_order")
@pytest.mark.parametrize("theirs", ["Fees Schedule", '"Fees Schedule"', "the fees schedule"])
def test_a_name_the_planner_asks_for_too_is_searched_once(theirs: str) -> None:
    r = Run({d.PLANNER_ROLE: [searches(theirs, "excavator")]}, settings=QUIET)
    assert [q for q in asked(r) if "fees" in q.lower()] == ["Fees Schedule"]
    assert asked(r)[-1] == "excavator"


def test_without_follow_ups_only_the_names_are_looked_up() -> None:
    """The setting turns off the planner's call, not what code finds."""
    r = Run(settings=Settings(dossier_max_questions=0, dossier_follow_ups=0))
    assert d.PLANNER_ROLE not in r.roles and [q for q in asked(r) if "Fees" in q]


def test_how_many_are_looked_up_is_bounded_and_a_condition_comes_before_a_mention() -> None:
    names = [f"{w} Handbook" for w in ("Alder", "Birch", "Cedar", "Dogwood", "Elder")]
    text = " ".join(f"See the {n}." for n in names) + " This is subject to the Oak Tree Order."

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        items = (ResultItem(text=text, doc_id="dig", title="Digging"),)
        return ToolResult(call=call, items=items if call.arguments["query"] == NEED else ())

    r = Run({d.PLANNER_ROLE: [searches()]}, settings=QUIET, behaviour=behaviour)
    named = [t.question for t in r.r.trail if t.note == d.NOTE_FOLLOW_UP]
    assert named == ["Oak Tree Order", *names[: d.NAMED_SEARCHES - 1]]


def named_far_down(call: ToolCall, t: float) -> ToolResult:
    """The need finds DOCS["dig"], which names the Fees Schedule; that stands tenth for a sentence of the
    situation, behind nine passages about ponds, and no search by its name finds it."""
    q, items = str(call.arguments["query"]), []
    if q == NEED:
        items = [ResultItem(text=DOCS["dig"][1], doc_id="dig", title="Digging")]
    elif call.arguments.get(APPLIES_ARG):
        tag = "".join(c for c in q if c.isalnum())
        items = [ResultItem(text=f"Rule {tag}{i} about ponds.", doc_id=f"{tag}{i}", title="Ponds") for i in range(10)]  # fmt: skip
        if q.startswith("I live"):
            items[9] = ResultItem(text=DOCS["fees"][1], doc_id="fees", title="Fees Schedule")
    return ToolResult(call=call, items=tuple(items))


@pytest.mark.usefixtures("auto_order")
def test_a_passage_named_by_one_that_is_read_is_read_and_not_sorted() -> None:
    r = wide_run(keeps(), behaviour=named_far_down)
    b = r.r.dossier
    assert b is not None and [c.doc_id for c in b.checks] == ["fees"]
    assert "£85.20" not in "".join(prompts(r, d.SCREENER_ROLE))
    assert shown_to(r, d.ASSESSOR_ROLE) == [d.SCREEN_FIRST + 1]
    assert b.passages_screened == b.passages_found - d.SCREEN_FIRST - 1


def test_a_passage_named_only_by_one_of_lower_rank_is_sorted_like_the_others() -> None:
    """What nobody reads names nothing: else one stray passage would pull in the next."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        res = named_far_down(call, t)
        items = [i for i in res.items if i.doc_id != "dig"]
        if str(call.arguments["query"]).startswith("I live") and items:
            items[8] = ResultItem(text="See the Fees Schedule.", doc_id="stray", title="Stray")
        return ToolResult(call=call, items=tuple(items))

    r = wide_run(keeps(), behaviour=behaviour, assessor=judges)
    assert r.r.dossier is not None and r.r.dossier.checks == ()
    assert "£85.20" in "".join(prompts(r, d.SCREENER_ROLE))


def test_the_fixture_names_its_document_the_way_the_rule_reads() -> None:
    assert PLAIN["Fees Schedule"] == ("fees",) and "See the Fees Schedule." in DOCS["dig"][1]
    assert json.loads(searches())["searches"] == []
