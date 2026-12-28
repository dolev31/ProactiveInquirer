"""What an independent review of the dossier format found, one test per finding: each
failed before its fix. The fakes are those of test_dossier_run.py."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from pinq_seek_client import render as client_render
from tests.seek.test_dossier_run import (
    CONTEXT,
    DOCS,
    NEED,
    Clock,
    Run,
    _new_passage,
    boom,
    judge,
    library,
    searches,
    settling,
)
from tests.seek.test_driver import STOP, ask

import pinq_service.api  # noqa: F401 (before mcp_server, which it imports)
from pinq_service import dossier as d
from pinq_service import mcp_server
from pinq_service.brief_render import _line
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult, error_result

NO_QUESTIONS = Settings(dossier_questioner="auto", dossier_max_questions=0)


def one_doc(text: str, title: str = "Permits") -> Callable[[ToolCall, float], ToolResult]:
    def behaviour(call: ToolCall, t: float) -> ToolResult:
        found = call.arguments["query"] == NEED and not call.arguments.get(APPLIES_ARG)
        items = (ResultItem(text=text, doc_id="p", title=title),) if found else ()
        return ToolResult(call=call, items=items)

    return behaviour


def reply(**kw: Any) -> str:
    """An assessor's reply; it says "no" of E1 unless `passages` says something else of it."""
    base = {"passages": [], "no": ["E1"], "answer": "", "missing": [], "settled": True}
    return json.dumps(base | kw)


def entry(verdict: str, do: str, quote: str, passage: str = "E1") -> dict[str, str]:
    return {"passage": passage, "verdict": verdict, "do": do, "quote": quote}


# ------------------------------------------------------------- 1. a quote as the prompt shows it


@pytest.mark.parametrize(
    "text",
    [
        "An outbuilding with a floor area over 12 m² needs form B-77.",
        "If the trench is deeper than 1½ m, a shoring certificate is required.",
        "The limit for the river discharge is 5 mg/l of CO₂ and of nitrate.",
        "Colours of the group (E120) need a label that names the insect.",
    ],
)
def test_a_sentence_copied_from_the_prompt_is_a_quote_of_its_source(text: str) -> None:
    def assessor(prompt: str) -> str:
        m = re.search(r"<<<E1 n=\w+\n.*?\n(.*?)\nE1 n=\w+>>>", prompt, re.S)
        assert m is not None
        read = m.group(1)
        return reply(passages=[entry("applies", read, read)], answer=f"{read} [E1]")

    for answered in (True, False):

        def one(prompt: str, answered: bool = answered) -> str:
            got = json.loads(assessor(prompt))
            return json.dumps(got if answered else {**got, "answer": "Ask the warden [E1]."})

        run = Run({d.ASSESSOR_ROLE: one}, behaviour=one_doc(text), settings=NO_QUESTIONS)
        block = run.r.dossier
        assert block is not None and block.dropped_unquoted == 0 and block.settled
        assert block.unverified_values == ()
        if not answered:
            assert [c.quote for c in block.checks] == [text]
            assert block.checks[0].instruction


# ------------------------------------------------------------- 2. a search that did not finish


def _failing(which: Callable[[str, bool], bool]) -> Callable[[ToolCall, float], ToolResult]:
    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query, applies = str(call.arguments["query"]), bool(call.arguments.get(APPLIES_ARG))
        return error_result(call, "timeout") if which(query, applies) else library()(call, t)

    return behaviour


@pytest.mark.parametrize(
    ("which", "says"),
    [
        (lambda q, applies: q == NEED and not applies, "the request itself"),
        (lambda q, applies: applies, "the situation"),
        (lambda q, applies: q == "excavator", "a follow-up"),
    ],
)
def test_a_lookup_that_failed_is_named(which: Any, says: str) -> None:
    b = Run({d.ASSESSOR_ROLE: settling}, behaviour=_failing(which), settings=NO_QUESTIONS).r.dossier
    assert b is not None and not b.complete
    assert any(says in x and "timeout" in x for x in b.not_done)


def test_nothing_found_by_a_search_that_failed_is_not_said_to_be_missing() -> None:
    behaviour = _failing(lambda q, applies: not (applies and q.startswith("My neighbour")))
    r = Run(behaviour=behaviour, settings=NO_QUESTIONS).r
    assert r.dossier is not None and r.dossier.status == "no_evidence" and not r.dossier.complete
    first = mcp_server.summary(r).splitlines()[0]
    assert "does not show the information is missing" in first


def test_lookups_the_caller_s_limit_cut_are_named() -> None:
    b = Run({d.ASSESSOR_ROLE: settling}, limits={"max_tool_calls": 2}).r.dossier
    assert b is not None and not b.complete
    assert any("max_tool_calls" in x for x in b.not_done)


def test_a_lookup_that_an_earlier_one_already_made_is_not_a_failure() -> None:
    script = {d.PLANNER_ROLE: [searches(CONTEXT.split(". ")[0] + ".")], d.ASSESSOR_ROLE: settling}
    b = Run(script, settings=NO_QUESTIONS).r.dossier
    assert b is not None and b.complete


# ------------------------------------------------------------- 3. why the questions stopped


@pytest.mark.usefixtures("eight_questions")
@pytest.mark.parametrize(
    ("kw", "cause"),
    [
        ({"limits": {"max_cost_usd": 0.001}}, "max_cost_usd"),
        ({"limits": {"max_tool_calls": 2}}, "max_tool_calls"),
        ({"script": {"inquirer": boom}, "context": ""}, "failed"),
    ],
)
def test_why_no_question_was_asked(kw: dict[str, Any], cause: str) -> None:
    run = Run(kw.pop("script", None), **kw)
    b = run.r.dossier
    assert b is not None and not b.complete
    assert cause in b.not_done[-1] and "time" not in b.not_done[-1]


def test_a_questioner_that_chooses_to_stop_leaves_nothing_undone() -> None:
    b = Run({"inquirer": [STOP]}, context="").r.dossier
    assert b is not None and b.complete and not b.not_done


@pytest.mark.usefixtures("eight_questions")
def test_questions_cut_by_the_cost_limit_are_named() -> None:
    r = Run(limits={"max_cost_usd": 0.0035}).r
    assert r.stop_reason == "cost" and r.dossier is not None
    assert not r.dossier.complete and "max_cost_usd" in r.dossier.not_done[-1]


# ------------------------------------------------------------- 4. what is a repeat of the answer


def _two(second: str) -> Callable[[ToolCall, float], ToolResult]:
    def behaviour(call: ToolCall, t: float) -> ToolResult:
        if call.arguments["query"] != NEED or call.arguments.get(APPLIES_ARG):
            return ToolResult(call=call, items=())
        first = "File form D-10 at least 28 days before you dig."
        return ToolResult(
            call=call,
            items=(
                ResultItem(text=first, doc_id="a", title="Digging"),
                ResultItem(text=second, doc_id="b", title="Neighbours"),
            ),
        )

    return behaviour


@pytest.mark.parametrize(
    ("verdict", "second", "answer"),
    [
        (
            "applies",
            "Written notice must be served on every adjoining owner 28 days before excavation.",
            "File form D-10 at least 28 days before you dig [E1].",
        ),
        (
            "answers",
            "The warden must also sign the application.",
            "File form D-10 at least 28 days before you dig [E1].",
        ),
        ("answers", "The warden must also sign the application.", ""),
    ],
)
def test_a_check_of_a_passage_the_answer_does_not_cite_is_no_repeat(
    verdict: str, second: str, answer: str
) -> None:
    said = reply(passages=[entry(verdict, second, second, "E2")], answer=answer)
    script = {d.ASSESSOR_ROLE: lambda p: said, d.PLANNER_ROLE: searches}
    b = Run(script, behaviour=_two(second), settings=Settings(dossier_max_questions=0)).r.dossier
    assert b is not None
    assert [c.quote for c in b.checks] == [second] and b.dropped_repeated == 0


# ------------------------------------------------------------- 5. the MCP text's answer line


@pytest.mark.parametrize("line", [_line, client_render._line])
def test_a_power_and_a_fraction_keep_their_value_on_the_answer_line(line: Any) -> None:
    got = line("Shore below 1½ m; load at most 10² kN; leak rate 10⁻⁶ [E1].")
    assert got == "Shore below 1+1/2 m; load at most 10^2 kN; leak rate 10^-6 [E1]."


# ------------------------------------------------------------- 6. a hostile title


def test_a_very_long_title_does_not_stall_the_run() -> None:
    t0 = time.perf_counter()
    units = [
        d.EvidenceUnit(
            uid="u", corpus_id="c", doc_id="x", span=(0, 1), text="t", title="a" * 60_000
        )
    ]
    d.references(units)
    assert time.perf_counter() - t0 < 1.0


# ------------------------------------------------------------- 7. a quote only partly there


def test_an_instruction_whose_quote_is_partly_made_up_is_not_returned() -> None:
    made_up = entry(
        "applies",
        "Get the abbot's written approval before you dig.",
        "Written approval of the abbot is mandatory. See the Fees Schedule.",
    )
    said = reply(passages=[made_up], answer="File form D-10 [E1].")
    script = {d.ASSESSOR_ROLE: lambda p: said, d.PLANNER_ROLE: searches}
    b = Run(script, settings=Settings(dossier_max_questions=0)).r.dossier
    assert b is not None
    assert [(c.instruction, c.quote) for c in b.checks] == [("", "See the Fees Schedule.")]


# ------------------------------------------------------------- 8. a long sentence keeps its head


def test_a_cut_sentence_keeps_its_beginning_and_shows_the_cut() -> None:
    bodies = ", ".join(f"the council of district number {i} acting by its clerk" for i in range(14))
    raw = (
        f"It is not permitted, except with the consent of the harbour board and of {bodies}, to "
        "use a mechanical excavator within fifty metres of the sea wall."
    )
    asked = "to use a mechanical excavator within fifty metres of the sea wall"
    got = d.quote_in(asked, raw)
    assert got is not None and got.startswith("It is not permitted") and asked in got
    assert "…" in got and len(got) <= d.QUOTE_MAX_CHARS


# ------------------------------------------------------------- 9. a code that was altered


@pytest.mark.parametrize(
    ("passage", "value", "holds"),
    [
        ("File form HR-204 first.", "r-204", False),
        ("Use form AD-10.", "d-10", False),
        ("Within 5 months of the event.", "5m", False),
        ("Rule 4.2.1 applies.", "2.1", False),
        ("Rule 4.2.1 applies.", "4.2", False),
        ("The code is X1.5 here.", "1.5", False),
        ("Use part HR-204-B.", "hr-204", False),
        # written another way, and the same
        ("a 14-day notice", "14", True),
        ("a fee of EUR85.20", "85.20", True),
        ("a load of 12kg", "12", True),
        ("a load of 12 kg", "12kg", True),
        ("a fence of 12m, no more", "12", True),
        ("form J - 5900 - 41", "j-5900-41", True),
        ("(see HR-204).", "hr-204", True),
    ],
)
def test_a_value_is_held_by_the_whole_code_only(passage: str, value: str, holds: bool) -> None:
    assert d.Holds(passage)(value) is holds


# ------------------------------------------------------------- 10. the cost limit


def _always_new(call: ToolCall, t: float) -> ToolResult:
    q = str(call.arguments["query"])
    return ToolResult(call=call, items=(ResultItem(text=f"Rule on {q}: X-1.", doc_id=q, title=q),))


@pytest.mark.usefixtures("eight_questions")
def test_once_the_limit_is_spent_only_the_verdicts_are_still_asked_for() -> None:
    n = iter(range(1000))
    script = {
        d.ASSESSOR_ROLE: lambda p: reply(settled=False),
        d.PLANNER_ROLE: lambda p: searches(f"s{next(n)}"),
        "inquirer": lambda p: ask(f"question {next(n)}?"),
    }
    run = Run(script, behaviour=_always_new, limits={"max_cost_usd": 0.0065})
    # 0.001 a call: the limit binds after the seventh, and one reading of what was found follows
    assert run.r.usage.cost_usd == pytest.approx(0.008)
    assert run.roles[-1] == d.ASSESSOR_ROLE and run.roles.count(d.PLANNER_ROLE) == 1
    assert run.r.dossier is not None
    # the questions were the search before this reading, and they were cut
    assert any("did not finish" in x and "max_cost_usd" in x for x in run.r.dossier.not_done)


def test_no_second_ask_and_no_backup_once_the_limit_is_spent() -> None:
    bad = {r: (lambda p: "no") for r in (*d.BACKUP_OF, *d.BACKUP_OF.values())}
    run = Run(bad, behaviour=_always_new, limits={"max_cost_usd": 0.0005})
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]  # nor a draft for a loop that cannot ask


@pytest.mark.usefixtures("eight_questions")
def test_no_draft_is_paid_for_when_the_caller_s_calls_are_used_up() -> None:
    run = Run(limits={"max_tool_calls": 2})
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert run.r.stop_reason == "max_tool_calls"


# ------------------------------------------------------------- 11. a model that hangs


def test_a_model_that_hangs_leaves_time_for_its_backup() -> None:
    clock = Clock()
    seen: dict[str, float] = {}

    def tick(role: str) -> None:
        seen.setdefault(role, clock.t)
        if role == d.ASSESSOR_ROLE:
            clock.t += 45.0

    def slow(prompt: str) -> str:
        raise TimeoutError("provider")

    script = {d.ASSESSOR_ROLE: slow, d.ASSESSOR_BACKUP_ROLE: judge}
    run = Run(script, on_call=tick, clock=clock, limits={"deadline_ms": 60000})
    assert run.roles.count(d.ASSESSOR_ROLE) == 1
    assert run.r.dossier is not None and run.r.dossier.status == "ok"


# ------------------------------------------------------------- 12. the record of a failed second


@pytest.mark.usefixtures("auto_order")
def test_the_record_counts_the_second_reading_s_calls_when_it_failed() -> None:
    replies: list[Any] = [judge]
    script = {
        d.ASSESSOR_ROLE: lambda p: replies.pop()(p) if replies else "",
        d.PLANNER_ROLE: [searches("excavator")],
    }
    run = Run(script, behaviour=_new_passage)
    record = run.out.persistence_record()
    made = Counter(c["actor"] for c in record["seek_phase_calls"])
    assert record["seek_dossier"]["calls"] == dict(made)
    assert made[d.ASSESSOR_ROLE] == 2  # the one that failed is paid for too
    assert record["seek_dossier"]["searches"] == ["Fees Schedule", "excavator"]
    assert run.r.dossier is not None and not run.r.dossier.complete
    assert run.r.dossier.passages_found == len(run.out.evidence_full)


# ------------------------------------------------------------- 13. text no protocol can carry


def test_a_model_s_broken_characters_do_not_reach_the_caller() -> None:
    bad = r"File it \ud83d now\u001b[2J"
    body = reply(
        passages=[entry("applies", "@@", DOCS["dig"][1])], answer="@@ [E1]", missing=["@@"]
    )
    script = {
        d.ASSESSOR_ROLE: lambda p: body.replace("@@", bad),
        d.PLANNER_ROLE: lambda p: '{"searches": [{"query": "fees \\ud83d schedule"}]}',
    }
    r = Run(script, settings=NO_QUESTIONS).r
    r.model_dump_json()
    text = mcp_server.summary(r)
    text.encode()
    assert "\x1b" not in text


# ------------------------------------------------------------- 14. a fallback without passages


def test_a_fallback_without_passages_does_not_say_they_are_given() -> None:
    script = {d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: boom}
    r = Run(script, want={"format": "dossier", "include_evidence": False}).r
    text = mcp_server.summary(r)
    assert "given as they are" not in text and "include_evidence" in text


# ------------------------------------------------------------- 15. an answer without a source


@pytest.mark.parametrize("answer", ["You need no permit at all [E9].", "You need no permit."])
def test_an_answer_that_cites_no_passage_is_not_settled(answer: str) -> None:
    r = Run({d.ASSESSOR_ROLE: lambda p: reply(answer=answer)}, settings=NO_QUESTIONS).r
    assert r.dossier is not None and not r.dossier.settled
    assert any("cite" in w for w in r.warnings) is ("[E9]" in answer)
