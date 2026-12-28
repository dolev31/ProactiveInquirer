"""What a second review of the dossier format found, one section per finding: each test
failed before its fix. The fakes are those of test_dossier_run.py and test_dossier_screen.py."""

from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pinq_seek_client import SeekResult, render_summary
from tests.seek._dossier_fakes import sorting
from tests.seek.test_dossier_run import (
    DOCS,
    NEED,
    Q1,
    Clock,
    Run,
    _new_passage,
    boom,
    judge,
    library,
    settling,
)
from tests.seek.test_dossier_screen import LONG, RULE, judges, keeps
from tests.seek.test_dossier_screen import run as wide_run
from tests.seek.test_driver import STOP, ask

import pinq_service.api  # noqa: F401 (before mcp_server, which it imports)
from pinq.types import EvidenceUnit
from pinq_service import dossier as d
from pinq_service import mcp_server
from pinq_service.api.app import probe_loop
from pinq_service.api.service import Readiness
from pinq_service.citations import count_words
from pinq_service.deadline import call_until
from pinq_service.models import DossierOut
from pinq_service.probe import ProbeResult, listing_state
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult, error_result


def unit(i: int, text: str, title: str = "T") -> EvidenceUnit:
    return EvidenceUnit.make(
        corpus_id="c", doc_id=str(i), span=f"0:{len(text)}", title=title, text=text
    )


def entry(verdict: str, do: Any = "", quote: str = "", passage: str = "E1") -> dict[str, Any]:
    return {"passage": passage, "verdict": verdict, "do": do, "quote": quote}


def checked(
    units: list[EvidenceUnit], answer: str, *entries: dict[str, Any], need: str = "", **kw: Any
) -> d.Checked:
    """What code makes of a reply with this answer (and, without an entry, a "no" for E1)."""
    body = {"passages": list(entries) or [entry("no")], "answer": answer, "missing": []}
    a = d.parse_assessment(json.dumps(body), len(units))
    assert a is not None
    return d.check(a, units, need=need, **{"context": "", "max_checks": 10, **kw})


# ------------------------------------------------- 1. a value whose parts stand apart is not there


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("9:30", "There are 9 rooms. Notice is 30 days."),
        ("9:30", "Notice is 30 days for the 9 rooms."),
        ("12-34", "The form is 12. The fee is 34 euros."),
        ("12-34", "Bring 12 copies and 34 euros."),
        ("10-20", "At least 10 people. The room is on floor 20."),
        ("9/30", "There are 9 rooms. Notice is 30 days."),
        ("12-34-30", "The form is 12, the fee is 34 euros, the notice 30 days."),
        ("2024-05-01", "In 2024 the office moved. Send 05 copies to desk 01."),
        ("2024-05-01", "It opened on 2 May 2024."),
        ("2024-05-01", "It opened on 1 May 2023."),
        ("2024-05-13", "It opened on 5/12/2024."),
        ("2024-05", "It opened on 5 June 2024."),
        ("30/9", "Closed on 9 October and for 30 days."),
        ("1.5:3", "mixed 1:3 by weight for 5 minutes"),
        ("9:03", "opens at 9:30"),
        # a suffix that is no unit makes another code
        ("204-ext", "File form 204."),
        ("204-bis", "File form 204."),
        ("204", "File form 204-bis."),
        ("204", "File form 204-EXT."),
    ],
)
def test_a_value_whose_parts_only_stand_apart_is_not_held(value: str, text: str) -> None:
    assert not d.Holds(text)(value)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        # a range
        ("10-20", "between 10 and 20 people"),
        ("10-20", "It takes 10 working days, up to 20 in summer."),
        ("10-20", "at least 10 employees and no more than 20"),
        ("10-20", "no more than 20, but at least 10"),
        ("10-20", "Minimum: 10\nMaximum: 20"),
        ("10-20", "| small | 10 | 20 |"),
        ("2-3", "two to three weeks"),
        ("1.5-2.5", "from 1.5 m to 2.5 m"),
        ("12-13", "as articles 12 and 13 say"),
        ("12-14", "see forms 12, 13 and 14"),
        ("2024-2025", "from 1 April 2024 to 31 March 2025"),
        ("2024/2025", "the 2024-2025 season"),
        # a time, a ratio
        ("9:30", "opens at 9.30 am"),
        ("09:30", "opens at 9:30"),
        ("1:10", "one adult for every ten children"),
        ("3/4", "3 out of 4 members"),
        ("24/7", "24 hours a day, seven days a week"),
        # a date, whichever way round
        ("2024-05-01", "closes on 1 May 2024"),
        ("2024-05-01", "closes on the 1st of May, 2024"),
        ("2024-05-01", "closes on May 1st, 2024"),
        ("2024-05-01", "closes on Wed 1 May 2024."),
        ("2024-05-01", "closes on 01/05/2024"),
        ("2024-05-01", "closes on 5/1/2024"),
        ("2024-05-01", "closes on 1.5.2024"),
        ("2024-05-01", "closes on 01-MAY-2024"),
        ("2024-05-01", "The 2024 season: it opens on 1 May and closes on 3 October."),
        ("2024-05-01", "open from 1 to 5 May 2024"),
        ("01/05/2024", "closes on 1 May 2024"),
        ("1.5.2024", "closes on 1 May 2024"),
        ("01/05/24", "closes on 1 May 2024"),
        ("9/30", "closes on 30 September"),
        ("30/9", "closes on Sept. 30"),
        ("2024-05", "in May 2024"),
        ("05/2024", "on 3 May 2024"),
        # a number and its unit, or a code spelled with a space
        ("204-ext", "File form 204 EXT."),
        ("3-turret", "a house with 3 turrets"),
        ("3-turret", "a three-turret house"),
    ],
)
def test_a_value_written_another_way_is_held(value: str, text: str) -> None:
    assert d.Holds("Nothing here.", text)(value)


def test_the_parts_of_a_value_must_stand_in_one_passage() -> None:
    apart = [unit(1, "Send at least 10 copies."), unit(2, "No more than 20 pages.")]
    assert checked(apart, "Send 10-20 [E1].").unverified_values == ("10-20",)
    assert checked([unit(1, "Send 10 to 20 copies.")], "Send 10-20 [E1].").unverified_values == ()
    # and the request is one text
    held = checked([unit(1, "Yes.")], "For 10-20 [E1].", need="I have 10 to 20 guests.")
    assert held.unverified_values == ()


@pytest.mark.parametrize(
    ("text", "answer", "unverified"),
    [
        ("Closes on 2024-05-01.", "It closes on 1 May 2024 [E1].", ()),
        ("Closes on 01/05/2024.", "It closes on May 1, 2024 [E1].", ()),
        ("Closes on 30/9.", "It closes on 30 September [E1].", ()),
        ("Closes on 2024-05-02.", "It closes on 1 May 2024 [E1].", ("1", "2024")),
        # the date is there; the same number elsewhere in the answer is not
        ("Closes on 2024-05-01.", "By 1 May 2024, for 5 days and 1 room [E1].", ("5", "1")),
    ],
)
def test_a_date_the_answer_writes_in_words_is_looked_for_as_a_date(
    text: str, answer: str, unverified: tuple[str, ...]
) -> None:
    assert checked([unit(1, text)], answer).unverified_values == unverified


def test_an_instruction_with_a_code_made_of_two_numbers_is_not_returned() -> None:
    raw = "Notice is 30 days. Bring 12 copies. The fee is 34 euros."
    do = ["File form 12-34 within 30 days.", "Bring 12 copies."]
    (k,) = checked([unit(1, raw)], "", entry("applies", do, "Bring 12 copies.")).checks
    assert k.instruction == "Bring 12 copies."


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("form 204-EXT", ["204-ext"]),
        ("form 204-bis", ["204-bis"]),
        ("a 10-20-day wait", ["10-20"]),
        ("a 24-hour-a-day line", ["24"]),
        ("a 3-bedroom flat", ["3"]),
        ("it costs 45\u2014unless you ask", ["45"]),  # a dash between words, not a hyphen
    ],
)
def test_only_a_unit_is_taken_off_a_number(text: str, found: list[str]) -> None:
    assert d.values(text) == found


# ------------------------------------------------- 2. what was not done is said

NO_QUESTIONS = Settings(dossier_questioner="auto", dossier_max_questions=0)


def block(run: Run) -> DossierOut:
    assert run.r.dossier is not None
    return run.r.dossier


def said(run: Run, *words: str) -> bool:
    """Whether the dossier is incomplete and one sentence of `not_done` has all of `words`."""
    b = block(run)
    return not b.complete and any(all(w in line for w in words) for line in b.not_done)


@pytest.mark.usefixtures("eight_questions")
def test_a_plan_that_failed_is_still_named_after_a_second_reading() -> None:
    dead = {d.PLANNER_ROLE: boom, d.PLANNER_BACKUP_ROLE: boom}
    one, two = Run(dead, settings=NO_QUESTIONS), Run(dead, behaviour=_new_passage)
    assert two.roles.count(d.ASSESSOR_ROLE) == 2
    assert said(one, "the planner failed") and said(two, "the planner failed")
    # the first reading's passages name a document, which was looked up all the same
    assert said(two, "only the documents that the passages name")


@pytest.mark.usefixtures("eight_questions")
@pytest.mark.parametrize("what", ["error", "timeout"])
@pytest.mark.parametrize("found_later", [False, True])
def test_a_question_whose_search_failed_is_named(what: str, found_later: bool) -> None:
    second = "What about ponds nearby?"

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query = call.arguments["query"]
        if query == Q1:
            return error_result(call, what)
        if query == second and found_later:
            new = ResultItem(
                text="A pond over 2 m deep needs a fence.", doc_id="deep", title="Deep"
            )
            return ToolResult(call=call, items=(new,))
        return library()(call, t)

    run = Run({"inquirer": [ask(Q1), ask(second), STOP]}, behaviour=behaviour)
    assert run.roles.count(d.ASSESSOR_ROLE) == 1 + found_later
    assert said(run, "a question", what)


@pytest.mark.usefixtures("auto_order")
def test_a_question_whose_search_failed_is_named_when_the_second_reading_fails_too() -> None:
    second = "What about ponds nearby?"
    readings = iter([True])

    def assessor(prompt: str) -> str:
        return judge(prompt) if next(readings, False) else boom(prompt)

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query = call.arguments["query"]
        if query == second:
            return error_result(call, "timeout")
        return _new_passage(call, t)

    script = {"inquirer": [ask(second), ask(Q1), STOP], d.ASSESSOR_ROLE: assessor}
    run = Run(script, behaviour=behaviour)
    assert said(run, "a question", "timeout")
    assert said(run, "what the questions found since was not judged")


def test_a_lookup_whose_result_could_not_be_read_is_named() -> None:
    def behaviour(call: ToolCall, t: float) -> ToolResult:
        if call.arguments["query"] == "excavator":
            bad = ResultItem(text=None, doc_id="x", title="X")  # type: ignore[arg-type]
            return ToolResult(call=call, items=(bad,))
        return library()(call, t)

    assert said(Run({d.ASSESSOR_ROLE: settling}, behaviour=behaviour), "a follow-up", "error")


@pytest.mark.usefixtures("eight_questions")
def test_a_questioner_whose_reply_is_no_action_did_not_choose_to_stop() -> None:
    assert said(Run({"inquirer": ["no json here"] * 4}), "the search did not finish", "questioner")
    # with something new found first, a second reading comes: it says so too
    script = {"inquirer": [ask(Q1), *["no json here"] * 4]}
    run = Run(script, behaviour=_new_passage)
    assert run.roles.count(d.ASSESSOR_ROLE) == 2
    assert said(run, "the search did not finish", "questioner")
    assert block(Run()).complete  # one that chose to stop


def test_a_search_that_the_question_limit_ended_did_not_finish() -> None:
    asks = {"inquirer": [ask(Q1), ask("Which other form?"), STOP]}
    one = Settings(dossier_max_questions=1)
    for behaviour in (library(), _new_passage):
        run = Run(asks, behaviour=behaviour, settings=one)
        assert run.r.stop_reason == "max_questions"
        assert said(run, "the search did not finish", "max_questions")
    # it asked all it was allowed, and then chose to stop
    run = Run({"inquirer": [ask(Q1), STOP]}, settings=one)
    assert run.r.stop_reason == "done" and block(run).complete


def test_a_sentence_of_the_situation_that_was_not_looked_up_is_named() -> None:
    s = Settings(dossier_max_questions=0, dossier_situation_queries=3)
    three = "I live by an abbey. I own an excavator. The trench is deep."
    assert block(Run(context=three, settings=s)).complete
    four = Run(context=f"{three} It crosses a road.", settings=s)
    assert said(four, "1 of 4 sentences of the situation", "at most 3")
    # one long list is one sentence, of which only the beginning can be sent
    listed = "I live by an abbey, " + ", ".join(f"my neighbour {i} owns a pond" for i in range(20))
    assert said(Run(context=listed, settings=s), "1 of 1 sentences of the situation", "300")
    # without an applicability index, or with the lookup turned off, there is no such lookup
    assert block(Run(context=f"{three} It crosses a road.", settings=s, applies=False)).complete
    off = Settings(dossier_max_questions=0, dossier_situation_queries=0)
    assert block(Run(context=three, settings=off)).complete


@pytest.mark.parametrize(
    ("entry", "kept"),
    [
        ({"passage": "E3"}, [2]),
        ({"label": "E3", "detail": "the abbey"}, [2]),
        ({"passage": ["E3", "E5"]}, [2, 4]),
        ("E3: Scheduled monuments", [2]),
        ({"passage": "[E3] Scheduled monuments"}, [2]),
        ("3. Scheduled monuments", [2]),
        ("E3, E5", [2, 4]),
        ("[E3][E5]", [2, 4]),
        ("E3 and E5", [2, 4]),
        ("E3-E5", [2, 3, 4]),
        # it names no passage, or not which
        ("Scheduled monuments", None),
        ({"title": "Scheduled monuments"}, None),
        ("E3 (not E5)", None),
        ("E3, E77", None),
        ("12 rooms", None),
        ({"passage": []}, None),
    ],
)
def test_a_passage_the_screener_keeps_is_kept_however_it_names_it(
    entry: Any, kept: list[int] | None
) -> None:
    """The entry was dropped in silence, and with it a rule that the request falls under."""
    assert d.parse_kept(json.dumps({"details": [], "keep": [entry]}), 14) == kept


def test_a_kept_passage_that_is_not_named_is_asked_for_again() -> None:
    unnamed = json.dumps({"details": [], "keep": ["the one on monuments"]})
    names = keeps("scheduled monument")

    def screener(prompt: str) -> str:
        told = unnamed in prompt  # the second try shows the model its first reply
        return names(prompt) if told or "scheduled monument" not in prompt else unnamed

    run = wide_run(screener)
    assert [c.doc_id for c in block(run).checks] == ["monument"] and block(run).complete


# ------------------------------------------------- 3. what a first reading found is read again


def crowded(rule_at: int, text: str) -> Any:
    """A library that answers every search with passages of its own; `text` stands at `rule_at`
    (from 0) among those of the situation's first sentence."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query, k = str(call.arguments["query"]), int(call.arguments["k"])
        applies = bool(call.arguments.get(APPLIES_ARG))
        if query == NEED and not applies:
            items = [ResultItem(text=DOCS["pond"][1], doc_id="pond", title="Ponds")]
        else:
            tag = re.sub(r"\W", "", query) + ("A" if applies else "")
            items = [
                ResultItem(text=f"Rule {tag}{i} about ponds.", doc_id=f"{tag}{i}", title="Ponds")
                for i in range(k)
            ]
            if applies and query.startswith("I live") and k > rule_at:
                items[rule_at] = ResultItem(text=text, doc_id="monument", title="Monuments")
        return ToolResult(call=call, items=tuple(items[:k]))

    return behaviour


@pytest.mark.usefixtures("auto_order")
@pytest.mark.parametrize("text", [RULE, DOCS["dig"][1]])
def test_a_passage_that_mattered_is_not_pushed_out_by_what_the_questions_found(text: str) -> None:
    """Nine sentences, 6 searches of the planner and 8 questions find 326 passages, of which 300 are
    sorted. The rule of the first reading was not among them."""
    towns = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
    plan = {"searches": [], "situation": [f"{w} permit" for w in towns]}
    script = {
        d.PLANNER_ROLE: lambda p: json.dumps(plan),
        d.ASSESSOR_ROLE: judges,
        d.SCREENER_ROLE: keeps(text[:20]),
        "inquirer": [*(ask(f"Question {i} on ponds?") for i in range(8)), STOP],
    }
    run = Run(script, behaviour=crowded(14, text), context=LONG, settings=sorting())
    assert run.roles.count(d.ASSESSOR_ROLE) == 2
    assert block(run).passages_found > sorting().dossier_screen_passages
    first, second = run.llms.llm.prompts[d.ASSESSOR_ROLE]
    assert text in first and text in second
    if text == RULE:
        assert [c.doc_id for c in block(run).checks] == ["monument"]


@pytest.mark.usefixtures("auto_order")
def test_without_a_sort_too_the_rule_of_the_first_reading_is_read_again() -> None:
    s = Settings(dossier_screen_passages=0, dossier_max_passages=10)
    script = {
        d.PLANNER_ROLE: lambda p: json.dumps({"searches": [], "situation": []}),
        d.ASSESSOR_ROLE: judges,
        "inquirer": [*(ask(f"Question {i} on ponds?") for i in range(8)), STOP],
    }
    run = Run(script, behaviour=crowded(2, RULE), settings=s)
    assert run.roles.count(d.ASSESSOR_ROLE) == 2
    assert [c.doc_id for c in block(run).checks] == ["monument"]


# ------------------------------------------------- 4. a quote that is partly made up, or long

MONUMENT = "Work near a scheduled monument needs statement M-77. Ask the office."


@pytest.mark.parametrize(
    "quote",
    [
        "Work near a scheduled monument needs statement M-77. Never dig.",  # a short part, made up
        "Work near a scheduled monument needs statement M-77. Never dig there at all.",
        "Never dig. Work near a scheduled monument needs statement M-77.",
    ],
)
def test_a_made_up_part_of_a_quote_costs_the_instruction_however_short_it_is(quote: str) -> None:
    said = entry("applies", ["Never dig there."], quote)
    (k,) = checked([unit(1, MONUMENT)], "", said).checks
    assert (k.quote, k.instruction) == (MONUMENT.split(". ")[0] + ".", "")


def test_a_short_part_that_does_stand_there_costs_nothing() -> None:
    raw = "Pay £85.20. It is due at once. Work near a scheduled monument needs statement M-77."
    joined = "Pay £85.20. ... Work near a scheduled monument needs statement M-77."
    found = d.quoted(joined, raw)
    assert found is not None and found[1]


def test_a_quote_of_which_a_part_is_left_out_is_not_whole() -> None:
    """Two sentences that stand far apart: the first is returned, and what the instruction took
    from the second is not in it."""
    far = "The office opens in the morning on every working day of the week. " * 14
    raw = (
        f"Work near a scheduled monument needs statement M-77. {far}A fence is needed at night too."
    )
    quote = "Work near a scheduled monument needs statement M-77. A fence is needed at night too."
    said = entry("applies", ["Attach statement M-77 and put up a fence."], quote)
    (k,) = checked([unit(1, raw)], "", said).checks
    assert k.quote == "Work near a scheduled monument needs statement M-77." and k.instruction == ""


def test_no_words_of_a_long_sentence_are_returned_twice() -> None:
    listed = " ".join(f"until officer number {i} has agreed to it in writing," for i in range(16))
    raw = f"The applicant must not begin any work on the site {listed} and the bond is paid."
    assert len(raw) > d.QUOTE_MAX_CHARS
    for start in (0, 60, 150, 199, 230, 400, 640):
        quote = raw[raw.rindex(" ", 0, start) + 1 if start else 0 :]
        got = d.quote_in(quote, raw)
        assert got is not None and len(got) <= d.QUOTE_MAX_CHARS
        pieces = [p.strip() for p in got.split("\u2026") if p.strip()]
        spans = [(raw.index(p), raw.index(p) + len(p)) for p in pieces]
        assert spans[0][0] == 0  # the "must not"
        for (_, end), (begin, _) in zip(spans, spans[1:], strict=False):
            assert end < begin  # apart, and something stands between
        assert quote[:40] in got


# ------------------------------------------------- 5. a label made by removing another


def test_an_answer_with_a_label_inside_a_label_is_returned_without_them() -> None:
    """The request failed with a ValueError ("'E123' is not in list")."""
    body = {"passages": [entry("no")], "missing": [], "settled": True}
    reply = json.dumps(body | {"answer": "File form D-10 [E1]. See [E1[E99]23]."})
    run = Run({d.ASSESSOR_ROLE: lambda p: reply}, settings=NO_QUESTIONS)
    assert run.r.answer.text == "File form D-10 [E1]. See."
    assert not block(run).settled  # it cited a passage that does not exist


# ------------------------------------------------- 6. a reply that judges nothing

NOTHING_JUDGED = json.dumps(
    {"passages": [], "no": ["E77"], "answer": "No permit is needed.", "missing": []}
)


def test_a_reply_without_a_verdict_is_malformed() -> None:
    assert d.parse_assessment(NOTHING_JUDGED, 3) is None
    one = json.dumps(json.loads(NOTHING_JUDGED) | {"no": ["E2"]})
    a = d.parse_assessment(one, 3)
    assert a is not None and [j.index for j in a.judgements] == [1]


def test_a_reply_that_judges_nothing_is_asked_for_again_then_the_backup_then_a_fallback() -> None:
    """The caller got `status` "ok", an answer, and 0 passages judged."""
    second = Run(
        {d.ASSESSOR_ROLE: lambda p: judge(p) if NOTHING_JUDGED in p else NOTHING_JUDGED},
        settings=NO_QUESTIONS,
    )
    assert second.roles.count(d.ASSESSOR_ROLE) == 2
    assert block(second).status == "ok" and block(second).passages_judged == 5
    silent = {d.ASSESSOR_ROLE: lambda p: NOTHING_JUDGED}
    backup = Run(silent | {d.ASSESSOR_BACKUP_ROLE: judge}, settings=NO_QUESTIONS)
    assert block(backup).status == "ok" and block(backup).passages_judged == 5
    run = Run(silent | {d.ASSESSOR_BACKUP_ROLE: lambda p: NOTHING_JUDGED}, settings=NO_QUESTIONS)
    assert block(run).status == "fallback" and run.r.answer.text == ""
    assert said(run, "the passages were not judged")


# ------------------------------------------------- 7. which passages name which, and what it costs


def named_as_before(
    units: list[EvidenceUnit], by: list[EvidenceUnit]
) -> dict[int, tuple[int, ...]]:
    """`named_in` as it was: a regular expression per name over every text."""
    texts = [" ".join(d._folded(u.text).split()) for u in by]
    most = max(3, len(by) // 4)
    out: dict[int, tuple[int, ...]] = {}
    for i, u in enumerate(units):
        found: set[int] = set()
        for name in d._names(u.title):
            word = re.compile(rf"(?<![^\W_]){re.escape(name)}(?![^\W_])")
            hits = {j for j, t in enumerate(texts) if word.search(t)}
            hits = {j for j in hits if by[j].title != u.title}
            if len(hits) <= most:
                found |= hits
        if found:
            out[i] = tuple(sorted(found))
    return out


def test_the_passages_that_name_others_are_the_same_as_before() -> None:
    r = random.Random(20261222)
    words = "flood risk rules fee schedule work permit night visits site plan crane annex".split()
    glue = [" ", " ", " ", ": ", " - ", ", ", "_", "/", " (", ") ", "'s ", ". "]

    def phrase(n: int) -> str:
        said = "".join(
            (r.choice(words) if r.random() < 0.8 else f"{r.choice('AbX')}-{r.randint(1, 30)}")
            + r.choice(glue)
            for _ in range(n)
        )
        return said.title() if r.random() < 0.3 else said

    n_named = 0
    for _ in range(150):
        titles = [
            r.choice(["", "4.2 ", "Section 8: ", "docs/rules.md: ", "Form HR-204 "])
            + phrase(r.randint(1, 4))
            for _ in range(r.randint(2, 14))
        ]
        units = [
            unit(
                i, phrase(30) + "".join(f" see {r.choice(titles)}{r.choice(glue)}" for _ in "ab"), t
            )
            for i, t in enumerate(titles)
        ]
        cut = r.randint(1, len(units))
        for by in (units, units[:cut]):
            before = named_as_before(units, by)
            n_named += len(before)
            assert d.named_in(units, by) == before
    assert n_named > 500  # the texts do name one another


def test_titles_that_are_lists_of_codes_do_not_hold_the_request_up() -> None:
    """100 such passages took 12.7 s of the processor, outside every time limit."""
    codes = [[f"zq{i:02}{j:02}-{j}" for j in range(30)] for i in range(100)]
    units = [
        unit(
            i,
            " ".join(c for row in (codes[i], codes[i - 1]) for c in row) + " rule." * 250,
            " ".join(own),
        )
        for i, own in enumerate(codes)
    ]
    start = time.process_time()
    named = d.named_in(units)
    assert time.process_time() - start < 2.0
    assert named == {i: ((i + 1) % 100,) for i in range(100)}


# ------------------------------------------------- 8. how long each step may take


@pytest.mark.parametrize("reserve", [12.0, 30.0])
def test_the_follow_up_searches_leave_the_verdicts_their_time(reserve: float) -> None:
    """They ran until 6 s before the deadline whatever `dossier_assess_reserve_s` said: a slow
    source left the verdict call 6 s of the 12 (or 30) kept for it."""
    clock, lock, sent, judged = Clock(), threading.Lock(), list[float](), list[float]()
    slow = [f"{w} permit" for w in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")]
    plan = {"organisation": "Riverside", "situation": slow, "searches": ["golf", "hotel", "india"]}

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        if any(w in call.arguments["query"] for w in ("permit", "golf", "hotel", "india")):
            with lock:
                sent.append(clock.t)
                clock.t += 3.0
        return library()(call, t)

    def on_call(role: str) -> None:
        if role == d.ASSESSOR_ROLE:
            judged.append(clock.t)

    s = Settings(dossier_max_questions=0, dossier_assess_reserve_s=reserve)
    script = {d.PLANNER_ROLE: lambda p: json.dumps(plan)}
    limits = {"deadline_ms": 60000}
    run = Run(script, behaviour=behaviour, clock=clock, on_call=on_call, settings=s, limits=limits)
    assert len(sent) > 5 and max(sent) < 60 - reserve
    assert judged[0] <= 60 - reserve + 3.0  # the search under way then is waited for
    assert block(run).status == "ok" and said(run, "a follow-up", "timeout")


def test_a_slow_plan_and_a_slow_sort_leave_the_verdicts_their_time() -> None:
    """On a crowded provider the plan took up to 29 s and the sort 25 more: the verdict call had 14 s
    left, was cut with its backup's, and nobody judged 18 of 73 requests. Both now stop 25 s before
    the deadline, and the plan has 25 s at most, its backup's try included."""
    clock, left = Clock(), dict[str, float]()

    def on_call(role: str) -> None:
        until = call_until()
        assert until is not None
        left.setdefault(role, until - time.monotonic())
        clock.t = max(clock.t, {d.PLANNER_ROLE: 14.0, d.SCREENER_ROLE: 20.0}.get(role, 0.0))

    kw: dict[str, Any] = {"clock": clock, "on_call": on_call, "limits": {"deadline_ms": 60000}}
    run = wide_run(
        keeps("ponds"), n=19, assessor=judges, settings=sorting(dossier_max_questions=0), **kw
    )
    assert block(run).status == "ok"
    assert left[d.PLANNER_ROLE] == pytest.approx(d.PLAN_MAX_S, abs=0.5)
    assert left[d.SCREENER_ROLE] == pytest.approx((60 - 25 - 14) * d.OWN_SHARE, abs=0.5)
    grace = Settings().answer_grace_s
    assert left[d.ASSESSOR_ROLE] == pytest.approx(min(60 - 20 + grace, d.ASSESS_OWN_S), abs=0.5)


@pytest.mark.parametrize(
    ("deadline", "first", "after_questions"),
    [(60.0, 25.0, 12.5), (120.0, 25.0, 12.5), (30.0, 15.0, 7.5), (8.0, 4.0, 2.0)],
)
def test_the_time_kept_for_the_verdicts(
    deadline: float, first: float, after_questions: float
) -> None:
    s = Settings(answer_reserve_s=2.0)
    assert s.dossier_lookups_reserve_s(deadline) == first
    assert s.dossier_lookups_reserve_s(deadline, asked=True) == after_questions


def test_a_long_reserve_does_not_cost_the_first_searches() -> None:
    s = Settings(dossier_max_questions=0, dossier_assess_reserve_s=100.0)
    run = Run(clock=Clock(), settings=s, limits={"deadline_ms": 60000})
    assert block(run).passages_found >= 2 and block(run).status == "ok"


@pytest.mark.usefixtures("eight_questions")
def test_a_second_reading_has_all_the_time_its_backup_would_not_use() -> None:
    """After a finished reading the assessor's backup is not asked, and its share of the time was
    kept for it all the same: a call of 20 s was cut with 28 s left."""
    clock, readings = Clock(), list[float]()

    def on_call(role: str) -> None:
        if role == "inquirer":
            clock.t = max(clock.t, 34.0)
        if role == d.ASSESSOR_ROLE:
            readings.append(clock.t)
            clock.t += 1.0 if len(readings) == 1 else 20.0

    limits = {"deadline_ms": 60000}
    run = Run(behaviour=_new_passage, clock=clock, on_call=on_call, limits=limits)
    assert len(readings) == 2 and readings[1] >= 34.0
    b = block(run)
    assert b.passages_judged == b.passages_found and "not judged" not in " ".join(b.not_done)


def test_without_money_for_a_backup_the_verdicts_have_all_the_time() -> None:
    clock = Clock()

    def on_call(role: str) -> None:
        clock.t += {d.PLANNER_ROLE: 1.0, d.ASSESSOR_ROLE: 45.0}.get(role, 0.0)

    limits = {"deadline_ms": 60000, "max_cost_usd": 0.0005}  # the plan costs more than that
    run = Run(clock=clock, on_call=on_call, limits=limits, settings=NO_QUESTIONS)
    assert block(run).status == "ok" and d.ASSESSOR_BACKUP_ROLE not in run.roles


@pytest.mark.parametrize(
    ("own", "backup", "calls"),
    [
        (14.0, 9.0, [0.0, 14.0]),  # a second try would take longer than what is left
        (8.0, 7.0, [0.0, 8.0, 15.0]),
        (5.0, 7.0, [0.0, 5.0, 10.0, 17.0]),  # time for both
        (2.0, 20.0, [0.0, 2.0, 4.0]),  # what the screener leaves is its backup's
    ],
)
def test_a_part_of_the_sort_ends_when_the_doc_says(
    own: float, backup: float, calls: list[float]
) -> None:
    """Each call had a limit of its own, counted from its start: a part with a second try took 46 s
    of the 25 at most."""
    clock, at = Clock(), list[float]()

    def on_call(role: str) -> None:
        if role in (d.SCREENER_ROLE, d.SCREENER_BACKUP_ROLE):
            at.append(clock.t)
            clock.t += own if role == d.SCREENER_ROLE else backup

    run = wide_run(
        lambda p: "not json",
        n=8,
        rule_at=7,
        screener_backup=lambda p: "not json" if backup < 20 else keeps("scheduled monument")(p),
        on_call=on_call,
        clock=clock,
        limits={"deadline_ms": 120000},
    )
    assert [t - at[0] for t in at] == calls
    assert clock.t - at[0] <= d.SCREEN_MAX_S
    if backup == 20.0:
        assert block(run).passages_screened > 0 and block(run).complete


# ------------------------------------------------- 9. the organisation's name in a search


@pytest.mark.parametrize(
    ("organisation", "query", "alone"),
    [
        ("IT", "permit for security visits at night", "permit for security visits at night"),
        ("City", "City capacity limit for publicity", "capacity limit for publicity"),
        ("Riverside Council", "riverside council's flood permit", "'s flood permit"),
        ("A+ Care", "A+ Care night rules", "night rules"),
    ],
)
def test_the_name_is_taken_out_of_a_search_as_words(
    organisation: str, query: str, alone: str
) -> None:
    """The organisation "IT" made "perm for secur y vis s at night" of the first."""
    reply = {"organisation": organisation, "situation": [query]}
    found = d.parse_searches(json.dumps(reply), limit=6, asked=[])
    assert found is not None
    assert found[0].forms == (f"{organisation} {alone}", alone)


# ------------------------------------------------- 10. what two settings do


def test_without_the_planner_s_call_the_documents_named_are_still_looked_up() -> None:
    run = Run(settings=Settings(dossier_max_questions=0, dossier_follow_ups=0))
    assert d.PLANNER_ROLE not in run.roles and block(run).complete
    assert "Fees Schedule" in [t.question for t in run.r.trail]
    assert "excavator" not in [t.question for t in run.r.trail]


LONGWINDED = "File form D-10 [E1]. " + "It is sent by post or by hand. " * 20


def long_answer(prompt: str) -> str:
    return json.dumps(json.loads(judge(prompt)) | {"answer": LONGWINDED, "settled": True})


def test_a_caller_s_word_limit_bounds_the_answer() -> None:
    """`want.max_words` was ignored: 20 gave 404 words."""
    script = {d.ASSESSOR_ROLE: long_answer}
    run = Run(script, want={"format": "dossier", "max_words": 20})
    text = run.r.answer.text
    assert text.startswith("File form D-10 [E1].") and count_words(text) == 20
    assert block(run).settled
    # as in the citing format: the first sentence with a citation that fits, before one without any
    script = {
        d.ASSESSOR_ROLE: lambda p: long_answer(p).replace(
            "File form D-10 [E1].", "Yes. It is so by the rules of the board. File D-10 [E1]."
        )
    }
    run = Run(script, want={"format": "dossier", "max_words": 5})
    assert run.r.answer.text == "File D-10 [E1]." and block(run).settled
    assert any("word cap" in w for w in run.r.warnings)


def test_a_check_is_no_repeat_of_words_that_were_cut() -> None:
    def assessor(prompt: str) -> str:
        fee = re.search(r"<<<(E\d+) n=\w+\nFees", prompt)
        assert fee is not None
        answer = f"File form D-10 [E1]. {'It is sent by post. ' * 5}The fee is £85.20 [{fee[1]}]."
        return json.dumps(json.loads(judge(prompt)) | {"answer": answer})

    whole, cut = (
        Run({d.ASSESSOR_ROLE: assessor}, want={"format": "dossier"} | more, settings=NO_QUESTIONS)
        for more in ({}, {"max_words": 10})
    )
    assert "£85.20" in whole.r.answer.text and "£85.20" not in cut.r.answer.text
    assert "fees" not in [c.doc_id for c in block(whole).checks]
    assert "fees" in [c.doc_id for c in block(cut).checks]


def test_without_a_word_limit_of_the_caller_s_no_answer_is_cut() -> None:
    """The model is asked for one to three sentences; the default of 60 words is the other
    formats', whose prompts name it."""
    run = Run({d.ASSESSOR_ROLE: long_answer})
    assert run.r.answer.text == LONGWINDED.strip()


# ------------------------------------------------- 11. what the agent reads when nothing was judged


def test_passages_that_nobody_judged_are_not_said_to_hold_no_answer() -> None:
    """An agent read "Answer: the passages found do not answer this." of passages that no model had
    judged, and answered from memory."""
    dead = {d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: boom}
    r = Run(dead, settings=NO_QUESTIONS).r
    assert r.dossier is not None and r.dossier.status == "fallback" and not r.answer.produced
    body = r.model_dump(mode="json")
    service = mcp_server.summary(r)
    client = render_summary(SeekResult.from_dict(body))
    without = render_summary(SeekResult.from_dict(body | {"retrieval": None}))  # one part dropped
    # a stored result of a reply without a verdict, which was "ok" before it was malformed
    old = body | {"retrieval": None, "dossier": body["dossier"] | {"status": "ok"}}
    assert client == service
    for text in (service, client, without, render_summary(SeekResult.from_dict(old))):
        first = text.splitlines()[0]
        assert first.startswith("No answer was written") and "unchecked" in first
        assert "do not answer this" not in text and "Answer:" not in text
        assert "the passages were not judged" in text
        assert all(DOCS[i][1] in text for i in ("dig", "monument"))
    omitted = r.model_copy(update={"evidence": (), "evidence_omitted": True})
    for text in (
        mcp_server.summary(omitted),
        render_summary(SeekResult.from_dict(omitted.model_dump(mode="json"))),
    ):
        assert text.startswith("No answer was written") and "include_evidence=false" in text


def test_passages_that_were_judged_and_hold_no_answer_are_said_to() -> None:
    script = {d.ASSESSOR_ROLE: lambda p: json.dumps(json.loads(judge(p)) | {"answer": ""})}
    r = Run(script, settings=NO_QUESTIONS).r
    text = mcp_server.summary(r)
    assert text.splitlines()[0] == "Answer: the passages found do not answer this."
    assert render_summary(SeekResult.from_dict(r.model_dump(mode="json"))) == text


# ------------------------------------------------- 12. the readiness check


def test_a_listing_that_cannot_be_read_does_not_end_the_readiness_checks() -> None:
    """The loop ended with a TypeError, and the service said "ready" from then on, whatever its
    models did."""

    class Service(SimpleNamespace):
        ready = property(lambda self: self.readiness.ready)

        async def io(self, check: Any) -> None:
            check()

    every = SimpleNamespace(probe_interval_s=0.005, probe_completion_interval_s=60.0)
    svc = Service(
        readiness=Readiness(3),
        settings=every,
        check_store=lambda: None,
        probe_detail="",
        next_step="",
    )
    listings, probes = iter(range(1000)), list[int]()

    def watch() -> str:
        if next(listings) in (2, 3):
            raise TypeError("unhashable type: 'list'")
        return "same"

    def probe() -> ProbeResult:
        probes.append(1)
        return ProbeResult(True, "ok")

    async def main() -> None:
        loop = asyncio.create_task(probe_loop(svc, probe, watch))  # type: ignore[arg-type]
        for _ in range(400):
            await asyncio.sleep(0.005)
            if loop.done() or len(probes) >= 3:
                break
        ended = loop.done()
        loop.cancel()
        assert not ended

    asyncio.run(main())
    assert len(probes) == 3  # at the start, when the listing broke, and when it was back


@pytest.mark.parametrize("body", [{"data": [{"id": ["x"]}, {"id": None}]}, {"data": 3}, [], "x"])
def test_a_listing_of_another_shape_is_a_reason_and_not_an_error(body: Any) -> None:
    s = Settings(
        questioner_base_url="http://q.example/v1", self_hosted_models=(Settings().questioner_model,)
    )
    answer = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    assert "questioner" in listing_state(s, {}, transport=answer)
