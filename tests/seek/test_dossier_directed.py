"""The dossier's time after its first reading: a draft that nobody reads, what a stored
run says of each reading, and `DOSSIER_QUESTIONER=directed`: what the first reading says is missing is searched for at
once, and one last call reads what that found beside what may matter. The Questioner asks only when something that a
document would state is missing all the same; `DOSSIER_MAX_QUESTIONS=0`: never."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.seek.test_dossier_parts import ANSWERS, APPLIES, many, reply
from tests.seek.test_dossier_run import Clock, Run, _new_passage, searches
from tests.seek.test_dossier_screen import RULE
from tests.seek.test_driver import STOP, ask

from pinq_service import dossier as d
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult

# ------------------------------------------------------------------- a draft that nobody reads


@pytest.mark.usefixtures("eight_questions")
@pytest.mark.parametrize(("reading_s", "asked"), [(28.0, True), (30.0, False), (34.0, False)])
def test_no_draft_is_paid_for_when_no_question_fits_any_more(reading_s: float, asked: bool) -> None:
    """The questions stop at 60 - 25 = 35 s and a turn is taken to last 6 s, so from 29 s on none is asked. In 22 of
    402 stored runs the loop was entered all the same: it asked nothing and wrote its final draft, which this format
    does not read, and the request waited for it until 35 s."""
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += reading_s if role == d.PLANNER_ROLE else 0.0

    settings = Settings(dossier_llm_timeout_s=120.0)
    run = Run(on_call=tick, clock=clock, limits={"deadline_ms": 60000}, settings=settings)
    assert ("inquirer" in run.roles) is asked
    assert ("drafter" in run.roles) is asked
    if not asked:
        assert run.r.stop_reason == "deadline" and run.r.dossier is not None
        assert "no question was asked after the first reading" in run.r.dossier.not_done[-1]


# --------------------------------------------------------------------------------- directed

DIRECTED = Settings(dossier_questioner="directed", dossier_max_questions=0)
ESCALATES = Settings(dossier_questioner="directed", dossier_max_questions=8)
WHO, WHERE = "The warden of the abbey is Ada Holm.", "Ada Holm works at the county office in Lund."
ASKED = "Where does the warden of the abbey work?"
MISSING = "Where Ada Holm works"


def two_steps(call: ToolCall, t: float) -> ToolResult:
    """The request finds who the warden is; only a search with her name finds where she works."""
    found = {ASKED: ("who", WHO), MISSING: ("where", WHERE)}.get(str(call.arguments["query"]))
    items = (ResultItem(text=found[1], doc_id=found[0], title=found[0]),) if found else ()
    return ToolResult(call=call, items=() if call.arguments.get(APPLIES_ARG) else items)


def reads(prompt: str) -> str:
    """The first call knows who; the last one, which has both passages, answers."""
    if WHERE in prompt:
        entry = {"passage": "E2", "verdict": "answers", "do": ["Go to Lund."], "quote": WHERE}
        return json.dumps(
            {"answer": "In Lund [E1] [E2].", "settled": True, "passages": [entry], "no": []}
        )
    said = {"passages": [{"passage": "E1", "verdict": "answers", "do": ["x"], "quote": WHO}]}
    return json.dumps(
        said | {"answer": "She is Ada Holm [E1].", "missing": [MISSING], "settled": False}
    )


def directed(assessor: Callable[[str], str] = reads, **kw: Any) -> Run:
    kw = {"settings": DIRECTED, "behaviour": two_steps, "need": ASKED, "context": ""} | kw
    return Run({d.PLANNER_ROLE: [searches()], d.ASSESSOR_ROLE: assessor}, **kw)


def test_what_is_missing_is_searched_for_and_read_in_one_last_call() -> None:
    run = directed()
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE, d.ASSESSOR_ROLE]  # and no Questioner
    r = run.r
    assert r.answer.text == "In Lund [E1] [E2]." and r.dossier is not None
    assert r.dossier.settled and r.dossier.complete and r.stop_reason == "done"
    assert [e.doc_id for e in r.evidence] == ["who", "where"]
    assert r.dossier.passages_judged == r.dossier.passages_found == 2
    assert [t.question for t in r.trail if t.note == d.NOTE_MISSING] == [MISSING]
    assert run.out.dossier["searches"] == [MISSING]


def test_a_request_whose_own_words_find_nothing_is_looked_for_in_the_planner_s() -> None:
    """With no question allowed the planner is the only one that can say it otherwise. When its searches find nothing
    too, that is said, and no Questioner tries again: `auto` has one more try there."""
    need = "Which town is the keeper of the monastery based in?"
    script = {d.PLANNER_ROLE: [searches(ASKED, MISSING)], d.ASSESSOR_ROLE: reads}
    kw: dict[str, Any] = {"settings": DIRECTED, "behaviour": two_steps, "context": ""}
    run = Run(script, need=need, **kw)
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert run.r.dossier is not None and run.r.dossier.settled
    assert run.r.answer.text == "In Lund [E1] [E2]."
    run = Run(script | {d.PLANNER_ROLE: [searches()]}, need=need, **kw)
    assert run.roles == [d.PLANNER_ROLE]
    assert run.r.dossier is not None and run.r.dossier.status == "no_evidence"


def test_the_last_call_is_told_what_was_judged_and_what_was_not() -> None:
    prompts: list[str] = []

    def keeps(prompt: str) -> str:
        prompts.append(prompt)
        return reads(prompt)

    directed(keeps)
    last = prompts[-1]
    assert "JUDGED BY THE READERS\nE1: answers\n" in last
    assert "NOT JUDGED YET\nE2\n" in last


def test_a_request_that_is_settled_or_misses_nothing_takes_no_other_step() -> None:
    def nothing_missing(prompt: str) -> str:
        """Not settled for a question that only the person can answer: 93 of 131 stored runs."""
        said = json.loads(reads(prompt))
        return json.dumps(said | {"missing": [], "ask_user": ["Do you mean the abbey in Lund?"]})

    run = directed(nothing_missing)
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert run.r.dossier is not None and not run.r.dossier.settled and run.r.dossier.complete
    assert run.r.dossier.ask_user == ("Do you mean the abbey in Lund?",)

    settled = directed(lambda p: json.dumps(json.loads(reads(p)) | {"settled": True}))
    assert settled.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]


def test_a_search_that_finds_nothing_costs_no_call() -> None:
    other = "The colour of the gate"
    run = directed(lambda p: json.dumps(json.loads(reads(p)) | {"missing": [other]}))
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert run.r.dossier is not None and run.r.dossier.missing == (other,)
    assert run.r.dossier.complete


def test_a_passage_that_was_called_no_before_is_judged_again_when_the_search_finds_it() -> None:
    """The part that did not know who the warden is had no use for the passage about her."""

    def both(call: ToolCall, t: float) -> ToolResult:
        query = str(call.arguments["query"])
        ids = {ASKED: (("who", WHO), ("where", WHERE)), MISSING: (("where", WHERE),)}.get(query, ())
        items = tuple(ResultItem(text=text, doc_id=i, title=i) for i, text in ids)
        return ToolResult(call=call, items=() if call.arguments.get(APPLIES_ARG) else items)

    prompts: list[str] = []

    def says_no_first(prompt: str) -> str:
        prompts.append(prompt)
        if "NOT JUDGED YET" in prompt:
            return reads(prompt)
        said = json.loads(reads(prompt.replace(WHERE, "")))
        return json.dumps(said | {"no": ["E2"]})

    run = directed(says_no_first, behaviour=both)
    assert run.r.answer.text == "In Lund [E1] [E2]."
    assert run.r.dossier is not None and run.r.dossier.verdicts == {"answers": 2}
    assert "NOT JUDGED YET\nE2\n" in prompts[-1]
    (reading,) = run.out.dossier["readings"]
    assert (reading["last"], reading["new"], reading["searches"]) == (1, 1, 1)


def test_when_the_last_call_fails_the_first_reading_stands_and_it_is_said() -> None:
    def fails(prompt: str) -> str:
        if "NOT JUDGED YET" in prompt:
            raise RuntimeError("the scripted model failed")
        return reads(prompt)

    run = Run(
        {
            d.PLANNER_ROLE: [searches()],
            d.ASSESSOR_ROLE: fails,
            d.ASSESSOR_BACKUP_ROLE: fails,
        },
        settings=DIRECTED,
        behaviour=two_steps,
        need=ASKED,
        context="",
    )
    b = run.r.dossier
    assert b is not None and b.status == "ok" and not b.settled and not b.complete
    assert run.r.answer.text == "She is Ada Holm [E1]." and b.missing == (MISSING,)
    assert "1 passage found for what was missing was not judged" in b.not_done[-1]


def test_without_time_for_the_last_call_nothing_is_searched() -> None:
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += 34.0 if role == d.ASSESSOR_ROLE else 0.0

    settings = DIRECTED.model_copy(update={"dossier_llm_timeout_s": 120.0})
    run = directed(settings=settings, clock=clock, on_call=tick, limits={"deadline_ms": 60000})
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert not [t for t in run.r.trail if t.note == d.NOTE_MISSING]


def test_the_parts_of_many_passages_end_in_the_same_last_call() -> None:
    """Two parts have an answer: they are read together, as in every order, but the last call writes
    no entry again for what the parts judged."""
    seen: list[str] = []

    def assessor(prompt: str) -> str:
        body = prompt.split("<<<PASSAGES", 1)[1]
        if "NOT JUDGED YET" in prompt:
            seen.append(prompt)
            where = {k: next(b.split(" ", 1)[0] for b in body.split("<<<E")[1:] if k in b) for k in
                     ("form D-10", RULE)}  # fmt: skip
            a, b = where["form D-10"], where[RULE]
            text = f"File D-10 [E{a}] with statement M-77 [E{b}]."
            return json.dumps({"answer": text, "settled": True, "passages": [], "no": []})
        if "D-10" in body:
            says = {"form D-10": ANSWERS}
            return reply(prompt, says, answer="File D-10 {form D-10}.", missing=[])
        if RULE in body:
            return reply(prompt, {RULE: APPLIES}, answer="Attach M-77 {" + RULE + "}.")
        return reply(prompt, {})

    settings = DIRECTED.model_copy(update={"dossier_assess_part": 30})
    r = many(assessor, settings=settings)
    b = r.r.dossier
    assert b is not None and b.settled and len(seen) == 1
    assert "NOT JUDGED YET\n(none)\n" in seen[0]
    assert r.r.answer.text == "File D-10 [E1] with statement M-77 [E2]."
    assert b.checks == () and b.dropped_repeated  # the answer says what the rule asks for
    assert b.passages_judged == b.passages_found


# ----------------------------------------- directed, and the Questioner for what is missing all the same

QUESTION = "At which office is the abbey's warden employed?"


def three_steps(call: ToolCall, t: float) -> ToolResult:
    """Neither the request nor the words for what is missing find where she works; a question does."""
    found = {ASKED: ("who", WHO), QUESTION: ("where", WHERE)}.get(str(call.arguments["query"]))
    items = (ResultItem(text=found[1], doc_id=found[0], title=found[0]),) if found else ()
    return ToolResult(call=call, items=() if call.arguments.get(APPLIES_ARG) else items)


def escalates(assessor: Callable[[str], str] = reads, **kw: Any) -> Run:
    kw = {"settings": ESCALATES, "behaviour": three_steps, "need": ASKED, "context": ""} | kw
    asks = [ask(QUESTION), STOP]
    script = {d.PLANNER_ROLE: [searches()], d.ASSESSOR_ROLE: assessor, "inquirer": asks}
    return Run(script, **kw)


def test_the_questioner_asks_for_what_the_direct_search_did_not_find() -> None:
    prompts: list[str] = []

    def keeps(prompt: str) -> str:
        prompts.append(prompt)
        return reads(prompt)

    run = escalates(keeps)
    b = run.r.dossier
    assert b is not None and b.settled and b.complete
    assert run.r.answer.text == "In Lund [E1] [E2]." and "inquirer" in run.roles
    # the second reading is the one short call: the first's verdicts stand, the new passage is judged
    assert run.roles.count(d.ASSESSOR_ROLE) == 2
    assert "JUDGED BY THE READERS\nE1: answers\n" in prompts[-1]
    assert "NOT JUDGED YET\nE2\n" in prompts[-1]
    assert b.passages_judged == b.passages_found == 2


@pytest.mark.parametrize(("found", "left"), [(5, 0), (20, 0), (24, 4)])
def test_new_passages_that_the_last_call_does_not_read_are_named(found: int, left: int) -> None:
    """At most 20, beside what may matter: however few one part has, all five are read."""

    def many_found(call: ToolCall, t: float) -> ToolResult:
        if str(call.arguments["query"]) != QUESTION or call.arguments.get(APPLIES_ARG):
            return three_steps(call, t)
        items = [ResultItem(text=WHERE, doc_id="where", title="where")]
        items += [
            ResultItem(text=f"Note {i}.", doc_id=f"n{i}", title=f"n{i}") for i in range(found - 1)
        ]
        return ToolResult(call=call, items=tuple(items))

    settings = ESCALATES.model_copy(update={"dossier_assess_part": 6, "k": 30})

    def judges_all(prompt: str) -> str:
        said = json.loads(reads(prompt))
        blocks = [b for b in prompt.split("<<<E")[1:] if "\nNote " in b]
        notes = [f"E{b.split(' ', 1)[0]}" for b in blocks]
        return json.dumps(said | ({"no": notes} if WHERE in prompt else {}))

    b = escalates(judges_all, behaviour=many_found, settings=settings).r.dossier
    assert b is not None and b.settled and b.complete is not bool(left)
    assert b.passages_found == found + 1 and b.passages_judged == found + 1 - left
    said = f"{left} of the {found} passages that the questions found were not read"
    assert b.not_done == ((said,) if left else ())


def test_no_question_is_asked_for_what_only_the_person_can_say() -> None:
    def for_the_person(prompt: str) -> str:
        said = json.loads(reads(prompt))
        return json.dumps(said | {"missing": [], "ask_user": ["Do you mean the abbey in Lund?"]})

    run = escalates(for_the_person)
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE] and run.r.stop_reason == "done"
    assert run.r.dossier is not None and not run.r.dossier.settled and run.r.dossier.complete


def test_a_first_reading_without_an_answer_is_asked_about() -> None:
    def none_yet(prompt: str) -> str:
        if WHERE in prompt:  # alone: what the first reading called "no" is not shown again
            return reads(prompt).replace("[E1] [E2]", "[E1]").replace('"E2"', '"E1"')
        return json.dumps({"answer": "", "settled": False, "passages": [], "no": ["E1"]})

    run = escalates(none_yet)
    assert "inquirer" in run.roles and run.r.dossier is not None and run.r.dossier.settled


def test_when_the_call_after_the_questions_fails_the_first_reading_stands() -> None:
    def fails(prompt: str) -> str:
        if WHERE in prompt:
            raise RuntimeError("the scripted model failed")
        return reads(prompt)

    b = (run := escalates(fails)).r.dossier
    assert b is not None and b.status == "ok" and not b.settled and not b.complete
    assert run.r.answer.text == "She is Ada Holm [E1]."
    assert "1 passage found since the first reading was not judged" in b.not_done[-1]


# ------------------------------------------------------------ what a stored run says of each reading


@pytest.mark.usefixtures("auto_order")
def test_the_stored_run_has_a_record_of_each_reading() -> None:
    run = Run(behaviour=_new_passage)
    first, second = run.out.persistence_record()["seek_dossier"]["readings"]
    assert (first["parts"], first["calls"], second["calls"]) == (1, 1, 1)
    assert not first["settled"] and first["missing"] == 1
    assert {v for _, v in first["verdicts"]} == {"answers", "applies", "maybe"}
    assert run.r.dossier is not None and "readings" not in run.r.dossier.model_dump()


def test_a_service_with_no_setting_of_its_own_searches_before_it_asks() -> None:
    """The default, chosen after measurement."""
    assert (Settings().dossier_questioner, Settings().dossier_questions()) == ("directed", 0)
    run = directed(settings=Settings())
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE, d.ASSESSOR_ROLE]
    assert run.r.answer.text == "In Lund [E1] [E2]." and run.r.dossier is not None
    assert [t.question for t in run.r.trail if t.note == d.NOTE_MISSING] == [MISSING]
    assert run.out.prompt_hashes["seek_dossier_last"] == d.LAST_TEMPLATE.sha


@pytest.mark.parametrize(("order", "unset"), [("directed", 0), ("auto", 8), ("always", 8)])
def test_the_most_questions_follow_the_order_unless_they_are_set(order: Any, unset: int) -> None:
    """A service that asks for an order with questions must not get none because of a default made for another."""
    assert Settings(dossier_questioner=order).dossier_questions() == unset
    for n in (0, 3):
        assert Settings(dossier_questioner=order, dossier_max_questions=n).dossier_questions() == n


def test_a_service_that_asks_for_the_old_order_has_it_with_the_old_prompts() -> None:
    old = Settings(dossier_questioner="auto")
    assert d.LAST_TEMPLATE not in d.templates_of(old)
    run = Run(settings=old, behaviour=_new_passage)
    assert "seek_dossier_last" not in run.out.prompt_hashes and "inquirer" in run.roles
    assert run.roles.count(d.ASSESSOR_ROLE) == 2
