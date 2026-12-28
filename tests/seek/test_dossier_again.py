"""The dossier's second reading, after questions: it adds to the first and takes nothing away.

Measured on the development set: of 40 requests that were asked about, 4 had their
second reading done by the backup model in the seconds left, and it dropped the rule that the first
reading had found in 3 of them.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest
from tests.seek.test_dossier_run import DOCS, Q1, Run, _new_passage, boom, judge, searches

from pinq_service import dossier as d
from pinq_service.settings import Settings
from pinq_service.sources.base import ResultItem, ToolCall, ToolResult


def in_turn(*replies: Callable[[str], str]) -> Callable[[str], str]:
    """The model's first reply by the first, its second by the second."""
    left = list(replies)
    return lambda prompt: left.pop(0)(prompt)


def nothing(prompt: str) -> str:
    """A hurried assessor: it answers, and says that no passage applies."""
    said = json.loads(judge(prompt))
    entries = [{**p, "verdict": "no"} for p in said["passages"] if p["verdict"] != "answers"]
    kept = [p for p in said["passages"] if p["verdict"] == "answers"]
    return json.dumps({**said, "passages": [*kept, *entries]})


def docs_of(run: Run) -> list[str]:
    assert run.r.dossier is not None
    return [c.doc_id for c in run.r.dossier.checks]


@pytest.mark.usefixtures("eight_questions")
def test_a_rule_that_the_first_reading_found_is_not_lost_in_the_second() -> None:
    first = docs_of(Run({}, behaviour=_new_passage, settings=Settings(dossier_max_questions=0)))
    assert "monument" in first and "machine" in first  # one that applies and one that may
    again = Run({d.ASSESSOR_ROLE: in_turn(judge, nothing)}, behaviour=_new_passage)
    assert again.roles.count(d.ASSESSOR_ROLE) == 2
    assert docs_of(again) == first
    assert again.r.dossier is not None and again.r.dossier.complete
    assert again.out.dossier["kept_from_first"] == len(first)
    # what is counted is what is returned
    assert sum(again.r.dossier.verdicts.values()) == again.r.dossier.passages_judged


def test_a_second_reading_that_leaves_a_passage_out_does_not_lose_it_either() -> None:
    def silent(prompt: str) -> str:
        said = json.loads(judge(prompt))
        return json.dumps(
            {**said, "passages": [p for p in said["passages"] if p["verdict"] == "answers"]}
        )

    first = docs_of(Run({}, behaviour=_new_passage, settings=Settings(dossier_max_questions=0)))
    assert docs_of(Run({d.ASSESSOR_ROLE: in_turn(judge, silent)}, behaviour=_new_passage)) == first


@pytest.mark.usefixtures("eight_questions")
def test_the_second_reading_s_own_word_on_a_rule_that_applies_stands() -> None:
    def other(prompt: str) -> str:
        said = json.loads(judge(prompt))
        for p in said["passages"]:
            if p["verdict"] == "maybe":
                p |= {"verdict": "applies", "do": "Have a banksman."}
        return json.dumps(said)

    r = Run({d.ASSESSOR_ROLE: in_turn(judge, other)}, behaviour=_new_passage).r
    assert r.dossier is not None
    machine = next(c for c in r.dossier.checks if c.doc_id == "machine")
    assert (machine.verdict, machine.instruction) == ("applies", "Have a banksman.")


@pytest.mark.usefixtures(
    "auto_order"
)  # its later answer has no source, which "directed" does not tell
def test_the_second_answer_replaces_the_first_and_what_it_answers_is_not_held_against_it() -> None:
    """The answer is the later reading's: a passage that answered before and does not now was
    read again with more beside it."""

    def corrected(prompt: str) -> str:
        said = json.loads(judge(prompt))
        said["passages"] = [
            {**p, "verdict": "no"} if p["verdict"] == "answers" else p for p in said["passages"]
        ]
        return json.dumps({**said, "answer": "No form is needed."})

    r = Run({d.ASSESSOR_ROLE: in_turn(judge, corrected)}, behaviour=_new_passage).r
    assert r.dossier is not None and r.answer.text == "No form is needed."
    assert "dig" not in [c.doc_id for c in r.dossier.checks]


@pytest.mark.usefixtures("auto_order")
def test_the_second_reading_is_not_handed_to_the_backup_model() -> None:
    """The first is a finished result by the model that was chosen; another model's hurried one is
    no better. The first reading has the backup, as before."""
    script = {d.ASSESSOR_ROLE: in_turn(judge, boom), d.ASSESSOR_BACKUP_ROLE: nothing}
    run = Run(script, behaviour=_new_passage)
    assert d.ASSESSOR_BACKUP_ROLE not in run.roles
    assert run.r.dossier is not None and not run.r.dossier.complete
    assert "what the questions found since was not judged" in run.r.dossier.not_done[-1]
    assert "monument" in docs_of(run)


@pytest.mark.usefixtures("auto_order")
def test_after_the_questions_the_planner_is_not_called_again_and_names_are_still_followed() -> None:
    """The questions were the search; a second plan took 8 s of the 25 that the second reading has.
    A document that a passage found since refers to is looked up by code."""
    text = "Work beside water is subject to the conditions in Rules for Work Near Water."

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        if call.arguments["query"] == Q1:
            item = ResultItem(text=text, doc_id="water", title="Work beside water")
            return ToolResult(call=call, items=(item,))
        if call.arguments["query"] == "Rules for Work Near Water":
            item = ResultItem(text=DOCS["fees"][1], doc_id="rules", title="Rules")
            return ToolResult(call=call, items=(item,))
        return _new_passage(call, t)

    run = Run({d.PLANNER_ROLE: [searches()]}, behaviour=behaviour)
    assert run.roles.count(d.PLANNER_ROLE) == 1 and run.roles.count(d.ASSESSOR_ROLE) == 2
    assert run.out.dossier["searches"] == ["Fees Schedule", "Rules for Work Near Water"]
    assert "rules" in docs_of(run)
