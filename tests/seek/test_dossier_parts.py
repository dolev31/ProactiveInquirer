"""Many passages are judged by several calls side by side. The time of the verdict call follows from
what it writes, an entry for each passage: on 22 requests over a library of long pages the median was
57 passages and 21 seconds, 5 were cut by the deadline before a single passage was judged, and most
of the others had no time left to ask a question. What a call reads is small again when each reads a
part; what the caller gets is one judgement, with the labels of the whole."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from typing import Any

import pytest
from tests.seek.test_dossier_run import Clock, Run
from tests.seek.test_dossier_screen import LABEL, RULE, judges, keeps, prompts, run, shown_to

from pinq_service import dossier as d
from pinq_service.settings import Settings

ALL = keeps("ponds", "scheduled monument")  # a screener that sorts nothing out
PARTS = Settings(dossier_questioner="auto", dossier_max_questions=0, dossier_assess_part=30)


def many(assessor: Any = judges, settings: Settings = PARTS, **kw: Any) -> Run:
    """About 95 passages kept: the need's one, the rule, and passages about ponds."""
    return run(ALL, n=19, rule_at=18, assessor=assessor, settings=settings, **kw)


def reply(prompt: str, says: dict[str, dict[str, Any]], **fields: Any) -> str:
    """A reply that says "no" of every passage but those holding a key of `says`."""
    entries, at = [], {}
    for block in prompt.split("<<<E")[1:]:
        label = f"E{block.split(' ', 1)[0]}"
        key = next((k for k in says if k in block), None)
        entries.append({"passage": label, "verdict": "no"} | (says[key] if key else {}))
        if key:
            at[key] = label
    body = {"answer": "", "missing": [], "ask_user": [], "settled": False} | fields
    body["answer"] = re.sub(r"\{(.+?)\}", lambda m: f"[{at[m.group(1)]}]", str(body["answer"]))
    return json.dumps({"passages": entries} | body)


APPLIES = {"verdict": "applies", "do": ["Attach statement M-77."], "quote": RULE}
ANSWERS = {"verdict": "answers", "do": ["File form D-10."], "quote": "form D-10"}


def by_part(first: Callable[[str], str], rest: Callable[[str], str]) -> Callable[[str], str]:
    """An assessor that answers by whether it was shown the need's own passage."""
    return lambda p: (first if "D-10" in p.split("PASSAGES", 2)[-1] else rest)(p)


@pytest.mark.usefixtures("auto_order")
def test_the_parts_are_even_read_side_by_side_and_make_one_judgement() -> None:
    together = threading.Barrier(4, timeout=10)

    def waits(prompt: str) -> str:
        together.wait()  # passes only when four calls are in flight at once
        return judges(prompt)

    r, whole = many(waits), many(settings=Settings(dossier_max_questions=0, dossier_assess_part=0))
    sizes = shown_to(r, d.ASSESSOR_ROLE)
    assert len(sizes) == 4 and max(sizes) <= 30 and max(sizes) - min(sizes) <= 1
    assert len(shown_to(whole, d.ASSESSOR_ROLE)) == 1
    a, b = r.r.dossier, whole.r.dossier
    assert a is not None and b is not None and a == b  # the same block, counts and checks included
    assert a.passages_judged == sum(sizes) == a.passages_found and a.not_done == ()
    assert r.r.answer == whole.r.answer and r.r.evidence == whole.r.evidence


def test_a_check_and_the_answer_carry_the_label_of_their_own_passage() -> None:
    r = many()
    b = r.r.dossier
    assert b is not None
    text = {e.id: e.text for e in r.r.evidence}
    assert [text[c.evidence_id] for c in b.checks] == [RULE]
    cited = {label: text[uid] for label, uid in dict(r.r.answer.citation_map).items()}
    assert "form D-10" in cited["E1"] and "[E1]" in r.r.answer.text
    assert cited[b.checks[0].label] == RULE


@pytest.mark.usefixtures("auto_order")
def test_few_passages_are_judged_in_one_call_as_before() -> None:
    kw: dict[str, Any] = {"n": 6, "rule_at": 5}
    on = run(ALL, assessor=judges, settings=Settings(dossier_max_questions=0), **kw)
    off = run(
        ALL,
        assessor=judges,
        settings=Settings(dossier_max_questions=0, dossier_assess_part=0),
        **kw,
    )
    (size,) = shown_to(on, d.ASSESSOR_ROLE)
    assert 30 < size <= Settings().dossier_assess_part
    assert prompts(on, d.ASSESSOR_ROLE) == prompts(off, d.ASSESSOR_ROLE)


def test_the_first_part_holds_what_the_searches_ranked_first() -> None:
    first = next(
        p for p in prompts(many(), d.ASSESSOR_ROLE) if "D-10" in p.split("PASSAGES", 2)[-1]
    )
    shown = first.split("<<<PASSAGES", 1)[1]
    assert len(LABEL.findall(first)) >= d.SCREEN_FIRST
    # the first passage of each of the searches stands in it
    assert len({m for m in re.findall(r"Rule (\w+?)0 about ponds", shown)}) >= 5


@pytest.mark.usefixtures("auto_order")
def test_when_another_part_answers_what_matters_is_read_once_more_together() -> None:
    """The part with the need's own passages did not settle the request and another one had an
    answer. Neither saw the other's passages, so neither can say what is missing."""
    calls: list[int] = []

    def assessor(prompt: str) -> str:
        calls.append(len(LABEL.findall(prompt)))
        body = prompt.split("<<<PASSAGES", 1)[1]
        if "D-10" in body and RULE in body:  # the reading of what matters
            says = {"form D-10": ANSWERS, RULE: APPLIES}
            text = "File D-10 {form D-10} with statement M-77 {" + RULE + "}."
            return reply(prompt, says, answer=text, settled=True)
        if "D-10" in body:
            says = {"form D-10": ANSWERS}
            return reply(prompt, says, answer="File D-10 {form D-10}.", missing=["the statement"])
        if RULE in body:
            return reply(prompt, {RULE: APPLIES}, answer="Attach M-77 {" + RULE + "}.")
        return reply(prompt, {})

    r = many(assessor)
    b = r.r.dossier
    assert b is not None and b.settled and b.missing == ()
    assert len(calls) == 5 and calls[-1] == 2  # four parts, then the two passages that matter
    assert r.r.answer.text == "File D-10 [E1] with statement M-77 [E2]."
    assert b.passages_judged == b.passages_found  # the "no" of the parts stands


def test_what_a_part_found_to_apply_is_not_lost_in_the_reading_of_what_matters() -> None:
    def assessor(prompt: str) -> str:
        body = prompt.split("<<<PASSAGES", 1)[1]
        if "D-10" in body:  # the second time beside the rule, of which it says "no"
            return reply(prompt, {"form D-10": ANSWERS}, answer="File D-10 {form D-10}.")
        if RULE in body:
            return reply(prompt, {RULE: APPLIES}, answer="Attach M-77 {" + RULE + "}.")
        return reply(prompt, {})

    b = many(assessor).r.dossier
    assert b is not None and [c.doc_id for c in b.checks] == ["monument"]


def test_without_time_for_that_both_answers_are_given_and_nothing_is_called_missing() -> None:
    clock = Clock()

    def assessor(prompt: str) -> str:
        clock.t += 4.0
        body = prompt.split("<<<PASSAGES", 1)[1]
        if "D-10" in body:
            says = {"form D-10": ANSWERS}
            return reply(prompt, says, answer="File D-10 {form D-10}.", missing=["the statement"])
        if RULE in body:
            return reply(
                prompt, {RULE: APPLIES}, answer="Attach M-77 {" + RULE + "}.", settled=True
            )
        return reply(prompt, {})

    r = many(assessor, clock=clock, limits={"deadline_ms": 30000})
    b = r.r.dossier
    assert b is not None and r.roles.count(d.ASSESSOR_ROLE) == 4
    assert r.r.answer.text == "Attach M-77 [E1]. File D-10 [E2]."
    assert not b.settled and b.missing == ()


def test_a_part_that_fails_loses_its_passages_and_no_others() -> None:
    def assessor(prompt: str) -> str:
        return judges(prompt) if RULE in prompt or "D-10" in prompt else "no json"

    r = many(assessor, assessor_backup=assessor)
    b = r.r.dossier
    assert b is not None and b.status == "ok" and not b.complete
    assert [c.doc_id for c in b.checks] == ["monument"] and "D-10" in r.r.answer.text
    lost = b.passages_found - b.passages_judged
    assert lost > 0
    assert b.not_done == (
        f"{lost} of {b.passages_found} passages were not judged: the assessor failed (its reply was "
        "not in the form asked for; its backup: its reply was not in the form asked for)",
    )


@pytest.mark.usefixtures("auto_order")
def test_when_the_part_with_the_need_s_passages_fails_they_are_in_the_last_reading() -> None:
    seen: list[str] = []

    def assessor(prompt: str) -> str:
        body = prompt.split("<<<PASSAGES", 1)[1]
        seen.append(body)
        n_first = sum("D-10" in b for b in seen)
        if "D-10" in body and n_first <= 2 and RULE not in body:
            return ""  # what a content filter sends
        return judges(prompt)

    r = many(assessor, assessor_backup=assessor)
    b = r.r.dossier
    assert b is not None and "D-10" in r.r.answer.text
    assert b.passages_judged == b.passages_found and b.complete


def test_when_every_part_fails_the_passages_come_unjudged() -> None:
    b = many(lambda p: "", assessor_backup=lambda p: "").r.dossier
    assert b is not None and b.status == "fallback" and not b.complete
    assert sum("not judged" in x for x in b.not_done) == 1


def test_a_label_that_a_part_was_not_shown_is_removed_not_taken_for_another_s() -> None:
    """ "E31" in a part of 24 is no passage of it, though the whole reading has a 31st."""

    def assessor(prompt: str) -> str:
        if "D-10" in prompt.split("<<<PASSAGES", 1)[1]:
            return reply(prompt, {"form D-10": ANSWERS}, answer="File D-10 {form D-10} [E31].")
        return reply(prompt, {})

    r = many(assessor)
    assert r.r.answer.text == "File D-10 [E1]."
    assert any("do not exist" in w for w in r.r.warnings)


@pytest.mark.parametrize("n, size, calls", [(40, 40, 1), (41, 40, 2), (100, 40, 3), (100, 0, 1)])
def test_how_many_calls_a_reading_makes(n: int, size: int, calls: int) -> None:
    cuts = d.even_parts(n, size)
    assert len(cuts) == calls and [i for c in cuts for i in c] == list(range(n))
    assert max(map(len, cuts)) - min(map(len, cuts)) <= 1


def test_the_process_allows_for_the_calls_of_a_reading_too() -> None:
    s = Settings(dossier_screen_passages=0, dossier_max_passages=100, dossier_assess_part=10)
    assert d.sort_calls(s) == 20  # each part's, and its backup's beside it (`_own_first`)
    assert d.sort_calls(s.model_copy(update={"dossier_backup_model": "none"})) == 10
