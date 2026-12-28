"""The check of a sentence before it goes out (pinq_service/check.py, setting `dossier_check_points`): one call reads
each sentence with the whole piece that it rests on, and leaves it, corrects it or drops it. On by default; off, nothing
is asked."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from tests.seek.test_dossier_ask import CREW, DRAFT, FEE, HAVE, PAY, asks, left_out, says
from tests.seek.test_dossier_run import CONTEXT, DOCS, NEED, SCRIPT, Run, boom

import pinq_service.api.app  # noqa: F401 (before mcp_server, which it imports)
from pinq_service import ask, check
from pinq_service import dossier as d
from pinq_service.settings import Settings

ON, OFF = Settings(), Settings(dossier_check_points=False)
MINE = "yes: they dig a trench"


def verdict(n: int, word: str, sentence: str = "", **more: Any) -> dict[str, Any]:
    lost = {"part": "a part", "kind": "if", "told": "no", "settled": ""}
    parts = [lost] if word == "correct" else []
    row = {"n": n, "for": "all", "theirs": MINE, "parts": parts, "taken": "", "word": word}
    return row | {"sentence": sentence} | more


def looks(*rows: dict[str, Any]) -> str:
    return json.dumps({"sentences": list(rows)})


def run(drafter: Any, checker: Any, settings: Settings = ON, **kw: Any) -> Run:
    """The assessor's model drafts in mode "ask" and checks: its first prompt is the Drafter's."""
    prompts: list[str] = []

    def assessor(prompt: str) -> str:
        prompts.append(prompt)
        if "THE SENTENCES, each with its whole page" not in prompt:
            return drafter(prompt)
        if isinstance(checker, Exception):
            raise checker
        return checker(prompt) if callable(checker) else checker

    script = {
        d.PLANNER_ROLE: lambda prompt: asks("Fees Schedule", "excavator"),
        d.ASSESSOR_ROLE: assessor,
        d.PLANNER_BACKUP_ROLE: boom,
        d.ASSESSOR_BACKUP_ROLE: boom,
    }
    draft = {"text": DRAFT, "mode": "ask", "searched": True}
    r = Run(script, draft=draft, settings=settings, **kw)
    r.asked = prompts  # type: ignore[attr-defined]
    return r


def written(r: Run) -> list[dict[str, str]]:
    return r.out.persistence_record()["seek_dossier"]["drafted"]


def test_off_nothing_is_asked_and_the_sentences_go_out_as_they_are() -> None:
    r = run(says(PAY, HAVE), looks(), OFF)
    assert r.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert [p.text for p in left_out(r).points] == [PAY[2], HAVE[2]]


def test_one_call_reads_the_person_the_reply_and_each_sentence_with_its_whole_page() -> None:
    r = run(says(PAY, HAVE), looks(verdict(1, "right"), verdict(2, "right")))
    assert r.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE, d.ASSESSOR_ROLE]
    prompt = r.asked[-1]  # type: ignore[attr-defined]
    assert all(x in prompt for x in (NEED, CONTEXT, DRAFT, PAY[2], HAVE[2], FEE, CREW))
    assert "TITLE OF THE PAGE: Fees Schedule" in prompt and "E1" not in prompt
    assert [p.text for p in left_out(r).points] == [PAY[2], HAVE[2]]


def test_a_sentence_is_corrected_with_its_quote_and_its_source() -> None:
    better = "If you need consent to dig, pay £85.20."
    out = left_out(run(says(PAY), looks(verdict(1, "correct", better))))
    assert [(p.text, p.quote, p.title) for p in out.points] == [(better, FEE, "Fees Schedule")]
    assert out.why == ""


def test_a_sentence_that_is_not_this_persons_is_dropped_and_the_labels_have_no_gap() -> None:
    r = run(says(PAY, HAVE), looks(verdict(1, "drop", theirs="no: others"), verdict(2, "right")))
    out = left_out(r)
    assert [(p.text, p.label) for p in out.points] == [(HAVE[2], "E1")]
    assert out.status == "ok" and "no: others" in out.why
    assert [e.doc_id for e in r.r.evidence] == ["machine"]


@pytest.mark.parametrize(
    ("better", "why"),
    [
        ("If you need consent, pay £85.20 within 14 days.", "14"),
        ("If you need consent, pay £85.20. " + "Please. " * 150, "too long"),
    ],
    ids=["a value that is not on the page", "too long"],
)
def test_code_looks_at_a_corrected_sentence_too(better: str, why: str) -> None:
    out = left_out(run(says(PAY), looks(verdict(1, "correct", better))))
    assert out.status == "ok" and out.points == () and why in out.why


def test_a_correction_that_only_adds_what_else_the_page_says_is_not_taken() -> None:
    more = {"part": "The office files it", "kind": "else", "told": "no", "settled": ""}
    longer = verdict(1, "correct", "Pay £85.20 for the consent. The office files it.", parts=[more])
    assert [p.text for p in left_out(run(says(PAY), looks(longer))).points] == [PAY[2]]


BECAUSE = (CREW, "if", "Because your excavator is over 8 t, a banksman must be present.")


@pytest.mark.parametrize(
    "row",
    [
        verdict(1, "right", taken="that it is over 8 t"),
        verdict(1, "correct", BECAUSE[2] + " It is a rule.", taken="that it is over 8 t"),
    ],
    ids=["left as it is", "more was added and the reason stayed"],
)
def test_what_the_check_calls_taken_for_granted_does_not_go_out(row: dict[str, Any]) -> None:
    said = says((*BECAUSE[:2], "The excavator is over 8 t, so a banksman must be present."))
    said = said if row["word"] == "right" else says(BECAUSE, told_by=NEED)
    r = run(said, looks(row))
    assert left_out(r).points == ()
    if row["word"] == "right":
        assert "for granted" in left_out(r).why


@pytest.mark.parametrize("reply", ["no idea", looks(verdict(2, "right")), RuntimeError("down")])
def test_without_the_check_nothing_goes_out(reply: Any) -> None:
    r = run(says(PAY), reply)
    out = left_out(r)
    assert (out.status, out.points) == ("failed", ()) and "check" in out.why
    assert r.r.evidence == ()


def test_the_stored_run_has_every_sentence_and_what_became_of_it() -> None:
    late = (FEE, "holds", "Pay £85.20 within 14 days.")
    better = "If the excavator is over 8 t, the crew needs a banksman."
    r = run(says(late, HAVE), looks(verdict(1, "correct", better)))
    first, second, third = written(r)
    assert (first["text"], first["kind"]) == (late[2], "holds") and "14" in first["dropped"]
    assert (second["text"], second["dropped"], second["quote"]) == (HAVE[2], "", CREW)
    assert (third["step"], third["now"], third["dropped"]) == ("check", better, "")
    assert "drafted" not in r.r.model_dump_json()  # of the stored run alone


def test_the_prompt_is_one_of_the_runs_only_when_it_is_on() -> None:
    from pinq_service.models import DraftIn

    for mode in ("ask", "review"):
        reply = DraftIn(text=DRAFT, mode=mode, searched=True)
        assert d.CHECK_TEMPLATE in d.templates_of(ON, reply)
        assert d.CHECK_TEMPLATE not in d.templates_of(OFF, reply)


def test_the_most_decisive_are_checked_and_no_more_than_one_call_can_read() -> None:
    reasons = ["if", "holds", "wrong", *["if"] * check.MOST]
    assert check.in_order(reasons)[:3] == [2, 1, 0] and len(check.in_order(reasons)) == check.MOST


def review(checker: Any, answer: str = "", points: str = "") -> Run:
    """Mode "review", whose first point is the answer's sentence: the last calls judge the points and check them."""
    own = SCRIPT[d.ASSESSOR_ROLE]
    judged = points or json.dumps(
        {
            "points": [
                {"point": i, "word": w} for i, w in enumerate(("wrong", "holds", "minor", "if"), 1)
            ]
        }
    )

    def assessor(prompt: str) -> str:
        if "THE SENTENCES, each with its whole page" in prompt:
            if isinstance(checker, Exception):
                raise checker
            return checker(prompt)
        if "THE REPLY THAT IS ABOUT TO GO OUT" in prompt:
            return judged
        said = own(prompt)
        return json.dumps(json.loads(said) | {"answer": answer}) if answer else said

    draft = {"text": DRAFT, "mode": "review", "searched": True}
    return Run({d.ASSESSOR_ROLE: assessor}, draft=draft, settings=ON)


def test_in_mode_review_each_point_is_checked_against_the_page_that_it_cites() -> None:
    asked: list[str] = []
    better = "If the monument is listed, attach statement M-77."

    def checker(prompt: str) -> str:
        asked.append(prompt)
        rows = (verdict(1, "right"), verdict(2, "correct", better), verdict(3, "drop"))
        return looks(*rows)

    r = review(checker)
    out = left_out(r)
    assert [(p.reason, p.text, p.label) for p in out.points] == [
        ("wrong", "File form D-10.", "E1"),
        ("holds", better, "E2"),
    ]
    (prompt,) = asked
    assert all(DOCS[x][1] in prompt for x in ("dig", "monument", "machine"))
    assert "SENTENCE 1 (told as a correction of the reply): File form D-10." in prompt
    assert [x["step"] for x in written(r)] == ["check"] * 3
    failed = left_out(review(RuntimeError("down")))
    assert (failed.status, failed.points) == ("failed", ())


def test_a_value_that_stands_on_another_page_of_the_answer_is_shown_with_that_page() -> None:
    asked: list[str] = []

    def checker(prompt: str) -> str:
        asked.append(prompt)
        kept = "If the trench is yours, file form D-10 and pay £85.20."
        return looks(verdict(1, "correct", kept), verdict(2, "right"), verdict(3, "right"))

    out = left_out(review(checker, answer="File form D-10 and pay £85.20 [E1]."))
    assert f"ANOTHER PAGE THAT IT USES, Fees Schedule: {DOCS['fees'][1]}" in asked[0]
    assert out.points[0].text == "If the trench is yours, file form D-10 and pay £85.20."


# ------------------------------------------------------------- a model that does not answer


@pytest.fixture
def hangs(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """A model that says nothing until the test is over, and limits of a moment."""
    for module, name in ((ask, "DRAFT_S"), (ask, "OTHER_ASKER_S"), (check, "CHECK_S")):
        monkeypatch.setattr(module, name, 0.4)
    for module in (ask, check):
        monkeypatch.setattr(module, "MIN_S", 0.1)
    monkeypatch.setitem(d.MIN_S, d.ASSESSOR_ROLE, 0.05)
    end = threading.Event()

    def silent(prompt: str) -> str:
        end.wait(30)
        return ""

    yield silent
    end.set()


def is_check(prompt: str) -> bool:
    return "THE SENTENCES, each with its whole page" in prompt


def hanging(
    hangs: Any, where: str, *, backup: Any = None, mode: str = "ask", settings: Settings = ON
) -> tuple[Run, float]:
    """A run in which the `where` of the assessor's own model hangs, and its backup's too without `backup`."""

    def own(prompt: str) -> str:
        if is_check(prompt):
            return hangs(prompt) if where == "check" else looks(verdict(1, "right"))
        if mode == "review" and "THE REPLY THAT IS ABOUT TO GO OUT" not in prompt:
            return SCRIPT[d.ASSESSOR_ROLE](prompt)
        if mode == "review":
            words = ("told", "holds", "minor", "told")
            return json.dumps({"points": [{"point": i, "word": w} for i, w in enumerate(words, 1)]})
        return hangs(prompt) if where == "drafter" else says(PAY)(prompt)

    def planner(prompt: str) -> str:
        return hangs(prompt) if where == "asker" and DRAFT not in prompt else asks("Fees Schedule")

    script = {
        d.PLANNER_ROLE: planner,
        d.PLANNER_BACKUP_ROLE: hangs,
        d.ASSESSOR_ROLE: own,
        d.ASSESSOR_BACKUP_ROLE: backup or hangs,
    }
    if mode == "review":
        script[d.PLANNER_ROLE] = SCRIPT[d.PLANNER_ROLE]
    t = time.monotonic()
    draft = {"text": DRAFT, "mode": mode, "searched": True}
    r = Run(script, draft=draft, settings=settings, limits={"deadline_ms": 60000})
    return r, time.monotonic() - t


@pytest.mark.parametrize(
    ("where", "mode"), [("drafter", "ask"), ("check", "ask"), ("check", "review")]
)
def test_when_a_call_and_its_backup_hang_the_reply_goes_out_plain_and_soon(
    hangs: Any, where: str, mode: str
) -> None:
    r, took = hanging(hangs, where, mode=mode)
    out = left_out(r)
    assert took < 5 and (out.status, out.points) == ("failed", ())
    assert f"the {where} failed (it was cut by its time limit" in out.why
    assert r.roles.count(d.ASSESSOR_BACKUP_ROLE) == 1
    if (
        where == "check"
    ):  # what could not be checked is in the stored run, with the reason, and only there
        assert [x["dropped"] for x in written(r) if x.get("step")] == [out.why]
        assert "banksman" not in json.dumps(r.r.dossier.left_out.model_dump())  # type: ignore[union-attr]


def test_when_only_the_drafter_s_own_model_hangs_its_backup_drafts(hangs: Any) -> None:
    def backup(prompt: str) -> str:
        return looks(verdict(1, "right")) if is_check(prompt) else says(PAY)(prompt)

    r, took = hanging(hangs, "drafter", backup=backup)
    assert took < 5 and [p.text for p in left_out(r).points] == [PAY[2]]


@pytest.mark.parametrize("mode", ["ask", "review"])
def test_when_only_the_check_s_own_model_hangs_its_backup_checks(hangs: Any, mode: str) -> None:
    r, took = hanging(hangs, "check", backup=lambda p: looks(verdict(1, "right")), mode=mode)
    assert took < 5 and left_out(r).status == "ok" and len(left_out(r).points) == 1


def test_a_second_asker_that_hangs_is_not_waited_for_long(hangs: Any) -> None:
    both = Settings(dossier_ask_askers=2)
    r, took = hanging(hangs, "asker", settings=both)
    assert took < 5 and left_out(r).questions == ("Fees Schedule",)
    assert [p.text for p in left_out(r).points] == [PAY[2]]


def test_a_drafter_of_its_own_that_hangs_is_cut_as_soon(hangs: Any) -> None:
    own = Settings(dossier_ask_drafter="drafter")
    script = {d.PLANNER_ROLE: lambda p: asks("Fees Schedule"), "drafter": hangs}
    t = time.monotonic()
    draft = {"text": DRAFT, "mode": "ask", "searched": True}
    r = Run(script, draft=draft, settings=own, limits={"deadline_ms": 60000})
    assert time.monotonic() - t < 5 and "cut by its time limit" in left_out(r).why
