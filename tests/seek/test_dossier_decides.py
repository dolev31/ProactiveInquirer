"""What `dossier_max_checks` cuts, and what is judged by default. On ConditionalQA more than ten rules
applied in 79 of 200 runs, and the ten returned were the first in passage order: "you can reclaim
92%" was, and "a private adoption does not qualify" was not. And a sort before the judging lost
rules in official words that the judge, shown them, knew ("a controlled-access port zone")."""

from __future__ import annotations

import json
from typing import Any

from tests.seek._dossier_fakes import shown
from tests.seek.test_dossier_run import Run
from tests.seek.test_dossier_screen import LONG, RULE, judges, prompts, shown_to, wide

from pinq_service import dossier as d
from pinq_service.settings import Settings

QUIET: dict[str, Any] = {"dossier_max_questions": 0}


def _deciding(*decides: bool | None, verdicts: str = "applies") -> Any:
    """An assessor that finds that every passage applies; `decides` in passage order, None: unsaid."""

    def reply(prompt: str) -> str:
        entries = []
        for i, (n, (_, text)) in enumerate(shown(prompt).items()):
            verdict = verdicts.split()[i % len(verdicts.split())]
            entry: dict[str, Any] = {
                "passage": f"E{n}",
                "verdict": verdict,
                "do": "Do it.",
                "quote": text,
            }
            if i < len(decides) and decides[i] is not None:
                entry["decides"] = decides[i]
            entries.append(entry)
        return json.dumps({"passages": entries, "answer": "Yes.", "missing": [], "settled": True})

    return reply


def _order(assessor: Any, **kw: Any) -> list[str]:
    run = Run({d.ASSESSOR_ROLE: assessor}, settings=Settings(**(QUIET | kw)))
    assert run.r.dossier is not None
    return [c.doc_id for c in run.r.dossier.checks]


def test_the_rules_that_could_change_the_outcome_come_first_and_are_cut_last() -> None:
    plain = _order(_deciding())
    assert len(plain) == 5  # every passage found, in the order it was read
    late = [False, False, False, True, False]
    assert _order(_deciding(*late)) == [plain[3], *plain[:3], plain[4]]
    assert _order(_deciding(*late), dossier_max_checks=1) == [plain[3]]


def test_a_possible_rule_that_decides_comes_before_a_certain_one_that_does_not() -> None:
    """Who is shut out is often only "maybe": the request does not say."""
    plain = _order(_deciding())
    got = _order(_deciding(False, True, verdicts="applies maybe applies applies applies"))
    assert got.index(plain[1]) < got.index(plain[0])


def test_a_model_that_does_not_say_gets_the_order_of_the_verdicts() -> None:
    plain = _order(_deciding())
    assert _order(_deciding(None, None, True)) == plain


def test_by_default_everything_found_is_judged_side_by_side_and_nothing_is_sorted() -> None:
    script = {d.ASSESSOR_ROLE: judges}
    run = Run(script, behaviour=wide(30, rule_at=14), context=LONG, settings=Settings(**QUIET))
    b = run.r.dossier
    assert b is not None and [c.doc_id for c in b.checks] == ["monument"] and b.not_done == ()
    assert prompts(run, d.SCREENER_ROLE) == [] and b.passages_screened == 0
    assert b.passages_judged == b.passages_found > 100
    parts = shown_to(run, d.ASSESSOR_ROLE)
    assert len(parts) >= 4 and max(parts) <= Settings().dossier_assess_part
    assert sum(RULE in p for p in prompts(run, d.ASSESSOR_ROLE)) >= 1


def test_the_planner_reads_the_first_passages_and_not_all_that_are_judged() -> None:
    """It names what to search for next. Shown all of some 200 passages, it was cut at 25 s in 6 of
    49 requests, and nothing was searched for the person's case."""
    script = {d.ASSESSOR_ROLE: judges}
    run = Run(script, behaviour=wide(30, rule_at=14), context=LONG, settings=Settings(**QUIET))
    assert run.r.dossier is not None and run.r.dossier.passages_judged > 100
    assert shown_to(run, d.PLANNER_ROLE) == [d.PLANNER_PASSAGES]
