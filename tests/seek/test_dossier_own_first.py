"""The chosen model's verdicts are waited for while there is time, also when the backup has replied.

In a measured run of 1,430 requests with a deadline of 60 s the assessor was cut after 60%
of the time it had left, mostly at about 22 s; a call that ended took up to 26 s. The backup model then judged,
and what the person's situation triggered was in the result in 24% of those cases, against 95% when
the chosen model had judged. The backup is now asked at the same moment, and its verdicts are used
only when the chosen model's have not come by the limit."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest
from tests.seek.test_dossier_run import Clock, Run, judge, settling

from pinq_service import dossier as d
from pinq_service.deadline import DeadlineExceeded, DeadlineLLM, Stop, stopped_by
from pinq_service.settings import Settings

QUICK = Settings(dossier_max_questions=0, dossier_follow_ups=0)
LIMITS = {"deadline_ms": 60000}


@pytest.fixture(autouse=True)
def _short_share(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(d, "OWN_SHARE", 0.002)  # the backup is asked after about 0.1 s


def other(prompt: str) -> str:
    """The backup's reply: the same verdicts, and an answer that is not the chosen model's."""
    return settling(prompt).replace("File form D-10 [E1].", "The backup's answer [E1].")


def test_a_slow_reply_of_the_chosen_model_is_used_though_the_backup_replied_first() -> None:
    replied = threading.Event()

    def slow(prompt: str) -> str:
        assert replied.wait(10), "the backup was not asked while the chosen model was at work"
        time.sleep(0.05)
        return settling(prompt)

    def quick(prompt: str) -> str:
        replied.set()
        return other(prompt)

    script = {d.ASSESSOR_ROLE: slow, d.ASSESSOR_BACKUP_ROLE: quick}
    run = Run(script, settings=QUICK, limits=LIMITS)
    assert run.r.answer.text == "File form D-10 [E1]."
    assert run.r.dossier is not None and run.r.dossier.complete
    assert run.out.dossier["calls"][d.ASSESSOR_BACKUP_ROLE] == 1  # paid for, and counted
    assert run.r.usage.cost_unknown_calls == 0


def test_when_the_chosen_model_never_replies_the_backup_s_verdicts_are_there() -> None:
    replied = threading.Event()

    def hangs(prompt: str) -> str:
        assert replied.wait(10)
        raise DeadlineExceeded("assessor", "cut")

    def quick(prompt: str) -> str:
        replied.set()
        return other(prompt)

    script = {d.ASSESSOR_ROLE: hangs, d.ASSESSOR_BACKUP_ROLE: quick}
    run = Run(script, settings=QUICK, limits=LIMITS)
    assert run.r.answer.text == "The backup's answer [E1]."
    assert run.roles.count(d.ASSESSOR_BACKUP_ROLE) == 1  # not asked a second time afterwards


def test_a_backup_still_at_work_when_the_chosen_model_replies_is_not_waited_for() -> None:
    asked, end = threading.Event(), threading.Event()

    def slow(prompt: str) -> str:
        assert asked.wait(10)
        return settling(prompt)

    def slower(prompt: str) -> str:
        asked.set()
        end.wait(20)
        return other(prompt)

    t0 = time.monotonic()
    try:
        script = {d.ASSESSOR_ROLE: slow, d.ASSESSOR_BACKUP_ROLE: slower}
        run = Run(script, settings=QUICK, limits=LIMITS)
    finally:
        end.set()
    assert time.monotonic() - t0 < 10
    assert run.r.answer.text == "File form D-10 [E1]."
    (cut,) = run.out.persistence_record()["seek_cut_calls"]
    assert (cut["role"], cut["abandoned"], cut["in_ledger"]) == (
        d.ASSESSOR_BACKUP_ROLE,
        True,
        False,
    )
    assert run.r.usage.cost_unknown_calls == 1  # it was sent: its cost is not known, and said so


def test_a_quick_reply_asks_no_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(d, "OWN_SHARE", 0.6)
    run = Run({d.ASSESSOR_ROLE: judge}, settings=QUICK, limits=LIMITS)
    assert d.ASSESSOR_BACKUP_ROLE not in run.roles


def test_a_failure_before_the_share_is_over_is_the_backup_s_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d, "OWN_SHARE", 0.6)
    t0 = time.monotonic()
    run = Run(
        {d.ASSESSOR_ROLE: lambda p: "", d.ASSESSOR_BACKUP_ROLE: other},
        settings=QUICK,
        limits=LIMITS,
    )
    assert run.r.answer.text == "The backup's answer [E1]." and time.monotonic() - t0 < 10


def test_the_chosen_model_s_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Up to `ASSESS_OWN_S` when there is that much, else all there is; its share when that is more."""
    monkeypatch.setattr(d, "OWN_SHARE", 0.6)
    for at, own in ((30.0, 30.0), (50.0, d.ASSESS_OWN_S), (100.0, 60.0)):
        limit = d.leaving_time_for_the_backup(lambda role, at=at: at, Settings(), Clock())
        assert limit(d.ASSESSOR_ROLE) == pytest.approx(own)
        assert limit(d.ASSESSOR_BACKUP_ROLE) == at
        # the planner has all that the plan may take: its backup works beside it too
        assert limit(d.PLANNER_ROLE) == pytest.approx(min(at, d.PLAN_MAX_S))
        assert limit(d.SCREENER_ROLE) == pytest.approx(0.6 * min(at, d.SCREEN_MAX_S))


PLANS = Settings(dossier_max_questions=0)


def plan(query: str) -> str:
    return json.dumps({"searches": [], "situation": [query]})


def test_a_slow_planner_is_still_waited_for_when_its_backup_fails() -> None:
    """Of 25 requests on a crowded gateway two lost every search for the person's case: the
    planner was cut at 15 s, and then its backup, which had the 10 s after that."""
    replied = threading.Event()

    def slow(prompt: str) -> str:
        assert replied.wait(10), "the backup was not asked while the planner was at work"
        time.sleep(0.05)
        return plan("ponds near a school")

    def fails(prompt: str) -> str:
        replied.set()
        raise DeadlineExceeded("planner", "cut")

    script = {d.PLANNER_ROLE: slow, d.PLANNER_BACKUP_ROLE: fails, d.ASSESSOR_ROLE: judge}
    run = Run(script, settings=PLANS, limits=LIMITS)
    assert "ponds near a school" in run.out.dossier["searches"]
    assert run.r.dossier is not None and not run.r.dossier.not_done


def test_the_first_plan_to_come_is_used_and_the_other_is_not_waited_for() -> None:
    """Unlike verdicts: a plan is worth what the time after it can still find and judge."""
    asked, end = threading.Event(), threading.Event()

    def hangs(prompt: str) -> str:
        asked.set()
        end.wait(20)
        return plan("late")

    def quick(prompt: str) -> str:
        assert asked.wait(10)
        return plan("ponds near a school")

    t0 = time.monotonic()
    try:
        script = {d.PLANNER_ROLE: hangs, d.PLANNER_BACKUP_ROLE: quick, d.ASSESSOR_ROLE: judge}
        run = Run(script, settings=PLANS, limits=LIMITS)
    finally:
        end.set()
    assert time.monotonic() - t0 < 10
    searches = run.out.dossier["searches"]
    assert "ponds near a school" in searches and "late" not in searches
    assert run.r.dossier is not None and not run.r.dossier.not_done


class _Hangs:
    def __init__(self) -> None:
        self.end = threading.Event()

    def complete(self, **kw: Any) -> Any:
        self.end.wait(20)
        raise RuntimeError("late")


def test_stopping_ends_the_wait_and_refuses_a_later_call() -> None:
    inner, stop = _Hangs(), Stop()
    llm = DeadlineLLM(inner, clock=time.monotonic, limit_for=lambda role: time.monotonic() + 20)
    threading.Timer(0.1, stop.stop).start()
    ask: dict[str, Any] = {"role": "assessor", "messages": [], "seed": 0}
    t0 = time.monotonic()
    try:
        with stopped_by(stop):
            for _ in range(2):  # the second is refused before it is sent
                with pytest.raises(DeadlineExceeded, match="no longer needed"):
                    llm.complete(**ask)
    finally:
        inner.end.set()
    assert time.monotonic() - t0 < 5 and len(llm.cut_calls) == 1
