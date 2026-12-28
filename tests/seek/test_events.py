"""Events and EventDrafter: progress reporting at the Drafter seam, without changing drafts."""

from __future__ import annotations

from typing import Any

import pytest

from pinq.budget import BudgetLedger
from pinq.types import Ask, Draft, Evidence, EvidenceUnit, TaskView
from pinq.view import make_view
from pinq_service.events import Event, EventDrafter, safe_sink


def _view() -> TaskView:
    return make_view(
        task_id="r",
        suite_id="seek",
        question="q?",
        instructions="",
        corpus_id="c",
        corpus_hash="h",
        word_cap=10,
    )


def _ev(*texts: str) -> Evidence:
    return Evidence.of(
        [
            EvidenceUnit.make(corpus_id="c", doc_id=f"d{i}", span="0:1", title="", text=t)
            for i, t in enumerate(texts)
        ]
    )


class CountingDrafter:
    def __init__(self) -> None:
        self.draft_calls = 0
        self.resolve_calls: list[tuple[Any, ...]] = []

    def resolve(self, view, ask, ev, *, seed, ledger):  # type: ignore[no-untyped-def]
        self.resolve_calls.append((view, ask, ev, seed, ledger))
        return ("reply", ev)

    def draft(self, view, ev, *, seed, ledger):  # type: ignore[no-untyped-def]
        self.draft_calls += 1
        return Draft(text=f"draft over {len(ev)} units, call {self.draft_calls}")


def test_event_drafter_emits_one_draft_per_question_indexed_by_the_question() -> None:
    events: list[Event] = []
    q = [0]
    d = EventDrafter(CountingDrafter(), events.append, question_index=lambda: q[0])
    led = BudgetLedger(cap=4)
    d1 = d.draft(_view(), _ev("a"), seed=0, ledger=led)
    q[0] = 1  # the second question found nothing new: same evidence, a memo hit
    d2 = d.draft(_view(), _ev("a"), seed=0, ledger=led)
    q[0] = 2
    d3 = d.draft(_view(), _ev("a", "b"), seed=0, ledger=led)
    d.draft(_view(), _ev("a", "b"), seed=0, ledger=led)  # the loop's final redraft: no event
    assert [dict(e.data) for e in events] == [
        {"index": 0, "sha": d1.sha, "cached": False},
        {"index": 1, "sha": d2.sha, "cached": True},
        {"index": 2, "sha": d3.sha, "cached": False},
    ]


def test_no_draft_event_before_any_question() -> None:
    events: list[Event] = []
    d = EventDrafter(CountingDrafter(), events.append, question_index=lambda: -1)
    d.draft(_view(), _ev(), seed=0, ledger=BudgetLedger(cap=1))
    assert events == []


def test_a_memo_hit_is_recorded_as_a_zero_cost_cache_hit_call() -> None:
    from pinq.types import CallTelemetry

    class Billing(CountingDrafter):
        def draft(self, view, ev, *, seed, ledger):  # type: ignore[no-untyped-def]
            ledger.record_call(
                CallTelemetry(
                    call_id="real",
                    actor="drafter",
                    model="gw/drafter",
                    provider="p",
                    request_sha="req",
                    response_sha="resp",
                    tok_prompt=100,
                    tok_completion=50,
                    usd=0.01,
                    wall_ms=900,
                )
            )
            return super().draft(view, ev, seed=seed, ledger=ledger)

    led = BudgetLedger(cap=4)
    d = EventDrafter(Billing(), lambda e: None)
    d.draft(_view(), _ev("a"), seed=0, ledger=led)
    d.draft(_view(), _ev("a"), seed=0, ledger=led)
    real, hit = led.calls
    assert hit.cache_hit and not real.cache_hit
    assert (hit.model, hit.actor, hit.request_sha) == ("gw/drafter", "drafter", "req")
    assert (hit.tok_prompt, hit.tok_completion, hit.usd, hit.wall_ms) == (0, 0, 0.0, 0)
    assert hit.call_id != real.call_id
    assert led.usage.tok_total == 150


def test_a_cut_or_failed_draft_falls_back_to_the_last_draft() -> None:
    from pinq_service.deadline import DeadlineExceeded, RunHealth

    class Flaky(CountingDrafter):
        def __init__(self, exc: Exception) -> None:
            super().__init__()
            self.exc = exc

        def draft(self, view, ev, *, seed, ledger):  # type: ignore[no-untyped-def]
            if self.draft_calls >= 1:
                raise self.exc
            return super().draft(view, ev, seed=seed, ledger=ledger)

        def resolve(self, view, ask, ev, *, seed, ledger):  # type: ignore[no-untyped-def]
            raise self.exc

    for exc in (DeadlineExceeded("drafter"), ConnectionError("down")):
        health = RunHealth()
        events: list[Event] = []
        d = EventDrafter(Flaky(exc), events.append, question_index=lambda: 0, health=health)
        led = BudgetLedger(cap=4)
        first = d.draft(_view(), _ev("a"), seed=0, ledger=led)
        assert d.draft(_view(), _ev("a", "b"), seed=0, ledger=led) is first
        assert d.resolve(_view(), Ask(text="x"), _ev("a"), seed=0, ledger=led) == ("", _ev("a"))
        if isinstance(exc, ConnectionError):
            assert health.failure == ("drafter", "ConnectionError")
        else:
            assert health.failure is None


def test_a_drafter_failure_before_any_question_is_raised() -> None:
    from pinq_service.deadline import RunHealth

    class Down(CountingDrafter):
        def draft(self, view, ev, *, seed, ledger):  # type: ignore[no-untyped-def]
            raise ConnectionError("down")

    d = EventDrafter(Down(), lambda e: None, question_index=lambda: -1, health=RunHealth())
    with pytest.raises(ConnectionError):
        d.draft(_view(), _ev(), seed=0, ledger=BudgetLedger(cap=1))


def test_event_drafter_memoizes_a_draft_of_the_same_evidence() -> None:
    """draft() is pure in (view, subset_hash, seed), so the loop's final redraft of the
    evidence the last turn already drafted is served from memory: no second LLM call and no
    second event."""
    events: list[Event] = []
    inner = CountingDrafter()
    d = EventDrafter(inner, events.append)
    led = BudgetLedger(cap=4)
    first = d.draft(_view(), _ev("a", "b"), seed=0, ledger=led)
    again = d.draft(_view(), _ev("b", "a"), seed=0, ledger=led)  # same set, other order
    assert again is first
    assert inner.draft_calls == 1
    d.draft(_view(), _ev("a", "b"), seed=1, ledger=led)  # another seed is another draft
    assert inner.draft_calls == 2


def test_event_drafter_delegates_resolve_unchanged() -> None:
    inner = CountingDrafter()
    d = EventDrafter(inner, lambda e: None)
    led = BudgetLedger(cap=4)
    ev = _ev("a")
    ask = Ask(text="x")
    assert d.resolve(_view(), ask, ev, seed=3, ledger=led) == ("reply", ev)
    assert inner.resolve_calls == [(_view(), ask, ev, 3, led)]


def test_event_drafter_exposes_inner_prompt_hashes() -> None:
    class WithHashes(CountingDrafter):
        prompt_hashes = {"drafter_draft": "abc"}

    assert EventDrafter(WithHashes(), lambda e: None).prompt_hashes == {"drafter_draft": "abc"}


def test_event_data_is_read_only() -> None:
    e = Event("question", {"index": 0, "text": "q"})
    with pytest.raises(TypeError):
        e.data["index"] = 1  # type: ignore[index]


def test_event_kind_is_checked() -> None:
    with pytest.raises(ValueError):
        Event("nonsense", {})  # type: ignore[arg-type]


def test_safe_sink_swallows_sink_failures() -> None:
    seen: list[Event] = []

    def bad(e: Event) -> None:
        seen.append(e)
        raise RuntimeError("client went away")

    sink = safe_sink(bad)
    sink(Event("started", {"run_id": "r"}))
    sink(Event("stopped", {"reason": "done"}))
    assert [e.kind for e in seen] == ["started", "stopped"]
