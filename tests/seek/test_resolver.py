"""Resolver: one Questioner question -> calls to every usable source -> EvidenceUnits.

Fake sources only. What is pinned: parallel execution, per-source concurrency, status
mapping, the tool-call budget, the router's place (need rendered, context only as
forbidden_text, failures contained), the trail, the events and their order."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from pinq_service import resolver as resolver_mod
from pinq_service.events import Event
from pinq_service.resolver import ROUTER_SOURCE, Resolver
from pinq_service.sources.base import (
    ResultItem,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
    search_spec,
)

GENERIC = ToolSpec(
    source="mcp:wx",
    name="get_weather",
    description="Weather for a city",
    input_schema={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
    kind="generic",
    query_arg=None,
    read_only=True,
)
REFUSED = ToolSpec(
    source="mcp:wx",
    name="delete_city",
    description="",
    input_schema={"type": "object"},
    kind="generic",
    query_arg=None,
    read_only=False,
    refused_reason="destructive",
)
MCP_SEARCH_NO_K = ToolSpec(
    source="mcp:docs",
    name="find",
    description="",
    input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
    kind="search",
    query_arg="q",
    read_only=True,
)

Behaviour = Callable[[ToolCall, float], ToolResult]


def items(call: ToolCall, *texts: str, **kw: Any) -> ToolResult:
    return ToolResult(
        call=call,
        items=tuple(ResultItem(text=t, doc_id=f"doc-{t}") for t in texts),
        **kw,
    )


class FakeSource:
    def __init__(
        self,
        name: str,
        behaviour: Behaviour | None = None,
        *,
        max_concurrency: int = 8,
    ) -> None:
        self.name = name
        self.max_concurrency = max_concurrency
        self.behaviour = behaviour or (lambda call, t: items(call, f"{name}-hit"))
        self.calls: list[tuple[ToolCall, float]] = []
        self.inflight = 0
        self.max_inflight = 0
        self._lock = threading.Lock()

    def open(self) -> list[ToolSpec]:  # pragma: no cover - the resolver never opens
        raise AssertionError("the resolver must not open sources")

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        with self._lock:
            self.calls.append((call, timeout_s))
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            return self.behaviour(call, timeout_s)
        finally:
            with self._lock:
                self.inflight -= 1

    def close(self) -> None:  # pragma: no cover
        raise AssertionError("the resolver must not close sources")


class Recorder:
    def __init__(self) -> None:
        self.rows: list[tuple[str, float]] = []

    def record(self, currency: str, amount: float = 1.0) -> None:
        self.rows.append((currency, amount))

    def total(self, currency: str) -> float:
        return sum(a for c, a in self.rows if c == currency)


class FakeRouter:
    def __init__(self, result: Any = None, exc: Exception | None = None) -> None:
        self.result = result if result is not None else ([], 0)
        self.exc = exc
        self.requests: list[dict[str, Any]] = []

    def propose(self, question, need, tools, *, forbidden_text=""):  # type: ignore[no-untyped-def]
        self.requests.append(
            {"question": question, "need": need, "tools": tools, "forbidden_text": forbidden_text}
        )
        if self.exc is not None:
            raise self.exc
        return self.result


def make(
    tools: list[ToolSpec],
    sources: Mapping[str, FakeSource],
    **kw: Any,
) -> tuple[Resolver, list[Event], Recorder]:
    events: list[Event] = []
    rec = Recorder()
    args: dict[str, Any] = dict(
        router=None,
        need="the need",
        context="",
        max_tool_calls=64,
        call_timeout_s=8.0,
        unit_chars=1200,
        sink=events.append,
        recorder=rec,
        corpus_hash="h",
    )
    args.update(kw)
    return Resolver(tools, sources, **args), events, rec


def statuses(r: Resolver, i: int = -1) -> list[tuple[str, str, str]]:
    return [(c.source, c.tool, st) for c, st in r.trail[i].calls]


# ----------------------------------------------------------------- calls and results


def test_every_usable_search_tool_is_called_with_the_question_and_k() -> None:
    a, b = FakeSource("hosted:a"), FakeSource("http:b")
    r, _, _ = make(
        [search_spec("hosted:a", ""), search_spec("http:b", "")], {"hosted:a": a, "http:b": b}
    )
    units = r.search("Who founded Tesla?", 5)
    assert [c.arguments for c, _ in a.calls] == [{"query": "Who founded Tesla?", "k": 5}]
    assert [c.arguments for c, _ in b.calls] == [{"query": "Who founded Tesla?", "k": 5}]
    assert [u.text for u in units] == ["hosted:a-hit", "http:b-hit"]
    assert {u.corpus_id for u in units} == {"hosted:a/search", "http:b/search"}


def test_k_is_dropped_when_the_tool_schema_has_no_k() -> None:
    s = FakeSource("mcp:docs")
    r, _, _ = make([MCP_SEARCH_NO_K], {"mcp:docs": s})
    r.search("what is x", 5)
    assert s.calls[0][0].arguments == {"q": "what is x"}


def test_refused_and_generic_tools_without_a_router_are_never_called() -> None:
    wx = FakeSource("mcp:wx")
    r, _, _ = make(
        [GENERIC, REFUSED, search_spec("hosted:a", "")],
        {"mcp:wx": wx, "hosted:a": FakeSource("hosted:a")},
    )
    r.search("q", 5)
    assert wx.calls == []


def test_calls_run_in_parallel() -> None:
    barrier = threading.Barrier(2, timeout=2.0)

    def meet(call: ToolCall, t: float) -> ToolResult:
        barrier.wait()  # raises BrokenBarrierError if the calls ran one after the other
        return items(call, call.source)

    a, b = FakeSource("hosted:a", meet), FakeSource("hosted:b", meet)
    r, _, _ = make(
        [search_spec("hosted:a", ""), search_spec("hosted:b", "")], {"hosted:a": a, "hosted:b": b}
    )
    r.search("q", 5)
    assert statuses(r) == [("hosted:a", "search", "ok"), ("hosted:b", "search", "ok")]


def test_per_source_concurrency_is_bounded_and_queueing_is_not_a_timeout() -> None:
    """Three calls to one source of max_concurrency 1: they run one at a time, and each gets
    the full timeout, because the slot is taken before the call (and its clock) starts."""

    def slow(call: ToolCall, t: float) -> ToolResult:
        time.sleep(0.05)
        return items(call, call.tool)

    src = FakeSource("mcp:docs", slow, max_concurrency=1)
    tools = [
        ToolSpec("mcp:docs", n, "", MCP_SEARCH_NO_K.input_schema, "search", "q", True)
        for n in ("t1", "t2", "t3")
    ]
    r, _, _ = make(tools, {"mcp:docs": src}, call_timeout_s=8.0)
    r.search("q", 5)
    assert src.max_inflight == 1
    assert [t for _, t in src.calls] == [8.0, 8.0, 8.0]
    assert [st for *_, st in statuses(r)] == ["ok", "ok", "ok"]


def test_units_are_deduplicated_and_capped_at_k_round_robin() -> None:
    def many(call: ToolCall, t: float) -> ToolResult:
        p = call.source[-1]
        return items(call, f"{p}1", f"{p}2", f"{p}1", f"{p}3")  # p1 twice: one unit

    a, b = FakeSource("hosted:a", many), FakeSource("hosted:b", many)
    r, _, _ = make(
        [search_spec("hosted:a", ""), search_spec("hosted:b", "")], {"hosted:a": a, "hosted:b": b}
    )
    units = r.search("q", 5)
    assert [u.text for u in units] == ["a1", "b1", "a2", "b2", "a3"]
    assert r.units_beyond_k == 1  # b3


def test_failing_source_is_recorded_and_the_others_still_returned() -> None:
    bad = FakeSource("http:bad", lambda c, t: error_result(c, "HTTP 500"))
    boom = FakeSource("http:boom", lambda c, t: (_ for _ in ()).throw(RuntimeError("bug")))
    slow = FakeSource("http:slow", lambda c, t: error_result(c, "timeout"))
    good = FakeSource("hosted:ok")
    gone = FakeSource("mcp:gone", lambda c, t: error_result(c, "session ended: ReadError"))
    tools = [
        search_spec(n, "") for n in ("http:bad", "http:boom", "http:slow", "hosted:ok", "mcp:gone")
    ]
    r, _, rec = make(
        tools,
        {
            "http:bad": bad,
            "http:boom": boom,
            "http:slow": slow,
            "hosted:ok": good,
            "mcp:gone": gone,
        },
    )
    units = r.search("q", 5)
    assert [u.text for u in units] == ["hosted:ok-hit"]
    assert [st for *_, st in statuses(r)] == ["error", "error", "timeout", "ok", "error"]
    assert rec.total("tool_calls") == 5
    assert rec.total("tool_errors") == 4


def test_a_call_that_overruns_its_timeout_is_abandoned_as_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resolver_mod, "STRAGGLER_GRACE_S", 0.1)
    release = threading.Event()

    def hang(call: ToolCall, t: float) -> ToolResult:
        release.wait(5.0)  # ignores its timeout: a buggy source
        return items(call, "late")

    try:
        r, _, _ = make(
            [search_spec("http:hang", ""), search_spec("hosted:ok", "")],
            {"http:hang": FakeSource("http:hang", hang), "hosted:ok": FakeSource("hosted:ok")},
            call_timeout_s=0.2,
        )
        t0 = time.monotonic()
        units = r.search("q", 5)
        assert time.monotonic() - t0 < 2.0
        assert [st for *_, st in statuses(r)] == ["timeout", "ok"]
        assert [u.text for u in units] == ["hosted:ok-hit"]
    finally:
        release.set()


def test_call_timeout_is_clamped_to_the_time_left() -> None:
    now = [100.0]
    src = FakeSource("hosted:a")
    r, _, _ = make(
        [search_spec("hosted:a", "")],
        {"hosted:a": src},
        call_timeout_s=8.0,
        clock=lambda: now[0],
        deadline_at=102.5,
    )
    r.search("q", 5)
    now[0] = 102.4
    r.search("q2", 5)
    assert [t for _, t in src.calls] == [2.5, resolver_mod.MIN_CALL_TIMEOUT_S]


def test_dropped_parts_are_counted_for_warnings() -> None:
    src = FakeSource("mcp:img", lambda c, t: items(c, "caption", dropped=2))
    r, _, _ = make([search_spec("mcp:img", "")], {"mcp:img": src})
    r.search("q", 5)
    r.search("q2", 5)
    assert any("mcp:img" in w and "4" in w for w in r.warnings())


# ----------------------------------------------------------------- budget


def test_budget_exhaustion_skips_further_calls_and_sets_the_flag() -> None:
    a, b = FakeSource("hosted:a"), FakeSource("hosted:b")
    r, _, rec = make(
        [search_spec("hosted:a", ""), search_spec("hosted:b", "")],
        {"hosted:a": a, "hosted:b": b},
        max_tool_calls=3,
    )
    r.search("q1", 5)
    assert not r.tool_budget_exhausted
    r.search("q2", 5)
    assert statuses(r) == [("hosted:a", "search", "ok"), ("hosted:b", "search", "skipped_budget")]
    assert r.tool_budget_exhausted
    assert r.search("q3", 5) == ()
    assert [st for *_, st in statuses(r)] == ["skipped_budget", "skipped_budget"]
    assert len(a.calls) + len(b.calls) == 3 == r.tool_calls
    assert rec.total("tool_calls") == 3


def test_budget_is_spent_exactly_when_it_reaches_zero() -> None:
    r, _, _ = make(
        [search_spec("hosted:a", "")], {"hosted:a": FakeSource("hosted:a")}, max_tool_calls=1
    )
    r.search("q1", 5)
    assert r.tool_budget_exhausted  # nothing left for another question


# ----------------------------------------------------------------- router


def test_router_calls_are_included_and_the_context_is_only_forbidden_text() -> None:
    wx = FakeSource("mcp:wx", lambda c, t: items(c, f"weather in {c.arguments['city']}"))
    routed = ToolCall("mcp:wx", "get_weather", {"city": "Oslo"})
    router = FakeRouter(([routed], 0))
    r, _, _ = make(
        [search_spec("hosted:a", ""), GENERIC, REFUSED],
        {"hosted:a": FakeSource("hosted:a"), "mcp:wx": wx},
        router=router,
        need="weather near the fjords",
        context="SECRET caller context",
    )
    units = r.search("What is the weather in Oslo?", 5)
    assert [u.text for u in units] == ["hosted:a-hit", "weather in Oslo"]
    req = router.requests[0]
    assert req["question"] == "What is the weather in Oslo?"
    assert req["need"] == "weather near the fjords"
    assert req["forbidden_text"] == "SECRET caller context"
    assert statuses(r) == [("hosted:a", "search", "ok"), ("mcp:wx", "get_weather", "ok")]


def test_router_is_not_asked_without_usable_generic_tools() -> None:
    router = FakeRouter()
    r, _, _ = make(
        [search_spec("hosted:a", ""), REFUSED], {"hosted:a": FakeSource("hosted:a")}, router=router
    )
    r.search("q", 5)
    assert router.requests == []


def test_router_failure_is_recorded_and_search_tools_still_run() -> None:
    wx = FakeSource("mcp:wx")
    router = FakeRouter(exc=TimeoutError("gateway"))
    r, _, _ = make(
        [search_spec("hosted:a", ""), GENERIC],
        {"hosted:a": FakeSource("hosted:a"), "mcp:wx": wx},
        router=router,
    )
    units = r.search("q", 5)
    assert [u.text for u in units] == ["hosted:a-hit"]
    assert wx.calls == []
    assert statuses(r) == [("hosted:a", "search", "ok"), (ROUTER_SOURCE, "propose", "error")]
    assert any("router" in w and "TimeoutError" in w for w in r.warnings())
    r.search("q2", 5)  # the next question asks the router again
    assert len(router.requests) == 2


def test_router_invalid_proposals_are_recorded_as_invalid_args() -> None:
    router = FakeRouter(([], 2))
    r, _, _ = make(
        [GENERIC],
        {"mcp:wx": FakeSource("mcp:wx")},
        router=router,
    )
    assert r.search("q", 5) == ()
    assert statuses(r) == [(ROUTER_SOURCE, "propose", "invalid_args")] * 2
    assert r.tool_calls == 0  # nothing was sent to a source
    assert any("2" in w and "invalid" in w for w in r.warnings())


def test_router_calls_respect_the_budget() -> None:
    router = FakeRouter(([ToolCall("mcp:wx", "get_weather", {"city": "Oslo"})], 0))
    wx = FakeSource("mcp:wx")
    r, _, _ = make(
        [search_spec("hosted:a", ""), GENERIC],
        {"hosted:a": FakeSource("hosted:a"), "mcp:wx": wx},
        router=router,
        max_tool_calls=1,
    )
    r.search("q", 5)
    assert statuses(r) == [
        ("hosted:a", "search", "ok"),
        ("mcp:wx", "get_weather", "skipped_budget"),
    ]
    assert wx.calls == []


# ----------------------------------------------------------------- trail and events


def test_trail_entries_match_calls_and_new_uids() -> None:
    r, _, _ = make([search_spec("hosted:a", "")], {"hosted:a": FakeSource("hosted:a")})
    first = r.search("q1", 5)
    again = r.search("q2", 5)  # the same hit: nothing new
    assert [t.index for t in r.trail] == [0, 1]
    assert [t.question for t in r.trail] == ["q1", "q2"]
    assert r.trail[0].new_uids == [u.uid for u in first]
    assert r.trail[1].new_uids == []
    assert [u.uid for u in again] == [u.uid for u in first]
    assert r.found_by == {first[0].uid: 0}
    assert list(r.units) == [first[0].uid]


def test_events_are_emitted_in_order_question_then_evidence() -> None:
    r, events, _ = make([search_spec("hosted:a", "")], {"hosted:a": FakeSource("hosted:a")})
    u1 = r.search("q1", 5)
    r.search("q2", 5)
    assert [e.kind for e in events] == ["question", "evidence", "question", "evidence"]
    assert dict(events[0].data) == {"index": 0, "text": "q1"}
    assert dict(events[1].data) == {"index": 0, "ids": [u1[0].uid], "n_new": 1}
    assert dict(events[3].data) == {"index": 1, "ids": [u1[0].uid], "n_new": 0}


def test_corpus_id_names_the_usable_tool_set_in_any_order() -> None:
    t1, t2 = search_spec("hosted:a", ""), search_spec("http:b", "")
    srcs = {"hosted:a": FakeSource("hosted:a"), "http:b": FakeSource("http:b")}
    r1, _, _ = make([t1, t2, REFUSED], srcs)
    r2, _, _ = make([t2, t1], srcs)
    r3, _, _ = make([t1], srcs)
    assert r1.corpus_id == r2.corpus_id != r3.corpus_id
    assert r1.corpus_id.startswith("seek:") and len(r1.corpus_id) == len("seek:") + 12
    assert r1.corpus_hash == "h"


def test_resolver_satisfies_the_retriever_protocol() -> None:
    from pinq.protocols import Retriever

    r, _, _ = make([search_spec("hosted:a", "")], {"hosted:a": FakeSource("hosted:a")})
    assert isinstance(r, Retriever)


def test_uri_of_a_unit_is_the_uri_of_the_item_it_came_from() -> None:
    def with_uris(call: ToolCall, t: float) -> ToolResult:
        return ToolResult(
            call=call,
            items=(
                ResultItem(text="has id and uri", doc_id="d1", uri="https://x.example/1"),
                ResultItem(text="uri only", uri="https://x.example/2"),
                ResultItem(text="neither"),
            ),
        )

    r, _, _ = make([search_spec("http:x", "")], {"http:x": FakeSource("http:x", with_uris)})
    units = r.search("q", 5)
    assert [r.uri_of(u) for u in units] == ["https://x.example/1", "https://x.example/2", None]


# ----------------------------------------------------------------- stragglers and the deadline


def _hanging(release: threading.Event) -> Callable[[ToolCall, float], ToolResult]:
    def hang(call: ToolCall, t: float) -> ToolResult:
        release.wait(10.0)  # ignores its timeout: a hostile source
        return items(call, "late")

    return hang


def test_straggler_wait_is_bounded_by_the_deadline() -> None:
    release = threading.Event()
    try:
        t0 = time.monotonic()
        r, _, _ = make(
            [search_spec("http:hang", "")],
            {"http:hang": FakeSource("http:hang", _hanging(release))},
            call_timeout_s=5.0,
            deadline_at=t0 + 0.3,
        )
        r.search("q", 5)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.3 + resolver_mod.MIN_CALL_TIMEOUT_S + 0.4
        assert statuses(r) == [("http:hang", "search", "timeout")]
    finally:
        release.set()


def test_one_call_waits_one_timeout_not_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resolver_mod, "STRAGGLER_GRACE_S", 0.05)
    release = threading.Event()
    try:
        r, _, _ = make(
            [search_spec("http:hang", "")],
            {"http:hang": FakeSource("http:hang", _hanging(release))},
            call_timeout_s=0.4,
        )
        t0 = time.monotonic()
        r.search("q", 5)
        assert time.monotonic() - t0 < 0.7  # 0.4 + grace, not 2 x 0.4 + grace
    finally:
        release.set()


def test_a_busy_source_slot_times_out_without_sending() -> None:
    """A slot still held by an abandoned call is waited for only until the time is up;
    the call is then recorded as a timeout and never sent."""
    release = threading.Event()
    src = FakeSource("mcp:one", _hanging(release), max_concurrency=1)
    try:
        r, _, _ = make(
            [search_spec("mcp:one", "")],
            {"mcp:one": src},
            call_timeout_s=0.2,
            deadline_at=time.monotonic() + 0.6,
        )
        r.search("q1", 5)  # hangs, abandoned at its bound; keeps the slot
        r.search("q2", 5)
        assert [st for *_, st in statuses(r, 1)] == ["timeout"]
        assert len(src.calls) == 1  # q2 was never sent
    finally:
        release.set()


def test_tool_threads_are_daemon_and_capped_process_wide(monkeypatch: pytest.MonkeyPatch) -> None:
    from pinq_service.resolver import CallLimiter

    monkeypatch.setattr(resolver_mod, "STRAGGLER_GRACE_S", 0.05)
    limiter = CallLimiter(total=2, per_tenant=2)
    release = threading.Event()
    base = threading.active_count()
    try:
        for i in range(5):  # five hostile runs, each with its own resolver and source
            r, _, _ = make(
                [search_spec("http:hang", "")],
                {"http:hang": FakeSource("http:hang", _hanging(release))},
                call_timeout_s=0.1,
                limiter=limiter,
                tenant="t",
            )
            r.search(f"q{i}", 5)
        time.sleep(0.05)  # refused workers exit at once
        assert threading.active_count() <= base + 2
        workers = [t for t in threading.enumerate() if t.name.startswith("seek-resolve")]
        assert workers and all(t.daemon for t in workers)
        assert [st for *_, st in statuses(r)] == ["error"]  # no capacity: refused, not queued
        assert r.busy_refusals == 1
        assert r.trail[-1].note == "every tool call was refused: the service is busy"
        assert any("refused" in w and "busy" in w for w in r.warnings())
        assert r.all_refused
    finally:
        release.set()


def test_at_most_max_workers_threads_per_question() -> None:
    lock = threading.Lock()
    names: set[str] = set()
    live = [0, 0]

    def slow(call: ToolCall, t: float) -> ToolResult:
        with lock:
            names.add(threading.current_thread().name + str(threading.get_ident()))
            live[0] += 1
            live[1] = max(live[1], live[0])
        time.sleep(0.02)
        with lock:
            live[0] -= 1
        return items(call, call.tool)

    tools = [
        ToolSpec("mcp:docs", f"t{i}", "", MCP_SEARCH_NO_K.input_schema, "search", "q", True)
        for i in range(20)
    ]
    src = FakeSource("mcp:docs", slow, max_concurrency=20)
    r, _, _ = make(tools, {"mcp:docs": src})
    r.search("q", 5)
    assert [st for *_, st in statuses(r)] == ["ok"] * 20
    assert live[1] <= resolver_mod.MAX_WORKERS
    assert len(names) <= resolver_mod.MAX_WORKERS


def test_the_process_slot_is_held_only_while_a_call_runs() -> None:
    from pinq_service.resolver import CallLimiter

    tools = [
        ToolSpec("mcp:docs", f"t{i}", "", MCP_SEARCH_NO_K.input_schema, "search", "q", True)
        for i in range(3)
    ]
    r, _, _ = make(
        tools,
        {"mcp:docs": FakeSource("mcp:docs", max_concurrency=1)},
        limiter=CallLimiter(total=1, per_tenant=1),
        tenant="t",
    )
    r.search("q", 5)
    assert [st for *_, st in statuses(r)] == ["ok"] * 3  # one slot, used three times in turn


def test_one_tenant_cannot_exhaust_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    from pinq_service.resolver import CallLimiter

    monkeypatch.setattr(resolver_mod, "STRAGGLER_GRACE_S", 0.05)

    limiter = CallLimiter(total=4, per_tenant=2)
    release = threading.Event()
    try:
        for i in range(3):
            hostile, _, _ = make(
                [search_spec("http:hang", "")],
                {"http:hang": FakeSource("http:hang", _hanging(release))},
                call_timeout_s=0.1,
                limiter=limiter,
                tenant="hostile",
            )
            hostile.search(f"q{i}", 5)
        assert [st for *_, st in statuses(hostile)] == ["error"]  # its share is used up
        good, _, _ = make(
            [search_spec("hosted:a", "")],
            {"hosted:a": FakeSource("hosted:a")},
            limiter=limiter,
            tenant="good",
        )
        good.search("q", 5)
        assert statuses(good) == [("hosted:a", "search", "ok")]
    finally:
        release.set()


def test_no_call_is_sent_after_the_deadline() -> None:
    src = FakeSource("hosted:a")
    router = FakeRouter(([ToolCall("mcp:wx", "get_weather", {"city": "Oslo"})], 0))
    r, _, _ = make(
        [search_spec("hosted:a", ""), GENERIC],
        {"hosted:a": src, "mcp:wx": FakeSource("mcp:wx")},
        router=router,
        clock=lambda: 10.0,
        deadline_at=10.0,
    )
    assert r.search("q", 5) == ()
    assert src.calls == [] and router.requests == []
    assert [st for *_, st in statuses(r)] == ["timeout"]
    assert r.tool_calls == 0


def test_router_cut_by_the_deadline_sends_nothing_for_that_question() -> None:
    from pinq_service.deadline import DeadlineExceeded

    src = FakeSource("hosted:a")
    r, _, _ = make(
        [search_spec("hosted:a", ""), GENERIC],
        {"hosted:a": src, "mcp:wx": FakeSource("mcp:wx")},
        router=FakeRouter(exc=DeadlineExceeded("router")),
    )
    assert r.search("q", 5) == ()
    assert src.calls == []
    assert statuses(r) == [("hosted:a", "search", "timeout"), (ROUTER_SOURCE, "propose", "timeout")]


# ----------------------------------------------------------------- the gate's units_of seam


def test_the_default_mapping_is_the_production_uid_rule() -> None:
    from pinq_service.evidence import units_from

    s = FakeSource("hosted:a")
    r, _, _ = make([search_spec("hosted:a", "")], {"hosted:a": s})
    units = r.search("q", 5)
    expected = units_from(items(s.calls[0][0], "hosted:a-hit"), unit_chars=1200)
    assert units == expected
    assert units[0].corpus_id == "hosted:a/search" and "@" in units[0].span


def test_units_of_returns_the_mapped_units_verbatim() -> None:
    """The gate-1 seam: research EvidenceUnits pass through unchanged (uid, score)."""
    import dataclasses

    from pinq.types import EvidenceUnit

    pre = dataclasses.replace(
        EvidenceUnit.make(corpus_id="musique_v1", doc_id="t:1", span="0:5", title="T", text="hi"),
        score=2.5,
    )
    seen: list[ToolResult] = []

    def research(result: ToolResult) -> tuple[EvidenceUnit, ...]:
        seen.append(result)
        return (pre,)

    r, _, _ = make(
        [search_spec("hosted:a", "")], {"hosted:a": FakeSource("hosted:a")}, units_of=research
    )
    units = r.search("q", 5)
    assert units == (pre,) and units[0] is pre and units[0].score == 2.5
    assert r.units == {pre.uid: pre} and r.trail[0].new_uids == [pre.uid]
    assert len(seen) == 1


def test_units_of_never_sees_an_error_result() -> None:
    seen: list[ToolResult] = []
    bad = FakeSource("hosted:a", lambda call, t: error_result(call, "HTTP 500"))
    r, _, _ = make(
        [search_spec("hosted:a", "")],
        {"hosted:a": bad},
        units_of=lambda res: seen.append(res) or (),
    )
    assert r.search("q", 5) == ()
    assert seen == []


def test_a_queued_call_whose_turn_comes_after_the_cutoff_is_not_sent() -> None:
    """Invariant 6: no source call starts after the cutoff. A second wave (more calls than
    workers) whose first wave ran past `deadline_at` is recorded "timeout", unsent."""
    n = resolver_mod.MAX_WORKERS + 1
    sources = {
        f"hosted:s{i}": FakeSource(
            f"hosted:s{i}", lambda call, t: (time.sleep(0.4), items(call, call.source))[1]
        )
        for i in range(n)
    }
    r, _, _ = make(
        [search_spec(name, "") for name in sources],
        sources,
        deadline_at=time.monotonic() + 0.2,
        call_timeout_s=5.0,
    )
    r.search("q", 5)
    sent = sum(len(s.calls) for s in sources.values())
    assert sent == resolver_mod.MAX_WORKERS
    assert [st for *_, st in statuses(r)].count("timeout") == 1


def test_a_busy_refusal_does_not_consume_the_tool_budget() -> None:
    from pinq_service.resolver import CallLimiter

    limiter = CallLimiter(total=1, per_tenant=1)
    assert limiter.try_acquire("t")  # the only slot is taken elsewhere
    try:
        r, _, rec = make(
            [search_spec("hosted:a", "")],
            {"hosted:a": FakeSource("hosted:a")},
            max_tool_calls=1,
            limiter=limiter,
            tenant="t",
        )
        r.search("q", 5)
        assert r.busy_refusals == 1
        assert r.tool_calls == 0 and rec.total("tool_calls") == 0  # nothing was sent
        assert not r.tool_budget_exhausted  # the refused call is refunded
    finally:
        limiter.release("t")
    r.search("q2", 5)
    assert r.tool_calls == 1 and r.tool_budget_exhausted


@pytest.mark.parametrize(
    ("k", "filled"),
    [("full", True), (None, True), ([1], True), (3, False), (1, True), (2.5, False)],
)
def test_a_routed_tool_s_own_k_is_whatever_it_says(k: Any, filled: bool) -> None:
    """A tool can name an argument `k` that is no number of passages. Its call then counts as one with a limit of its
    own; comparing the two raised, and a call that had succeeded returned nothing."""
    schema = {"type": "object", "properties": {"id": {"type": "string"}, "k": {}}}
    lookup = ToolSpec("mcp:x", "lookup", "d", schema, "generic", None, True)
    sources = {"mcp:x": FakeSource("mcp:x"), "hosted:a": FakeSource("hosted:a")}
    router = FakeRouter(([ToolCall("mcp:x", "lookup", {"id": "7", "k": k})], 0))
    r, _, _ = make([search_spec("hosted:a", ""), lookup], sources, router=router)
    assert len(r.search("Who?", 5)) == 2 and r.health.failure is None
    assert r.trail[0].note == "" and [s for *_, s in statuses(r)] == ["ok", "ok"]
    assert r.trail[0].filled is filled
