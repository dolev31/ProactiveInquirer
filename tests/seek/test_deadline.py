"""Deadline-bounded LLM calls: DeadlineLLM (any LLM, injected clock) and the MeteredClient
subclass that turns the time left into the provider call's own timeout."""

from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from pinq.budget import BudgetLedger
from pinq.types import CallTelemetry
from pinq_adapters.llm.pricing import PriceTable
from pinq_service.deadline import DeadlineExceeded, DeadlineLLM, call_until
from pinq_service.llm import ServiceMeteredClient

TEL = CallTelemetry(
    call_id="c", actor="drafter", model="m", provider="p", request_sha="r", response_sha="s"
)


class Clocked:
    """An inner LLM whose call takes `cost` seconds of the injected clock, or raises."""

    def __init__(self, now: list[float], cost: float = 0.0, exc: Exception | None = None):
        self.now, self.cost, self.exc = now, cost, exc
        self.calls = 0
        self.until_seen: list[float | None] = []

    def complete(self, *, role: str, messages: Any, seed: int, max_tokens: Any = None, **kw: Any):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.until_seen.append(call_until())
        self.now[0] += self.cost
        if self.exc is not None:
            raise self.exc
        return "ok", TEL


def _llm(inner: Any, now: list[float], limits: Mapping[str, float | None]) -> DeadlineLLM:
    return DeadlineLLM(inner, clock=lambda: now[0], limit_for=lambda role: limits.get(role))


def _call(llm: Any, role: str = "drafter") -> Any:
    return llm.complete(role=role, messages=[{"role": "user", "content": "x"}], seed=0)


def test_no_limit_passes_through() -> None:
    now = [0.0]
    inner = Clocked(now, cost=100.0)
    assert _call(_llm(inner, now, {}))[0] == "ok"
    assert inner.until_seen == [None]


def test_no_time_left_refuses_the_call() -> None:
    now = [10.0]
    inner = Clocked(now)
    with pytest.raises(DeadlineExceeded) as info:
        _call(_llm(inner, now, {"drafter": 10.0}))
    assert info.value.role == "drafter"
    assert inner.calls == 0


def test_a_reply_after_the_limit_is_cut() -> None:
    now = [0.0]
    inner = Clocked(now, cost=5.0)
    with pytest.raises(DeadlineExceeded) as info:
        _call(_llm(inner, now, {"inquirer": 4.0}), "inquirer")
    assert info.value.role == "inquirer"


def test_a_reply_within_the_limit_is_kept() -> None:
    now = [0.0]
    assert _call(_llm(Clocked(now, cost=3.9), now, {"drafter": 4.0}))[0] == "ok"


def test_an_error_after_the_limit_is_a_deadline_and_before_it_is_the_error() -> None:
    now = [0.0]
    late = Clocked(now, cost=5.0, exc=ConnectionError("x"))
    with pytest.raises(DeadlineExceeded):
        _call(_llm(late, now, {"drafter": 4.0}))
    now = [0.0]
    early = Clocked(now, cost=1.0, exc=ConnectionError("x"))
    with pytest.raises(ConnectionError):
        _call(_llm(early, now, {"drafter": 4.0}))


def test_the_time_left_is_published_to_the_inner_call_in_monotonic_time() -> None:
    now = [100.0]
    inner = Clocked(now)
    t0 = time.monotonic()
    _call(_llm(inner, now, {"drafter": 102.5}))
    (until,) = inner.until_seen
    assert until is not None and t0 + 2.4 <= until <= time.monotonic() + 2.5
    assert call_until() is None  # reset after the call


def test_deadline_exceeded_is_not_retryable() -> None:
    """MeteredClient retries TimeoutError and ConnectionError; a call with no time left must
    not be retried."""
    assert not issubclass(DeadlineExceeded, (TimeoutError, ConnectionError))


# ----------------------------------------------------------------- MeteredClient subclass


class _FakeTimeout(TimeoutError):
    pass


@pytest.fixture
def fake_litellm(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """A stand-in `litellm` module: records the timeout of each completion."""
    state: dict[str, Any] = {"timeouts": [], "sleep_to_timeout": False}

    def completion(**kw: Any) -> Any:
        state["timeouts"].append(kw["timeout"])
        if state["sleep_to_timeout"]:  # a provider that honours its timeout, then fails
            time.sleep(kw["timeout"])
            raise _FakeTimeout("provider timeout")
        msg = types.SimpleNamespace(content="hello")
        usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=1)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    mod = types.ModuleType("litellm")
    mod.completion = completion  # type: ignore[attr-defined]
    for name in (
        "RateLimitError",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailableError",
        "APIError",
        "AuthenticationError",
    ):
        setattr(mod, name, type(name, (Exception,), {}))
    mod.Timeout = _FakeTimeout  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", mod)
    yield state
    # Before monkeypatch restores sys.modules: no abandoned worker may still be inside a call.
    for t in threading.enumerate():
        if t.name.startswith("seek-llm-"):
            t.join(timeout=5.0)


def _drain(llm: DeadlineLLM, timeout: float = 5.0) -> None:
    """Wait until every call this DeadlineLLM abandoned has ended."""
    end = time.monotonic() + timeout
    while llm.abandoned.inflight and time.monotonic() < end:
        time.sleep(0.005)
    assert llm.abandoned.inflight == 0, "an abandoned call did not end"


PRICES = PriceTable(version="t", models={"m": {"input": 0.0, "output": 0.0}}, fallback={})


def _client(timeout: float = 25.0) -> ServiceMeteredClient:
    return ServiceMeteredClient(
        BudgetLedger(cap=1),
        price_table=PRICES,
        models={"drafter": "m"},
        timeout=timeout,
        max_attempts=2,
        retry_initial_wait=0.05,
        env={},
    )


def test_service_client_uses_the_time_left_as_the_provider_timeout(fake_litellm: dict) -> None:
    client = _client(timeout=25.0)
    now = [time.monotonic()]
    llm = DeadlineLLM(client, clock=time.monotonic, limit_for=lambda r: now[0] + 3.0)
    assert _call(llm)[0] == "hello"
    (t,) = fake_litellm["timeouts"]
    assert 2.5 < t <= 3.0
    assert client._timeout == 25.0  # restored after the call
    _call(client)  # no deadline: the configured timeout
    assert fake_litellm["timeouts"][-1] == 25.0


def test_service_client_never_exceeds_its_configured_timeout(fake_litellm: dict) -> None:
    client = _client(timeout=5.0)
    llm = DeadlineLLM(client, clock=time.monotonic, limit_for=lambda r: time.monotonic() + 60)
    _call(llm)
    assert fake_litellm["timeouts"] == [5.0]


def test_a_slow_provider_is_cut_at_the_deadline_in_real_time(fake_litellm: dict) -> None:
    """End to end on the real client: the provider honours the clamped timeout, the retry
    finds no time left, and the caller gets DeadlineExceeded about when the limit passed."""
    fake_litellm["sleep_to_timeout"] = True
    client = _client(timeout=25.0)
    t0 = time.monotonic()
    llm = DeadlineLLM(client, clock=time.monotonic, limit_for=lambda r: t0 + 0.3)
    with pytest.raises(DeadlineExceeded) as info:
        _call(llm)
    elapsed = time.monotonic() - t0
    # The abandoned worker still runs (its retry backoff, then a refused attempt): drain it
    # while the fake litellm is installed, or it outlives the test and imports the real one.
    _drain(llm)
    assert info.value.role == "drafter"
    assert len(fake_litellm["timeouts"]) == 1  # the retry was refused, not sent
    assert 0.25 <= elapsed < 0.3 + 1.5  # at most one retry backoff past the limit


# ----------------------------------------------------------------- the hard bound
# A live run: a citation-repair call sent with 7 s
# left returned 1.35 s after deadline + grace. httpx's per-socket timeouts do not bound a
# whole call, so DeadlineLLM waits for a call only until its limit, then abandons it.


class Sleeper:
    """An inner LLM that ignores every timeout: it blocks until released (or `cap` s)."""

    def __init__(self, cap: float = 5.0) -> None:
        self.release = threading.Event()
        self.cap = cap
        self.started = threading.Event()
        self.ended = threading.Event()

    def complete(self, *, role: str, messages: Any, seed: int, max_tokens: Any = None, **kw: Any):  # type: ignore[no-untyped-def]
        self.started.set()
        try:
            self.release.wait(self.cap)
            return "late", TEL
        finally:
            self.ended.set()


def test_a_call_that_ignores_its_timeout_is_abandoned_at_the_limit() -> None:
    inner = Sleeper()
    t0 = time.monotonic()
    llm = DeadlineLLM(inner, clock=time.monotonic, limit_for=lambda r: t0 + 0.3)
    try:
        with pytest.raises(DeadlineExceeded) as info:
            _call(llm, "answerer")
        elapsed = time.monotonic() - t0
        assert info.value.role == "answerer"
        assert elapsed < 0.3 + 0.25, f"returned {elapsed - 0.3:.2f} s past the limit"
        assert llm.health.cut_role == "answerer"
    finally:
        inner.release.set()


def test_an_abandoned_call_does_not_narrow_the_next_call_s_timeout(fake_litellm: dict) -> None:
    """After a call is abandoned its worker still runs on the run's client. The provider
    timeout must be each call's own: a narrowed timeout written on the shared client by the
    abandoned call would leak into (and be restored over) the next call's."""
    inside, release = threading.Event(), threading.Event()
    seen: list[float] = []

    def completion(**kw: Any) -> Any:
        seen.append(kw["timeout"])
        if len(seen) == 1:  # the first call hangs inside the provider
            inside.set()
            release.wait(5.0)
        msg = types.SimpleNamespace(content="hello")
        usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=1)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    sys.modules["litellm"].completion = completion  # type: ignore[attr-defined]
    client = _client(timeout=25.0)
    t0 = time.monotonic()
    llm = DeadlineLLM(client, clock=time.monotonic, limit_for=lambda r: t0 + 0.3)
    try:
        with pytest.raises(DeadlineExceeded):
            _call(llm)
        assert inside.is_set()
        _call(client)  # the next call on the same client, no deadline: the configured timeout
        assert seen[1] == 25.0
    finally:
        release.set()
    deadline = time.monotonic() + 2.0
    while llm.abandoned.inflight and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client._timeout == 25.0  # nothing restored a stale value over it


def test_abandoned_calls_are_counted_and_released_when_their_worker_ends() -> None:
    from pinq_service.deadline import AbandonedCalls

    pool = AbandonedCalls(limit=4)
    inner = Sleeper()
    t0 = time.monotonic()
    llm = DeadlineLLM(inner, clock=time.monotonic, limit_for=lambda r: t0 + 0.1, abandoned=pool)
    with pytest.raises(DeadlineExceeded):
        _call(llm)
    assert (pool.inflight, pool.total) == (1, 1)
    (cut,) = llm.cut_calls
    assert cut.role == "drafter" and cut.abandoned and not cut.in_ledger
    assert 80 <= cut.wall_ms <= 400
    inner.release.set()
    assert inner.ended.wait(2.0)
    deadline = time.monotonic() + 2.0
    while pool.inflight and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (pool.inflight, pool.total) == (0, 1)


def test_new_calls_are_refused_while_the_abandoned_bound_is_reached() -> None:
    from pinq_service.deadline import AbandonedCalls, LLMSaturated

    pool = AbandonedCalls(limit=1)
    hung = Sleeper()
    t0 = time.monotonic()
    llm = DeadlineLLM(hung, clock=time.monotonic, limit_for=lambda r: t0 + 0.1, abandoned=pool)
    try:
        with pytest.raises(DeadlineExceeded):
            _call(llm)
        quick = Clocked([0.0])
        other = DeadlineLLM(
            quick, clock=time.monotonic, limit_for=lambda r: time.monotonic() + 5, abandoned=pool
        )
        with pytest.raises(LLMSaturated) as info:
            _call(other, "inquirer")
        assert not isinstance(info.value, DeadlineExceeded)  # a failure, not a deadline cut
        assert quick.calls == 0 and pool.refused == 1
        assert other.health.failed_role == "inquirer" and other.health.cut_role is None
    finally:
        hung.release.set()
    assert hung.ended.wait(2.0)
    deadline = time.monotonic() + 2.0
    while pool.inflight and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _call(other, "inquirer")[0] == "ok"  # admitted again once the worker ended


def test_an_abandoned_call_s_late_telemetry_never_reaches_the_ledger() -> None:
    """The ledger the run has read must not change afterwards, and a call is never both a
    ledger row and a cut call of unknown cost."""
    from pinq_service.deadline import GatedLedger

    ledger = BudgetLedger(cap=1)
    gated = GatedLedger(ledger)

    class Recording(Sleeper):
        def complete(self, **kw: Any):  # type: ignore[no-untyped-def, override]
            out = super().complete(**kw)
            gated.record_call(TEL)  # as MeteredClient records, after its reply
            return out

    inner = Recording()
    t0 = time.monotonic()
    llm = DeadlineLLM(inner, clock=time.monotonic, limit_for=lambda r: t0 + 0.1)
    with pytest.raises(DeadlineExceeded):
        _call(llm)
    inner.release.set()
    assert inner.ended.wait(2.0)
    time.sleep(0.05)
    assert ledger.calls == [] and gated.dropped == 1
    assert gated.cap == ledger.cap  # every other attribute is the ledger's own
    # A call that ends in time is recorded as usual.
    fast = DeadlineLLM(
        Clocked([0.0]), clock=time.monotonic, limit_for=lambda r: time.monotonic() + 5
    )
    gated.record_call(TEL)
    assert len(ledger.calls) == 1
    assert fast.cut_calls == []


def test_a_late_reply_is_a_cut_call_whose_cost_is_in_the_ledger_only_if_recorded() -> None:
    """`in_ledger` is what the gate saw, never assumed: a late reply whose client recorded
    it through the GatedLedger is in the ledger; one that did not record is not."""
    from pinq_service.deadline import GatedLedger

    now = [0.0]
    llm = _llm(Clocked(now, cost=5.0), now, {"inquirer": 4.0})  # records nothing
    with pytest.raises(DeadlineExceeded):
        _call(llm, "inquirer")
    (cut,) = llm.cut_calls
    assert (cut.role, cut.wall_ms, cut.in_ledger, cut.abandoned) == ("inquirer", 5000, False, False)

    ledger = BudgetLedger(cap=1)
    gated = GatedLedger(ledger)

    class Recording(Clocked):
        def complete(self, **kw: Any):  # type: ignore[no-untyped-def, override]
            out = super().complete(**kw)
            gated.record_call(TEL)
            return out

    now2 = [0.0]
    llm2 = _llm(Recording(now2, cost=5.0), now2, {"inquirer": 4.0})
    with pytest.raises(DeadlineExceeded):
        _call(llm2, "inquirer")
    (cut2,) = llm2.cut_calls
    assert cut2.in_ledger is True and len(ledger.calls) == 1


def test_an_error_past_the_limit_is_a_cut_call_of_unknown_cost() -> None:
    now = [0.0]
    llm = _llm(Clocked(now, cost=5.0, exc=ConnectionError("x")), now, {"drafter": 4.0})
    with pytest.raises(DeadlineExceeded):
        _call(llm)
    (cut,) = llm.cut_calls
    assert (cut.wall_ms, cut.in_ledger, cut.abandoned) == (5000, False, False)


def test_a_refused_or_failed_call_is_not_a_cut_call() -> None:
    now = [10.0]
    llm = _llm(Clocked(now), now, {"drafter": 10.0})
    with pytest.raises(DeadlineExceeded):
        _call(llm)  # nothing was sent
    now2 = [0.0]
    failing = _llm(Clocked(now2, cost=1.0, exc=ConnectionError("x")), now2, {"drafter": 4.0})
    with pytest.raises(ConnectionError):
        _call(failing)
    assert llm.cut_calls == [] and failing.cut_calls == []


# ----------------------------------------------------------------- threads and litellm


def test_litellm_is_imported_when_the_client_is_built_never_first_in_a_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MeteredClient imports litellm lazily, inside a call. With calls on worker threads, two
    workers (or a worker and the main thread) could race the first import of a module with
    circular imports ("partially initialized module 'litellm'"). The service client imports
    it when it is built, on the building thread."""
    importers: list[str] = []

    class Finder:
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
            if name == "litellm":
                importers.append(threading.current_thread().name)
                import importlib.machinery

                return importlib.machinery.ModuleSpec("litellm", Loader())
            return None

    class Loader:
        def create_module(self, spec: Any) -> Any:
            return None

        def exec_module(self, module: Any) -> None:
            for name in ("RateLimitError", "APIConnectionError", "Timeout", "InternalServerError"):
                setattr(module, name, type(name, (Exception,), {}))
            for name in ("ServiceUnavailableError", "APIError", "AuthenticationError"):
                setattr(module, name, type(name, (Exception,), {}))

    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    _client()
    assert importers == [threading.current_thread().name]
    assert "litellm" in sys.modules


def test_a_provider_timeout_is_never_zero(fake_litellm: dict) -> None:
    """litellm reads `timeout or 600`: a timeout of 0.0 would mean ten minutes."""
    client = _client(timeout=25.0)
    from pinq_service import deadline as dl

    token = dl._CALL_UNTIL.set(time.monotonic() - 1.0)  # the limit already passed
    try:
        assert client._timeout > 0
    finally:
        dl._CALL_UNTIL.reset(token)


def test_call_ids_stay_unique_when_abandoned_calls_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MeteredClient's call-id sequence is a read-modify-write (`self._seq += 1`): an
    abandoned call and the next call on the same client may step it at once. The service
    client serializes the step; the parent's step is made visibly racy here to prove it."""
    from pinq_adapters.llm.litellm_client import MeteredClient

    def racy(self: Any, req_sha: str) -> str:
        seq = self._seq
        time.sleep(0.0005)  # a switch between the read and the write
        self._seq = seq + 1
        return f"{req_sha}-{self._seq}"

    monkeypatch.setattr(MeteredClient, "_next_call_id", racy)
    client = _client()
    ids: list[str] = []

    def burst() -> None:
        ids.extend(client._next_call_id("r") for _ in range(50))

    threads = [threading.Thread(target=burst) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(ids)) == len(ids) == 200


def test_the_cap_counts_running_calls_so_it_is_hard() -> None:
    """A call reserves its slot at admission: calls admitted together cannot all be
    abandoned past the bound (the cap counts model-call threads alive, running or
    abandoned)."""
    from pinq_service.deadline import AbandonedCalls, LLMSaturated

    pool = AbandonedCalls(limit=1)
    running = Sleeper()
    t0 = time.monotonic()
    first = DeadlineLLM(running, clock=time.monotonic, limit_for=lambda r: t0 + 5, abandoned=pool)
    worker = threading.Thread(target=lambda: _call(first), name="test-caller")
    worker.start()
    assert running.started.wait(2.0)
    try:
        second = DeadlineLLM(
            Clocked([0.0]), clock=time.monotonic, limit_for=lambda r: t0 + 5, abandoned=pool
        )
        with pytest.raises(LLMSaturated):
            _call(second)
        assert (pool.live, pool.inflight, pool.refused) == (1, 0, 1)
    finally:
        running.release.set()
        worker.join(2.0)
    assert (pool.live, pool.inflight) == (0, 0)


def test_an_interrupt_while_waiting_still_tracks_the_call_as_abandoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinq_service import deadline as dl

    class Interrupted(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            raise KeyboardInterrupt

    real = dl._CallState
    monkeypatch.setattr(dl, "_CallState", lambda: real(done=Interrupted()))
    pool = dl.AbandonedCalls(limit=4)
    inner = Sleeper()
    t0 = time.monotonic()
    llm = DeadlineLLM(inner, clock=time.monotonic, limit_for=lambda r: t0 + 5, abandoned=pool)
    with pytest.raises(KeyboardInterrupt):
        _call(llm)
    assert (pool.live, pool.inflight, pool.total) == (1, 1, 1)
    inner.release.set()
    _drain(llm)
    assert pool.live == 0


def test_late_telemetry_is_counted_with_its_cost_process_wide() -> None:
    """A dropped late reply is not silent: its count and its (now known) cost are kept on the
    process-wide AbandonedCalls, under its lock, for the metrics."""
    from pinq_service.deadline import AbandonedCalls, GatedLedger

    pool = AbandonedCalls(limit=4)
    ledger = BudgetLedger(cap=1)
    gated = GatedLedger(ledger, abandoned=pool)
    priced = CallTelemetry(
        call_id="c",
        actor="answerer",
        model="m",
        provider="p",
        request_sha="r",
        response_sha="s",
        usd=0.25,
    )

    class Recording(Sleeper):
        def complete(self, **kw: Any):  # type: ignore[no-untyped-def, override]
            out = super().complete(**kw)
            gated.record_call(priced)
            return out

    inner = Recording()
    t0 = time.monotonic()
    llm = DeadlineLLM(inner, clock=time.monotonic, limit_for=lambda r: t0 + 0.1, abandoned=pool)
    with pytest.raises(DeadlineExceeded):
        _call(llm, "answerer")
    inner.release.set()
    _drain(llm)
    assert ledger.calls == []
    assert (gated.dropped, pool.late_dropped, pool.late_usd) == (1, 1, 0.25)
