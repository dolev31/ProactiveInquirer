"""Deadline-bounded LLM calls.

Each role's calls have a time limit (an absolute time of the driver's clock):
  inquirer, drafter, router -> the guard cutoff, deadline - answer_reserve_s;
  answerer                  -> deadline + answer_grace_s.

`DeadlineLLM` wraps any `pinq.protocols.LLM`:
- no time left before the call -> `DeadlineExceeded`, nothing is sent;
- too many model-call worker threads alive in the process, running or abandoned
  (`AbandonedCalls.live`; a call reserves its slot at admission, so the cap is hard; the
  bound is `settings.llm_max_abandoned_calls`, at least `pool_size`, plus the calls that a
  dossier has at once beyond the first, `dossier.sort_calls` - 1, for `pool_size` runs)
  -> `LLMSaturated`, nothing is sent. It is not a
  deadline cut: the seams treat it as a failure, so the run is "degraded" (or the request
  is 503 `upstream_unavailable` before the first question);
- otherwise the call runs on its own daemon WORKER THREAD, with `call_until()` set to its
  limit in `time.monotonic()` terms (a context variable of the worker's context).
  `llm.ServiceMeteredClient` reads it and makes the time left the provider call's own
  timeout, on every attempt; an attempt that would start with no time left raises
  `DeadlineExceeded` instead of being sent;
- the caller waits for the worker ONLY UNTIL THE LIMIT. A call still running then is
  ABANDONED: the caller gets `DeadlineExceeded` at the limit, and the worker ends by its own
  client timeout (its reply, if one comes, is discarded and is NOT recorded in the run's
  ledger, see `GatedLedger`). This is the hard bound: httpx's timeouts bound each socket
  operation, not a whole call (a body dribbled after the headers, an uninterruptible retry
  backoff), which once returned 1.35 s past deadline + grace. Abandoned calls
  still running are counted process-wide (`AbandonedCalls.inflight`, and `total`). An
  interrupt (KeyboardInterrupt, ...) while waiting abandons the call the same way, tracked, and
  so does its caller when it needs the reply no more (`Stop`);
- an exception, or a reply, that arrives after the limit -> `DeadlineExceeded` (a late reply
  is discarded: its tokens are in the ledger, its text is not used).

**Accounting.** Every call that was sent and then cut is a `CutCall` in
`DeadlineLLM.cut_calls`: its role, its wall time (the driver's clock, from the start of the
call to the cut) and whether its telemetry reached the ledger (a late reply did: tokens and
cost are known; an abandoned call or one that raised past its limit did not: its tokens and
cost are UNKNOWN, and the provider may still bill it). The driver adds the wall time of the
second kind to `latency_ms_by_stage`, counts every cut call in `usage.cut_calls_by_role`
and the unknown-cost ones in `usage.cost_unknown_calls`. A call refused before it was sent
costs nothing and is not a CutCall.

**The ledger.** The LLM clients record into `GatedLedger(ledger)`, which the driver hands
to its LLM factory: a call's telemetry is recorded while its DeadlineLLM still waits for
it, and dropped (logged at DEBUG) once the call was abandoned, so the run's ledger never
changes after the run has read it, and a late reply is never both a ledger row and a cut
call of unknown cost. A dropped late reply is still counted: per run (`GatedLedger.dropped`,
the response's `usage.late_telemetry_dropped` when it arrives before the response is built)
and process-wide with its now known cost (`AbandonedCalls.late_dropped`, `late_usd`; the
metrics `seek_llm_late_telemetry_dropped` and `seek_llm_late_telemetry_usd`).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any

from pinq.protocols import LLM
from pinq.types import CallTelemetry
from pinq_service.redaction import format_exception

logger = logging.getLogger(__name__)

_CALL_UNTIL: ContextVar[float | None] = ContextVar("seek_llm_call_until", default=None)


class DeadlineExceeded(RuntimeError):
    """An LLM call was refused or cut because its role's time limit passed.

    Deliberately not a TimeoutError: MeteredClient retries TimeoutError, and a call with no
    time left must not be retried.
    """

    def __init__(self, role: str, message: str = "") -> None:
        super().__init__(message or f"{role}: the deadline passed")
        self.role = role


class LLMSaturated(RuntimeError):
    """A call refused, unsent, because too many abandoned calls are still running in the
    process (`AbandonedCalls`): a degraded condition, not a deadline cut."""

    def __init__(self, role: str, inflight: int) -> None:
        super().__init__(f"{role}: {inflight} abandoned model calls still running; refused")
        self.role = role


@dataclass(frozen=True, slots=True)
class CutCall:
    """A call that was sent and then cut by its limit (module docstring, "Accounting")."""

    role: str
    wall_ms: int
    in_ledger: bool  # its telemetry (tokens, cost) is in the run's ledger: a late reply
    abandoned: bool  # still running at the limit; the caller did not wait for it


class AbandonedCalls:
    """Model-call worker threads alive in the process, running or abandoned (one per driver,
    one driver per process). The cap is HARD: a call reserves its slot at admission
    (`live`), so calls admitted together cannot all be abandoned past `limit`.

    `live`: calls whose worker thread is alive (running, or abandoned and still running);
    a call is refused, unsent, while `live >= limit` (`refused` counts them). `inflight`:
    the abandoned ones still running; `total`: every call ever abandoned. `late_dropped`
    and `late_usd`: telemetry of abandoned calls that replied after all (GatedLedger), not
    in any run's ledger, with its cost, which is then known.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("the abandoned-call limit must be positive")
        self.limit = limit
        self._lock = threading.Lock()
        self.live = 0
        self.inflight = 0
        self.total = 0
        self.refused = 0
        self.late_dropped = 0
        self.late_usd = 0.0

    def admit(self) -> int | None:
        """None when a new call may start (its slot is then reserved); else the number of
        live calls (the refusal counted)."""
        with self._lock:
            if self.live >= self.limit:
                self.refused += 1
                return self.live
            self.live += 1
            return None

    def _abandoned(self) -> None:
        with self._lock:
            self.inflight += 1
            self.total += 1

    def _ended(self, abandoned: bool) -> None:
        with self._lock:
            self.live -= 1
            if abandoned:
                self.inflight -= 1

    def _late(self, call: CallTelemetry) -> None:
        with self._lock:
            self.late_dropped += 1
            self.late_usd += float(call.usd or 0.0)


DEFAULT_MAX_ABANDONED = 64
_PROCESS_ABANDONED = AbandonedCalls(DEFAULT_MAX_ABANDONED)


@dataclass
class _CallState:
    """One call's state, shared by the caller and the worker (under `lock`)."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    done: threading.Event = field(default_factory=threading.Event)
    recorded: bool = False  # its telemetry reached the ledger
    abandoned: bool = False  # the caller stopped waiting for it
    finished: bool = False  # the worker returned or raised
    result: tuple[str, CallTelemetry] | None = None
    error: BaseException | None = None


_CALL_STATE: ContextVar[_CallState | None] = ContextVar("seek_llm_call_state", default=None)


class Stop:
    """Ends the wait for the calls made under it (`stopped_by`), once, from any thread. A call that
    was sent is then a cut one, abandoned like one at its limit; a later one is refused, unsent."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiting: list[_CallState] = []
        self._stopped = False

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            for state in self._waiting:
                state.done.set()

    def _add(self, state: _CallState) -> bool:
        with self._lock:
            self._waiting.append(state)
            return not self._stopped


_STOP: ContextVar[Stop | None] = ContextVar("seek_llm_stop", default=None)


@contextmanager
def stopped_by(stop: Stop) -> Iterator[None]:
    """The model calls of this context end when `stop` says so."""
    token = _STOP.set(stop)
    try:
        yield
    finally:
        _STOP.reset(token)


class GatedLedger:
    """The run's ledger as its LLM clients see it (module docstring, "The ledger"): a call's
    telemetry is recorded unless its DeadlineLLM abandoned the call; every other attribute
    is the ledger's own."""

    def __init__(self, ledger: Any, *, abandoned: AbandonedCalls | None = None) -> None:
        self._ledger = ledger
        self._abandoned = abandoned if abandoned is not None else _PROCESS_ABANDONED
        self._lock = threading.Lock()
        self.dropped = 0  # telemetry of this run's abandoned calls that arrived late

    def record_call(self, call: CallTelemetry) -> None:
        state = _CALL_STATE.get()
        if state is None:
            self._ledger.record_call(call)
            return
        with state.lock:
            if state.abandoned:
                with self._lock:
                    self.dropped += 1
                self._abandoned._late(call)
                logger.debug("telemetry of an abandoned %s call dropped", call.actor)
                return
            with self._lock:  # a run's calls can end side by side; the ledger has no lock
                self._ledger.record_call(call)
            state.recorded = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ledger, name)


@dataclass
class RunHealth:
    """What went wrong in one run, shared by the wrappers at the loop's seams.

    `cut_role`: the first role whose call was cut by its deadline. `failure`: (role,
    exception class) of the first LLM failure a wrapper absorbed after the first question.
    `failed_role`: the role of the most recent LLM call that raised (set by DeadlineLLM),
    which names the stage of a failure before the first question. No messages are kept:
    upstream error text can carry URLs and must not reach a response.
    """

    cut_role: str | None = None
    failure: tuple[str, str] | None = None
    failed_role: str | None = None

    def cut(self, role: str) -> None:
        if self.cut_role is None:
            self.cut_role = role

    def fail(self, role: str, exc: BaseException) -> None:
        """Record a failure; its traceback is logged at DEBUG, redacted."""
        logger.debug("%s failed with %s:\n%s", role, type(exc).__name__, format_exception(exc))
        if self.failure is None:
            self.failure = (role, type(exc).__name__)

    @property
    def broken(self) -> bool:
        return self.cut_role is not None or self.failure is not None


def call_until() -> float | None:
    """The current call's limit in `time.monotonic()` terms, or None."""
    return _CALL_UNTIL.get()


class DeadlineLLM:
    """`inner`, with each role's calls bounded by `limit_for(role)` (None: unbounded)."""

    def __init__(
        self,
        inner: LLM,
        *,
        clock: Callable[[], float],
        limit_for: Callable[[str], float | None],
        health: RunHealth | None = None,
        abandoned: AbandonedCalls | None = None,
    ) -> None:
        self._inner = inner
        self._clock = clock
        self._limit_for = limit_for
        self.health = health if health is not None else RunHealth()
        self.abandoned = abandoned if abandoned is not None else _PROCESS_ABANDONED
        self.cut_calls: list[CutCall] = []

    def time_left(self, role: str) -> float | None:
        """Seconds until `role`'s limit (negative once it passed), or None: unbounded."""
        limit = self._limit_for(role)
        return None if limit is None else limit - self._clock()

    def _abandon(self, state: _CallState) -> None:
        """Stop waiting for `state`'s call: abandoned (and counted) unless it finished."""
        with state.lock:
            if not state.finished and not state.abandoned:
                state.abandoned = True
                self.abandoned._abandoned()

    def _cut(self, role: str, message: str) -> DeadlineExceeded:
        self.health.cut(role)
        return DeadlineExceeded(role, message)

    def _cut_sent(
        self, role: str, t0: float, message: str, *, in_ledger: bool, abandoned: bool = False
    ) -> DeadlineExceeded:
        wall_ms = max(int((self._clock() - t0) * 1000), 0)
        self.cut_calls.append(CutCall(role, wall_ms, in_ledger=in_ledger, abandoned=abandoned))
        return self._cut(role, message)

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        limit = self._limit_for(role)
        if limit is None:
            try:
                return self._inner.complete(
                    role=role, messages=messages, seed=seed, max_tokens=max_tokens, **kw
                )
            except Exception:
                self.health.failed_role = role
                raise
        left = limit - self._clock()
        if left <= 0:
            raise self._cut(role, f"{role}: no time left before the deadline")
        state = _CallState()
        stop = _STOP.get()
        if stop is not None and not stop._add(state):
            raise DeadlineExceeded(role, f"{role}: no longer needed")
        busy = self.abandoned.admit()
        if busy is not None:
            self.health.failed_role = role
            raise LLMSaturated(role, busy)

        until = time.monotonic() + left
        abandoned_calls = self.abandoned

        def work() -> None:
            _CALL_UNTIL.set(until)
            _CALL_STATE.set(state)
            try:
                state.result = self._inner.complete(
                    role=role, messages=messages, seed=seed, max_tokens=max_tokens, **kw
                )
            except BaseException as e:  # noqa: BLE001 - handed to the caller
                state.error = e
            finally:
                with state.lock:
                    state.finished = True
                    abandoned = state.abandoned
                abandoned_calls._ended(abandoned)
                state.done.set()

        t0 = self._clock()
        ctx = copy_context()  # the caller's context vars, plus this call's own
        try:
            threading.Thread(
                target=ctx.run, args=(work,), name=f"seek-llm-{role}", daemon=True
            ).start()
        except RuntimeError as e:  # cannot start a thread: refuse, as when saturated
            abandoned_calls._ended(False)
            self.health.failed_role = role
            raise LLMSaturated(role, self.abandoned.live) from e
        try:
            state.done.wait(max(limit - self._clock(), 0.0))
        except BaseException:  # interrupted while waiting: the call is abandoned, tracked
            self._abandon(state)
            raise
        self._abandon(state)
        if state.abandoned:
            raise self._cut_sent(
                role,
                t0,
                f"{role}: call abandoned "
                + ("at the deadline" if self._clock() >= limit else "as no longer needed"),
                in_ledger=state.recorded,
                abandoned=True,
            )
        if state.error is not None:
            e = state.error
            if isinstance(e, DeadlineExceeded) or self._clock() >= limit:
                raise self._cut_sent(
                    role,
                    t0,
                    f"{role}: call cut by the deadline ({type(e).__name__})",
                    in_ledger=state.recorded,
                ) from e
            self.health.failed_role = role
            raise e
        if state.result is None:  # pragma: no cover - finished means a result or an error
            raise RuntimeError(f"{role}: the call ended without a reply")
        if self._clock() > limit:
            raise self._cut_sent(
                role, t0, f"{role}: the reply arrived after the deadline", in_ledger=state.recorded
            )
        return state.result
