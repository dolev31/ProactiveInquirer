"""Progress events and the Drafter seam that emits them.

Kinds and payloads:
  started{run_id}  question{index, text}  evidence{index, ids, n_new}  draft{index, sha}
  stopped{reason}  answer{...SeekResponse}  error{code, message}

The driver emits started/stopped/answer, the Resolver question/evidence, EventDrafter draft.
"error" is the edge's to emit (the API knows the status code an exception maps to). Every
event of one run is emitted from the thread running that run, in order. Payloads are plain
JSON values and are never mutated after emission (`data` is a read-only mapping).

A sink is the caller's (a stream's queue, a metrics hook). The driver wraps it in
`safe_sink`, so a sink that raises (a client that went away) never ends the run.

**EventDrafter** wraps a Drafter. `draft()` is pure in (view, evidence.subset_hash, seed)
(CONTRIBUTING.md), so EventDrafter memoizes the LAST draft by that key: a question that found
nothing new, and the loop's final redraft, cost no drafter call (the research harness's
response cache makes them free there; here they would cost a call inside the answer
reserve). A memo hit is recorded in the ledger as a cache_hit row with zero tokens and zero
USD, copied from the call that produced the draft (research's cache charges a hit as-if, at
its recorded tokens; the service charges what it spent, so its cost ceiling stays true).

One `draft{index, sha, cached}` event per question: `index` is the current question
(`question_index()`, the Resolver's `len(trail) - 1`), emitted on the question's first draft,
memo hits included (`cached: true`); the final redraft of the last question emits nothing,
and no event is emitted before the first question.

**Cuts and failures** (`deadline.RunHealth`). A drafter call cut by its deadline, or failing
after the first question, does not end the loop: `resolve` returns ("", the evidence it was
given) and `draft` returns the last draft (or an empty one), the failure is recorded in
`health`, and the GuardedInquirer stops the run before the next question. Once the run is
cut or failed no further drafter call is made. A failure before the first question
propagates. The event of a fallback draft carries `"cut": true`.

**Overlap** (`overlap=True`, settings.overlap_drafter; off by default). `resolve(view, ask,
ev)` also starts `inner.draft(view, ev)` on a daemon thread, unless the memo already holds that
draft or the run is broken: the plain Drafter's resolve returns the evidence it was given and
neither call reads the other's reply, so the loop's `draft(view, merged)` that follows asks for
exactly that draft and gets the speculative one. The requests are byte-identical to the serial
path's. The speculative call's ledger rows are HELD (`StagedLedger`, which the driver puts under
the LLM clients' gated ledger) and committed by `draft()` on the run's thread before anything
else, so the ledger is only ever written by one thread at a time, keeps the serial ORDER
(resolve, then draft), and the rows land inside the turn's usage window. Everything after the
commit is the serial `draft()`: the memo check, the broken-run fallback, the inner call (here:
the speculative reply, or its exception, absorbed exactly as the inner call's would be).
What differs from the serial path, by construction:
- a call id is (request, the client's sequence number when the reply arrives): when the draft's
  reply arrives first, the pair's two call ids (and memo rows copied from that draft) are not
  the serial path's ids;
- a resolve that fails or is cut after its draft was sent: the draft is spent, its row is
  committed (in that turn's window, after the questioner's) and its reply discarded; the serial
  path never sends it. Its cost and tokens are then in the run's usage. Were it cut too, it
  would be one more cut call (`usage.cut_calls_by_role`, `cost_unknown_calls`);
- a drafter whose resolve changes the evidence (query expansion) would waste the speculative
  draft (committed, then the real draft is made): the driver overlaps only the plain
  `LLMDrafter`;
- a run holds two model-call slots (deadline.AbandonedCalls) while a pair is in flight.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Mapping
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, get_args

from pinq.budget import BudgetLedger
from pinq.protocols import Drafter
from pinq.types import Ask, CallTelemetry, Draft, Evidence, TaskView
from pinq_service.deadline import DeadlineExceeded, RunHealth

logger = logging.getLogger(__name__)

EventKind = Literal["started", "question", "evidence", "draft", "stopped", "answer", "error"]
_KINDS = frozenset(get_args(EventKind))


@dataclass(frozen=True, slots=True)
class Event:
    kind: EventKind
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"unknown event kind {self.kind!r}")
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))


EventSink = Callable[[Event], None]


def safe_sink(sink: EventSink) -> EventSink:
    """`sink`, with its exceptions logged (type only) and swallowed."""

    def emit(event: Event) -> None:
        try:
            sink(event)
        except Exception as e:
            logger.warning("event sink raised %s on a %s event", type(e).__name__, event.kind)

    return emit


@dataclass
class _Speculation:
    """One speculative draft: its memo key, its reply or exception, and the ledger rows its
    calls recorded, held until the run's thread commits them."""

    key: tuple[str, str, int]
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    held: list[CallTelemetry] = field(default_factory=list)
    result: Draft | None = None
    error: BaseException | None = None

    def hold(self, call: CallTelemetry) -> None:
        with self.lock:
            self.held.append(call)


# The speculation whose calls the current context records (set only on a speculation's thread;
# DeadlineLLM's worker threads copy their caller's context, so they see it too).
_SPECULATION: ContextVar[_Speculation | None] = ContextVar("seek_draft_speculation", default=None)


class StagedLedger:
    """The run's ledger as the LLM clients see it under overlap: a call recorded from inside a
    speculative draft is held by that speculation (committed later by `EventDrafter.draft` on
    the run's thread); every other call, and every attribute, is the ledger's own."""

    def __init__(self, ledger: Any) -> None:
        self._ledger = ledger

    def record_call(self, call: CallTelemetry) -> None:
        spec = _SPECULATION.get()
        if spec is None:
            self._ledger.record_call(call)
        else:
            spec.hold(call)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ledger, name)


class EventDrafter:
    """Satisfies `pinq.protocols.Drafter`; see the module docstring."""

    def __init__(
        self,
        inner: Drafter,
        sink: EventSink,
        *,
        question_index: Callable[[], int] = lambda: -1,
        health: RunHealth | None = None,
        overlap: bool = False,
    ) -> None:
        self.inner = inner
        self.overlap = overlap
        self._spec: _Speculation | None = None
        self._sink = sink
        self._question_index = question_index
        self.health = health if health is not None else RunHealth()
        self._last: tuple[tuple[str, str, int], Draft, CallTelemetry | None] | None = None
        self._emitted = -1
        self._hits = 0
        # subset_hash of every evidence set a fallback draft was returned for: a turn or a
        # final draft stamped with it carries a draft of OTHER evidence (persistence marks it).
        self.fallback_subsets: set[str] = set()
        # question indices whose resolve() returned "" because it was cut, failed or skipped
        self.resolve_cuts: set[int] = set()

    @property
    def last_draft(self) -> Draft | None:
        """The most recent draft of this run, if any."""
        return self._last[1] if self._last is not None else None

    @property
    def prompt_hashes(self) -> Mapping[str, str]:
        return dict(getattr(self.inner, "prompt_hashes", {}) or {})

    def _absorb(self, e: Exception) -> None:
        """A cut is already recorded by DeadlineLLM; a failure after the first question is
        recorded here; a failure before it propagates."""
        if isinstance(e, DeadlineExceeded):
            self.health.cut(e.role)
            return
        if self._question_index() < 0:
            raise e
        self.health.fail("drafter", e)

    def resolve(
        self, view: TaskView, ask: Ask, ev: Evidence, *, seed: int, ledger: BudgetLedger
    ) -> tuple[str, Evidence]:
        if self.health.broken:
            self.resolve_cuts.add(self._question_index())
            return "", ev
        if self.overlap:
            self._speculate(view, ev, seed=seed, ledger=ledger)
        try:
            return self.inner.resolve(view, ask, ev, seed=seed, ledger=ledger)
        except Exception as e:
            self._absorb(e)
            self.resolve_cuts.add(self._question_index())
            return "", ev

    def _speculate(self, view: TaskView, ev: Evidence, *, seed: int, ledger: BudgetLedger) -> None:
        """Start `inner.draft(view, ev)` on its own thread, unless the memo holds it."""
        self.settle(ledger)
        key = (view.key, ev.subset_hash, seed)
        if self._last is not None and self._last[0] == key:
            return  # draft() will be a memo hit: nothing to send
        spec = _Speculation(key)

        def work() -> None:
            _SPECULATION.set(spec)
            try:
                spec.result = self.inner.draft(view, ev, seed=seed, ledger=ledger)
            except BaseException as e:  # noqa: BLE001 - handed to draft() on the run's thread
                spec.error = e
            finally:
                spec.done.set()

        ctx = copy_context()  # the run thread's context, plus the speculation's own
        try:
            threading.Thread(
                target=ctx.run, args=(work,), name="seek-draft-overlap", daemon=True
            ).start()
        except RuntimeError:  # cannot start a thread: the serial path
            return
        self._spec = spec

    def _join(self, ledger: BudgetLedger) -> _Speculation | None:
        """Wait for the pending speculation, if any, and commit its held rows to `ledger`."""
        spec, self._spec = self._spec, None
        if spec is None:
            return None
        spec.done.wait()  # bounded: its model call is bounded by the drafter's deadline
        with spec.lock:
            held = list(spec.held)
        for call in held:
            ledger.record_call(call)
        return spec

    def settle(self, ledger: BudgetLedger) -> None:
        """Commit a speculation the loop never asked for (a no-op without one)."""
        self._join(ledger)

    def _emit(self, d: Draft, *, cached: bool, cut: bool = False) -> None:
        index = self._question_index()
        if index < 0 or index == self._emitted:
            return
        self._emitted = index
        data: dict[str, Any] = {"index": index, "sha": d.sha, "cached": cached}
        if cut:
            data["cut"] = True
        self._sink(Event("draft", data))

    def draft(self, view: TaskView, ev: Evidence, *, seed: int, ledger: BudgetLedger) -> Draft:
        key = (view.key, ev.subset_hash, seed)
        spec = self._join(ledger)  # None unless overlap: the serial path from here on
        if self._last is not None and self._last[0] == key:
            _, d, tel = self._last
            if tel is not None:
                self._hits += 1
                call_id = hashlib.sha256(f"memo|{tel.call_id}|{self._hits}".encode()).hexdigest()
                ledger.record_call(
                    replace(
                        tel,
                        call_id=call_id[:32],
                        tok_prompt=0,
                        tok_completion=0,
                        tok_reasoning=0,
                        tok_cached=0,
                        usd=0.0,
                        wall_ms=0,
                        ttft_ms=0,
                        cache_hit=True,
                        retries=0,
                        rate_limit_stall_ms=0,
                        attempt=0,
                    )
                )
            self._emit(d, cached=True)
            return d
        fallback = self.last_draft or Draft(text="")
        if self.health.broken:
            self.fallback_subsets.add(ev.subset_hash)
            self._emit(fallback, cached=False, cut=True)
            return fallback
        n_before = ledger.n_calls
        mine = spec is not None and spec.key == key  # the speculative draft is this draft
        try:
            if spec is not None and mine:
                if spec.error is not None:
                    raise spec.error
                if spec.result is None:  # pragma: no cover - done means a reply or an error
                    raise RuntimeError("the speculative draft ended without a reply")
                d = spec.result
            else:
                d = self.inner.draft(view, ev, seed=seed, ledger=ledger)
        except Exception as e:
            self._absorb(e)
            self.fallback_subsets.add(ev.subset_hash)
            self._emit(fallback, cached=False, cut=True)
            return fallback
        if spec is not None and mine:
            tel = spec.held[-1] if spec.held else None
        else:
            tel = ledger.calls[-1] if ledger.n_calls > n_before else None
        self._last = (key, d, tel)
        self._emit(d, cached=False)
        return d
