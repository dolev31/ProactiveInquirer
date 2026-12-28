"""Resolver: the service's `pinq.protocols.Retriever`.

`run_loop` calls `search(question, k)` once per accepted ask. The Resolver sends the question
to every usable source tool and returns what came back as EvidenceUnits:

- every usable SEARCH tool is called with `{query_arg: question, "k": k}` ("k" only when the
  tool's schema has an integer "k");
- when a router is given and usable GENERIC tools exist, `router.propose(question, need,
  tools, forbidden_text=context)` proposes calls for them. The caller's `need` is rendered
  into the router prompt; its `context` is passed only as `forbidden_text` (router module
  docstring). A router exception (an LLM failure) is contained: it is recorded for that
  question as the pseudo call `(router)/propose` with status "error", generic tools are
  skipped for that question, and the run goes on. Proposals still invalid after the router's
  repair are recorded as `(router)/propose` "invalid_args", one per proposal. Pseudo calls
  are never sent anywhere and do not count against the tool budget;
- each real call takes one unit of `max_tool_calls` (for the whole run); a call refused as
  busy (below) was never sent and is refunded. When none is left the
  call is recorded "skipped_budget" and not made; `tool_budget_exhausted` is then true and the
  GuardedInquirer stops the run before the next question ("max_tool_calls").

**Execution.** The calls of one question run on at most `MAX_WORKERS` daemon worker threads
that pull from a queue; once the question's wait bound passes no queued call is started. A
running call holds a slot of the shared `CallLimiter`: at most `MAX_INFLIGHT_CALLS` per
process and `max_inflight_per_tenant` per tenant, taken only while the call runs. A call
that finds no slot is refused ("error", "service busy"), not queued; refusals are counted
(`busy_refusals`, a warning, the ledger's `tool_busy`), a question whose every call was
refused says so in its trail `note`, and `all_refused` tells the driver that nothing at all
could be sent. So a hostile source can hold at most its tenant's share of threads and slots,
and threads it leaves hung never block interpreter exit. Each source has a
semaphore of `source.max_concurrency`, taken BEFORE the call starts (and so before its
timeout starts): a call that waits for a free connection never times out for having waited.
Slots are waited for only until the question's wait bound; a slot still held by an abandoned
call becomes a "timeout", unsent. Each call's timeout is `call_timeout_s`, clamped to the
time left before `deadline_at` (never below `MIN_CALL_TIMEOUT_S`), and a call whose turn
comes at or after `deadline_at` (a queued second wave) is not sent at all ("timeout").
Sources bound their own
calls; as a safety net against one that does not, the Resolver stops waiting after the
calls' worst-case schedule plus `STRAGGLER_GRACE_S`, and never later than `deadline_at` +
`MIN_CALL_TIMEOUT_S`, and records the stragglers as "timeout" (their threads are abandoned,
not joined).

**Grounding.** `is_grounding()` (the GuardedInquirer's `last_grounding`) is read when a
question arrives: the service's grounding ask is resolved like a question by the SEARCH
tools, and its trail entry and `question` event carry `grounding: true` (the event key is
present only then). It is never routed: its text is a title or first sentence of the
caller context, and the context never reaches the router (router module docstring). Like
the Questioner's questions, which routinely name the context's entities, it IS sent as a
query to the request's search tools.

**Lookups.** `lookup(query, k)` is `search` for a query the service itself wrote (the linked
phase's title lookups, linked.py): the SEARCH tools only, never the router (so no model is
called), never a grounding ask, with the same trail entry, events, budget, cutoff and failure
containment. `extend_budget(n, routed=False)` raises the budget for such lookups without the
router's calls.

**The cutoff.** `deadline_at` is the guard cutoff. A question that starts past it, or whose
router call is cut by it (`DeadlineExceeded`), sends nothing: every planned call is recorded
"timeout" (the router as `(router)/propose` "timeout") and nothing is charged.

**Status.** "ok"; "timeout" for a result whose error is exactly "timeout"; "error" for any
other error result ("HTTP 500", "session ended: ...", "session is closed (...)",
"transport error: ...", a schema violation) and for a source that raised. A source that
was called and never answered "ok" in the run is a failed source: `warnings()` says so,
with its status counts only (`source <name> failed: no call succeeded (2 error)`), as a
source that fails to open is a warning (a dead HTTP source opens without contacting its
server, so its failure shows only in its calls). Calls refused as busy and calls unsent
past the cutoff are not the source's failures and are not counted.

**Evidence.** Results become units through `evidence.units_from` (uids from source output
only). `units_of` replaces that mapping for one caller only, the gate-1 harness
(`scripts/seek/gate.py`, through `driver.ResearchParity`), whose source hands back the
research suite's own EvidenceUnits so `pi score` can match them to gold; the API, the MCP
server and the CLI never set it. It is called for successful results only. The units of
one question are merged round-robin by rank across calls in call order
(search tools in tool order, then routed calls), deduplicated by uid and capped at `k`: the
Retriever contract, and the evidence volume per question the Questioner was trained on
(`units_beyond_k` counts what the cap left out). Units seen in an earlier question are
returned again (the loop knows they are not new) but are not counted as new.

All bookkeeping (trail, units, found_by, counters) is written by the thread that calls
`search`, which is the run's thread; worker threads only run `source.call`.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import math
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pinq.protocols import Recorder
from pinq.types import EvidenceUnit
from pinq_service.canon import scrub
from pinq_service.deadline import DeadlineExceeded, RunHealth
from pinq_service.events import Event, EventSink
from pinq_service.evidence import units_from
from pinq_service.models import EvidenceOut, ToolCallOut, ToolCallStatus, TrailOut
from pinq_service.sources.base import (
    APPLIES_ARG,
    Source,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
)

MAX_WORKERS = 8  # concurrent calls per question
MAX_INFLIGHT_CALLS = 256  # running tool calls per process (abandoned stragglers included)
DEFAULT_PER_TENANT = 64
BUSY = "service busy: too many tool calls in flight"
MIN_CALL_TIMEOUT_S = 0.5
STRAGGLER_GRACE_S = 2.0
ROUTER_SOURCE = "(router)"  # not a valid source name, so it cannot collide with one
_PROPOSE = "propose"

UnitsOf = Callable[[ToolResult], tuple[EvidenceUnit, ...]]


class Router(Protocol):
    def propose(
        self,
        question: str,
        need: str,
        tools: Sequence[ToolSpec],
        *,
        forbidden_text: str = "",
    ) -> tuple[list[ToolCall], int]: ...


class CallLimiter:
    """Running tool calls: at most `total` per process and `per_tenant` per tenant.

    Non-blocking: a call that finds no slot is refused ("service busy") rather than queued.
    A call that never returns keeps its slots, so a hostile source can use up its tenant's
    share, never the whole pool. Build one per process and share it across requests.
    """

    def __init__(self, total: int = MAX_INFLIGHT_CALLS, per_tenant: int = DEFAULT_PER_TENANT):
        if total < 1 or per_tenant < 1:
            raise ValueError("call limits must be positive")
        self._total = threading.BoundedSemaphore(total)
        self._per_tenant = per_tenant
        self._tenants: dict[str, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()

    def _share(self, tenant: str) -> threading.BoundedSemaphore:
        with self._lock:
            share = self._tenants.get(tenant)
            if share is None:
                share = self._tenants[tenant] = threading.BoundedSemaphore(self._per_tenant)
            return share

    def try_acquire(self, tenant: str) -> bool:
        share = self._share(tenant)
        if not share.acquire(blocking=False):
            return False
        if not self._total.acquire(blocking=False):
            share.release()
            return False
        return True

    def release(self, tenant: str) -> None:
        self._total.release()
        self._share(tenant).release()


_DEFAULT_LIMITER = CallLimiter()


@dataclass
class TrailEntry:
    index: int
    question: str
    calls: list[tuple[ToolCall, ToolCallStatus]] = field(default_factory=list)
    new_uids: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    note: str = ""  # e.g. every call refused because the service was busy
    grounding: bool = False  # the service's grounding ask (guards.GuardedInquirer)
    lookup: str = ""  # one of the service's own lookups: its `Lookup.note`
    failed: bool = False  # resolving it raised: what its calls returned was not kept
    filled: bool = False  # a search gave as many results as it was asked for: it may have more


@dataclass(frozen=True, slots=True)
class Lookup:
    """One trail entry the service itself asks for (`Resolver.lookups`): `queries` are sent to
    every search tool (`plain`), to the applicability index of every search tool that has one
    (`applies`), or both; at most `per_query` results are asked of each call and `k` passages
    kept, merged by rank across the calls. `question` and `note` are what the trail says."""

    question: str
    queries: tuple[str, ...]
    k: int
    per_query: int
    plain: bool = True
    applies: bool = False
    note: str = ""


def status_of(result: ToolResult) -> ToolCallStatus:
    if not result.is_error:
        return "ok"
    return "timeout" if result.error == "timeout" else "error"


def _accepts_k(spec: ToolSpec) -> bool:
    props = spec.input_schema.get("properties")
    if not isinstance(props, Mapping) or "k" not in props:
        return False
    k = props["k"]
    return isinstance(k, Mapping) and k.get("type", "integer") in ("integer", "number")


def trail_out(entries: Sequence[TrailEntry]) -> tuple[TrailOut, ...]:
    """The response's `trail` entries for `entries` (a slice of `Resolver.trail`)."""
    return tuple(
        TrailOut(
            index=t.index,
            question=t.question,
            tool_calls=tuple(
                ToolCallOut(source=c.source, tool=c.tool, status=s) for c, s in t.calls
            ),
            new_evidence_ids=tuple(t.new_uids),
            note=t.note,
            grounding=t.grounding,
        )
        for t in entries
    )


def evidence_out(
    resolver: Resolver, units: Sequence[EvidenceUnit], *, last: int
) -> tuple[EvidenceOut, ...]:
    """The response's `evidence` entries for `units`: `found_by_question` is the index of the
    question that first found the unit, else `last`."""
    return tuple(
        EvidenceOut(
            id=u.uid,
            source=u.corpus_id.split("/", 1)[0],
            doc_id=u.doc_id,
            title=u.title,
            uri=resolver.uri_of(u),
            text=u.text,
            found_by_question=resolver.found_by.get(u.uid, last),
        )
        for u in units
    )


def corpus_id_of(tools: Sequence[ToolSpec]) -> str:
    ids = sorted({f"{t.source}/{t.name}" for t in tools if t.usable})
    return "seek:" + hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:12]


class Resolver:
    """Satisfies `pinq.protocols.Retriever`; see the module docstring."""

    def __init__(
        self,
        tools: Sequence[ToolSpec],
        sources: Mapping[str, Source],
        *,
        router: Router | None,
        need: str,
        context: str,
        max_tool_calls: int,
        call_timeout_s: float,
        unit_chars: int,
        sink: EventSink,
        recorder: Recorder,
        corpus_hash: str,
        clock: Callable[[], float] = time.monotonic,
        deadline_at: float | None = None,
        lookups_by: Callable[[], float] | None = None,
        limiter: CallLimiter | None = None,
        tenant: str = "",
        health: RunHealth | None = None,
        units_of: UnitsOf | None = None,
        is_grounding: Callable[[], bool] = lambda: False,
    ) -> None:
        if max_tool_calls < 0 or call_timeout_s <= 0:
            raise ValueError("max_tool_calls must be >= 0 and call_timeout_s positive")
        self._tools = tuple(tools)
        self._search = [t for t in self._tools if t.usable and t.kind == "search"]
        self._applies = [t for t in self._search if t.applies]  # with an applicability index
        self._generic = [t for t in self._tools if t.usable and t.kind == "generic"]
        self._sources = dict(sources)
        self._slots = {
            name: threading.BoundedSemaphore(max(1, int(s.max_concurrency)))
            for name, s in self._sources.items()
        }
        self._router = router
        self._need = need
        self._context = context
        self._remaining = max_tool_calls
        self._call_timeout_s = call_timeout_s
        self._unit_chars = unit_chars
        self._units_of = units_of
        self._is_grounding = is_grounding
        self._sink = sink
        self._recorder = recorder
        self._clock = clock
        self._deadline_at = self._questions_by = deadline_at
        # the cutoff of `lookups`, when it is earlier than that of the questions
        self._lookups_by = lookups_by or (lambda: deadline_at)
        self.corpus_id = corpus_id_of(self._tools)
        self.corpus_hash = corpus_hash
        self.trail: list[TrailEntry] = []
        self.units: dict[str, EvidenceUnit] = {}  # every unit returned, in first-seen order
        self.found_by: dict[str, int] = {}  # uid -> index of the question that first found it
        self.tool_calls = 0
        self.units_beyond_k = 0
        self.busy_refusals = 0
        self._ran_any = False  # some call was actually sent to a source
        self._limiter = limiter if limiter is not None else _DEFAULT_LIMITER
        self._tenant = tenant
        self.health = health if health is not None else RunHealth()
        self._k = 0
        self._dropped: Counter[str] = Counter()
        # source -> status -> calls that reached the source (not refused as busy, not unsent
        # past the cutoff): a source none of whose calls was "ok" is a failed source.
        self._outcomes: dict[str, Counter[str]] = {}
        self._skipped = 0
        self._router_invalid = 0
        self._router_errors: list[tuple[int, str]] = []
        self._uris: dict[tuple[str, str], str] = {}  # (corpus_id, doc_id) -> item uri
        self._until = 0.0  # the current question's wait bound, in clock terms

    # ----------------------------------------------------------------- state

    @property
    def all_refused(self) -> bool:
        """Some call was planned, and every one was refused as busy: nothing was sent."""
        return self.busy_refusals > 0 and not self._ran_any

    @property
    def tool_budget_exhausted(self) -> bool:
        return self._remaining <= 0

    @property
    def trail_len(self) -> int:
        """Questions resolved so far: the index the next question's trail entry gets."""
        return len(self.trail)

    @property
    def n_search_tools(self) -> int:
        """The usable search tools: what a lookup (`lookup`) sends its query to."""
        return len(self._search)

    @property
    def n_applies_tools(self) -> int:
        """The usable search tools that hold an applicability index (`ToolSpec.applies`)."""
        return len(self._applies)

    def extend_calls(self, calls: int) -> None:
        """Raise the tool budget by `calls` calls: the service's own lookups (`lookups`) are paid
        for apart from the run's questions, unless the caller named `max_tool_calls`."""
        if calls < 0:
            raise ValueError("calls must be >= 0")
        self._remaining = max(self._remaining, 0) + calls

    def calls_of(self, items: Sequence[Lookup]) -> int:
        """How many calls `lookups(items)` plans."""
        return len({c for item in items for c in self._lookup_calls(item)})

    def extend_budget(self, questions: int, *, routed: bool = True) -> None:
        """Raise the tool budget by `questions` questions' worth of calls: every usable search
        tool once, plus the router's calls when generic tools are routed (not when `routed` is
        False: the linked phase's lookups never ask the router). The also_needed phase
        (anticipate.run_anticipation) calls it before its own questions, so a run that spent
        its budget still resolves them."""
        if questions < 0:
            raise ValueError("questions must be >= 0")
        routed_calls = 0
        if routed and self._router is not None and self._generic:
            routed_calls = int(getattr(self._router, "max_calls", len(self._generic)))
        self._remaining = max(self._remaining, 0) + questions * (len(self._search) + routed_calls)

    def uri_of(self, unit: EvidenceUnit) -> str | None:
        """The `uri` of the result item `unit` was cut from (EvidenceUnit has no uri)."""
        return self._uris.get((unit.corpus_id, unit.doc_id))

    def failed_sources(self) -> list[str]:
        """A warning per source that was called and never answered "ok" (a dead HTTP source
        opens, having no discovery step, and then fails every call). Statuses only: an
        error's text can carry upstream detail."""
        out = []
        for name, outcomes in sorted(self._outcomes.items()):
            if outcomes["ok"]:
                continue
            parts = ", ".join(f"{n} {status}" for status, n in sorted(outcomes.items()))
            out.append(f"source {name} failed: no call succeeded ({parts})")
        return out

    def warnings(self) -> list[str]:
        out = self.failed_sources()
        out += [
            f"{src}: {n} result part(s) were not text (image, audio, binary) and were dropped"
            for src, n in sorted(self._dropped.items())
        ]
        out += [
            f"router failed on question {i} ({cls}); generic tools were skipped for it"
            for i, cls in self._router_errors
        ]
        if self._router_invalid:
            out.append(
                f"router: {self._router_invalid} proposed tool call(s) had invalid arguments "
                "and were skipped"
            )
        if self._skipped:
            out.append(f"{self._skipped} tool call(s) not made: max_tool_calls reached")
        if self.busy_refusals:
            out.append(
                f"{self.busy_refusals} tool call(s) refused: the service is busy "
                "(too many tool calls in flight)"
            )
        if self.units_beyond_k:
            out.append(
                f"{self.units_beyond_k} evidence unit(s) beyond k={self._k} per question "
                "were not kept"
            )
        return out

    # ----------------------------------------------------------------- calls

    def _search_call(
        self, spec: ToolSpec, query: str, k: int, *, applies: bool = False
    ) -> ToolCall:
        if spec.query_arg is None:  # ToolSpec guarantees it for kind == "search"
            raise ValueError(f"{spec.source}/{spec.name}: a search tool needs a query_arg")
        args: dict[str, Any] = {spec.query_arg: query}
        if _accepts_k(spec):
            args["k"] = k
        if applies:  # search what each passage applies to, not its text (ToolSpec.applies)
            args[APPLIES_ARG] = True
        return ToolCall(spec.source, spec.name, args)

    def _timeout(self) -> float:
        if self._deadline_at is None:
            return self._call_timeout_s
        left = self._deadline_at - self._clock()
        return max(min(self._call_timeout_s, left), MIN_CALL_TIMEOUT_S)

    def _time_left(self) -> float:
        """Seconds until this question's wait bound (`_until`), never negative."""
        return max(self._until - self._clock(), 0.0)

    def _invoke(self, call: ToolCall) -> ToolResult:
        source = self._sources.get(call.source)
        if source is None:
            return error_result(call, f"unknown source {call.source}")
        # The source slot is taken before the call's clock starts and waited for only until
        # the question's bound: a slot held by an abandoned call becomes a timeout, unsent.
        slot = self._slots[call.source]
        if not slot.acquire(timeout=self._time_left()):
            return error_result(call, "timeout")
        try:
            if self._deadline_at is not None and self._clock() >= self._deadline_at:
                # Its turn came after the cutoff (a queued second wave): never sent.
                return error_result(call, "timeout")
            # The process-wide and tenant slots are held only while the call runs.
            if not self._limiter.try_acquire(self._tenant):
                return error_result(call, BUSY)
            try:
                return source.call(call, timeout_s=self._timeout())
            except Exception as e:  # the contract says never; a bug must not end the run
                return error_result(call, f"source raised {type(e).__name__}")
            finally:
                self._limiter.release(self._tenant)
        finally:
            slot.release()

    def _wait_bound(self, calls: Sequence[ToolCall]) -> float:
        """Seconds to wait for `calls`: their worst-case schedule (the deeper of the worker
        waves and the longest per-source queue, one timeout each, plus a grace), and never
        past the deadline (+ MIN_CALL_TIMEOUT_S, the shortest timeout a call is given)."""
        per_source = Counter(c.source for c in calls)
        queue = max(
            math.ceil(n / max(1, int(getattr(self._sources.get(s), "max_concurrency", 1))))
            for s, n in per_source.items()
        )
        waves = max(math.ceil(len(calls) / MAX_WORKERS), queue)
        bound = waves * self._call_timeout_s + STRAGGLER_GRACE_S
        if self._deadline_at is not None:
            left = max(self._deadline_at - self._clock(), 0.0)
            bound = min(bound, left + MIN_CALL_TIMEOUT_S)
        return bound

    def _execute(self, calls: Sequence[ToolCall]) -> list[ToolResult]:
        """Run `calls` on at most MAX_WORKERS daemon worker threads pulling from a queue (an
        abandoned straggler never blocks interpreter exit; once the wait bound passes, no
        queued call is started)."""
        if not calls:
            return []
        bound = self._wait_bound(calls)
        self._until = self._clock() + bound
        todo: queue.SimpleQueue[int] = queue.SimpleQueue()
        for i in range(len(calls)):
            todo.put(i)
        futures: list[concurrent.futures.Future[ToolResult]] = [
            concurrent.futures.Future() for _ in calls
        ]
        stop = threading.Event()

        def work() -> None:
            while not stop.is_set():
                try:
                    i = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    result = self._invoke(calls[i])
                except BaseException as e:  # pragma: no cover - _invoke catches source errors
                    result = error_result(calls[i], f"source raised {type(e).__name__}")
                futures[i].set_result(result)

        started = 0
        for n in range(min(MAX_WORKERS, len(calls))):
            try:
                threading.Thread(target=work, name=f"seek-resolve-{n}", daemon=True).start()
                started += 1
            except RuntimeError:  # cannot start a thread: run with the workers there are
                break
        if started == 0:
            return [error_result(c, BUSY) for c in calls]
        concurrent.futures.wait(futures, timeout=bound)
        stop.set()
        return [
            fut.result() if fut.done() else error_result(call, "timeout")
            for call, fut in zip(calls, futures, strict=True)
        ]

    def _units(self, result: ToolResult) -> tuple[EvidenceUnit, ...]:
        if result.is_error:
            return ()
        if self._units_of is not None:
            return tuple(self._units_of(result))
        return units_from(result, unit_chars=self._unit_chars)

    # ----------------------------------------------------------------- Retriever

    def search(self, query: str, k: int) -> tuple[EvidenceUnit, ...]:
        """Never raises: a bug in resolution is recorded in `health` (the run becomes
        "degraded" with the evidence found so far) and the question returns nothing."""
        return self._question(query, k, route=True)

    def lookup(self, query: str, k: int) -> tuple[EvidenceUnit, ...]:
        """`search` for a query the service itself wrote (the linked phase's title lookups):
        resolved by the SEARCH tools only, never routed, so no model is called; never a
        grounding ask. Same trail entry, events, budget, cutoff and failure containment."""
        return self._question(query, k, route=False)

    def _question(self, query: str, k: int, *, route: bool) -> tuple[EvidenceUnit, ...]:
        t0 = self._clock()
        index = len(self.trail)
        entry = TrailEntry(
            index=index, question=query, grounding=bool(route and self._is_grounding())
        )
        self.trail.append(entry)
        self._k = k
        data: dict[str, Any] = {"index": index, "text": query}
        if entry.grounding:
            data["grounding"] = True
        self._sink(Event("question", data))
        try:
            return self._resolve(entry, query, k, t0, route=route)
        except Exception as e:
            self.health.fail("retriever", e)
            entry.note = entry.note or f"resolution failed ({type(e).__name__})"
            entry.failed = True
            entry.elapsed_ms = int((self._clock() - t0) * 1000)
            self._sink(Event("evidence", {"index": index, "ids": [], "n_new": 0}))
            return ()

    def lookups(self, items: Sequence[Lookup]) -> list[tuple[EvidenceUnit, ...]]:
        """Resolve the service's own lookups (the `dossier` format's), all calls at once: one
        trail entry each, settled in the given order, so the trail and the order units are first
        seen in do not depend on which call returns first. SEARCH tools only, never routed. Same
        budget, slots and failure containment as a question, and a cutoff of their own
        (`lookups_by`). What they find is in `units` and `found_by`; a call an earlier item of the
        batch already plans is not sent twice. Returned: what each found, by rank, known before or
        not."""
        self._deadline_at = self._lookups_by()
        try:
            return self._lookups(items)
        finally:
            self._deadline_at = self._questions_by

    def _lookups(self, items: Sequence[Lookup]) -> list[tuple[EvidenceUnit, ...]]:
        t0 = self._clock()
        found: list[tuple[EvidenceUnit, ...]] = []
        entries: list[TrailEntry] = []
        for item in items:
            entry = TrailEntry(
                index=len(self.trail), question=item.question, note=item.note, lookup=item.note
            )
            self.trail.append(entry)
            entries.append(entry)
            self._sink(Event("question", {"index": entry.index, "text": item.question}))
        settled = 0
        try:
            plans: list[list[ToolCall]] = []
            planned_before: set[ToolCall] = set()
            for item in items:
                plan = [c for c in self._lookup_calls(item) if c not in planned_before]
                planned_before.update(plan)
                plans.append(plan)
            late = self._deadline_at is not None and self._clock() >= self._deadline_at
            results = self._send([c for plan in plans for c in plan], late)
            for item, entry, plan in zip(items, entries, plans, strict=True):
                found.append(
                    self._settle(entry, plan, results, [], late, item.k, t0, count_beyond=False)
                )
                settled += 1
        except Exception as e:  # a bug never ends the run (as `_question`)
            self.health.fail("retriever", e)
            for entry in entries[settled:]:
                entry.note = f"resolution failed ({type(e).__name__})"
                entry.failed = True
                entry.elapsed_ms = int((self._clock() - t0) * 1000)
                self._sink(Event("evidence", {"index": entry.index, "ids": [], "n_new": 0}))
        return found

    def _lookup_calls(self, item: Lookup) -> list[ToolCall]:
        """`item`'s calls: per query, the plain search of every search tool, then the
        applicability search of every tool that has that index."""
        calls: list[ToolCall] = []
        for query in item.queries:
            if item.plain:
                calls += [self._search_call(s, query, item.per_query) for s in self._search]
            if item.applies:
                calls += [
                    self._search_call(s, query, item.per_query, applies=True) for s in self._applies
                ]
        return list(dict.fromkeys(calls))

    def _resolve(
        self, entry: TrailEntry, query: str, k: int, t0: float, *, route: bool = True
    ) -> tuple[EvidenceUnit, ...]:
        index = entry.index

        planned = [self._search_call(spec, query, k) for spec in self._search]
        pseudo: list[ToolCallStatus] = []
        late = self._deadline_at is not None and self._clock() >= self._deadline_at
        # The router never sees a grounding ask: its text comes from the caller context,
        # which never reaches the router (router module docstring).
        if (
            route
            and self._router is not None
            and self._generic
            and not late
            and not entry.grounding
        ):
            try:
                routed, n_invalid = self._router.propose(
                    query, self._need, self._tools, forbidden_text=self._context
                )
            except DeadlineExceeded:
                routed, n_invalid, late = [], 0, True
                pseudo.append("timeout")
            except Exception as e:
                routed, n_invalid = [], 0
                pseudo.append("error")
                self._router_errors.append((index, type(e).__name__))
            planned += routed
            pseudo += ["invalid_args"] * n_invalid
            self._router_invalid += n_invalid
        planned = list(dict.fromkeys(planned))  # one call per key

        results = self._send(planned, late)
        return self._settle(entry, planned, results, pseudo, late, k, t0)

    def _send(self, planned: Sequence[ToolCall], late: bool) -> dict[ToolCall, ToolResult]:
        """Run `planned` within the tool budget. A call the budget does not cover is not in the
        returned results."""
        if late:  # past the cutoff: nothing is sent, nothing is charged
            return {c: error_result(c, "timeout") for c in planned}
        to_run: list[ToolCall] = []
        for call in planned:
            if self._remaining > 0:
                self._remaining -= 1
                to_run.append(call)
        results = dict(zip(to_run, self._execute(to_run), strict=True))
        # A call refused as busy was never sent: it costs no tool call and is refunded.
        refused = sum(1 for r in results.values() if r.is_error and r.error == BUSY)
        self._remaining += refused
        sent = len(to_run) - refused
        self.tool_calls += sent
        if sent:
            self._recorder.record("tool_calls", sent)
        return results

    def _settle(
        self,
        entry: TrailEntry,
        planned: Sequence[ToolCall],
        results: Mapping[ToolCall, ToolResult],
        pseudo: Sequence[ToolCallStatus],
        late: bool,
        k: int,
        t0: float,
        *,
        count_beyond: bool = True,
    ) -> tuple[EvidenceUnit, ...]:
        """Record one question's results: its trail entry, the source outcomes, and the units it
        found, merged by rank across its calls and cut to `k`."""
        index = entry.index
        per_call: list[tuple[EvidenceUnit, ...]] = []
        n_errors = n_busy = 0
        for call in planned:
            result = results.get(call)
            if result is None:
                entry.calls.append((call, "skipped_budget"))
                self._skipped += 1
                continue
            status = status_of(result)
            if result.is_error and result.error == BUSY:
                n_busy += 1
            elif not late:
                self._ran_any = True
                if call.source in self._sources:
                    self._outcomes.setdefault(call.source, Counter())[status] += 1
            entry.calls.append((call, status))
            n_errors += status != "ok"
            if result.dropped:
                self._dropped[call.source] += result.dropped
            if not result.is_error:
                k_asked = call.arguments.get("k")
                # No number: the tool has a limit of its own (its `k` can be anything).
                own_limit = not isinstance(k_asked, (int, float))
                entry.filled |= own_limit or len(result.items) + result.dropped >= k_asked
                for item in result.items:
                    if item.uri:  # then doc_id is never the text hash (evidence.units_from)
                        doc_id = scrub(item.doc_id or item.uri)
                        self._uris[(f"{call.source}/{call.tool}", doc_id)] = scrub(item.uri)
            per_call.append(self._units(result))
        entry.calls += [(ToolCall(ROUTER_SOURCE, _PROPOSE, {}), st) for st in pseudo]

        if n_errors:
            self._recorder.record("tool_errors", n_errors)
        if n_busy:
            self.busy_refusals += n_busy
            self._recorder.record("tool_busy", n_busy)
            if n_busy == len(per_call):
                entry.note = "every tool call was refused: the service is busy"

        merged: dict[str, EvidenceUnit] = {}
        for rank in range(max((len(u) for u in per_call), default=0)):
            for units in per_call:
                if rank < len(units):
                    merged.setdefault(units[rank].uid, units[rank])
        kept = list(merged.values())[: max(k, 0)]
        if count_beyond:
            self.units_beyond_k += len(merged) - len(kept)

        for u in kept:
            if u.uid not in self.units:
                self.units[u.uid] = u
                self.found_by[u.uid] = index
                entry.new_uids.append(u.uid)
        entry.elapsed_ms = int((self._clock() - t0) * 1000)
        self._sink(
            Event(
                "evidence",
                {"index": index, "ids": [u.uid for u in kept], "n_new": len(entry.new_uids)},
            )
        )
        return tuple(kept)
