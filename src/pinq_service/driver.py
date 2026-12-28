"""SeekDriver: one SeekRequest through the research loop, unchanged.

`run_loop` (imported from `pinq.loop` and never wrapped, patched or subclassed) sequences the
run. The service plugs into its seams only:

  inquirer  = GuardedInquirer(PromptedInquirer)   the `inquirer_trained` arm's Questioner,
                                                  with the deadline/cost/tool-budget/repeat
                                                  stops outside it
  retriever = Resolver                            the request's sources and tools
  drafter   = EventDrafter(LLMDrafter)            progress events, memoized redrafts
  answerer  = GuardedAnswerer(CitingAnswerer)     per-claim [E#] citations (default), or
              GuardedAnswerer(FrozenLLMAnswerer)  as the paper measured it
                                                  (`answerer_mode = "frozen"`, parity runs)

The research components are built by `pinq_expt.arms.build` from the `inquirer_trained`
arm, so they are exactly what the paper ran. Every LLM call goes through
`deadline.DeadlineLLM`: questioner, drafter and router calls end by the cutoff (deadline -
answer_reserve_s), the answer call by deadline + answer_grace_s.

**`execute(req, *, tenant, run_id, sink)`**, synchronous, on the caller's thread:
1. `req.limits.clamp(settings)` (LimitsError propagates: the API's 422; a deadline must
   exceed the answer reserve plus one estimated turn). The deadline clock starts here,
   before the sources are built and opened; asking stops when the next turn would not end
   before the cutoff, `deadline - answer_reserve_s` (GuardedInquirer). If opening the
   sources used the time up to the cutoff, nothing is asked and no LLM is called: stop
   "deadline", an empty hedged answer, an empty trajectory and a warning.
2. Sources: the request's, else the tenant's defaults. Each is built by the SourceFactory
   and opened, all in parallel; a build or open failure (`SourceError`, or anything else
   `open` raises) is a warning, and so is every refused tool. No usable tool at all
   (search tools, or generic tools when `router_calls > 0`) -> `NoUsableSources` (422).
   Every source that was built is closed in a `finally`, whatever happens, including those
   whose `open` raised.
3. One `BudgetLedger(cap=max_questions + g)` and one LLM (`llm_factory(ledger)`) per run; the
   loop runs with `max_turns = max_questions + g + 1`, so the Questioner may still STOP after
   its last allowed question. `g` is the number of grounding asks: with caller context and
   `settings.context_grounding` and at least one usable SEARCH tool (a grounding ask is
   never routed to generic tools),
   `grounding.grounding_asks(context, max_asks)` (one by default), which the GuardedInquirer
   issues before the policy's first act. They are
   resolved, charged and recorded like any question (they use tool calls of
   `max_tool_calls`), but `max_questions` stays the Questioner's: the cap is raised by `g`.
   The run's first question is then the service's, so a Questioner failure on its first act
   comes after a question: the run is "degraded" and answered from the grounding evidence,
   not a 503. `usage.grounding_asks` counts them (`usage.questions` includes them); each
   trail entry and `question` event says `grounding`; the stored record marks the turns
   (`seek_grounding`) and carries `seek_grounding` {enabled, max_asks, version, asks}.
4. Cuts and failures never escape the loop after the first question: each seam absorbs
   them into one `deadline.RunHealth` (a cut questioner call is a guard stop; a cut or
   failed drafter call returns the previous draft; a cut router call sends nothing for that
   question; a cut or failed answer is empty) and the guard stops before the next question.
   `run_loop` therefore always returns, and its trajectory is the run's, scorable; such a
   run is marked `SeekOutcome.cut`. A failure (an exception other than a deadline cut) makes
   the run "degraded": evidence so far, answer "" (hedged), no further LLM spend, a warning
   naming the exception class. A failure before the first question raises
   `UpstreamUnavailable(stage, exc_class)` (the API's 503), with no upstream text.
5. stop_reason: "degraded" after a failure; else the guard's FIRST cause; else "deadline"
   when a later drafter call was cut; else the loop's "policy_stop" -> "done",
   "budget"/"max_turns" -> "max_questions". A cut answer call does not change it (the
   warning and the empty, hedged answer say so).
6. Citations: the cited ids that are in the evidence (`citations.finalize`), and for the
   citing answerer the `citation_map` of its markers. The response evidence is in the
   trajectory's canonical order, the order the answerer numbers it: `evidence[k-1]` is E<k>. Frozen mode adds the warning
   "citations: evidence shown, not per-claim". With `include_evidence = false` the
   evidence list is empty and `evidence_omitted` is true; citations still name ids.
7. The `evidence` result format (a request or a connection names it;
   docs/SEEK_EVIDENCE_FORMAT.md): the loop, the questions, the pack, the trail and the stop
   reason are those of any format, and the answer step is `NoAnswerer`, which calls no model
   and writes no ledger row, so `usage` has no answer stage. The response's `evidence` is the
   digest of the pack (`evidence_digest.digest_evidence`: trail order, bounded by
   `evidence_digest_chars`), its `retrieval` block states the sizes, and its `answer` is the
   empty unproduced one. The whole pack stays in the stored record's trajectory.

Events, in order, all on the calling thread: `started`, then per question `question`,
`evidence`, `draft` (one per question, `cached` for a memo hit), then `stopped` and
`answer` (the response as JSON). The sink is wrapped in `safe_sink`; the driver never
emits `error` (the edge maps exceptions).

**Threads.** Besides the calling thread: one short-lived pool to open (and one to close)
the sources, a daemon thread per tool call (at most `resolver.MAX_WORKERS` at a time per
question, `resolver.MAX_INFLIGHT_CALLS` per process), a daemon thread per model call (the
run waits for it only until its limit; an abandoned one runs on, at most
`settings.llm_max_abandoned_calls` per process, plus those that a dossier
has at once beyond the first, `dossier.sort_calls` - 1 per run: `deadline`), and each MCP source's own
event-loop thread. Run `execute` in a bounded worker pool; it returns by deadline +
answer_grace_s, plus the time to close the sources.

**Accounting.** A model call cut by the deadline (`deadline.CutCall`) is counted in
`usage.cut_calls_by_role`; when its telemetry never reached the ledger (abandoned, or
failed past its limit) its wall time is added to `latency_ms_by_stage` and it is counted in
`usage.cost_unknown_calls` with a warning: its tokens and cost are unknown, never a silent
zero. The stored run lists the cut calls (`seek_cut_calls`).

**Telemetry.** A drafter memo hit is a zero-token, zero-USD `cache_hit` row in the ledger
(research's cache charges hits as-if; see `events`). Failures are logged with redacted
tracebacks at DEBUG (`redaction`).

**also_needed** (`want.anticipate` on|control; anticipate.py). Off (unset, or "off"), nothing
below runs and no byte of the response or the record changes. Otherwise, after the answer
and the run's warnings, and before `stopped`: the gate (`_anticipate`: no evidence, no
answer, a degraded or cut run -> `skipped_no_evidence`; less than `anticipate_min_s` before
the deadline -> `skipped_deadline`; a warning, no call), then `run_anticipation` over the
same Resolver (its questions' events are emitted like any question's). Its two roles are
bounded by the deadline itself on a DeadlineLLM of their own health (their cuts are the
run's CutCalls), so the phase never marks the run cut or degraded; the run's `cut`, `error`
and stop reason are read before it. The response's `trail`, `open_questions`, evidence
`found_by_question`, `usage.questions`, `usage.tool_calls`, `usage.grounding_asks` and
`latency_ms_by_stage["retrieve"]` are the run's alone (the trail up to the phase); the
phase adds `also_needed`, its warning, `usage.anticipate_tool_calls`, the `anticipate`
latency stage, its roles' tokens, latencies, cost and models, the record's
`seek_anticipation` (its trail included) and `seek_phase_calls` (its model calls, which the
trajectory, built before the phase, never holds), the two prompt hashes and the two reasoning
efforts.

**linked** (`want.linked` on; linked.py, docs/SEEK_LINKED.md). Off (unset, or "off"), nothing
below runs and no byte of the response or the record changes (tests/seek/test_linked_off.py
pins this). On, after the also_needed phase (when both are on) and before `stopped`:
`_linked` gates on time (less than `linked_min_s` before the deadline: the references come
back `not_searched`, no source call), then `run_linked` over the same Resolver, whose lookups
(`Resolver.lookup`: search tools only, no router, no model) are bounded by the guard cutoff.
It reads only the run's evidence units. A bug in it is contained as a `failed` block; it
never adds a warning, a usage field, a latency stage, or a model call. The response's
`trail`, evidence, `usage` and `warnings` are the run's alone; the phase adds `linked` and
the record's `seek_linked` (counts, ids and its trail, no quote text).

**Gate-1 parity mode** (`parity=ResearchParity(...)`), used ONLY by the gate-1 harness
(`scripts/seek/gate.py`); the API, the MCP server and the CLI never pass it, and without it
nothing above changes. It makes one run measurable with the paper's own scorer:
- `view`: the research suite's own TaskView is used verbatim instead of the compiled one
  (its task id, suite id, corpus handles, word cap and SUITE INSTRUCTIONS: the paper's QA
  suites do have instructions, so an empty-context request is NOT the prompt the trained
  Questioner was measured on). The template version is `PARITY_TEMPLATE_VERSION` and the
  service's instructions template is not in the prompt hashes (it was not rendered);
- `units_of`: the Resolver maps each successful tool result with it instead of
  `evidence.units_from`, so the research EvidenceUnits (uid, score) come back unchanged and
  match gold. Production uid rules are untouched: only this caller supplies a mapping;
- `seed`: the run's seed, passed to `run_loop` (and the router and the answer fallback) as
  `pi run` passes a unit's seed. Without parity it is 0.

**What is safe to persist.** `SeekOutcome.trajectory` is the research trajectory (the view,
including the caller context inside `instructions`, every turn, evidence text, call
telemetry); it holds no source URL, header or key. Requests must be stored redacted
(`model_dump` already renders header values as "***").
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import logging
import re
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlsplit

from pinq.budget import BudgetLedger
from pinq.loop import run_loop
from pinq.protocols import LLM, Recorder
from pinq.types import (
    Ask,
    CallTelemetry,
    Evidence,
    EvidenceUnit,
    Outcome,
    TaskView,
    Trajectory,
)
from pinq_expt.arms import ARMS, Components, build
from pinq_expt.components import LLMDrafter, prompt_hashes_of
from pinq_service import ask, compiler, how_to
from pinq_service.answerer import NONCE_SCHEME, CitingAnswerer, GuardedAnswerer, NoAnswerer
from pinq_service.anticipate import (
    ANTICIPATE_TEMPLATE,
    ANTICIPATOR_ROLE,
    READ_TEMPLATE,
    READER_ROLE,
    AnticipationResult,
    run_anticipation,
    skipped,
)
from pinq_service.attribution import AttributingAnswerer
from pinq_service.brief import REPAIR_ROLE, BriefAnswerer, BriefResult, status_of
from pinq_service.citations import (
    finalize,
    is_hedged_service,
    meta_opening_unhedged,
    opens_with_meta,
)
from pinq_service.deadline import AbandonedCalls, CutCall, DeadlineLLM, GatedLedger, RunHealth
from pinq_service.dossier import (
    ASSESSOR_BACKUP_ROLE,
    ASSESSOR_ROLE,
    PLANNER_BACKUP_ROLE,
    PLANNER_ROLE,
    SCREENER_BACKUP_ROLE,
    SCREENER_ROLE,
    DossierResult,
    DossierRun,
    leaving_time_for_the_backup,
    opening,
    sort_calls,
    templates_of,
)
from pinq_service.egress import EgressPolicy
from pinq_service.events import Event, EventDrafter, EventSink, StagedLedger, safe_sink
from pinq_service.evidence_digest import digest_evidence
from pinq_service.grounding import GROUNDING_VERSION, grounding_asks
from pinq_service.guards import GuardedInquirer, normalize_question
from pinq_service.linked import LinkedResult, run_linked
from pinq_service.linked import failed as linked_failed
from pinq_service.llm import (
    LLMFactory,
    anticipate_efforts,
    dossier_efforts,
    reasoning_efforts,
    unknown_cost_calls,
)
from pinq_service.models import (
    DOSSIER_FORMAT,
    EVIDENCE_FORMAT,
    MAX_TOOL_CALLS,
    AnswerOut,
    BriefFindingOut,
    BriefOut,
    BriefSourceOut,
    ClaimOut,
    EvidenceOut,
    HostedSourceSpec,
    HttpSourceSpec,
    LinkedOut,
    McpSourceSpec,
    RetrievalOut,
    SeekRequest,
    SeekResponse,
    SourceSpec,
    StopCause,
    UsageOut,
)
from pinq_service.questioner import (
    QUESTIONER_ROLE,
    REASKS,
    REASKS_SKIPPED,
    GatewayQuestionerLLM,
)
from pinq_service.redaction import format_exception
from pinq_service.resolver import (
    MAX_INFLIGHT_CALLS,
    CallLimiter,
    Resolver,
    UnitsOf,
    evidence_out,
    trail_out,
)
from pinq_service.router import ROUTER_TEMPLATE, ToolRouter
from pinq_service.settings import BACKUP_OF, Settings
from pinq_service.sources.base import Source, SourceError, ToolSpec
from pinq_service.sources.hosted import CollectionRegistry, HostedSource, embedder_pool
from pinq_service.sources.http import HttpSearchSource
from pinq_service.sources.mcp import McpSource, session_slots
from pinq_service.sources.net import UrlChecker

__all__ = [
    "BuiltSource",
    "DefaultSourceFactory",
    "NoUsableSources",
    "PARITY_TEMPLATE_VERSION",
    "ResearchParity",
    "SeekDriver",
    "SeekOutcome",
    "SimpleTenant",
    "SourceFactory",
    "Tenant",
    "UpstreamUnavailable",
    "run_loop",
    "source_names",
    "trained_components",
]

logger = logging.getLogger(__name__)

TRAINED_ARM = "inquirer_trained"
ANSWERER_ROLE = "answerer"
ATTRIBUTOR_ROLE = "attributor"  # answerer_mode "attributed": bounded like the answer
SOURCE_OPEN_TIMEOUT_S = 10.0
MIN_OPEN_TIMEOUT_S = 0.5
# a limit of the request that ended the questions -> how the dossier's `not_done` names it
LIMIT_CAUSES: dict[str, str] = {
    "cost": "max_cost_usd was reached",
    "max_tool_calls": "max_tool_calls was reached",
    "max_questions": "max_questions was reached",
}
# the policy's STOP on a reply it cannot read: the Questioner did not choose to end the search
MALFORMED_CAUSE = "the questioner's reply was not a valid action"
_ROLE_NAMES = {"inquirer": "questioner"}  # ledger actor -> the API's role name
_NAME_CHARS = re.compile(r"[^A-Za-z0-9:_.-]")
PARITY_TEMPLATE_VERSION = "research-view"


@dataclass(frozen=True, slots=True)
class ResearchParity:
    """Gate-1 parity mode (module docstring). For `scripts/seek/gate.py` only."""

    view: TaskView  # the research suite's own view, used verbatim
    units_of: UnitsOf  # tool result -> the research EvidenceUnits it carries, unchanged
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.view, TaskView):
            raise TypeError("ResearchParity.view must be a pinq TaskView (pinq.view.make_view)")
        if not callable(self.units_of):
            raise TypeError("ResearchParity.units_of must be callable")


class UpstreamUnavailable(RuntimeError):
    """An LLM role failed before the first question (the API's 503 upstream_unavailable).

    Carries the stage (questioner, drafter, router, answerer) and the exception class ONLY:
    upstream messages can carry URLs and credentials. The traceback is logged, redacted, at
    DEBUG.
    """

    def __init__(self, stage: str, exc_class: str) -> None:
        super().__init__(f"upstream unavailable: the {stage} failed ({exc_class})")
        self.stage = stage
        self.exc_class = exc_class


# Read by an agent as often as by a developer: it says nothing was searched (a model given the
# bare refusal told its user the documents hold no answer) and what the operator runs.
NO_DEFAULT_SOURCE = (
    "the request names no sources and the tenant has no default. Nothing was searched: this is a "
    "configuration error and says nothing about the documents. Name `sources` in the request, or "
    "(operator) run: pinq-seek collections default --tenant <id> --name <collection>"
)


class NoUsableSources(RuntimeError):
    """No source yielded a usable tool (the API's 422). `warnings` says why, per source."""

    def __init__(self, message: str, warnings: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.warnings = tuple(warnings)


class Tenant(Protocol):
    """What the driver needs of a tenant (TenantRegistry entries satisfy it)."""

    @property
    def id(self) -> str: ...  # a models.COLLECTION_PATTERN name: hosted collections live under it

    @property
    def default_sources(self) -> Sequence[SourceSpec]: ...

    @property
    def max_cost_usd(self) -> float | None: ...


@dataclass(frozen=True, slots=True)
class SimpleTenant:
    id: str
    default_sources: tuple[SourceSpec, ...] = ()
    max_cost_usd: float | None = None


# --------------------------------------------------------------------------- sources


@dataclass(frozen=True, slots=True)
class BuiltSource:
    source: Source
    # What the source serves, for corpus_hash: a collection version or a URL. Never a header.
    identity: str


class SourceFactory(Protocol):
    def build(
        self, spec: SourceSpec, *, name: str, tenant: Tenant, open_timeout_s: float
    ) -> BuiltSource:
        """A built (not yet opened) source; SourceError when it cannot be built at all."""
        ...


class DefaultSourceFactory:
    """Builds Hosted/Http/Mcp sources over process-wide singletons, injected once.

    `from_settings` builds the singletons: the CollectionRegistry (its LRU is shared by all
    requests), the EgressPolicy (boot-time DNS resolver check) and the MCP session slots.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        registry: CollectionRegistry,
        egress: UrlChecker,
        mcp_slots: Any,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.egress = egress
        self.mcp_slots = mcp_slots

    @classmethod
    def from_settings(cls, settings: Settings) -> DefaultSourceFactory:
        return cls(
            settings,
            registry=CollectionRegistry(
                settings.collections_dir,
                unit_chars=settings.unit_chars,
                cache_bytes=settings.hosted_cache_bytes,
                max_collection_bytes=settings.hosted_max_collection_bytes,
                embedders=embedder_pool(settings),
            ),
            egress=EgressPolicy.from_settings(settings),
            mcp_slots=session_slots(
                settings.max_mcp_sessions, settings.max_mcp_sessions_per_tenant
            ),
        )

    def build(
        self, spec: SourceSpec, *, name: str, tenant: Tenant, open_timeout_s: float
    ) -> BuiltSource:
        cap = self.settings.max_tool_output_bytes
        if isinstance(spec, HostedSourceSpec):
            # a cold index builds in the background: never past the open timeout here
            coll = self.registry.get(tenant.id, spec.collection, timeout_s=open_timeout_s)
            # hosted:<tenant>/<collection>@<docs sha256>, plus the mode and embedder of a
            # hybrid collection only (HostedCollection.identity)
            return BuiltSource(HostedSource(name, coll), coll.identity)
        if isinstance(spec, HttpSourceSpec):
            src = HttpSearchSource(
                name,
                str(spec.url),
                spec.headers,
                egress=self.egress,
                max_output_bytes=cap,
                open_timeout_s=open_timeout_s,
            )
            return BuiltSource(src, f"http:{spec.url}")
        if isinstance(spec, McpSourceSpec):
            src = McpSource(
                name,
                str(spec.url),
                spec.headers,
                spec.tools,
                egress=self.egress,
                max_output_bytes=cap,
                open_timeout_s=open_timeout_s,
                session_slots=self.mcp_slots,
                tenant=tenant.id,
            )
            return BuiltSource(src, f"mcp:{spec.url}")
        raise TypeError(f"unknown source spec {type(spec).__name__}")  # pragma: no cover


def _default_name(spec: SourceSpec) -> str:
    if isinstance(spec, HostedSourceSpec):
        return f"hosted:{spec.collection}"
    host = urlsplit(str(spec.url)).hostname or "source"
    return f"{spec.type}:{_NAME_CHARS.sub('_', host.lower())}"[:58]


def source_names(specs: Sequence[SourceSpec]) -> list[str]:
    """Each spec's name: its own, else `<type>:<collection|host>`, suffixed -2, -3, ...
    until unique (explicit names are unique by validation and are never renamed)."""
    used = {s.name for s in specs if s.name is not None}
    out: list[str] = []
    for spec in specs:
        if spec.name is not None:
            out.append(spec.name)
            continue
        base = _default_name(spec)
        name, i = base, 2
        while name in used:
            name, i = f"{base}-{i}", i + 1
        used.add(name)
        out.append(name)
    return out


@dataclass
class _Opened:
    sources: dict[str, Source] = field(default_factory=dict)
    tools: list[ToolSpec] = field(default_factory=list)
    identities: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    open_ms: int = 0


def _close_all(built: Sequence[BuiltSource]) -> None:
    def close(b: BuiltSource) -> None:
        try:
            b.source.close()
        except Exception as e:
            logger.warning("closing source %s raised %s", b.source.name, type(e).__name__)

    if not built:
        return
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(built), thread_name_prefix="seek-close"
    ) as pool:
        list(pool.map(close, built))


# --------------------------------------------------------------------------- components


def trained_components(llm: LLM, recorder: Recorder, unit_chars: int) -> Components:
    """The `inquirer_trained` arm's Questioner, Drafter and Answerer, as the paper built them."""
    return build(ARMS[TRAINED_ARM], llm=llm, recorder=recorder, unit_chars=unit_chars)


@dataclass(frozen=True)
class SeekOutcome:
    """Everything a run produced, for the run store.

    `trajectory` is the research-format trajectory `run_loop` returned; for a run whose
    source opening used the time to ask it is an empty one (no turns, no answer). It is
    never None: a failure before the first question raises instead. `stop_cause` is the
    service's stop reason (the trajectory's own `stop_reason` is the loop's). `cut` is true
    when a call was cut by its deadline or failed and a seam substituted a fallback (an
    empty drafter reply, the previous draft, an empty answer): such a trajectory is not
    exchangeable with an uncut run and scoring must treat it as truncated. `error` is the
    exception class of the failure that degraded the run.
    """

    response: SeekResponse
    trajectory: Trajectory
    view: TaskView
    template_version: str
    prompt_hashes: dict[str, str]
    stop_cause: StopCause
    cut: bool = False
    error: str = ""
    draft_fallbacks: frozenset[str] = frozenset()  # EventDrafter.fallback_subsets
    resolve_cuts: frozenset[int] = frozenset()  # EventDrafter.resolve_cuts (question index)
    # The evidence the run gathered, whether or not the caller asked for it (stored with the
    # run: GET /v1/runs/{id} returns it even when want.include_evidence was false).
    evidence_full: tuple[EvidenceOut, ...] = ()
    busy_refusals: int = 0  # tool calls refused by the shared call pool (metrics)
    citations_dropped: int = 0  # cited ids not in the evidence + unresolved markers (+ junk)
    malformed: int = 0  # the questioner's replies that were not a valid action
    # A gateway Questioner's re-asks after a malformed reply (questioner.py), and its
    # request policy {json_mode, reask, effort}
    questioner_reasks: int = 0
    questioner_reasks_skipped: int = 0  # not sent: less than one turn's estimate left
    questioner: Mapping[str, Any] = field(default_factory=dict)
    # Repeated questions the loop EXECUTED (turns whose question was asked earlier in the
    # run; `executed_repeats`), within settings.repeat_allowance per question
    repeats_executed: int = 0
    # The answer (finalized text) opens with text about the evidence ("The evidence ...";
    # citations.opens_with_meta), and of those the ones that are not a hedge
    # (citations.meta_opening_unhedged). Counted, never rewritten.
    meta_opening: bool = False
    meta_opening_unhedged: bool = False
    # The configuration that shaped the run, for the stored record
    repeat_allowance: int = 0
    reasoning_effort: Mapping[str, str] = field(default_factory=dict)
    answer_template: str = ""  # the citing answerer's template name (answerer.TEMPLATES)
    # the answerer mode the run ran: want.format, else the server's answerer_mode
    answer_format: str = ""
    profile: str = ""  # settings.profile: the defaults every role was configured from
    # settings.profile_overrides(): what ran differently from the profile's defaults
    profile_overrides: Mapping[str, str] = field(default_factory=dict)
    # settings.model_extra_body: the fields that every request to a model carried
    model_extra_body: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # answerer_mode "attributed": `AttributionResult.record()` of the answer (coverages,
    # claim states, re-ask counts, frozen_text, claims) plus its `settings`; {} in the
    # other modes or when no answer was written
    attribution: Mapping[str, Any] = field(default_factory=dict)
    citation_repaired: bool = False  # the citing answerer needed its repair call
    # answerer_mode "brief": `BriefResult` as a record (status, counts, answer_dropped, repair,
    # chosen, truncated_reply, warnings; no finding text); {} in the other modes
    brief: Mapping[str, Any] = field(default_factory=dict)
    # Context grounding: {enabled, max_asks, version, asks} (asks: the grounding questions
    # resolved; they are the trajectory's first `asks` turns)
    grounding: Mapping[str, Any] = field(default_factory=dict)
    cut_calls: tuple[CutCall, ...] = ()  # model calls sent and then cut (deadline.CutCall)
    abandoned_inflight: int = 0  # process-wide abandoned calls still running, at the end
    # Process-wide, since start: late replies of abandoned calls, dropped from every ledger,
    # and their cost (known once they replied). Snapshots at the end of this run (metrics).
    late_dropped_total: int = 0
    late_usd_total: float = 0.0
    # want.anticipate on|control: `AnticipationResult.record()` (anticipate.py); {} when off
    anticipation: Mapping[str, Any] = field(default_factory=dict)
    # want.linked on: `LinkedResult.record()` (linked.py); {} when off
    linked: Mapping[str, Any] = field(default_factory=dict)
    # want.format "dossier": `DossierResult.record()` (dossier.py); {} in every other format
    dossier: Mapping[str, Any] = field(default_factory=dict)
    # the phase's own model calls (the ledger rows it added): they run after the trajectory
    # is built, so `trajectory.calls` never holds them; () when the phase is off or made none
    phase_calls: tuple[CallTelemetry, ...] = ()

    def persistence_record(self) -> dict[str, Any]:
        """The JSON record a RunStore persists: the response, the run identity and the
        trajectory, with the service's truth stamped on it (pinq types are not modified):

        - `seek_stop_cause`, `seek_cut`, `seek_error`, `seek_cut_calls` (the model calls
          cut by the deadline, `deadline.CutCall`) and `seek_repeats_executed` (repeated
          questions the loop executed), `seek_meta_opening` / `seek_meta_opening_unhedged`
          (the answer opens with text about the evidence / and is not a hedge:
          `citations`), `seek_repeat_allowance`, `seek_reasoning_effort` (per gateway
          role), `seek_answer_template` (the citing template's name), `seek_answer_format`
          (the answerer mode the run ran: want.format, else the server's), `seek_profile`
          (`settings.profile`) and `seek_profile_overrides` (what differed from it) at the
          top level, and `seek_model_extra_body` (`settings.model_extra_body`) when it is set;
        - `trajectory.stop_reason` is run_loop's for "done" and "max_questions", and "error"
          for every stop the service forced (deadline, cost, repeat_guard, max_tool_calls,
          degraded), including the empty trajectory of a run that never got to ask (stop
          cause "deadline"): the loop recorded those as its own "policy_stop", which they
          were not. A Questioner STOP on turn 0 stays "policy_stop";
        - a turn (or the final draft) carrying a fallback draft of other evidence has its
          draft blanked and is marked `seek_draft_fallback` (`seek_final_draft_fallback`);
          a turn whose drafter reply was not produced (its resolve was cut, failed or
          skipped after a cut) is marked `seek_resolve_cut` (its `response_text` is "");
        - the context grounding turns (the first `seek_grounding.asks` turns) are marked
          `seek_grounding`;
        - `response` is `stored_response()`: the full evidence even when the caller asked
          for none (`want.include_evidence = false`), so a stored run is complete;
        - `seek_linked` (the linked phase's record: counts, ids, statuses and its trail, no quote
          text) only when the run asked for it; it makes no model call, so there is no
          `seek_phase_calls` for it;
        - `seek_anticipation` (the also_needed phase's record) and `seek_phase_calls` (the
          ledger rows of its model calls, `[]` when it made none) only when the run asked for
          it, so a run without it has the record it had before the phase existed. The phase
          runs after the trajectory is built, so `trajectory.calls` never holds its calls and
          stays the research trajectory; the run's whole bill is `trajectory.calls` plus
          `seek_phase_calls`, and equals the response's `usage.cost_usd`;
        - `seek_dossier` (the dossier format's own steps) and `seek_phase_calls` (the ledger rows
          of its planner and assessor calls) only for a run of that format. Its lookups and
          follow-up searches are in the response's trail and evidence, not in the trajectory,
          which stays the Questioner's.

        The record holds the caller's context and the evidence text: store it per tenant and
        never log it.
        """
        traj = _plain(dataclasses.asdict(self.trajectory))
        if self.stop_cause not in ("done", "max_questions"):
            traj["stop_reason"] = "error"
        for i, (turn, record) in enumerate(zip(self.trajectory.turns, traj["turns"], strict=True)):
            if turn.subset_hash_after in self.draft_fallbacks:
                record.update(draft_sha="", draft_text="", seek_draft_fallback=True)
            if i in self.resolve_cuts:
                record["seek_resolve_cut"] = True
            if i < int(self.grounding.get("asks", 0)):
                record["seek_grounding"] = True
        if self.draft_fallbacks and self.trajectory.evidence.subset_hash in self.draft_fallbacks:
            traj["final_draft"] = None
            traj["seek_final_draft_fallback"] = True
        record = {
            "run_id": self.response.run_id,
            "seek_stop_cause": self.stop_cause,
            "seek_cut": self.cut,
            "seek_error": self.error,
            "seek_cut_calls": [dataclasses.asdict(c) for c in self.cut_calls],
            "seek_repeats_executed": self.repeats_executed,
            "seek_meta_opening": self.meta_opening,
            "seek_meta_opening_unhedged": self.meta_opening_unhedged,
            "seek_repeat_allowance": self.repeat_allowance,
            "seek_reasoning_effort": dict(self.reasoning_effort),
            "seek_answer_template": self.answer_template,
            "seek_answer_format": self.answer_format,
            "seek_profile": self.profile,
            "seek_profile_overrides": dict(self.profile_overrides),
            "seek_questioner_reasks": self.questioner_reasks,
            "seek_questioner_reasks_skipped": self.questioner_reasks_skipped,
            "seek_questioner": dict(self.questioner),
            "seek_attribution": dict(self.attribution),
            "seek_brief": dict(self.brief),
            "seek_grounding": dict(self.grounding),
            "template_version": self.template_version,
            "prompt_hashes": dict(self.prompt_hashes),
            "trajectory": traj,
            "response": self.stored_response().model_dump(mode="json"),
        }
        if self.model_extra_body:
            record["seek_model_extra_body"] = _plain(self.model_extra_body)
        if self.anticipation:
            record["seek_anticipation"] = _plain(self.anticipation)
            record["seek_phase_calls"] = _plain([dataclasses.asdict(c) for c in self.phase_calls])
        if self.linked:
            record["seek_linked"] = _plain(self.linked)
        if self.dossier:
            record["seek_dossier"] = _plain(self.dossier)
            record["seek_phase_calls"] = _plain([dataclasses.asdict(c) for c in self.phase_calls])
        return record

    def stored_response(self) -> SeekResponse:
        """The response as stored: with the full evidence, so `evidence_omitted` is false."""
        if not self.response.evidence_omitted:
            return self.response
        return self.response.model_copy(
            update={"evidence": self.evidence_full, "evidence_omitted": False}
        )


def brief_result_record(last: BriefResult | None, out: BriefOut | None = None) -> dict[str, Any]:
    """The brief of a run as a JSON-safe record for the run store and the metrics: the
    computed status, the counts and outcomes, not the finding texts (those are in the
    response). Built for EVERY brief run: without an answer call (`last` None: cut,
    failed, no evidence) the counts are zero and `repair` is None."""
    status = out.status if out is not None else (last.status if last is not None else "not_found")
    rec: dict[str, Any] = {
        "status": status,
        "answer_dropped": "none",
        "basis": out.answer_basis if out is not None else (last.basis if last else None),
        "n_gathered": out.n_gathered if out is not None else (last.n_gathered if last else 0),
        "n_proposed": 0,
        "n_verified": 0,
        "n_rejected": 0,
        "n_duplicate": 0,
        "rejected": [],
        "repair": None,
        "chosen": None,
        "truncated_reply": False,
        "answer_cut": False,
        "warnings": [],
    }
    if last is not None:
        rec.update(
            answer_dropped=last.answer_dropped,
            n_proposed=last.n_proposed,
            n_verified=last.n_verified,
            n_rejected=last.n_rejected,
            n_duplicate=last.n_duplicate,
            rejected=[list(r) for r in last.rejected],
            repair=last.repair,
            chosen=last.chosen,
            truncated_reply=last.truncated_reply,
            answer_cut=last.answer_cut,
            warnings=list(last.warnings),
        )
    return rec


def executed_repeats(traj: Trajectory, *, grounding_turns: int = 0) -> int:
    """Asks the loop executed whose normalised question was asked earlier in the run (a turn
    is stamped only for an ask that was retrieved for). The first `grounding_turns` turns are
    the service's grounding asks: neither counted nor remembered (the policy's repeats are
    of its own questions)."""
    seen: set[str] = set()
    n = 0
    for turn in traj.turns[grounding_turns:]:
        if isinstance(turn.action, Ask):
            q = normalize_question(turn.action.text)
            n += q in seen
            seen.add(q)
    return n


def _plain(value: Any) -> Any:
    """JSON-ready: tuples and sets become lists, mappings dicts."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    return value


# --------------------------------------------------------------------------- the driver


class SeekDriver:
    def __init__(
        self,
        settings: Settings,
        *,
        source_factory: SourceFactory,
        llm_factory: LLMFactory,
        clock: Callable[[], float] = time.monotonic,
        limiter: CallLimiter | None = None,
        parity: ResearchParity | None = None,
    ) -> None:
        self._settings = settings
        self._parity = parity
        self._factory = source_factory
        self._llm_factory = llm_factory
        self._clock = clock
        # One per driver, and one driver per process: the tool-call pool every request shares.
        self.limiter = limiter or CallLimiter(MAX_INFLIGHT_CALLS, settings.max_inflight_per_tenant)
        # Likewise: model calls abandoned at their deadline and still running (deadline.py).
        # The setting allows for one live call per run; a dossier's sort has several at once.
        more = settings.pool_size * (sort_calls(settings) - 1)
        self.abandoned = AbandonedCalls(settings.llm_max_abandoned_calls + more)

    def run(
        self,
        req: SeekRequest,
        *,
        tenant: Tenant,
        run_id: str,
        sink: EventSink = lambda e: None,
    ) -> SeekResponse:
        """The SeekResponse of `execute`."""
        return self.execute(req, tenant=tenant, run_id=run_id, sink=sink).response

    # ----------------------------------------------------------------- sources

    def _open(
        self, specs: Sequence[SourceSpec], tenant: Tenant, cutoff: float, built: list[BuiltSource]
    ) -> _Opened:
        t0 = self._clock()
        out = _Opened()
        timeout = max(min(SOURCE_OPEN_TIMEOUT_S, cutoff - t0), MIN_OPEN_TIMEOUT_S)
        for spec, name in zip(specs, source_names(specs), strict=True):
            try:
                b = self._factory.build(spec, name=name, tenant=tenant, open_timeout_s=timeout)
            except SourceError as e:
                out.warnings.append(f"source {name} is unavailable: {e}")
                continue
            built.append(b)
        if not built:
            return out
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(built), thread_name_prefix="seek-open"
        ) as pool:
            futures = [pool.submit(b.source.open) for b in built]
        for b, fut in zip(built, futures, strict=True):
            name = b.source.name
            try:
                specs_ = fut.result()
            except SourceError as e:
                out.warnings.append(f"source {name} failed to open: {e}")
                continue
            except Exception as e:
                out.warnings.append(f"source {name} failed to open: {type(e).__name__}")
                continue
            out.sources[name] = b.source
            out.identities.append(b.identity)
            for t in specs_:
                if t.source != name:  # a source may only describe its own tools
                    out.warnings.append(f"source {name} listed a tool of {t.source}; ignored")
                    continue
                if not t.usable:
                    out.warnings.append(f"tool {t.source}/{t.name} refused: {t.refused_reason}")
                out.tools.append(t)
        out.open_ms = int((self._clock() - t0) * 1000)
        return out

    # ----------------------------------------------------------------- the run

    def execute(
        self,
        req: SeekRequest,
        *,
        tenant: Tenant,
        run_id: str,
        sink: EventSink = lambda e: None,
    ) -> SeekOutcome:
        settings = self._settings
        parity = self._parity
        seed = parity.seed if parity is not None else 0
        limits = req.limits.clamp(settings)  # LimitsError -> the caller
        # The answerer this request runs: want.format, else the server's answerer_mode
        # (FormatError -> the caller), and the brief's answer rule: want.brief_rule, else the
        # server's brief_answer_rule. Everything below reads `mode` and `answer_rule`, never
        # the settings.
        mode = req.want.answer_format(settings)
        answer_rule = req.want.answer_rule(settings)
        anticipate = req.want.anticipate_mode(settings)  # FormatError -> the caller
        linked = req.want.linked_mode(settings)  # likewise
        if not (limits.max_questions and limits.max_tool_calls and limits.deadline_ms):
            raise RuntimeError("Limits.clamp left a limit unset")  # clamp fills all three
        t_start = self._clock()
        deadline_at = t_start + limits.deadline_ms / 1000
        cutoff = deadline_at - settings.answer_reserve_s
        # When the questions stop: the cutoff, or earlier for the dossier format, whose own
        # searches and two model calls come after them.
        dossier_mode = mode == DOSSIER_FORMAT
        draft = req.draft_of(settings)  # FormatError -> the caller
        max_questions = limits.max_questions
        if dossier_mode:
            max_questions = min(max_questions, settings.dossier_questions())
        reserve = (
            settings.dossier_cutoff_reserve_s(limits.deadline_ms / 1000)
            if dossier_mode
            else settings.answer_reserve_s
        )
        questions_by = deadline_at - reserve
        dossier: DossierResult | None = None  # the first reading's, then the last
        over = False  # a draft that leaves nothing to look up (`asks_first`): no step follows

        judged = False  # every reading is done: what is left of the time is the last step's

        def lookups_by() -> float:
            """When the dossier's own searches, plan and sort stop, for the reading under way."""
            if judged:
                return deadline_at
            if draft is not None and draft.mode == "ask":  # no verdicts: two short calls follow
                return deadline_at - min(ask.AFTER_S, limits.deadline_ms / 2000)
            always = settings.dossier_questioner == "always" and max_questions > 0
            return deadline_at - settings.dossier_lookups_reserve_s(
                limits.deadline_ms / 1000, asked=always or dossier is not None
            )

        max_cost = limits.max_cost_usd if limits.max_cost_usd is not None else tenant.max_cost_usd
        sink = safe_sink(sink)

        specs = tuple(req.sources or tenant.default_sources)
        if not specs:
            raise NoUsableSources(NO_DEFAULT_SOURCE)
        sink(Event("started", {"run_id": run_id}))
        built: list[BuiltSource] = []
        try:
            opened = self._open(specs, tenant, cutoff, built)
            usable = [t for t in opened.tools if t.usable]
            routable = settings.router_calls > 0 and any(t.kind == "generic" for t in usable)
            if not any(t.kind == "search" for t in usable) and not routable:
                raise NoUsableSources("no source offered a usable tool", opened.warnings)

            # Only a SEARCH tool can resolve a grounding ask (it is never routed): without
            # one it would be a charged question over no evidence, so none is issued.
            grounding = (
                grounding_asks(req.context, settings.context_grounding_max_asks)
                if settings.context_grounding
                and max_questions
                and any(t.kind == "search" for t in usable)
                else ()
            )
            ledger = BudgetLedger(cap=max_questions + len(grounding))
            # A caller's max_tool_calls is a hard limit on source load and binds the
            # grounding asks too; the default (2 per question) counts them as questions.
            tool_budget = (
                limits.max_tool_calls
                if req.limits.max_tool_calls is not None
                else min(2 * (max_questions + len(grounding)), MAX_TOOL_CALLS)
            )
            health = RunHealth()
            # overlap_drafter: a speculative draft's rows are held, then committed by the
            # EventDrafter on this thread (events.StagedLedger); off, the clients see the gate
            # over the ledger exactly as before the setting existed.
            overlap = settings.overlap_drafter
            gated = GatedLedger(
                StagedLedger(ledger) if overlap else ledger, abandoned=self.abandoned
            )
            inner_llm = self._llm_factory(gated)  # type: ignore[arg-type]
            llm = DeadlineLLM(
                # The clients record through the gate: an abandoned call's late telemetry
                # never reaches the run's ledger (deadline.GatedLedger).
                inner_llm,
                clock=self._clock,
                limit_for=self._limits(deadline_at=deadline_at, questions_by=questions_by),
                health=health,
                abandoned=self.abandoned,
            )
            # A GATEWAY Questioner gets JSON mode and one re-ask on a malformed reply
            # (questioner.py); the self-hosted one is called exactly as trained. The wrapper
            # acts on role "inquirer" only, outside DeadlineLLM (each call bounded on its own).
            comps_llm: Any = llm
            if settings.questioner_json or settings.questioner_reasks_enabled:
                comps_llm = GatewayQuestionerLLM(
                    llm,
                    ledger,
                    json_mode=settings.questioner_json,
                    reask=settings.questioner_reasks_enabled,
                    # a re-ask is sent only with more than one turn's estimate left
                    time_left=lambda: llm.time_left(QUESTIONER_ROLE),
                    estimate=lambda: inquirer.turn_estimate,
                )
            comps = trained_components(comps_llm, ledger, settings.unit_chars)
            inner_answerer: Any = comps.answerer  # frozen mode: the paper's, unchanged
            if mode == "citing":
                inner_answerer = CitingAnswerer(
                    llm,
                    answer_style=req.want.answer_style,
                    max_words=req.want.max_words,
                    unit_chars=settings.unit_chars,
                    nonce_secret=settings.answer_nonce_secret.get_secret_value(),
                    time_left=lambda: llm.time_left(ANSWERER_ROLE),
                    clock=self._clock,
                    repair_min_s=settings.answer_repair_min_s,
                    template=settings.answer_template,
                )
            elif mode == "attributed":
                # The attribution call is bounded like the answer (deadline + grace) but
                # reports to a health of its own: its cut or failure leaves the frozen answer
                # uncited (AttributingAnswerer) and never marks the run cut or degraded. Its
                # cut calls are accounted with the run's (one list).
                attr_llm = DeadlineLLM(
                    inner_llm,
                    clock=self._clock,
                    limit_for=self._limits(deadline_at=deadline_at),
                    health=RunHealth(),
                    abandoned=self.abandoned,
                )
                attr_llm.cut_calls = llm.cut_calls
                # The one re-ask (unresolved claims only) is sent only with more than
                # max(the first attribution call, one turn's estimate) left before the
                # attributor's limit, as the gateway Questioner's re-ask is bounded.
                inner_answerer = AttributingAnswerer(
                    comps.answerer,
                    attr_llm,
                    nonce_secret=settings.answer_nonce_secret.get_secret_value(),
                    unit_chars=settings.unit_chars,
                    reask=settings.attribution_reask,
                    json_mode=settings.attribution_json,
                    time_left=lambda: attr_llm.time_left(ATTRIBUTOR_ROLE),
                    estimate=lambda: inquirer.turn_estimate,
                    clock=self._clock,
                )
            elif mode == "brief":
                # The repair call is bounded like the answer but reports to a health of its
                # own: its cut or failure keeps the first reply and never marks the run cut or
                # degraded (as the attribution call above). The FIRST call is the run's
                # answer call, on `llm` with today's health semantics.
                repair_llm = DeadlineLLM(
                    inner_llm,
                    clock=self._clock,
                    limit_for=self._limits(deadline_at=deadline_at),
                    health=RunHealth(),
                    abandoned=self.abandoned,
                )
                repair_llm.cut_calls = llm.cut_calls
                inner_answerer = BriefAnswerer(
                    llm,
                    repair_llm=repair_llm,
                    max_words=req.want.max_words,
                    unit_chars=settings.unit_chars,
                    nonce_secret=settings.answer_nonce_secret.get_secret_value(),
                    json_mode=settings.brief_json,
                    time_left=lambda: llm.time_left(ANSWERER_ROLE),
                    clock=self._clock,
                    repair_min_s=settings.answer_repair_min_s,
                    answer_rule=answer_rule,
                )
            elif mode in (EVIDENCE_FORMAT, DOSSIER_FORMAT):
                # No answer step in the loop: no model call, no ledger row, no answer prompt
                # (NoAnswerer). The dossier's answer comes from its assessor, after the loop.
                inner_answerer = NoAnswerer()
            router = (
                ToolRouter(llm, max_calls=settings.router_calls, seed=seed) if routable else None
            )
            corpus_hash = hashlib.sha256(
                "\n".join(sorted(opened.identities)).encode("utf-8")
            ).hexdigest()[:16]
            resolver = Resolver(
                opened.tools,
                opened.sources,
                router=router,
                need=req.need,
                context=req.context,
                max_tool_calls=tool_budget,
                call_timeout_s=settings.call_timeout_s,
                unit_chars=settings.unit_chars,
                sink=sink,
                recorder=ledger,
                corpus_hash=corpus_hash,
                clock=self._clock,
                deadline_at=cutoff,
                lookups_by=lookups_by if dossier_mode else None,
                limiter=self.limiter,
                tenant=tenant.id,
                health=health,
                units_of=parity.units_of if parity is not None else None,
                is_grounding=lambda: inquirer.last_grounding,
            )
            if parity is not None:
                view, template_version = parity.view, PARITY_TEMPLATE_VERSION
            else:
                view, template_version = compiler.compile(
                    req,
                    settings=settings,
                    run_id=run_id,
                    corpus_id=resolver.corpus_id,
                    corpus_hash=resolver.corpus_hash,
                )
            inquirer = GuardedInquirer(
                comps.inquirer,
                clock=self._clock,
                deadline_at=deadline_at,
                answer_reserve_s=reserve,
                cost_probe=lambda: ledger.spent.get("usd", 0.0),
                max_cost_usd=max_cost,
                tool_budget_exhausted=lambda: resolver.tool_budget_exhausted,
                turn_estimate_s=settings.turn_estimate_s,
                health=health,
                repeat_allowance=settings.repeat_allowance,
                grounding=grounding,
            )
            drafter = EventDrafter(
                comps.drafter,
                sink,
                question_index=lambda: len(resolver.trail) - 1,
                health=health,
                # only the plain Drafter: its resolve returns the evidence it was given, so the
                # draft sent with it is the one the loop asks for next (events, "Overlap")
                overlap=overlap and type(comps.drafter) is LLMDrafter,
            )
            answerer = GuardedAnswerer(inner_answerer, health, asked=lambda: bool(resolver.trail))
            hashes = dict(prompt_hashes_of(comps.inquirer, comps.drafter, inner_answerer))
            if parity is None:  # parity runs render the research view, not this template
                hashes["seek_instructions"] = compiler.TEMPLATE_SHA
            if isinstance(inner_answerer, (CitingAnswerer, AttributingAnswerer, BriefAnswerer)):
                hashes["nonce_scheme"] = NONCE_SCHEME
            if router is not None:
                hashes["seek_router"] = hashlib.sha256(ROUTER_TEMPLATE.encode()).hexdigest()
            if anticipate != "off":
                hashes[ANTICIPATE_TEMPLATE.name] = ANTICIPATE_TEMPLATE.sha
                hashes[READ_TEMPLATE.name] = READ_TEMPLATE.sha
            own_budget = req.limits.max_tool_calls is None  # else the caller's bounds every call

            def spent() -> bool:
                return max_cost is not None and ledger.spent.get("usd", 0.0) >= max_cost

            if dossier_mode:
                hashes |= {t.name: t.sha for t in templates_of(settings, draft)}

                def look_up() -> None:
                    first = opening(
                        req.need, req.context, settings, applies=resolver.n_applies_tools > 0
                    )
                    if own_budget:
                        resolver.extend_calls(resolver.calls_of(first))
                    resolver.lookups(first)

                draft_first = draft is not None and draft.asks_first
                if not draft_first:
                    look_up()
                dossier_run = self._dossier_run(
                    req=req,
                    resolver=resolver,
                    inner_llm=inner_llm,
                    cut_calls=llm.cut_calls,
                    deadline_at=deadline_at,
                    questions_by=questions_by,
                    lookups_by=lookups_by,
                    seed=seed,
                    extend=own_budget,
                    spent=spent,
                )
                if draft_first and draft is not None:
                    dossier = dossier_run.nothing_to_ask(draft)
                    over = dossier is not None
                    if not over:
                        look_up()
                # Read before asking: a request that these passages settle needs no question.
                if not over and (max_questions == 0 or settings.dossier_questioner != "always"):
                    dossier = dossier_run.judge()
            n_first, n_first_units = ledger.n_calls, len(resolver.units)
            asks = max_questions > 0 and not (dossier is not None and dossier.block.settled)
            asks = asks and not over
            if asks and dossier is not None and settings.dossier_questioner == "directed":
                # else only the person can say what is open: no document is asked for it. An earlier
                # call's answer counts as none: the last one had none.
                no_answer = not dossier.answer or dossier.stands
                asks = bool(dossier.block.missing or no_answer or dossier_run.failed)

            notes: list[str] = []
            # The dossier format only: no question allowed or needed, or the first reading used up
            # what the request may spend. The loop would pay for a draft before it saw that.
            used_up: StopCause | None = None
            if asks and dossier is not None:
                if spent():
                    used_up = "cost"
                elif resolver.tool_budget_exhausted:
                    used_up = "max_tool_calls"
            if not asks or used_up is not None:
                stop: StopCause = used_up or "done"
                traj = Trajectory(
                    view=view,
                    turns=(),
                    evidence=Evidence(),
                    outcome=Outcome(answer=None),
                    usage=ledger.usage,
                    stop_reason="policy_stop",
                )
            elif (
                self._clock() + (0.0 if dossier is None else settings.turn_estimate_s)
                >= questions_by
            ):
                # Opening the sources used the time to ask: no question, no LLM call. After a
                # dossier's first reading, the guard's own rule for a first question
                # (`GuardedInquirer`): the loop would ask none, and still wait for a final draft
                # that this format does not read.
                stop = "deadline"
                traj = Trajectory(
                    view=view,
                    turns=(),
                    evidence=Evidence(),
                    outcome=Outcome(answer=None),
                    usage=ledger.usage,
                    stop_reason="error",  # the loop never ran: not a policy stop
                )
                if dossier is None:
                    notes.append(
                        "opening the sources used the time to ask (deadline - answer_reserve_s); "
                        "no question was asked and no answer was written"
                    )
            else:
                try:
                    traj = run_loop(
                        view=view,
                        inquirer=inquirer,
                        retriever=resolver,
                        drafter=drafter,
                        answerer=answerer,
                        ledger=ledger,
                        max_turns=max_questions + len(grounding) + 1,
                        k=settings.k,
                        seed=seed,
                    )
                except Exception as e:
                    if not resolver.trail:  # before the first question
                        if health.failed_role is None:
                            raise  # not an upstream failure: a bug, re-raised as is
                        stage = _ROLE_NAMES.get(health.failed_role, health.failed_role)
                        logger.debug(
                            "run %s: %s failed before the first question:\n%s",
                            run_id,
                            stage,
                            format_exception(e),
                        )
                        raise UpstreamUnavailable(stage, type(e).__name__) from None
                    # The seams absorb failures after the first question, so this is a bug
                    # in a wrapper: still degraded, with the evidence so far and an answer.
                    health.fail("loop", e)
                    drafter.settle(ledger)  # a speculative draft's rows (overlap_drafter only)
                    evidence = Evidence.of(list(resolver.units.values()))
                    traj = Trajectory(
                        view=view,
                        turns=(),
                        evidence=evidence,
                        outcome=Outcome(
                            answer=answerer.answer(
                                view, evidence, drafter.last_draft, seed=seed, ledger=ledger
                            )
                        ),
                        usage=ledger.usage,
                        stop_reason="error",
                        calls=tuple(ledger.calls),
                    )
                stop = self._stop_reason(inquirer, health, traj, notes)
                if stop != "degraded" and resolver.all_refused:
                    stop = "degraded"
                    notes.append(
                        "degraded: every tool call was refused because the service was busy; "
                        "no source was consulted"
                    )

            answer = traj.outcome.answer
            # A brief answer call that RETURNED is a produced answer even when its answer is
            # null (the brief chose "no answer": a deliberate result, not a missing one);
            # never inferred from the text. No evidence means no call was made.
            brief_called = (
                isinstance(inner_answerer, BriefAnswerer)
                and answerer.produced
                and inner_answerer.last is not None
                and inner_answerer.last.n_gathered > 0
            )
            produced = brief_called or (answer is not None and bool(answer.text.strip()))
            if health.failure is not None:
                role, cls = health.failure
                logger.warning("run %s degraded: %s failed with %s", run_id, role, cls)
                notes.append(
                    f"degraded: the {_ROLE_NAMES.get(role, role)} failed ({cls}); "
                    + (
                        "no answer is written in this format, the evidence gathered so far is "
                        "returned"
                        if mode == EVIDENCE_FORMAT
                        else "the result is from the evidence gathered so far"
                        if dossier_mode
                        else "the answer is from the evidence gathered so far"
                        if produced
                        else "the answer was not written, the evidence gathered so far is returned"
                    )
                )
            elif health.cut_role == ANSWERER_ROLE and not produced:
                notes.append(
                    "the answer was not written within the deadline (deadline + "
                    "answer_grace_s); the evidence gathered so far is returned"
                )
            elif health.cut_role is not None and health.cut_role != ANSWERER_ROLE:
                notes.append(
                    f"the {_ROLE_NAMES.get(health.cut_role, health.cut_role)} call was cut by "
                    "the deadline; "
                    + (
                        "the evidence gathered so far is returned"
                        if mode == EVIDENCE_FORMAT
                        else "the answer is from the evidence gathered so far"
                    )
                )

            uids = traj.evidence.uids
            # In the trajectory's canonical order: the order the citing answerer numbers the
            # evidence in, so evidence[k-1] is the item the answer calls E<k>.
            units = list(traj.evidence.units)
            citation_map: tuple[tuple[str, str], ...] = ()
            attribution: dict[str, Any] = {}
            claims: tuple[ClaimOut, ...] = ()
            text, cited = "", []
            dropped = 0
            repaired = False
            if answer is not None and produced:
                text, cited, cw = finalize(answer, set(uids), max_words=req.want.max_words)
                notes += cw
                dropped = len(set(answer.cited_unit_ids) - set(uids))
                if isinstance(inner_answerer, CitingAnswerer):
                    if answerer.produced and inner_answerer.last is not None:
                        citation_map = tuple(
                            (m, uid) for m, uid in inner_answerer.last.citation_map if uid in cited
                        )
                        notes += inner_answerer.last.warnings
                        dropped += inner_answerer.last.dropped
                        repaired = inner_answerer.last.repaired
                elif isinstance(inner_answerer, AttributingAnswerer):
                    if answerer.produced and inner_answerer.last is not None:
                        att = inner_answerer.last
                        citation_map = tuple((m, u) for m, u in att.citation_map if u in cited)
                        notes += att.warnings
                        attribution = att.record() | {"settings": dict(att.settings)}
                        claims = tuple(
                            ClaimOut(
                                index=c.index,
                                text=c.text,
                                status=c.status,  # type: ignore[arg-type]
                                evidence_ids=tuple(u for u in c.evidence_ids if u in cited),
                                quote=c.quote,
                            )
                            for c in att.claims
                        )
                elif isinstance(inner_answerer, BriefAnswerer):
                    if brief_called and inner_answerer.last is not None:
                        notes += inner_answerer.last.warnings
                else:
                    notes.append("citations: evidence shown, not per-claim")
            n_loop_calls = ledger.n_calls
            if dossier_mode:
                if n_first:  # the first reading's calls are the format's, not the loop's
                    traj = dataclasses.replace(
                        traj,
                        calls=tuple(ledger.calls[n_first:]),
                        usage=ledger.usage_since(n_first),
                    )
                cause = LIMIT_CAUSES.get(stop) or self._search_cause(
                    stop, resolver=resolver, health=health
                )
                if cause is None and ledger.spent.get("malformed"):
                    cause = MALFORMED_CAUSE
                if dossier is None:
                    dossier = dossier_run.judge(search_cause=cause)
                elif asks:
                    dossier = self._read_again(
                        dossier_run,
                        dossier,
                        cause,
                        asked=bool(traj.turns),
                        found=len(resolver.units) > n_first_units,
                    )
                judged = True
                if req.want.include_evidence and not over:
                    dossier = dossier_run.with_how_to(dossier)
                if draft is not None and not over:
                    dossier = dossier_run.with_left_out(dossier, draft)
                # the whole pack: the Questioner's passages, the lookups' and the follow-up's
                units = list(resolver.units.values())
                notes += dossier.warnings
                text, citation_map = dossier.answer, dossier.citation_map
                cited = [uid for _, uid in citation_map]
            hedged = not text.strip() or is_hedged_service(text)
            hedged |= dossier is not None and dossier.stands
            brief_out: BriefOut | None = None
            brief_rec: dict[str, Any] = {}
            if isinstance(inner_answerer, BriefAnswerer):
                last = inner_answerer.last if brief_called else None
                if last is not None:
                    hedged = last.answer is None  # a null answer is the hedge; never a text test
                brief_out = self._brief_out(
                    last, units, stop=stop, resolver=resolver, settings=settings, health=health
                )
                brief_rec = brief_result_record(last, brief_out)
            unknown = [c for c in llm.cut_calls if not c.in_ledger]
            if unknown:
                notes.append(
                    f"{len(unknown)} model call(s) cut by the deadline before the provider "
                    "reported usage: their tokens and cost are unknown and not in cost_usd "
                    "(the provider may bill them); their wall time is in the latencies"
                )
            if ledger.spent.get("malformed"):
                notes.append(
                    "the questioner's reply was not a valid action (malformed); it stopped there"
                )
            warnings = opened.warnings + resolver.warnings() + notes

            # The run's own state, read before the also_needed phase (which resolves more
            # questions on the same Resolver and may cut a router call of the run's health).
            n_trail, run_tool_calls = resolver.trail_len, resolver.tool_calls
            cut, error = health.broken, health.failure[1] if health.failure else ""
            phase: AnticipationResult | None = None
            phase_ms = 0
            n_calls_before_phase = len(ledger.calls)
            if anticipate != "off":
                t_phase = self._clock()
                phase = self._anticipate(
                    anticipate,
                    req=req,
                    units=units,
                    answer_text=text if produced else None,
                    produced=produced,
                    stop=stop,
                    cut=cut,
                    resolver=resolver,
                    inner_llm=inner_llm,
                    cut_calls=llm.cut_calls,
                    deadline_at=deadline_at,
                    seed=seed,
                )
                phase_ms = int((self._clock() - t_phase) * 1000)
                warnings = warnings + list(phase.warnings)
            link_phase: LinkedResult | None = None
            if linked != "off":
                link_phase = self._linked(
                    units=units,
                    resolver=resolver,
                    deadline_at=deadline_at,
                    # what the caller is shown: the whole pack, except in the evidence format
                    seen=(
                        self._digest_uids(resolver, units, n_trail)
                        if mode == EVIDENCE_FORMAT
                        else None
                    ),
                )

            sink(Event("stopped", {"reason": stop}))
            response = self._response(
                run_id=run_id,
                req=req,
                resolver=resolver,
                n_trail=n_trail,
                run_tool_calls=run_tool_calls,
                phase=phase,
                phase_ms=phase_ms,
                anticipate=anticipate,
                linked=link_phase.block if link_phase is not None else None,
                units=units,
                text=text,
                cited=cited,
                citation_map=citation_map,
                hedged=hedged,
                stop=stop,
                ledger=ledger,
                warnings=warnings,
                open_ms=opened.open_ms,
                total_ms=int((self._clock() - t_start) * 1000),
                router_used=router is not None,
                cut_calls=llm.cut_calls,
                late_dropped=gated.dropped,
                attribution_coverage=attribution.get("coverage"),
                attribution_claim_coverage=attribution.get("claim_coverage"),
                attribution_claim_coverage_verified=attribution.get("claim_coverage_verified"),
                attribution_claim_supported_or_disclosed=attribution.get(
                    "claim_supported_or_disclosed"
                ),
                claims=claims,
                attributed=mode == "attributed",
                produced=produced if isinstance(inner_answerer, BriefAnswerer) else None,
                brief=brief_out,
                evidence_format=mode == EVIDENCE_FORMAT,
                search_cause=self._search_cause(stop, resolver=resolver, health=health),
                dossier=dossier,
            )
            sink(Event("answer", response.model_dump(mode="json")))
            return SeekOutcome(
                response=response,
                evidence_full=self._evidence(resolver, units, n_trail=n_trail),
                busy_refusals=resolver.busy_refusals,
                citations_dropped=dropped,
                malformed=int(ledger.spent.get("malformed", 0)),
                questioner_reasks=int(ledger.spent.get(REASKS, 0)),
                questioner_reasks_skipped=int(ledger.spent.get(REASKS_SKIPPED, 0)),
                questioner={
                    "json_mode": settings.questioner_json,
                    "reask": settings.questioner_reasks_enabled,
                    "effort": settings.questioner_effort,
                },
                repeats_executed=executed_repeats(traj, grounding_turns=inquirer.grounding_issued),
                grounding={
                    "enabled": settings.context_grounding,
                    "max_asks": settings.context_grounding_max_asks,
                    "version": GROUNDING_VERSION,
                    "asks": sum(1 for t in resolver.trail[:n_trail] if t.grounding),
                },
                attribution=attribution,
                meta_opening=opens_with_meta(text),
                meta_opening_unhedged=meta_opening_unhedged(text),
                repeat_allowance=settings.repeat_allowance,
                reasoning_effort={
                    role: effort
                    for role, effort in reasoning_efforts(settings).items()
                    if not (
                        mode in (EVIDENCE_FORMAT, DOSSIER_FORMAT) and role == ANSWERER_ROLE
                    )  # never ran
                }
                | (anticipate_efforts(settings) if anticipate != "off" else {})
                | (dossier_efforts(settings) if dossier_mode else {}),
                # as the gate records it: only the citing answerer renders a citing template
                answer_template=settings.answer_template if mode == "citing" else "n/a",
                answer_format=mode,
                citation_repaired=repaired,
                brief=brief_rec,
                profile=settings.profile,
                profile_overrides=settings.profile_overrides(),
                model_extra_body=settings.model_extra_body,
                trajectory=traj,
                view=view,
                template_version=template_version,
                prompt_hashes=hashes,
                stop_cause=stop,
                cut=cut,
                error=error,
                draft_fallbacks=frozenset(drafter.fallback_subsets),
                resolve_cuts=frozenset(drafter.resolve_cuts),
                cut_calls=tuple(llm.cut_calls),
                abandoned_inflight=self.abandoned.inflight,
                late_dropped_total=self.abandoned.late_dropped,
                late_usd_total=self.abandoned.late_usd,
                anticipation=phase.record() if phase is not None else {},
                phase_calls=(
                    tuple(ledger.calls[n_calls_before_phase:])
                    if phase is not None
                    else (*ledger.calls[:n_first], *ledger.calls[n_loop_calls:])
                    if dossier is not None
                    else ()
                ),
                linked=link_phase.record() if link_phase is not None else {},
                dossier=dossier.record() | {"passages_shown": response.dossier.passages_shown}
                if dossier is not None and response.dossier is not None
                else {},
            )
        finally:
            _close_all(built)

    @staticmethod
    def _read_again(
        run: DossierRun, first: DossierResult, cause: str | None, *, asked: bool, found: bool
    ) -> DossierResult:
        """The dossier after the Questioner's turn, which came because `first` did not settle the
        request: a second reading when it found something, else `first`, and `first` when the
        second fails. `cause`: why the questions ended early, None when it chose to stop."""
        what = (
            "the search did not finish"
            if asked
            else "no question was asked after the first reading"
        )
        since = [] if cause is None else [f"{what} ({cause})"]
        since += run.unfinished_questions()
        if not found:
            return first.but(*since) if since else first
        second = run.judge(search_cause=cause)
        if second.block.status == "ok" or first.block.status != "ok":
            return second
        return first.but(*since, run.not_read_again(first, second), after=second)

    def _dossier_run(
        self,
        *,
        req: SeekRequest,
        resolver: Resolver,
        inner_llm: Any,
        cut_calls: list[CutCall],
        deadline_at: float,
        questions_by: float,
        lookups_by: Callable[[], float],
        seed: int,
        extend: bool,
        spent: Callable[[], bool],
    ) -> DossierRun:
        """The dossier format's follow-up and verdicts for this request, on a DeadlineLLM of its own health: a
        failed or cut call of theirs is named in the block and never marks the run degraded. Its
        cut calls are the run's (one list)."""
        llm = DeadlineLLM(
            inner_llm,
            clock=self._clock,
            limit_for=leaving_time_for_the_backup(
                self._limits(
                    deadline_at=deadline_at, questions_by=questions_by, lookups_by=lookups_by
                ),
                self._settings,
                self._clock,
            ),
            health=RunHealth(),
            abandoned=self.abandoned,
        )
        llm.cut_calls = cut_calls
        return DossierRun(
            need=req.need,
            context=req.context,
            resolver=resolver,
            llm=llm,
            settings=self._settings,
            time_left=llm.time_left,
            clock=self._clock,
            seed=seed,
            extend=extend,
            spent=spent,
            max_words=req.want.max_words if "max_words" in req.want.model_fields_set else None,
        )

    def _digest_uids(
        self, resolver: Resolver, units: Sequence[EvidenceUnit], n_trail: int
    ) -> frozenset[str]:
        """The ids of the passages the `evidence` format returns for this run: the digest of the
        pack as `_response` computes it (same pack, the run's own trail, the operator's bound)."""
        evidence = self._evidence(resolver, units, n_trail=n_trail)
        trail = trail_out(resolver.trail[:n_trail])
        digest = digest_evidence(evidence, trail, self._settings.evidence_digest_chars)
        return frozenset(e.id for e in digest.items)

    def _linked(
        self,
        *,
        units: Sequence[EvidenceUnit],
        resolver: Resolver,
        deadline_at: float,
        seen: frozenset[str] | None = None,
    ) -> LinkedResult:
        """The linked phase: the time gate (under `linked_min_s` left before the deadline, the
        references are returned without a lookup and the note says so), then
        `linked.run_linked`, whose lookups stop at the guard cutoff. `units` is the run's whole
        pack (the scan); `seen` the passages the caller was shown, None for a format that shows
        the whole pack. A bug in it never fails the request: it is a `failed` block and a debug
        log."""
        settings = self._settings
        left = deadline_at - self._clock()
        search = left >= settings.linked_min_s
        why_not = (
            ""
            if search
            else f"{max(left, 0.0):.1f} s were left, under linked_min_s "
            f"({settings.linked_min_s:g} s)"
        )
        try:
            return run_linked(
                evidence=units,
                resolver=resolver,
                settings=settings,
                clock=self._clock,
                search_until=deadline_at - settings.answer_reserve_s,
                search=search,
                why_not=why_not,
                seen=seen,
            )
        except Exception as e:  # a bug: the opt-in phase never fails the request
            logger.debug("linked failed:\n%s", format_exception(e))
            return linked_failed(settings, f"linked failed ({type(e).__name__})")

    def _anticipate(
        self,
        anticipate: str,
        *,
        req: SeekRequest,
        units: Sequence[EvidenceUnit],
        answer_text: str | None,
        produced: bool,
        stop: StopCause,
        cut: bool,
        resolver: Resolver,
        inner_llm: Any,
        cut_calls: list[CutCall],
        deadline_at: float,
        seed: int,
    ) -> AnticipationResult:
        """The also_needed phase: the gate (no call when it is shut), then
        `anticipate.run_anticipation` on a DeadlineLLM of its own health, bounded by the
        deadline (`_limits`), whose cut calls are the run's."""
        settings = self._settings
        mode: Any = anticipate
        why = (
            "the run gathered no evidence"
            if not units
            else "the run wrote no answer"
            if not produced
            else "the run was degraded"
            if stop == "degraded"
            else "the run was cut by the deadline"
            if cut
            else ""
        )
        if why:
            return skipped(mode, "skipped_no_evidence", f"also_needed skipped: {why}")
        left = deadline_at - self._clock()
        if left < settings.anticipate_min_s:
            return skipped(
                mode,
                "skipped_deadline",
                f"also_needed skipped: {max(left, 0.0):.1f} s were left before the deadline, "
                f"under anticipate_min_s ({settings.anticipate_min_s:g} s)",
            )
        phase_llm = DeadlineLLM(
            inner_llm,
            clock=self._clock,
            limit_for=self._limits(deadline_at=deadline_at),
            health=RunHealth(),
            abandoned=self.abandoned,
        )
        phase_llm.cut_calls = cut_calls  # one list: the run's cut calls
        try:
            return self._run_anticipation(
                mode, req, units, answer_text, resolver, phase_llm, deadline_at, seed
            )
        except Exception as e:  # a bug: the opt-in phase never fails the request
            logger.debug("also_needed failed:\n%s", format_exception(e))
            return skipped(mode, "failed", f"also_needed failed ({type(e).__name__})")

    def _run_anticipation(
        self,
        mode: Any,
        req: SeekRequest,
        units: Sequence[EvidenceUnit],
        answer_text: str | None,
        resolver: Resolver,
        phase_llm: Any,
        deadline_at: float,
        seed: int,
    ) -> AnticipationResult:
        settings = self._settings
        return run_anticipation(
            mode=mode,
            need=req.need,
            context=req.context,
            answer_text=answer_text,
            evidence=units,
            asked=[t.question for t in resolver.trail],
            resolver=resolver,
            llm=phase_llm,
            settings=settings,
            k=settings.k,
            clock=self._clock,
            deadline_at=deadline_at,
            nonce_secret=settings.answer_nonce_secret.get_secret_value(),
            questions_max=settings.anticipate_questions,
            seed=seed,
        )

    def _limits(
        self,
        *,
        deadline_at: float,
        questions_by: float | None = None,
        lookups_by: Callable[[], float] | None = None,
    ) -> Callable[[str], float | None]:
        """Per-role time limits: the answerer (and the dossier's assessor) may run to deadline +
        answer_grace_s, the also_needed roles (after the answer) to the deadline, the dossier's
        planner and screener as long as its searches (`lookups_by`), every other role only to the guard cutoff
        (`questions_by`, by default deadline - answer_reserve_s)."""
        s = self._settings
        cutoff = deadline_at - s.answer_reserve_s if questions_by is None else questions_by
        answer_by = deadline_at + s.answer_grace_s

        def limit(role: str) -> float:
            if role in (ANSWERER_ROLE, ATTRIBUTOR_ROLE, REPAIR_ROLE):
                return answer_by
            if role in (ASSESSOR_ROLE, ASSESSOR_BACKUP_ROLE):
                return answer_by
            if lookups_by is not None and role in (
                PLANNER_ROLE,
                PLANNER_BACKUP_ROLE,
                SCREENER_ROLE,
                SCREENER_BACKUP_ROLE,
            ):
                return lookups_by()
            if role in (ANTICIPATOR_ROLE, READER_ROLE, how_to.ROLE):
                return deadline_at
            return cutoff

        return limit

    @staticmethod
    def _stop_reason(
        inquirer: GuardedInquirer, health: RunHealth, traj: Trajectory, warnings: list[str]
    ) -> StopCause:
        """A failure makes the run "degraded"; else the first cause the guard recorded;
        else "deadline" if a later call (the final draft, the answer) was cut; else the
        loop's own reason."""
        if health.failure is not None:
            return "degraded"
        if inquirer.cause is not None:
            return inquirer.cause
        if health.cut_role is not None and health.cut_role != ANSWERER_ROLE:
            return "deadline"
        if traj.stop_reason == "policy_stop":
            return "done"
        if traj.stop_reason in ("budget", "max_turns"):
            return "max_questions"
        warnings.append(f"the research loop ended with {traj.stop_reason!r}")
        return "degraded"

    @staticmethod
    def _brief_out(
        last: BriefResult | None,
        units: Sequence[EvidenceUnit],
        *,
        stop: StopCause,
        resolver: Resolver,
        settings: Settings,
        health: RunHealth,
    ) -> BriefOut:
        """The response's `brief`. `last` is the answerer's result when its call
        returned; None when it was cut, failed or there was no evidence, then the brief is built
        from the gathered evidence alone. Completeness comes from the call and the stop cause,
        never from the status."""
        n = len(units)
        cause: str | None = None
        if last is None and n > 0:
            cause = "answer call failed"  # cut by the deadline or failed
        elif stop == "deadline":
            cause = "deadline"
        elif stop == "degraded":
            if resolver.all_refused:
                cause = "sources unavailable"  # nothing at all could be sent
            elif health.failure is not None:
                role = health.failure[0]  # a model role failed: name it
                cause = f"{_ROLE_NAMES.get(role, role)} failed"
            else:
                cause = "degraded"
        by_uid = {u.uid: (i, u) for i, u in enumerate(units, start=1)}
        findings = tuple(
            BriefFindingOut(
                label=f.label,
                evidence_id=f.uid,
                doc_id=by_uid[f.uid][1].doc_id,
                title=by_uid[f.uid][1].title,
                text=f.shown,
            )
            for f in (last.findings if last is not None else ())
        )
        answer = last.answer if last is not None else None
        return BriefOut(
            status=status_of(len(findings), answer, n),  # type: ignore[arg-type]
            complete=cause is None,
            incomplete_cause=cause,
            answer=answer,
            answer_basis=last.basis if last is not None else None,  # type: ignore[arg-type]
            answer_cut=last.answer_cut if last is not None else False,
            findings=findings,
            unknown=last.unknown if last is not None else (),
            n_gathered=n,
            sources=tuple(
                BriefSourceOut(label=f"E{i}", evidence_id=u.uid, title=u.title)
                for i, u in enumerate(units, start=1)
            ),
            source_chars=settings.brief_source_chars,
            sources_budget_chars=settings.brief_sources_budget_chars,
        )

    @staticmethod
    def _search_cause(stop: StopCause, *, resolver: Resolver, health: RunHealth) -> str | None:
        """Why the search did not finish (the `evidence` format's `retrieval.incomplete_cause`),
        or None: the brief's own rule for it (`_brief_out`), without its answer-call cause."""
        if stop == "deadline":
            return "deadline"
        if stop != "degraded":
            return None
        if resolver.all_refused:
            return "sources unavailable"
        if health.failure is not None:
            role = health.failure[0]
            return f"{_ROLE_NAMES.get(role, role)} failed"
        return "degraded"

    @staticmethod
    def _evidence(
        resolver: Resolver, units: Sequence[EvidenceUnit], *, n_trail: int | None = None
    ) -> tuple[EvidenceOut, ...]:
        """The response's evidence; `n_trail`: the run's own questions (the trail before the
        also_needed phase), default all."""
        n = len(resolver.trail) if n_trail is None else n_trail
        return evidence_out(resolver, units, last=max(n - 1, 0))

    def _response(
        self,
        *,
        run_id: str,
        req: SeekRequest,
        resolver: Resolver,
        units: Sequence[EvidenceUnit],
        text: str,
        cited: Sequence[str],
        citation_map: tuple[tuple[str, str], ...],
        hedged: bool,
        stop: StopCause,
        ledger: BudgetLedger,
        warnings: Sequence[str],
        open_ms: int,
        total_ms: int,
        router_used: bool,
        cut_calls: Sequence[CutCall] = (),
        late_dropped: int = 0,
        attribution_coverage: float | None = None,
        attribution_claim_coverage: float | None = None,
        attribution_claim_coverage_verified: float | None = None,
        attribution_claim_supported_or_disclosed: float | None = None,
        claims: tuple[ClaimOut, ...] = (),
        attributed: bool = False,
        produced: bool | None = None,
        brief: BriefOut | None = None,
        n_trail: int | None = None,
        run_tool_calls: int | None = None,
        phase: AnticipationResult | None = None,
        phase_ms: int = 0,
        anticipate: str = "off",
        linked: LinkedOut | None = None,
        evidence_format: bool = False,
        search_cause: str | None = None,
        dossier: DossierResult | None = None,
    ) -> SeekResponse:
        # The run's own questions: the trail before the also_needed phase (all without it).
        entries = resolver.trail if n_trail is None else resolver.trail[:n_trail]
        block = dossier.block if dossier is not None else None
        fallback = block is not None and block.status == "fallback"
        if dossier is not None and fallback:  # of all it found, what would have been judged
            units = dossier.shown or units
        evidence = self._evidence(resolver, units, n_trail=len(entries))
        trail = trail_out(entries)
        retrieval: RetrievalOut | None = None
        if evidence_format or fallback:  # the digest of the pack: what the caller is shown
            budget = self._settings.evidence_digest_chars
            digest = digest_evidence(evidence, trail, budget)
            evidence = digest.items
            retrieval = RetrievalOut(
                complete=search_cause is None,
                incomplete_cause=search_cause,
                items_available=digest.available,
                items_returned=len(digest.items),
                chars_available=digest.chars_available,
                chars_returned=digest.chars_returned,
                budget_chars=budget,
            )
            if block is not None:
                block = block.model_copy(update={"passages_shown": len(evidence)})
        elif dossier is not None:  # the passages the result cites
            evidence = evidence_out(resolver, dossier.shown, last=max(len(entries) - 1, 0))
        if block is None:
            open_questions = [t.question for t in entries if not t.new_uids]
        else:  # its lookups find most passages first: a question that adds none is not open
            open_questions = list(block.missing)
        if hedged and text and block is None:
            open_questions.append(text)

        tokens: dict[str, int] = defaultdict(int)
        latency: dict[str, int] = defaultdict(int)
        for c in ledger.calls:
            role = _ROLE_NAMES.get(c.actor, c.actor)
            tokens[role] += c.tok_prompt + c.tok_completion
            latency[role] += c.wall_ms
        cut: dict[str, int] = defaultdict(int)
        for cc in cut_calls:  # a cut call outside the ledger still took its time
            role = _ROLE_NAMES.get(cc.role, cc.role)
            cut[role] += 1
            if not cc.in_ledger:
                latency[role] += cc.wall_ms
        latency["sources_open"] = open_ms
        latency["retrieve"] = sum(t.elapsed_ms for t in entries)
        if anticipate != "off":
            latency["anticipate"] = phase_ms
        latency["total"] = total_ms
        s = self._settings
        models = {"questioner": s.questioner_model, "drafter": s.drafter_model}
        if not evidence_format and dossier is None:  # no answer step, no model to name
            models["answerer"] = s.answerer_model
        if dossier is not None:
            models[PLANNER_ROLE], models[ASSESSOR_ROLE] = s.planner_route, s.assessor_route
            if dossier.calls.get(SCREENER_ROLE):
                models[SCREENER_ROLE] = s.screener_route
            if dossier.calls.get(how_to.ROLE):
                models[how_to.ROLE] = s.how_to_route
            for own, backup in BACKUP_OF.items():
                if dossier.calls.get(backup):
                    models[backup] = s.dossier_backup(own)
        if router_used:
            models["router"] = s.router_model
        if attributed:
            models["attributor"] = s.attribution_model or s.answerer_model
        if brief is not None:
            models["answerer_repair"] = s.answerer_model
        if anticipate != "off":
            models[ANTICIPATOR_ROLE] = s.anticipator_route
            models[READER_ROLE] = s.reader_route
        n_unpriced, unpriced = unknown_cost_calls(s, ledger.calls)
        return SeekResponse(
            run_id=run_id,
            answer=AnswerOut(
                text=text,
                citations=tuple(cited),
                hedged=hedged,
                citation_map=citation_map,
                produced=bool(text.strip()) if produced is None else produced,
                attribution_coverage=attribution_coverage,
                attribution_claim_coverage=attribution_claim_coverage,
                attribution_claim_coverage_verified=attribution_claim_coverage_verified,
                attribution_claim_supported_or_disclosed=attribution_claim_supported_or_disclosed,
                claims=claims,
            ),
            evidence=evidence if req.want.include_evidence else (),
            evidence_omitted=not req.want.include_evidence,
            trail=trail,
            open_questions=tuple(open_questions),
            stop_reason=stop,
            usage=UsageOut(
                questions=int(ledger.spent.get("retrieval_calls", 0)),
                tool_calls=resolver.tool_calls if run_tool_calls is None else run_tool_calls,
                tokens_by_role=dict(tokens),
                cost_usd=round(ledger.usage.usd, 6),
                latency_ms_by_stage=dict(latency),
                models=models,
                cut_calls_by_role=dict(cut),
                cost_unknown_calls=sum(1 for cc in cut_calls if not cc.in_ledger) + n_unpriced,
                late_telemetry_dropped=late_dropped,
                grounding_asks=sum(1 for t in entries if t.grounding),
                anticipate_tool_calls=(
                    None if anticipate == "off" else (phase.tool_calls if phase else 0)
                ),
            ),
            warnings=tuple(warnings) + ((unpriced,) if unpriced else ()),
            brief=brief,
            also_needed=phase.block if phase is not None else None,
            linked=linked,
            retrieval=retrieval,
            dossier=block,
        )
