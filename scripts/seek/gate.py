"""Gate 1: the paper's held-out QA suites through the Q&D Seek driver.

    python scripts/seek/gate.py --suite musique --n-tasks 200 --seeds 0 1 --out DIR
    python scripts/seek/gate.py --suite musique --n-tasks 200 --seeds 0 1 --out DIR --dry-run

Each unit (task, seed) is one `SeekDriver.execute` with the service's own guards, resolver,
drafter wrapper and LLM clients, and is written as a research run directory by the same
functions `pi run` uses (`pi_run.worker`: manifest, turns, calls, ledger, evidence, outcome,
status written last). `pi compact` and `pi score` then score it in a SEPARATE process that
holds the gold root; this process never sets PI_GOLD_ROOT, refuses to start when it is set
(`pi_run.worker.assert_firewall`) and imports nothing from pi_eval. docs/SEEK_EVALUATION.md
has the commands.

WHAT MAKES THE NUMBERS COMPARABLE WITH THE PAPER'S TRAINED RECIPE
- Evidence ids. The service's sources mint `(source/tool, doc_id, start:end@digest)` uids,
  which can never equal the research `(corpus_id, "<task>:<idx>", span)` uids gold is keyed
  by. So the only source here is `ResearchPoolSource`: the task's own per-task BM25 pool,
  built by the suite adapter exactly as `pi run` builds it (`suite.retriever(task)` over
  `pinq_adapters.retrieval.bm25`), whose results carry the research EvidenceUnits; the
  driver's parity mode (`driver.ResearchParity.units_of`) hands them through the Resolver
  unchanged (uid, score). Production uid rules are untouched: only this harness sets it.
- The view. The paper's QA suites DO have suite instructions (e.g. musique's "Answer the
  question using a closed pool of 20 paragraphs..."), rendered into the Questioner,
  Drafter and Answerer prompts; the service renders its own generic instruction instead.
  So parity mode runs the suite's own TaskView verbatim (`ResearchParity.view`): same
  question, instructions, word cap (`--instructions suite`, the default). `--instructions
  generic` (the service's instruction, what production renders without context) and
  `--instructions empty` (none) run the same tasks with only that slot changed, so the
  effect of the service's instructions is measured on the same units.
- Components: the `inquirer_trained` arm's Questioner and Drafter, and the paper's frozen
  Answerer (`answerer_mode = "frozen"`). The shipped prompt set (no PI_PROMPT_OVERLAY: the
  trained held-out runs are `prompt_variant_id = v1`; an overlay is refused).
- Budget: cap 8 questions (`budget_cap: 8`, the frontier/recipe grids), k per suite as in
  tier1_confirmatory (musique 5, strategyqa 2, wiki2 3), the test split, the first N test
  tasks in corpus order (`pi run`'s own selection), seeds as given (0 and 1 by default).
  The loop runs `max_turns = cap + 1`, so the Questioner may STOP after its last question;
  with cap 8 that is the same sequence of acts as the grids' `max_turns: 16`.
- The deadline is 300 s (the protocol maximum): the slowest research unit on musique took
  86 s (pi_run.worker's measured table), so it should not bind. A unit whose deadline,
  cost or tool budget did bind, or that was degraded or cut, is NOT a parity measurement:
  its directory is written in full and its status is "error" (excluded by `ELIGIBLE`,
  re-run by the next invocation, which resumes everything that is not "ok").
- Reading the gate. The summary (`_gate1_summary.<suite>.json`) counts excluded units by
  suite and cause; the gate is `readable` only when every unit is ok or at most
  `--max-excluded` (2%) of the suite's units are excluded, and `compare.py` then compares
  with the recipe on the IDENTICAL (task, seed) set (`_gate1_units.<suite>.json`), plus a
  sensitivity row scoring the excluded units as failures and a row without repeat-guard
  units. Exit 0 = readable.
- Aborts. A ParityError (a non-research unit reached the Resolver, a view or prompt the
  manifest does not describe) or a ReconcileError in any unit stops the gate: the failing
  worker sets the stop event, no further unit starts, the partial summary is written with
  `aborted`, and the script exits 3.
- A dirty tree is refused (its run ids would be `dev-`) unless `--allow-dirty`.

WHAT IS STILL THE SERVICE, ON PURPOSE (the gate measures the service, not a re-run of pi run)
- The repeat guard: up to `repeat_allowance` repeats of one question are executed as the
  research loop executes them (`--repeat-allowance`, default the Settings value, 1); the
  next repeat stops the run (`seek_stop_cause = repeat_guard`, status "ok", trajectory
  `stop_reason = "error"` because the policy did not stop itself; the stopping metrics count
  `policy_stop` only). `--repeat-allowance 0` is the v1 guard (stop on the first repeat).
  Each unit records `seek_repeats_executed` (status.json, seek.json); the summary totals it.
- The service's LLM clients: thinking OFF on the Questioner route (as the QA proxy config
  ran it), temperature 0, no disk cache, with the research client's per-call policy
  (`llm_timeout_s` 120, 8 attempts, 4 s initial backoff) instead of the service's latency
  defaults. A failure that survives that becomes an "error" unit; re-run the same command.
- A drafter memo hit is a zero-token `cache_hit` row (research charges cache hits as-if), so
  usage columns are not comparable with research rows; quality metrics are.

GATE 3, LARGE CORPUS (`--corpus union`; `--corpus task`, the default, is gate 1's per-task
pool). Every unit searches ONE BM25 index over the union of every per-task pool of the plan's
split (scripts/seek/union.py: deduplicated by (title, text), the asking task handed its own
copy of a duplicated paragraph), built once per invocation; the hits are research
EvidenceUnits, uids unchanged, so `pi score` matches them to gold as in gate 1. It applies to
both --mode qd and --mode plain_rag. The suite's corpus directory is `--corpus-dir`.

RUN IDENTITY. arm_id `seek_inquirer_trained` (never pooled with the research arm), the
model pins of the routes actually configured (`collect_pins`, as `pi run`), every prompt
hash, code_version and dirty from git (a dirty tree gives `dev-` run ids, which ELIGIBLE
excludes), and `upstream_pins` carrying the gate's whole configuration (harness and
template versions, instructions mode, corpus mode and the union's content sha, deadline,
client policy, repeat allowance, each gateway role's reasoning effort, the context grounding
setting (`--context-grounding on|off`: with a context, the service's one grounding ask before
the Questioner's first act; `seek_grounding_asks` in status.json), `seek_gate_config_sha`): a
configuration change mints new run ids rather than
resuming runs made under the old one.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import inspect
import json
import os
import re
import sys
import threading
import time
import typing
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if __name__ == "__main__":  # pragma: no cover
    for _p in (str(REPO / "src"), str(REPO)):  # src: the packages; REPO: scripts.seek.*
        if _p not in sys.path:
            sys.path.insert(0, _p)

from scripts.seek.union import UnionIndex  # noqa: E402

from pi_run.cli import _resolve_corpus, _select_task_ids  # noqa: E402
from pi_run.manifest import (  # noqa: E402
    build_manifest,
    git_info,
    manifest_to_dict,
    template_id_of,
)
from pi_run.worker import (  # noqa: E402
    STATUS,
    FirewallError,
    ReconcileError,
    UnitSpec,
    _billed,
    _write_jsonl,
    assert_firewall,
    call_rows,
    collect_pins,
    evidence_rows,
    ledger_rows,
    load_suite,
    outcome_dict,
    read_status,
    reconcile,
    turn_rows,
    write_atomic,
)
from pinq import promptlib  # noqa: E402
from pinq.budget import BudgetLedger  # noqa: E402
from pinq.loop import run_loop  # noqa: E402
from pinq.types import Ask, EvidenceUnit, Stop, TaskView  # noqa: E402
from pinq.view import make_view  # noqa: E402
from pinq_adapters.llm.litellm_client import (  # noqa: E402
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_RETRY_INITIAL_WAIT,
)
from pinq_expt.components import UNIT_CHARS, prompt_hashes_of  # noqa: E402
from pinq_service import compiler, markers  # noqa: E402
from pinq_service.answerer import TEMPLATES, CitingAnswerer  # noqa: E402
from pinq_service.attribution import (  # noqa: E402
    ATTRIBUTION_MAX_TOKENS,
    ATTRIBUTION_VERSION,
    QUOTE_MIN_CHARS,
    RECORD_FIELDS,
    AttributingAnswerer,
    AttributionResult,
)
from pinq_service.brief import BRIEF_VERSION, BriefAnswerer, BriefResult, brief_policy  # noqa: E402
from pinq_service.citations import (  # noqa: E402
    finalize,
    meta_opening_unhedged,
    opens_with_meta,
)
from pinq_service.driver import (  # noqa: E402
    PARITY_TEMPLATE_VERSION,
    BuiltSource,
    ResearchParity,
    SeekDriver,
    SimpleTenant,
    brief_result_record,
    trained_components,
)
from pinq_service.grounding import GROUNDING_VERSION  # noqa: E402
from pinq_service.llm import LLMFactory, make_llm_factory, reasoning_efforts  # noqa: E402
from pinq_service.models import SeekRequest  # noqa: E402
from pinq_service.probe import run_probe  # noqa: E402
from pinq_service.resolver import CallLimiter  # noqa: E402
from pinq_service.settings import ENV_PREFIX, PROFILES, ReasoningEffort, Settings  # noqa: E402
from pinq_service.sources.base import (  # noqa: E402
    ResultItem,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
    search_arguments,
    search_spec,
)

HELD_OUT = ("musique", "strategyqa", "wiki2")
# k per suite: tier1_confirmatory / the frontier and recipe grids. synth is for rehearsals.
SUITE_K: Mapping[str, int] = {"musique": 5, "strategyqa": 2, "wiki2": 3, "synth": 5}
BUDGET_CAP = 8
N_TASKS = 200
SEEDS = (0, 1)
SPLIT = "test"
DEADLINE_MS = 300_000  # the protocol maximum; see the module docstring
ARM_ID = "seek_inquirer_trained"
PROMPTED_ARM_ID = "seek_inquirer_prompted"
# Which research arm the qd Questioner stands for: the trained one (gate 1), or the paper's
# "same model, prompted" comparator (the same PromptedInquirer and prompt; the model pin is
# the only difference, e.g. a gateway model such as Claude Haiku).
QUESTIONER_ARMS = ("trained", "prompted")
PLAIN_RAG_ARM_ID = "seek_plain_rag"
MODES = ("qd", "plain_rag")
ANSWERERS = ("frozen", "citing", "attributed", "brief")
# The citing answerer keys its evidence fences with an HMAC of this; the gate runs on public
# benchmark text, so a fixed key keeps its prompts reproducible across invocations (and
# resume). The service itself refuses any fixed key (require_production refuses the dev one;
# a deployment sets its own secret).
GATE_NONCE_SECRET = "seek-gate1-nonce-v1"  # pragma: allowlist secret
GRID_NAME = "seek_gate1"
# v3: --corpus union (gate 3), --context-file (gate 2). v4: --repeat-allowance (guard v2),
# the role reasoning efforts; both in upstream_pins.
HARNESS_VERSION = "seek-gate-v4"
# The research client's per-call policy (MeteredClient defaults): timeout 120 s, 8 attempts,
# 4 s initial backoff. The service's own defaults (25 s, 2, 0.5 s) are tuned for latency.
LLM_TIMEOUT_S = 120.0
# Which SUITE INSTRUCTIONS the Questioner sees: the suite's own (gate 1, parity), the
# service's generic instruction (what production renders without context), or none.
INSTRUCTIONS_MODES = ("suite", "generic", "empty")
# Which pool a unit searches (gate 3): its own per-task pool (gate 1), or one BM25 index over
# the union of every per-task pool of the plan's split (scripts/seek/union.py).
CORPUS_MODES = ("task", "union")
# Gate 2: the caller-context variants a --context-file may carry (scripts/seek/build_contexts.py
# writes them, gold side; this process reads only the file). "none" is the absence of a file.
CONTEXT_VARIANTS = ("helpful", "irrelevant", "misleading")
CONTEXT_KEYS = frozenset({"suite", "task_id", "context", "variant"})
CANARY_PREFIX = "PINQCANARY"  # pinq.tripwire.PREFIX: no context may carry even the prefix
# The largest share of a suite's units that may be excluded (status "error") for the gate to
# be read at all; the comparison is then on the identical (task, seed) set (compare.py).
MAX_EXCLUDED = 0.02
SOURCE_NAME = "research"
TENANT = SimpleTenant(id="gate1")
# Seek stop causes a parity measurement may end with. Anything else (deadline, cost,
# max_tool_calls, degraded), or a cut run, means a service ceiling or a failure shaped the
# trajectory: written in full, status "error".
ADMISSIBLE = frozenset({"done", "max_questions", "repeat_guard"})
SIDECAR = "seek.json"
REASONING_EFFORTS: tuple[str, ...] = typing.get_args(ReasoningEffort)
ANSWER_TEMPLATES: tuple[str, ...] = tuple(sorted(TEMPLATES))  # answerer.TEMPLATES, by name


class GateError(RuntimeError):
    """A configuration the gate refuses to run (exit 2)."""


class ParityError(RuntimeError):
    """The driver did not run what the manifest says it ran. Never a unit-level error: it
    aborts the gate."""


class GateAborted(RuntimeError):
    """A fatal error stopped the gate; the partial summary is written and marked aborted."""


# --------------------------------------------------------------------------- the source


@dataclasses.dataclass(frozen=True, slots=True)
class ResearchItem(ResultItem):
    """A result item carrying the research EvidenceUnit it was cut from, unchanged."""

    unit: EvidenceUnit | None = None


class ResearchPoolSource:
    """One `search` tool over a task's own BM25 pool (`suite.retriever(task)`), in process.

    Its items carry the retriever's EvidenceUnits (research uid, span, title, score), which
    `research_units` hands to the Resolver verbatim.
    """

    max_concurrency = 1  # one search per question

    def __init__(self, name: str, retriever: Any, description: str = "") -> None:
        self.name = name
        self._retriever = retriever
        self._description = description or "BM25 over this task's own paragraph pool (gate 1)"

    def open(self) -> list[ToolSpec]:
        return [search_spec(self.name, self._description)]

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        t0 = time.monotonic()
        try:
            query, k = search_arguments(call, self.name)
        except ValueError as e:
            return error_result(call, str(e))
        units = tuple(self._retriever.search(query, k))
        return ToolResult(
            call=call,
            items=tuple(
                ResearchItem(text=u.text, doc_id=u.doc_id, title=u.title, unit=u) for u in units
            ),
            elapsed_ms=int((time.monotonic() - t0) * 1000),
        )

    def close(self) -> None:
        return None


def research_units(result: ToolResult) -> tuple[EvidenceUnit, ...]:
    """`ResearchParity.units_of`: the research units a result carries, in rank order."""
    out: list[EvidenceUnit] = []
    for item in result.items:
        if not isinstance(item, ResearchItem) or item.unit is None:
            raise ParityError("a tool result item that is not a research unit reached gate 1")
        out.append(item.unit)
    return tuple(out)


class _RecordingUnitsOf:
    """`research_units`, remembering a ParityError: the Resolver contains exceptions (the run
    would merely end "degraded"), and a parity failure must abort the gate instead."""

    def __init__(self) -> None:
        self.error: ParityError | None = None

    def __call__(self, result: ToolResult) -> tuple[EvidenceUnit, ...]:
        try:
            return research_units(result)
        except ParityError as e:
            self.error = self.error or e
            raise


class ResearchSourceFactory:
    """The driver's SourceFactory for one unit: the request's one source is the task's pool."""

    def __init__(self, retriever: Any, identity: str, description: str = "") -> None:
        self._retriever = retriever
        self._identity = identity
        self._description = description

    def build(self, spec: Any, *, name: str, tenant: Any, open_timeout_s: float) -> BuiltSource:
        return BuiltSource(
            ResearchPoolSource(name, self._retriever, self._description), self._identity
        )


class _CapturingFactory:
    """The run's LLM factory, keeping the ledger the driver built (reconcile, ledger.jsonl)."""

    def __init__(self, factory: LLMFactory) -> None:
        self._factory = factory
        self.ledger: BudgetLedger | None = None

    def __call__(self, ledger: BudgetLedger) -> Any:
        self.ledger = ledger
        return self._factory(ledger)


# --------------------------------------------------------------------------- configuration


def gate_settings(suite_id: str, *, answerer: str = "frozen", **overrides: Any) -> Settings:
    """The service Settings for a gate run: the environment's model routes (PINQ_SEEK_*),
    with the parity configuration fixed on top (overrides win over the environment).
    `answerer`: "frozen" (the paper's, gate 1) or "citing" (the production default)."""
    if answerer not in ANSWERERS:
        raise GateError(f"--answerer must be one of {', '.join(ANSWERERS)}")
    if suite_id not in SUITE_K:
        raise GateError(
            f"gate 1 runs {', '.join(HELD_OUT)} (or synth to rehearse), not {suite_id!r}"
        )
    fixed: dict[str, Any] = dict(
        answerer_mode=answerer,
        k=SUITE_K[suite_id],
        unit_chars=UNIT_CHARS,
        default_max_questions=BUDGET_CAP,
        max_questions_limit=16,
        default_deadline_ms=DEADLINE_MS,
        router_calls=0,
        llm_timeout_s=LLM_TIMEOUT_S,
        llm_max_attempts=DEFAULT_MAX_ATTEMPTS,
        llm_retry_initial_wait_s=DEFAULT_RETRY_INITIAL_WAIT,
        # The provider's default effort, as the research recipe ran (production defaults to
        # low for drafter and answerer); --<role>-reasoning-effort overrides it.
        drafter_reasoning_effort="none",
        answerer_reasoning_effort="none",
        router_reasoning_effort="none",
    )
    if not os.environ.get(f"{ENV_PREFIX}ANSWER_NONCE_SECRET"):
        fixed["answer_nonce_secret"] = GATE_NONCE_SECRET  # see GATE_NONCE_SECRET
    profile = overrides.get("profile") or os.environ.get(f"{ENV_PREFIX}PROFILE") or "custom"
    if profile in PROFILES and profile != "custom":
        # Under a profile the profile's role settings stand (the reasoning efforts it sets,
        # gateway: drafter/answerer low): the gate's own recipe values would run something
        # other than the profile the record names. A flag (an override) still wins, and the
        # record names it (seek_profile_overrides). No profile: exactly as before.
        for key in PROFILES[profile]:
            fixed.pop(key, None)
        if profile == "gateway":
            # the environment's vLLM route describes the trained Questioner, not this one
            fixed.update(questioner_base_url="", questioner_adapter_sha="")
    fixed.update(overrides)
    settings = Settings(**fixed)
    if settings.questioner_on_gateway and (
        settings.questioner_base_url or settings.questioner_adapter_sha
    ):
        # A gateway Questioner (e.g. --questioner-model openai/aws/claude-haiku-5-5): the
        # environment's vLLM URL and adapter sha describe the trained one; drop them so the
        # probe, the client and run identity name only what this run uses.
        settings = Settings(**(fixed | {"questioner_base_url": "", "questioner_adapter_sha": ""}))
    if settings.answerer_mode != answerer or settings.unit_chars != UNIT_CHARS:
        raise GateError(
            f"the gate runs the {answerer} answerer (--answerer) at the research unit_chars"
        )
    return settings


@dataclasses.dataclass(frozen=True)
class Contexts:
    """One --context-file: one variant, one context per (suite, task). Read here and nowhere
    else; its lines carry exactly CONTEXT_KEYS (text, never a uid, label or answer)."""

    path: str
    sha256: str
    variant: str
    by_task: Mapping[str, str] = dataclasses.field(repr=False)

    def describe(self) -> dict[str, Any]:
        return {"variant": self.variant, "file_sha256": self.sha256, "rows": len(self.by_task)}


def _check_exclusions(
    path: Path, suite_id: str, by_task: Mapping[str, str], excluded: Sequence[str]
) -> None:
    """A context file built with exclusions X is not a file for a gate run with exclusions Y."""
    want = sorted(set(excluded))
    present = [t for t in want if t in by_task]
    if present:
        raise GateError(
            f"--context-file {path} has a row for excluded task(s) {present}: it was built "
            "without the --exclude-task the gate runs with"
        )
    record = path.parent / f"{suite_id}.build.json"
    if not record.exists():
        return
    try:
        built = sorted(set(json.loads(record.read_text()).get("excluded_tasks", [])))
    except (OSError, ValueError, AttributeError) as e:
        raise GateError(f"{record}: {type(e).__name__}: {e}") from e
    if built != want:
        raise GateError(
            f"--context-file {path} was built with --exclude-task {built}, the gate runs with "
            f"{want}: every arm must run the identical task set"
        )


def load_contexts(path: Path, suite_id: str, excluded: Sequence[str] = ()) -> Contexts:
    """The file's rows for `suite_id`, refused unless every line is exactly CONTEXT_KEYS, one
    variant throughout, one row per task, a non-empty context the service accepts, and no
    canary prefix anywhere in it. `excluded` is the gate's --exclude-task set: the file must
    have been built with the same one (its sibling `<suite>.build.json` records it), and
    carry no row for an excluded task."""
    try:
        blob = Path(path).read_bytes()
        lines = blob.decode("utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise GateError(f"--context-file {path}: {type(e).__name__}: {e}") from e
    by_task: dict[str, str] = {}
    variants: set[str] = set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise GateError(f"{path}:{n}: not JSON ({e.msg})") from e
        if not isinstance(row, dict) or set(row) != CONTEXT_KEYS:
            raise GateError(
                f"{path}:{n}: a context line has exactly the keys {sorted(CONTEXT_KEYS)}"
            )
        variants.add(str(row["variant"]))
        if row["suite"] != suite_id:
            continue
        task, text = str(row["task_id"]), row["context"]
        if task in by_task:
            raise GateError(f"{path}:{n}: task {task} has two contexts")
        if not isinstance(text, str) or not text.strip() or len(text) > compiler.MAX_CONTEXT_CHARS:
            raise GateError(
                f"{path}:{n}: a context is a non-empty string of at most "
                f"{compiler.MAX_CONTEXT_CHARS} characters"
            )
        if CANARY_PREFIX in text:
            raise GateError(f"{path}:{n}: a context carries a canary nonce: gold reached it")
        by_task[task] = text
    if len(variants) != 1 or not variants <= set(CONTEXT_VARIANTS):
        raise GateError(
            f"{path}: one variant per file, one of {', '.join(CONTEXT_VARIANTS)} "
            f"(found {sorted(variants)})"
        )
    if not by_task:
        raise GateError(f"{path}: no context for suite {suite_id}")
    _check_exclusions(Path(path), suite_id, by_task, excluded)
    return Contexts(
        path=str(path),
        sha256=hashlib.sha256(blob).hexdigest(),
        variant=variants.pop(),
        by_task=by_task,
    )


@dataclasses.dataclass(frozen=True)
class GatePlan:
    suite_id: str
    corpus_dir: Path
    task_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    out: Path
    split: str | None
    k: int
    budget_cap: int = BUDGET_CAP
    deadline_ms: int = DEADLINE_MS
    instructions: str = "suite"
    answerer: str = "frozen"
    mode: str = "qd"
    questioner_arm: str = "trained"
    plain_rag_k: int | None = None
    corpus_mode: str = "task"
    # gate 2: tasks dropped from the selection on every arm (--exclude-task)
    excluded_tasks: tuple[str, ...] = ()
    # gate 3: the union index (built by make_plan when corpus_mode is "union")
    union: UnionIndex | None = dataclasses.field(default=None, compare=False, repr=False)
    # gate 2: the caller context per task (--context-file); None renders no context
    contexts: Contexts | None = dataclasses.field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.contexts is not None:
            if self.instructions != "generic":
                raise GateError(
                    "--context-file renders the context as production does, after the "
                    "service's generic instruction: it needs --instructions generic"
                )
            missing = [t for t in self.task_ids if t not in self.contexts.by_task]
            if missing:
                raise GateError(
                    f"--context-file has no context for {len(missing)} planned task(s), "
                    f"e.g. {missing[:3]}"
                )
        if self.corpus_mode not in CORPUS_MODES:
            raise GateError(f"--corpus must be one of {', '.join(CORPUS_MODES)}")
        if (self.corpus_mode == "union") != (self.union is not None):
            raise GateError("--corpus union needs its union index (make_plan builds it)")
        if self.instructions not in INSTRUCTIONS_MODES:
            raise GateError(f"--instructions must be one of {', '.join(INSTRUCTIONS_MODES)}")
        if self.answerer not in ANSWERERS:
            raise GateError(f"--answerer must be one of {', '.join(ANSWERERS)}")
        if self.mode not in MODES:
            raise GateError(f"--mode must be one of {', '.join(MODES)}")
        if self.questioner_arm not in QUESTIONER_ARMS:
            raise GateError(f"--questioner-arm must be one of {', '.join(QUESTIONER_ARMS)}")
        if self.questioner_arm != "trained" and self.mode != "qd":
            raise GateError("--questioner-arm applies to --mode qd (plain_rag has no Questioner)")
        if self.plain_rag_k is not None and (self.mode != "plain_rag" or self.plain_rag_k < 1):
            raise GateError("--plain-rag-k is a positive k for --mode plain_rag only")

    @property
    def arm_id(self) -> str:
        if self.mode != "qd":
            return PLAIN_RAG_ARM_ID
        return ARM_ID if self.questioner_arm == "trained" else PROMPTED_ARM_ID

    @property
    def unit_budget_cap(self) -> int:
        """Questions per unit: the cap for qd, the one retrieval for plain_rag."""
        return self.budget_cap if self.mode == "qd" else 1

    @property
    def max_turns(self) -> int:
        return self.unit_budget_cap + 1

    @property
    def retrieval_k(self) -> int:
        """k per retrieval: the suite's, or --plain-rag-k (an equal-evidence variant)."""
        return self.plain_rag_k or self.k

    def context_of(self, task_id: str) -> str:
        """The caller context the unit's request carries ("" without --context-file)."""
        return self.contexts.by_task[task_id] if self.contexts is not None else ""

    def units(self) -> list[tuple[str, int]]:
        """Task-major, as `pi run` plans them."""
        return [(t, s) for t in self.task_ids for s in self.seeds]

    def describe(self, settings: Settings | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {
            "suite": self.suite_id,
            "corpus_dir": str(self.corpus_dir),
            "split": self.split,
            "n_tasks": len(self.task_ids),
            **({"excluded_tasks": list(self.excluded_tasks)} if self.excluded_tasks else {}),
            "seeds": list(self.seeds),
            "units": len(self.units()),
            "k": self.k,
            "budget_cap": self.unit_budget_cap,
            "max_turns": self.max_turns,
            "deadline_ms": self.deadline_ms,
            "instructions": self.instructions,
            "mode": self.mode,
            "answerer": self.answerer,
            "plain_rag_k": self.plain_rag_k,
            "questioner_arm": self.questioner_arm,
            "corpus": self.corpus_mode,
            "union": self.union.describe() if self.union is not None else None,
            "context": self.contexts.describe() if self.contexts is not None else None,
            "arm_id": self.arm_id,
            "harness": HARNESS_VERSION,
            "out": str(self.out),
        }
        if settings is not None:
            d["models"] = {
                "questioner": settings.questioner_model,
                "questioner_adapter_sha": settings.questioner_adapter_sha,
                "drafter": settings.drafter_model,
                "answerer": settings.answerer_model,
                "attribution": settings.attribution_model or settings.answerer_model,
            }
            d["answerer_mode"] = settings.answerer_mode
            if settings.answerer_mode == "attributed":  # other modes: not in their config sha
                d["attribution"] = attribution_policy(settings)
            if settings.answerer_mode == "brief":  # likewise
                d["brief"] = brief_policy_of(settings)
            if settings.profile != "custom":  # no profile: the config sha of earlier runs
                d["profile"] = settings.profile
                d["profile_overrides"] = settings.profile_overrides()
            d["answer_template"] = settings.answer_template
            d["repeat_allowance"] = settings.repeat_allowance
            if self.mode == "qd":  # plain_rag never grounds: not in its config sha
                d["context_grounding"] = {
                    "enabled": settings.context_grounding,
                    "max_asks": settings.context_grounding_max_asks,
                    "version": GROUNDING_VERSION,
                }
            d["reasoning_effort"] = {
                **reasoning_efforts(settings),
                "questioner": settings.questioner_effort,  # effective (auto resolved)
            }
            # a gateway Questioner's JSON mode and malformed re-ask (questioner.py)
            if self.mode == "qd":  # plain_rag has no Questioner
                d["questioner_policy"] = {
                    "json_mode": settings.questioner_json,
                    "reask": settings.questioner_reasks_enabled,
                }
            d["llm"] = {
                "timeout_s": settings.llm_timeout_s,
                "max_attempts": settings.llm_max_attempts,
                "retry_initial_wait_s": settings.llm_retry_initial_wait_s,
            }
            if self.instructions == "generic":
                d["seek_instructions_template"] = compiler.TEMPLATE_VERSION
                d["seek_instructions_template_sha"] = compiler.TEMPLATE_SHA
        return d

    def config_sha(self, settings: Settings) -> str:
        """The gate's own configuration, recorded as the manifest's grid_sha256."""
        blob = json.dumps(self.describe(settings) | {"out": ""}, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


def make_plan(
    suite_id: str,
    *,
    n_tasks: int,
    seeds: Sequence[int],
    out: Path,
    corpus: str | None = None,
    root: Path = REPO,
    split: str | None = SPLIT,
    task_offset: int = 0,
    instructions: str = "suite",
    answerer: str = "frozen",
    mode: str = "qd",
    plain_rag_k: int | None = None,
    corpus_mode: str = "task",
    context_file: Path | None = None,
    questioner_arm: str = "trained",
    exclude_tasks: Sequence[str] = (),
) -> tuple[GatePlan, Any]:
    """The plan and the loaded suite: corpus and task selection exactly as `pi run` makes them."""
    if suite_id not in SUITE_K:
        raise GateError(
            f"gate 1 runs {', '.join(HELD_OUT)} (or synth to rehearse), not {suite_id!r}"
        )
    if n_tasks < 1 or not seeds:
        raise GateError("--n-tasks must be positive and --seeds non-empty")
    corpus_dir = _resolve_corpus(root, suite_id, corpus)
    suite = load_suite(suite_id, str(corpus_dir))
    params = set(inspect.signature(suite.retriever).parameters)
    if len(params) != 1:  # the closed-pool suites: retriever(tid) and nothing to wire
        raise GateError(f"suite {suite_id!r} needs a wired retriever; gate 1 runs pool suites")
    task_ids = _select_task_ids(suite, suite_id, n=n_tasks, split=split, offset=task_offset)
    excluded = tuple(sorted(set(exclude_tasks)))
    stray = [t for t in excluded if t not in task_ids]
    if stray:
        raise GateError(f"--exclude-task {stray}: not among the {len(task_ids)} selected tasks")
    task_ids = [t for t in task_ids if t not in excluded]
    if not task_ids:
        raise GateError(f"no {split or 'any'}-split tasks in {corpus_dir}")
    if corpus_mode not in CORPUS_MODES:
        raise GateError(f"--corpus must be one of {', '.join(CORPUS_MODES)}")
    union = None
    if corpus_mode == "union":  # every pool of the split, not only the planned tasks'
        if not callable(getattr(suite, "units", None)):
            raise GateError(f"suite {suite_id!r} exposes no per-task units: no union to build")
        split_tasks = _select_task_ids(suite, suite_id, n=sys.maxsize, split=split, offset=0)
        union = UnionIndex.build(suite, split_tasks)
    plan = GatePlan(
        suite_id=suite_id,
        corpus_dir=Path(corpus_dir),
        task_ids=tuple(task_ids),
        seeds=tuple(int(s) for s in seeds),
        out=Path(out),
        split=split,
        k=SUITE_K[suite_id],
        instructions=instructions,
        answerer=answerer,
        mode=mode,
        plain_rag_k=plain_rag_k,
        corpus_mode=corpus_mode,
        union=union,
        contexts=(load_contexts(Path(context_file), suite_id, excluded) if context_file else None),
        questioner_arm=questioner_arm,
        excluded_tasks=excluded,
    )
    return plan, suite


@dataclasses.dataclass(frozen=True)
class Instrument:
    """What every unit of one gate run shares: what was configured and what will render."""

    settings: Settings
    pins: Mapping[str, Any]
    prompt_hashes: Mapping[str, str]
    policy_id: str
    code_version: str
    dirty: bool
    dirty_files: tuple[str, ...]
    config_sha: str


def instrument(
    plan: GatePlan, settings: Settings, llm_factory: LLMFactory, root: Path
) -> Instrument:
    """Pins and prompt hashes read off the components the driver builds, as `pi run` does
    (`collect_pins`, `prompt_hashes_of`). Building a client makes no model call."""
    ledger = BudgetLedger(cap=plan.budget_cap)
    llm = llm_factory(ledger)
    comps = trained_components(llm, ledger, settings.unit_chars)
    answerer = make_answerer(plan, settings, llm, comps.answerer, word_cap=60)
    if plan.mode == "qd":
        parts: tuple[Any, ...] = (comps.inquirer, comps.drafter, answerer)
        policy_id = str(getattr(comps.inquirer, "policy_id", ARM_ID))
    else:  # one retrieval and the answerer: no questioner, no drafter
        parts, policy_id = (answerer,), "plain_rag"
    # the attribution call's route is a pin of its own (collect_pins reads llm_role)
    pinned = parts + ((ATTRIBUTOR_PART,) if plan.answerer == "attributed" else ())
    pinned += (REPAIR_PART,) if plan.answerer == "brief" else ()
    gi = git_info(str(root))
    return Instrument(
        settings=settings,
        pins=collect_pins(llm, pinned),
        prompt_hashes={
            "answerer": str(getattr(answerer, "prompt_hash", "")),
            **prompt_hashes_of(*parts),
        },
        policy_id=policy_id,
        code_version=gi.sha,
        dirty=gi.dirty,
        dirty_files=tuple(gi.dirty_files),
        config_sha=plan.config_sha(settings),
    )


def make_answerer(
    plan: GatePlan,
    settings: Settings,
    llm: Any,
    frozen: Any,
    *,
    word_cap: int,
    time_left: Callable[[], float | None] | None = None,
) -> Any:
    """The plan's answerer: the paper's frozen one (as built with the arm), the frozen one
    with its answer attributed after the fact (AttributingAnswerer), or the production
    CitingAnswerer, configured as the driver configures it for a request."""
    if plan.answerer == "frozen":
        return frozen
    if plan.answerer == "attributed":
        return AttributingAnswerer(
            frozen,
            llm,
            nonce_secret=settings.answer_nonce_secret.get_secret_value(),
            unit_chars=settings.unit_chars,
            reask=settings.attribution_reask,
            json_mode=settings.attribution_json,
            # the re-ask bounded as the driver bounds it: the unit's time left, the turn
            # estimate (the Settings' default; plain_rag has no measured turn)
            time_left=time_left,
            estimate=lambda: settings.turn_estimate_s,
        )
    if plan.answerer == "brief":
        # one call and at most one repair, both on the unit's client (the replay has no run
        # health to protect); the repair gated by the unit's time left as the driver gates it
        return BriefAnswerer(
            llm,
            repair_llm=llm,
            max_words=min(word_cap, 400),
            unit_chars=settings.unit_chars,
            nonce_secret=settings.answer_nonce_secret.get_secret_value(),
            json_mode=settings.brief_json,
            time_left=time_left,
            repair_min_s=settings.answer_repair_min_s if time_left is not None else 0.0,
            answer_rule=settings.brief_answer_rule,
        )
    return CitingAnswerer(
        llm,
        answer_style="short",
        max_words=min(word_cap, 400),
        unit_chars=settings.unit_chars,
        nonce_secret=settings.answer_nonce_secret.get_secret_value(),
        template=settings.answer_template,
    )


# collect_pins reads `llm_role` off the parts: the attribution call's own route
ATTRIBUTOR_PART = SimpleNamespace(llm_role="attributor")
REPAIR_PART = SimpleNamespace(llm_role="answerer_repair")  # the brief repair call's route


def attribution_policy(settings: Settings) -> dict[str, Any]:
    """What shapes a verified attribution beyond its prompts (AttributingAnswerer.settings):
    run identity of attributed runs only."""
    return {
        "version": ATTRIBUTION_VERSION,
        "reask": settings.attribution_reask,
        "json_mode": settings.attribution_json,
        "quote_min_chars": QUOTE_MIN_CHARS,
        "max_tokens": ATTRIBUTION_MAX_TOKENS,
    }


def _attribution_pins(s: Settings) -> dict[str, str]:
    """upstream_pins of an attributed run's attribution policy; none for the other modes
    (their run ids never split on these settings)."""
    if s.answerer_mode != "attributed":
        return {}
    return {
        "seek_attribution_version": ATTRIBUTION_VERSION,
        "seek_attribution_reask": "on" if s.attribution_reask else "off",
        "seek_attribution_json_mode": "on" if s.attribution_json else "off",
    }


def brief_policy_of(s: Settings) -> dict[str, Any]:
    """`brief.brief_policy` for these Settings: the JSON mode, the repair on, what decides
    whether the repair runs (answer_repair_min_s, answer_grace_s) and the answer rule (named
    only when not strict)."""
    return brief_policy(
        s.brief_json,
        True,
        repair_min_s=s.answer_repair_min_s,
        answer_grace_s=s.answer_grace_s,
        answer_rule=s.brief_answer_rule,
    )


def _brief_pins(s: Settings) -> dict[str, str]:
    """upstream_pins of a brief run's policy (`brief.brief_policy`, whole, as JSON); none for
    the other modes (their run ids never split on these). The two prompt hashes are in the
    manifest's prompt_hashes (`BriefAnswerer.prompt_hashes`: the answer rule's pair)."""
    if s.answerer_mode != "brief":
        return {}
    return {
        "seek_brief_version": BRIEF_VERSION,
        "seek_brief_json_mode": "on" if s.brief_json else "off",
        "seek_brief_policy": json.dumps(brief_policy_of(s), sort_keys=True),
    }


def brief_record(
    rec: Mapping[str, Any],
    *,
    complete: bool = True,
    cause: str | None = None,
    wall_ms: int = 0,
    repair_wall_ms: int = 0,
) -> dict[str, Any]:
    """The unit's brief record for seek.json (brief mode only), from `driver.brief_result_record`:
    status, completeness, basis, finding counts, why an answer was dropped, the repair and
    which reply won, and the answer call's wall time."""
    keys = (
        "status", "basis", "answer_dropped", "n_gathered", "n_proposed", "n_verified",
        "n_rejected", "n_duplicate", "repair", "chosen", "truncated_reply",
    )  # fmt: skip
    return {k: rec.get(k) for k in keys} | {
        "complete": complete,
        "incomplete_cause": cause,
        "answer_wall_ms": wall_ms,  # the FIRST answer call's; the repair's is apart
        "repair_wall_ms": repair_wall_ms,
    }


_COUNTS = frozenset(
    {
        "labelled", "verified", "claims_total", "claims_world", "claims_cited",
        "claims_unsupported", "claims_unresolved", "n_abstentions", "reask_sent",
        "reask_skipped", "reask_failed", "inherited", "dropped",
    }
)  # fmt: skip


def _attribution_fields(att: Mapping[str, Any], answerer: str) -> dict[str, Any]:
    """The unit's attribution record for seek.json (attributed mode only):
    `attribution_<field>` for every `RECORD_FIELDS` field of `AttributionResult.record()`,
    `attribution_claims` (each claim's index, text, status, evidence ids and quote),
    `attribution_checks` (every offered support and its check) and `attribution_replies`
    (every attributor reply). With
    no answer written (`att` empty) the attribution counts as failed."""
    if answerer != "attributed":
        return {}
    out = {
        f"attribution_{k}": (int(att.get(k) or 0) if k in _COUNTS else att.get(k))
        for k in RECORD_FIELDS
    }
    out["attribution_failed"] = bool(att.get("failed", not att))
    out["attribution_json_mode"] = bool(att.get("json_mode", False))
    out["attribution_claims"] = list(att.get("claims") or [])
    # P0: every offered support with its check, and every attributor reply
    out["attribution_checks"] = list(att.get("checks") or [])
    out["attribution_replies"] = list(att.get("replies") or [])
    return out


def _status_fields(sidecar: Mapping[str, Any]) -> dict[str, Any]:
    """seek.json's attribution scalars as status.json's `seek_attribution_<field>`."""
    return {f"seek_attribution_{k}": sidecar.get(f"attribution_{k}") for k in RECORD_FIELDS}


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _attribution_summary(ran: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Units attributed, failed; POOLED world-claim coverages over every attributed unit
    (`pooled_*`: a failed attribution counts its world claims with 0 verified and 0
    disclosed); mean coverages over the units that did not fail (world-claim
    ones over units with a world claim: `units_all_abstentions` counts units whose claim
    sentences are all abstentions; all-sentence ones and `mean_claim_coverage` over units
    with a claim sentence: `units_without_claims` counts the others that did not fail); the
    pooled citation precision proxy (verified / labelled supports), claim state totals,
    re-asks sent / skipped / failed, verdicts inherited, labels dropped."""
    rows = [r for r in ran if "seek_attribution_failed" in r]
    ok = [r for r in rows if r.get("seek_attribution_coverage") is not None]

    def mean_of(field: str) -> float | None:
        key = f"seek_attribution_{field}"
        return _mean([float(r[key]) for r in ok if r.get(key) is not None])

    def total(field: str) -> int:
        return sum(int(r.get(f"seek_attribution_{field}") or 0) for r in rows)

    claims = [r for r in ok if r.get("seek_attribution_claim_coverage") is not None]
    labelled, verified = total("labelled"), total("verified")
    # Pooled over EVERY attributed unit: a failed attribution keeps its world claims (from
    # the sentence split) with 0 verified and 0 disclosed. The rules read these.
    world = total("claims_world")
    cited, unsupported = total("claims_cited"), total("claims_unsupported")
    return {
        "version": ATTRIBUTION_VERSION,
        "units": len(rows),
        "failed": sum(1 for r in rows if r["seek_attribution_failed"]),
        "mean_coverage": mean_of("coverage"),
        "mean_claim_coverage": mean_of("claim_coverage"),
        "mean_claim_coverage_verified": mean_of("claim_coverage_verified"),
        "mean_claim_supported_or_disclosed": mean_of("claim_supported_or_disclosed"),
        "mean_claim_coverage_verified_all_sentences": mean_of(
            "claim_coverage_verified_all_sentences"
        ),
        "mean_claim_supported_or_disclosed_all_sentences": mean_of(
            "claim_supported_or_disclosed_all_sentences"
        ),
        "pooled_claim_coverage_verified": round(cited / world, 6) if world else None,
        "pooled_claim_supported_or_disclosed": (
            round((cited + unsupported) / world, 6) if world else None
        ),
        "mean_abstention_share": mean_of("abstention_share"),
        "mean_verified_before_reask": mean_of("verified_before_reask"),
        "citation_precision_proxy": round(verified / labelled, 6) if labelled else None,
        "labelled": labelled,
        "verified": verified,
        "claims": {
            "total": total("claims_total"),
            "world": total("claims_world"),
            "cited": cited,
            "unsupported": unsupported,
            "unresolved": total("claims_unresolved"),
            "abstention": total("n_abstentions"),
        },
        "units_all_abstentions": sum(
            1
            for r in claims
            if int(r.get("seek_attribution_claims_total") or 0) > 0
            and int(r.get("seek_attribution_claims_world") or 0) == 0
        ),
        "reasks": {
            "sent": total("reask_sent"),
            "skipped": total("reask_skipped"),
            "failed": total("reask_failed"),
        },
        "json_mode_units": sum(1 for r in rows if r.get("seek_attribution_json_mode")),
        "units_without_claims": len(ok) - len(claims),
        "verdicts_inherited": total("inherited"),
        "labels_dropped": total("dropped"),
    }


def scored_text(text: str) -> str:
    """The answer as `pi score` should read it: without citation markers in any form the
    answerer reads (`markers.strip`: `[E1]`, `【E1】`, `［E1］`, ... and marker junk). They are
    citations, not content; the cited ids are in `cited_unit_ids`."""
    return re.sub(r"\s+([.,;:!?])", r"\1", markers.strip(text)).strip()


class AskOnce:
    """plain_rag's 'policy': ask the task's question itself once, then stop."""

    policy_id = "plain_rag"

    def __init__(self) -> None:
        self._asked = False

    def reset(self, view: TaskView, seed: int) -> None:
        self._asked = False

    def act(self, s: Any) -> Any:
        if self._asked:
            return Stop(reason="policy_stop")
        self._asked = True
        return Ask(text=s.view.question, rationale="plain RAG: one retrieval of the need")


class NoDrafter:
    """plain_rag has no drafter: resolving returns the evidence unchanged and no reply; there
    is no draft, so the answerer renders "(no draft)". (Research's drafter_only arm is NOT
    this: its Drafter makes a real call, over empty evidence, and the answerer sees that.)"""

    prompt_name = ""

    def resolve(self, view: TaskView, ask: Any, ev: Any, *, seed: int, ledger: Any) -> Any:
        return "", ev

    def draft(self, view: TaskView, ev: Any, *, seed: int, ledger: Any) -> None:
        return None


def view_for(plan: GatePlan, suite: Any, task_id: str) -> TaskView:
    """The task's view under the plan's instructions mode. "suite" is the research view
    itself; the other two differ from it in `instructions` only."""
    view = suite.view(task_id)
    if plan.instructions == "suite":
        return view
    if plan.instructions == "generic":
        # production's rule (compiler.compile): the generic instruction, then the caller's
        # context fenced as data when there is one (gate 2). Without context: generic only.
        text = compiler.render_instructions(plan.context_of(task_id))
    else:
        text = ""
    return make_view(**(dataclasses.asdict(view) | {"instructions": text}))


def retriever_for(plan: GatePlan, suite: Any, task_id: str) -> Any:
    """The unit's retriever: its own per-task pool, or the union index for that task."""
    if plan.union is not None:
        return plan.union.for_task(task_id)
    return suite.retriever(task_id)


def source_identity(plan: GatePlan, view: TaskView, task_id: str) -> str:
    if plan.union is not None:
        return f"research-union:{plan.suite_id}@{plan.union.sha[:16]}"
    return f"research:{plan.suite_id}/{task_id}@{view.corpus_hash}"


def upstream_pins(
    plan: GatePlan, suite: Any, inst: Instrument, task_id: str = ""
) -> dict[str, str]:
    """The gate's full configuration, as run identity; with --context-file, the unit's own
    context (its sha256) too, so a changed context is a new run."""
    s = inst.settings
    context = plan.context_of(task_id) if task_id else ""
    return {
        **({"seek_excluded_tasks": ",".join(plan.excluded_tasks)} if plan.excluded_tasks else {}),
        "seek_context_variant": plan.contexts.variant if plan.contexts is not None else "none",
        "seek_context_sha": hashlib.sha256(context.encode()).hexdigest() if context else "",
        "suite_version": str(getattr(suite, "suite_version", "")),
        "seek_harness": HARNESS_VERSION,
        "seek_template": PARITY_TEMPLATE_VERSION,
        "seek_instructions": plan.instructions,
        # what the generic instruction rendered (replays check it); "" for suite and empty
        "seek_instructions_template_sha": (
            compiler.TEMPLATE_SHA if plan.instructions == "generic" else ""
        ),
        "seek_answerer_mode": s.answerer_mode,
        # the citing answerer's template by name (its sha is the answerer prompt hash too)
        "seek_answer_template": s.answer_template if s.answerer_mode == "citing" else "n/a",
        "seek_mode": plan.mode,
        "seek_plain_rag_k": "" if plan.plain_rag_k is None else str(plan.plain_rag_k),
        "seek_corpus": plan.corpus_mode,
        "seek_union_sha": plan.union.sha if plan.union is not None else "",
        "seek_deadline_ms": str(plan.deadline_ms),
        "seek_repeat_allowance": str(s.repeat_allowance),
        # PINQ_SEEK_PROFILE (settings.PROFILES); none (custom) adds no pin, so the run ids
        # of every gate run made before profiles existed do not move
        **(
            {
                "seek_profile": s.profile,
                # what ran differently from the profile's defaults (field=value; "" for none)
                "seek_profile_overrides": ",".join(
                    f"{k}={v}" for k, v in sorted(s.profile_overrides().items())
                ),
            }
            if s.profile != "custom"
            else {}
        ),
        **_qd_pins(plan, s),
        **{f"seek_{r}_reasoning_effort": e for r, e in reasoning_efforts(s).items()},
        "seek_questioner_reasoning_effort": s.questioner_effort,  # effective (auto resolved)
        "seek_questioner_arm": plan.questioner_arm,
        "seek_answerer_model": s.answerer_model,
        "seek_attribution_model": s.attribution_model or s.answerer_model,
        **_attribution_pins(s),
        **_brief_pins(s),
        "seek_llm_timeout_s": f"{s.llm_timeout_s:g}",
        "seek_llm_max_attempts": str(s.llm_max_attempts),
        "seek_llm_retry_initial_wait_s": f"{s.llm_retry_initial_wait_s:g}",
        "seek_gate_config_sha": inst.config_sha,
    }


def _qd_pins(plan: GatePlan, s: Settings) -> dict[str, str]:
    """Pins of what only the Q&D loop has: the service's grounding ask and a gateway
    Questioner's request policy. plain_rag never grounds and has no Questioner, so it carries
    none of them (its run ids never split on these settings; its pin keys stay those of the
    earlier plain_rag runs)."""
    if plan.mode != "qd":
        return {}
    return {
        "seek_context_grounding": "on" if s.context_grounding else "off",
        "seek_context_grounding_max_asks": str(s.context_grounding_max_asks),
        "seek_grounding_version": GROUNDING_VERSION,
        "seek_questioner_json_mode": "on" if s.questioner_json else "off",
        "seek_questioner_reask": "on" if s.questioner_reasks_enabled else "off",
    }


def unit_status(stop_cause: str, cut: bool) -> str:
    """The unit's status: "ok" for a parity measurement, "error" when a ceiling or a
    failure shaped the run."""
    return "ok" if stop_cause in ADMISSIBLE and not cut else "error"


# --------------------------------------------------------------------------- one unit


def seek_request(view: TaskView, plan: GatePlan, context: str = "") -> SeekRequest:
    """The request for one task: the question as the need, the caller context (gate 2; none
    otherwise), the cap, and the parity view's word cap (the view itself reaches the driver
    through ResearchParity, its instructions rendered from this context by `view_for`)."""
    return SeekRequest.model_validate(
        {
            "need": view.question,
            "context": context,
            "want": {"max_words": min(view.word_cap, 400), "include_evidence": True},
            "sources": [{"type": "hosted", "collection": SOURCE_NAME, "name": SOURCE_NAME}],
            "limits": {
                "max_questions": plan.budget_cap,
                "max_tool_calls": 2 * plan.budget_cap,
                "deadline_ms": plan.deadline_ms,
            },
        }
    )


def run_unit(
    plan: GatePlan,
    suite: Any,
    task_id: str,
    seed: int,
    *,
    stop: threading.Event | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """`_run_unit`, setting `stop` on the failing worker itself when the unit fails fatally,
    so no other unit can start between the failure and the gate seeing it."""
    try:
        return _run_unit(plan, suite, task_id, seed, stop=stop, **kw)
    except (ParityError, ReconcileError):
        if stop is not None:
            stop.set()
        raise


def _run_unit(
    plan: GatePlan,
    suite: Any,
    task_id: str,
    seed: int,
    *,
    inst: Instrument,
    llm_factory: LLMFactory,
    limiter: CallLimiter,
    concurrency: int = 1,
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    """One (task, seed) through SeekDriver, written as a research run directory.

    Mirrors `pi_run.worker.run_unit`: status.json is the sentinel, written last; a prior
    "ok" is resumed, anything else re-run; a task-level failure is a status, never a raise;
    a parity or reconcile failure raises (the results would be wrong, not missing). When
    `stop` is set (another unit failed fatally) the unit does not start: status "not_run".
    """
    if stop is not None and stop.is_set():
        return {"suite_id": plan.suite_id, "task_id": task_id, "seed": seed, "status": "not_run"}
    started = time.time()
    t0 = time.perf_counter()
    view = view_for(plan, suite, task_id)
    spec = UnitSpec(
        suite_id=plan.suite_id,
        corpus_dir=str(plan.corpus_dir),
        task_id=task_id,
        arm_id=plan.arm_id,
        seed=seed,
        runs_root=str(plan.out),
        cache_root="",
        max_turns=plan.max_turns,
        k=plan.retrieval_k,
        budget_cap=plan.unit_budget_cap,
        code_version=inst.code_version,
        dirty=inst.dirty,
        dirty_files=inst.dirty_files,
        concurrency=concurrency,
        grid_sha256=inst.config_sha,
        grid_name=GRID_NAME,
    )
    manifest = build_manifest(
        suite_id=plan.suite_id,
        task_id=task_id,
        arm_id=plan.arm_id,
        policy_id=inst.policy_id,
        seed=seed,
        corpus_hash=view.corpus_hash,
        corpus_dir=plan.corpus_dir.name,
        k=plan.retrieval_k,
        grid_sha256=inst.config_sha,
        grid_name=GRID_NAME,
        budget_cap=plan.unit_budget_cap,
        max_turns=plan.max_turns,
        word_cap=view.word_cap,
        code_version=inst.code_version,
        dirty=inst.dirty,
        dirty_files=inst.dirty_files,
        template_id=template_id_of(suite, task_id),
        prompt_hashes=dict(inst.prompt_hashes),
        # In run identity (upstream_pins is a semantic field): a change to the gate's
        # configuration mints new run ids instead of resuming runs made under the old one.
        upstream_pins=upstream_pins(plan, suite, inst, task_id),
        prompt_variant_id=promptlib.variant_id(),
        pins=dict(inst.pins),
        concurrency=concurrency,
    )
    run_dir = plan.out / manifest.run_id
    status_path = run_dir / STATUS
    prior = read_status(status_path) if status_path.exists() else None
    if prior is not None and str(prior.get("status")) == "ok":
        return {
            **prior,
            "key": list(spec.key),
            "status": "resumed",
            "prior_status": "ok",
            "run_id": manifest.run_id,
        }

    status: dict[str, Any] = {
        "run_id": manifest.run_id,
        "key": list(spec.key),
        "suite_id": plan.suite_id,
        "task_id": task_id,
        "arm_id": plan.arm_id,
        "seed": seed,
        "started_at": started,
        "code_version": inst.code_version,
        "dirty": inst.dirty,
        "pilot": False,
        "seek_harness": HARNESS_VERSION,
    }
    capture = _CapturingFactory(llm_factory)
    try:
        if plan.mode == "qd":
            done = _execute_qd(
                plan, suite, task_id, seed, view, manifest.run_id, inst, capture, limiter
            )
        else:
            done = _execute_plain_rag(plan, suite, task_id, seed, view, inst, capture)
    except (ParityError, ReconcileError):
        raise  # the results would be wrong, not missing: abort the gate
    except Exception as exc:  # one task's failure is data, not a gate abort
        status.update(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "finished_at": time.time(),
                "wall_ms": int((time.perf_counter() - t0) * 1000),
                "usd_billed": _billed(capture.ledger) if capture.ledger is not None else 0.0,
            }
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(run_dir / "manifest.json", json.dumps(manifest_to_dict(manifest), indent=2))
        write_atomic(status_path, json.dumps(status, indent=2, sort_keys=True))
        return status

    traj, ledger = done.traj, done.ledger
    rec = reconcile(traj, ledger)
    if not rec["docs_ok"]:
        raise ReconcileError(
            f"{manifest.run_id}: ledger saw {rec['ledger_unique_docs']} unique docs but the "
            f"trajectory carries {rec['evidence_unique_docs']}. Unmetered nested retrieval."
        )
    outcome_json = outcome_dict(traj)
    outcome_json["stop_reason"] = done.stop_reason
    answer = traj.outcome.answer
    if answer is not None and outcome_json["answer"] is not None:
        if done.frozen_text is not None:  # attributed: the frozen answer's text, exactly
            outcome_json["answer"]["text"] = done.frozen_text
        elif plan.answerer == "citing":
            outcome_json["answer"]["text"] = scored_text(answer.text)  # markers are not content
    verdict = unit_status(done.stop_cause, done.cut)

    run_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(run_dir / "manifest.json", json.dumps(manifest_to_dict(manifest), indent=2))
    _write_jsonl(run_dir / "turns.jsonl", turn_rows(traj))
    _write_jsonl(run_dir / "calls.jsonl", call_rows(traj))
    _write_jsonl(run_dir / "ledger.jsonl", ledger_rows(ledger))
    _write_jsonl(run_dir / "evidence.jsonl", evidence_rows(traj))
    write_atomic(run_dir / "outcome.json", json.dumps(outcome_json, indent=2, sort_keys=True))
    sidecar = dict(done.sidecar)
    sidecar["answer_text"] = answer.text if answer is not None else ""
    # "The evidence ..." openings (raw) and those that are not a hedge, on the finalized
    # answer text, as the driver counts them (counted, not judged)
    meta = bool(sidecar.get("meta_opening", False))
    meta_unhedged = bool(sidecar.get("meta_opening_unhedged", False))
    write_atomic(run_dir / SIDECAR, json.dumps(sidecar, indent=2, sort_keys=True))
    status.update(
        {
            "status": verdict,
            "finished_at": time.time(),
            "wall_ms": int((time.perf_counter() - t0) * 1000),
            "n_turns": len(traj.turns),
            "n_asks": traj.n_asks,
            "n_calls": len(traj.calls),
            "cache_races": 0,
            "n_evidence": len(traj.evidence),
            "stop_reason": done.stop_reason,
            "usage": traj.usage.as_dict(),
            "usd_billed": _billed(ledger),
            "spent": dict(sorted(ledger.spent.items())),
            "unique_docs": ledger.unique_docs,
            "reconciled": rec["tokens_ok"] and rec["docs_ok"],
            "reconcile": rec,
            "seek_stop_cause": done.stop_cause,
            "seek_cut": done.cut,
            "seek_repeats_executed": int(done.sidecar.get("seek_repeats_executed", 0)),
            # the service's grounding asks among n_asks (equal-evidence accounting)
            "seek_grounding_asks": int((done.sidecar.get("seek_grounding") or {}).get("asks", 0)),
            # a gateway Questioner's re-asks after a malformed reply (also spent.questioner_reasks)
            "seek_questioner_reasks": int(done.sidecar.get("seek_questioner_reasks", 0)),
            "seek_questioner_reasks_skipped": int(
                done.sidecar.get("seek_questioner_reasks_skipped", 0)
            ),
            "seek_meta_opening": meta,
            "seek_meta_opening_unhedged": meta_unhedged,
        }
    )
    if "attribution_coverage" in sidecar:
        status.update(_status_fields(sidecar))
    if verdict != "ok":
        status["error"] = (
            f"seek stop cause {done.stop_cause!r}"
            + (" (cut)" if done.cut else "")
            + ": not a parity measurement"
        )
    write_atomic(status_path, json.dumps(status, indent=2, sort_keys=True))  # LAST
    return status


# --------------------------------------------------------------------------- the gate


@dataclasses.dataclass(frozen=True)
class _Executed:
    traj: Any
    ledger: BudgetLedger
    stop_cause: str
    cut: bool
    stop_reason: str  # as written to outcome.json and status.json
    sidecar: Mapping[str, Any]
    frozen_text: str | None = None  # attributed mode: the answer as the frozen answerer wrote it


def _execute_qd(
    plan: GatePlan,
    suite: Any,
    task_id: str,
    seed: int,
    view: TaskView,
    run_id: str,
    inst: Instrument,
    capture: _CapturingFactory,
    limiter: CallLimiter,
) -> _Executed:
    """One unit through SeekDriver in parity mode (the service's own loop)."""
    units_of = _RecordingUnitsOf()
    driver = SeekDriver(
        inst.settings,
        source_factory=ResearchSourceFactory(
            retriever_for(plan, suite, task_id),
            source_identity(plan, view, task_id),
            "BM25 over the union of the suite's paragraph pools (gate 3)"
            if plan.union is not None
            else "",
        ),
        llm_factory=capture,
        limiter=limiter,
        parity=ResearchParity(view=view, units_of=units_of, seed=seed),
    )
    req = seek_request(view, plan, plan.context_of(task_id))
    outcome = driver.execute(req, tenant=TENANT, run_id=run_id)
    if units_of.error is not None:  # contained by the Resolver as "degraded": not here
        raise units_of.error
    traj, ledger = outcome.trajectory, capture.ledger
    if ledger is None or traj.view != view:
        raise ParityError(f"{run_id}: the driver did not run the research view")
    rendered = {k: v for k, v in outcome.prompt_hashes.items() if k in inst.prompt_hashes}
    if rendered != {k: inst.prompt_hashes[k] for k in rendered} or not rendered:
        raise ParityError(f"{run_id}: the prompts rendered are not the manifest's")
    record = outcome.persistence_record()  # the service's own stop_reason rule
    return _Executed(
        traj=traj,
        ledger=ledger,
        stop_cause=outcome.stop_cause,
        cut=outcome.cut,
        stop_reason=str(record["trajectory"]["stop_reason"]),
        frozen_text=outcome.attribution.get("frozen_text"),
        sidecar={
            "seek_stop_cause": outcome.stop_cause,
            "seek_cut": outcome.cut,
            "seek_error": outcome.error,
            "seek_repeats_executed": outcome.repeats_executed,
            "seek_grounding": dict(outcome.grounding),
            "seek_questioner_reasks": outcome.questioner_reasks,
            "seek_questioner_reasks_skipped": outcome.questioner_reasks_skipped,
            "meta_opening": outcome.meta_opening,
            "meta_opening_unhedged": outcome.meta_opening_unhedged,
            **_attribution_fields(outcome.attribution, plan.answerer),
            **(_brief_sidecar(outcome) if plan.answerer == "brief" else {}),
            # what the request carried (gate 2): the context's sha256, "" without one
            "request_context_sha256": (
                hashlib.sha256(req.context.encode()).hexdigest() if req.context else ""
            ),
            "template_version": outcome.template_version,
            "prompt_hashes_rendered": dict(outcome.prompt_hashes),
            "warnings": list(outcome.response.warnings),
            "hedged": outcome.response.answer.hedged,
            "citation_map": dict(outcome.response.answer.citation_map),
            "usage": outcome.response.usage.model_dump(mode="json"),
        },
    )


def _brief_plain_rag(last: BriefResult, ledger: BudgetLedger) -> dict[str, Any]:
    ms = sum(c.wall_ms for c in ledger.calls if c.actor == "answerer")
    repair_ms = sum(c.wall_ms for c in ledger.calls if c.actor == "answerer_repair")
    return {
        "brief": brief_record(
            brief_result_record(last),
            wall_ms=int(ms),
            repair_wall_ms=int(repair_ms),
        ),
        "hedged": last.answer is None,
    }


def _brief_sidecar(outcome: Any) -> dict[str, Any]:
    b = outcome.response.brief
    stages = outcome.response.usage.latency_ms_by_stage
    return {
        "brief": brief_record(
            outcome.brief,
            complete=b.complete if b is not None else True,
            cause=b.incomplete_cause if b is not None else None,
            wall_ms=int(stages.get("answerer", 0)),
            repair_wall_ms=int(stages.get("answerer_repair", 0)),
        )
    }


def _execute_plain_rag(
    plan: GatePlan,
    suite: Any,
    task_id: str,
    seed: int,
    view: TaskView,
    inst: Instrument,
    capture: _CapturingFactory,
) -> _Executed:
    """The baseline an agent would otherwise use: ONE retrieval of the task's question from
    the same per-task research pool (k = the suite's, or --plain-rag-k), then the answerer;
    no questioner, no drafter (the answerer sees "(no draft)"). Run through the research
    loop itself (`run_loop` with AskOnce and NoDrafter), so it is a research-format run with
    one ask, metered and reconciled like any other."""
    # The unit's own limit for its answer (deadline + answer_grace_s from its start), as the
    # driver's DeadlineLLM gives a qd unit: it bounds the attribution re-ask.
    answer_by = time.monotonic() + plan.deadline_ms / 1000 + inst.settings.answer_grace_s
    ledger = BudgetLedger(cap=1)
    llm = capture(ledger)
    frozen = trained_components(llm, ledger, inst.settings.unit_chars).answerer
    answerer = make_answerer(
        plan,
        inst.settings,
        llm,
        frozen,
        word_cap=view.word_cap,
        time_left=lambda: answer_by - time.monotonic(),
    )
    traj = run_loop(
        view=view,
        inquirer=AskOnce(),
        retriever=retriever_for(plan, suite, task_id),
        drafter=NoDrafter(),
        answerer=answerer,
        ledger=ledger,
        max_turns=2,
        k=plan.retrieval_k,
        seed=seed,
        draft_every_turn=False,
    )
    rendered = {"answerer": str(getattr(answerer, "prompt_hash", ""))}
    if rendered["answerer"] != inst.prompt_hashes.get("answerer"):
        raise ParityError("plain_rag: the answerer rendered is not the manifest's")
    last = getattr(answerer, "last", None)
    answer = traj.outcome.answer
    final = ""  # the finalized text, as the driver reads it (citations.finalize)
    if answer is not None:
        final, _, _ = finalize(answer, set(traj.evidence.uids), max_words=min(view.word_cap, 400))
    return _Executed(
        traj=traj,
        ledger=ledger,
        stop_cause="done",
        cut=False,
        stop_reason=traj.stop_reason,
        sidecar={
            "seek_mode": "plain_rag",
            "retrieval_k": plan.retrieval_k,
            "citation_map": dict(getattr(last, "citation_map", ())),
            "warnings": list(last.warnings) if last is not None else [],
            "meta_opening": opens_with_meta(final),
            "meta_opening_unhedged": meta_opening_unhedged(final),
            **(_brief_plain_rag(last, ledger) if isinstance(last, BriefResult) else {}),
            **_attribution_fields(
                last.record() if isinstance(last, AttributionResult) else {}, plan.answerer
            ),
        },
        frozen_text=last.frozen_text if isinstance(last, AttributionResult) else None,
    )


def check_environment(env: Mapping[str, str] | None = None) -> None:
    """The firewall (PI_GOLD_ROOT unset, canaries armed) and the shipped prompt set."""
    assert_firewall(dict(env) if env is not None else None)
    if promptlib.variant_id() != "v1":
        raise GateError(
            "PI_PROMPT_OVERLAY is set: the trained recipe's held-out runs used the shipped "
            "prompts (prompt_variant_id v1). Unset it."
        )


def summarize(
    plan: GatePlan,
    settings: Settings,
    inst: Instrument,
    results: Sequence[Mapping[str, Any]],
    *,
    max_excluded: float,
    aborted: str = "",
) -> dict[str, Any]:
    """The gate's summary: units by status and cause, what was excluded and why, and
    whether the gate may be read (every unit ok, or at most `max_excluded` excluded)."""
    units = len(plan.units())
    ran = [r for r in results if r["status"] != "not_run"]

    def final(r: Mapping[str, Any]) -> str:
        return str(r["prior_status"] if r["status"] == "resumed" else r["status"])

    by_status = Counter(final(r) for r in ran)
    excluded = [r for r in ran if final(r) != "ok"]
    n_ok = by_status.get("ok", 0)
    fraction = len(excluded) / units if units else 0.0
    return {
        "plan": plan.describe(settings),
        "excluded_tasks": list(plan.excluded_tasks),
        "config_sha": inst.config_sha,
        "code_version": inst.code_version,
        "dirty": inst.dirty,
        "prompt_hashes": dict(inst.prompt_hashes),
        "pins": {r: getattr(p, "model_id", str(p)) for r, p in inst.pins.items()},
        "units": units,
        "not_run": units - len(ran),
        "by_status": dict(sorted(by_status.items())),
        "resumed": sum(1 for r in ran if r["status"] == "resumed"),
        "by_seek_stop_cause": dict(
            sorted(Counter(str(r.get("seek_stop_cause", "")) for r in ran).items())
        ),
        "excluded": {
            "suite": plan.suite_id,
            "n": len(excluded),
            "fraction": round(fraction, 6),
            "max_fraction": max_excluded,
            # a unit that raised before running has no seek stop cause: its exception class
            "by_cause": dict(
                sorted(
                    Counter(
                        str(r.get("seek_stop_cause") or str(r.get("error", "")).split(":")[0])
                        for r in excluded
                    ).items()
                )
            ),
        },
        # Repeated questions the guard let through and the loop executed (repeat_allowance):
        # in total, and the units that executed at least one.
        "repeats_executed": {
            "total": sum(int(r.get("seek_repeats_executed", 0)) for r in ran),
            "units": sum(1 for r in ran if int(r.get("seek_repeats_executed", 0)) > 0),
        },
        # The service's context grounding asks (in n_asks): in total, and the units with one
        "grounding_asks": {
            "total": sum(int(r.get("seek_grounding_asks", 0)) for r in ran),
            "units": sum(1 for r in ran if int(r.get("seek_grounding_asks", 0)) > 0),
        },
        # A gateway Questioner's re-asks after a malformed reply: total, and units with one
        "questioner_reasks": {
            "total": sum(int(r.get("seek_questioner_reasks", 0)) for r in ran),
            "units": sum(1 for r in ran if int(r.get("seek_questioner_reasks", 0)) > 0),
            # not sent: less than one turn's estimate was left (questioner.py)
            "skipped": sum(int(r.get("seek_questioner_reasks_skipped", 0)) for r in ran),
        },
        # Answers that open with text about the evidence ("The evidence ..."), any status
        "meta_openings": sum(1 for r in ran if r.get("seek_meta_opening")),
        # ... of those, the ones that are not a hedge: the measure (citations)
        "meta_openings_unhedged": sum(1 for r in ran if r.get("seek_meta_opening_unhedged")),
        "attribution": _attribution_summary(ran) if plan.answerer == "attributed" else None,
        "errors": sorted({str(r["error"]) for r in ran if r.get("error")})[:20],
        "aborted": aborted,
        "ok": not aborted and n_ok == units,
        # Readable: every unit ok, or few enough excluded that the comparison on the identical
        # (task, seed) set (scripts/seek/compare.py) is meaningful. Never after an abort.
        "readable": not aborted and len(ran) == units and fraction <= max_excluded,
    }


def unit_index(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per unit for compare.py: which (task, seed) is in the comparison set."""
    rows = []
    for r in results:
        if r["status"] == "not_run":
            continue
        status = r["prior_status"] if r["status"] == "resumed" else r["status"]
        rows.append(
            {
                "run_id": r.get("run_id", ""),
                "task_id": r["task_id"],
                "seed": r["seed"],
                "status": status,
                "seek_stop_cause": r.get("seek_stop_cause", ""),
            }
        )
    return sorted(rows, key=lambda x: (x["task_id"], x["seed"]))


def run_gate(
    plan: GatePlan,
    suite: Any,
    *,
    settings: Settings,
    llm_factory: LLMFactory,
    concurrency: int = 1,
    root: Path = REPO,
    progress: Callable[[str], None] | None = None,
    allow_dirty: bool = False,
    max_excluded: float = MAX_EXCLUDED,
) -> dict[str, Any]:
    """Run every unit of `plan`; returns the summary (also written to the out directory).

    A ParityError or ReconcileError in any unit stops the gate: no further unit starts
    (workers check a stop event; queued units are cancelled), the partial summary is
    written marked `aborted`, and GateAborted is raised.
    """
    check_environment()
    inst = instrument(plan, settings, llm_factory, root)
    if inst.dirty and not allow_dirty:
        raise GateError(
            "the working tree is dirty: its run ids would be dev- (excluded from reporting). "
            "Commit, or pass --allow-dirty for a rehearsal."
        )
    limiter = CallLimiter(per_tenant=max(64, 2 * concurrency))
    plan.out.mkdir(parents=True, exist_ok=True)
    units = plan.units()
    results: list[dict[str, Any]] = []
    stop = threading.Event()
    aborted = ""
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, concurrency), thread_name_prefix="gate1"
    )
    try:
        futures = {
            pool.submit(
                run_unit,
                plan,
                suite,
                task,
                seed,
                inst=inst,
                llm_factory=llm_factory,
                limiter=limiter,
                concurrency=concurrency,
                stop=stop,
            ): (task, seed)
            for task, seed in units
        }
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            done += 1
            task, seed = futures[fut]
            try:
                res = fut.result()
            except (ParityError, ReconcileError) as e:
                aborted = f"{type(e).__name__} on {task} seed={seed}: {e}"
                stop.set()  # running workers finish their unit; queued ones return not_run
                for other in futures:
                    other.cancel()  # those not started yet never start
                break  # as_completed never yields a future cancelled this way
            results.append(res)
            if progress is not None and res["status"] != "not_run":
                progress(
                    f"[{done}/{len(units)}] {task} seed={seed} {res['status']} "
                    f"{res.get('seek_stop_cause', '')} {res.get('error', '')}".rstrip()
                )
        if aborted:  # collect what was running when the gate stopped
            for fut, (task, seed) in futures.items():
                if fut.cancelled() or not fut.done() and not fut.running():
                    continue
                try:
                    res = fut.result()
                except (ParityError, ReconcileError):
                    continue
                if res not in results:
                    results.append(res)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    summary = summarize(plan, settings, inst, results, max_excluded=max_excluded, aborted=aborted)
    write_atomic(
        plan.out / f"_gate1_summary.{plan.suite_id}.json",
        json.dumps(summary, indent=2, sort_keys=True),
    )
    write_atomic(
        plan.out / f"_gate1_units.{plan.suite_id}.json",
        json.dumps(unit_index(results), indent=2, sort_keys=True),
    )
    if aborted:
        raise GateAborted(aborted)
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gate.py", description="Q&D Seek gate 1: held-out suites through SeekDriver"
    )
    p.add_argument("--suite", required=True, choices=sorted(SUITE_K))
    p.add_argument("--n-tasks", type=int, default=N_TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--out", required=True, help="a FRESH runs root for this gate's run dirs")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="print the plan; call no model")
    p.add_argument("--corpus-dir", default=None, help="the suite's corpus dir (default: resolved)")
    p.add_argument(
        "--corpus",
        dest="corpus_mode",
        choices=CORPUS_MODES,
        default="task",
        help="task: each unit searches its own per-task pool (gate 1); union: one BM25 index "
        "over the union of every per-task pool of the split (gate 3)",
    )
    p.add_argument("--root", default=str(REPO), help="the repository root (corpora, git)")
    p.add_argument("--split", default=SPLIT, help="test (the gate); dev/train only to rehearse")
    p.add_argument("--task-offset", type=int, default=0)
    p.add_argument("--no-probe", action="store_true", help="skip the Questioner probe")
    p.add_argument(
        "--questioner-model",
        default=None,
        help="the Questioner's model (default PINQ_SEEK_QUESTIONER_MODEL). One not in "
        "self_hosted_models is a gateway model, e.g. openai/aws/claude-haiku-5-5: the gateway "
        "route, no thinking switch, its own --questioner-reasoning-effort",
    )
    p.add_argument(
        "--questioner-json-mode",
        choices=("auto", "on", "off"),
        default=None,
        help="a gateway Questioner's JSON mode (response_format json_object) and its one "
        "re-ask on a malformed reply follow the Settings (auto: on for a gateway Questioner, "
        "never the self-hosted one); run identity",
    )
    p.add_argument(
        "--questioner-arm",
        choices=QUESTIONER_ARMS,
        default=None,
        help="the research arm the Questioner stands for: trained (gate 1) or prompted (the "
        "paper's same-model prompted comparator; same prompt, another model pin). Default: "
        "prompted under --profile gateway (refused as trained there), else trained",
    )
    p.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default=None,
        help="PINQ_SEEK_PROFILE for this run (default: the environment's, else custom). Under "
        "a profile its role settings stand (gateway: drafter/answerer effort low) unless a "
        "flag overrides one, which the run records (seek_profile_overrides); the deadline "
        "stays the gate's 300 s",
    )
    p.add_argument("--answerer-model", default=None, help="the answerer's model")
    p.add_argument(
        "--attribution-model",
        default=None,
        help="--answerer attributed: the attribution call's model (default the answerer's)",
    )
    add_attribution_flags(p)
    p.add_argument(
        "--answer-template",
        choices=ANSWER_TEMPLATES,
        default=None,
        help="--answerer citing: the citing template by name (default: the Settings value, "
        "citing_v2; citing_v1 is the earlier one); run identity",
    )
    p.add_argument(
        "--instructions",
        choices=INSTRUCTIONS_MODES,
        default="suite",
        help="the Questioner's instructions: the suite's own (gate 1), the service's generic "
        "instruction, or none",
    )
    p.add_argument(
        "--max-excluded",
        type=float,
        default=MAX_EXCLUDED,
        help="largest share of units excluded (status error) for the gate to be readable",
    )
    p.add_argument("--allow-dirty", action="store_true", help="rehearse on a dirty tree")
    p.add_argument(
        "--answerer",
        choices=ANSWERERS,
        default="frozen",
        help="frozen: the paper's answerer (gate 1); citing: the production CitingAnswerer",
    )
    p.add_argument(
        "--mode",
        choices=MODES,
        default="qd",
        help="qd: the service's Q&D loop (gate 1); plain_rag: one retrieval of the question, "
        "then the answerer (the baseline)",
    )
    p.add_argument(
        "--context-file",
        default=None,
        help="gate 2: a JSONL of {suite, task_id, context, variant} (build_contexts.py); each "
        "unit's request carries its task's context, rendered as production renders it "
        "(needs --instructions generic)",
    )
    p.add_argument(
        "--exclude-task",
        action="append",
        default=[],
        metavar="TASK_ID",
        help="gate 2: drop this task from the selection (repeatable). Every arm of a suite "
        "takes the same set, and --context-file must have been built with it "
        "(build_contexts.py --exclude-task); recorded in the run identity and the summary",
    )
    p.add_argument(
        "--context-grounding",
        choices=("on", "off"),
        default=None,
        help="the service's grounding ask from the caller context (qd; default: the Settings "
        "value, PINQ_SEEK_CONTEXT_GROUNDING or on); run identity",
    )
    p.add_argument(
        "--repeat-allowance",
        type=int,
        default=None,
        help="repeats of one question the guard lets the loop execute before it stops the "
        "run (default: the Settings value, PINQ_SEEK_REPEAT_ALLOWANCE or 1; 0 = the v1 guard)",
    )
    for role in ("drafter", "answerer", "router", "attributor", "questioner"):
        p.add_argument(
            f"--{role}-reasoning-effort",
            choices=REASONING_EFFORTS,
            default=None,
            help=f"the {role} route's reasoning effort (default: the Settings value; none = "
            "the provider's default, nothing sent)",
        )
    p.add_argument(
        "--plain-rag-k",
        type=int,
        default=None,
        help="plain_rag only: k for its one retrieval (default the suite's k)",
    )
    return p


def add_attribution_flags(p: argparse.ArgumentParser) -> None:
    """--answerer attributed: the verified attribution's re-ask and JSON mode."""
    p.add_argument(
        "--brief-json-mode",
        choices=("auto", "on", "off"),
        default=None,
        help="--answerer brief: response_format json_object on the brief calls (auto: on for "
        "an answerer model in settings.JSON_MODE_MODELS); run identity",
    )
    p.add_argument(
        "--attribution-reask",
        choices=("on", "off"),
        default=None,
        help="--answerer attributed: ONE re-ask listing the claims still unresolved "
        "(default: the Settings value, on); run identity",
    )
    p.add_argument(
        "--attribution-json-mode",
        choices=("auto", "on", "off"),
        default=None,
        help="--answerer attributed: response_format json_object on the attribution calls "
        "(auto: on for a model in settings.JSON_MODE_MODELS); run identity",
    )


def attribution_overrides(a: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if a.attribution_reask is not None:
        out["attribution_reask"] = a.attribution_reask == "on"
    if a.attribution_json_mode is not None:
        out["attribution_json_mode"] = a.attribution_json_mode
    if getattr(a, "brief_json_mode", None) is not None:
        out["brief_json_mode"] = a.brief_json_mode
    return out


def main(argv: Sequence[str] | None = None, *, llm_factory: LLMFactory | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        overrides: dict[str, Any] = {}
        if a.repeat_allowance is not None:
            overrides["repeat_allowance"] = a.repeat_allowance
        if a.context_grounding is not None:
            overrides["context_grounding"] = a.context_grounding == "on"
        for role in ("drafter", "answerer", "router", "attributor", "questioner"):
            effort = getattr(a, f"{role}_reasoning_effort")
            if effort is not None:
                overrides[f"{role}_reasoning_effort"] = effort
        if a.profile is not None:
            overrides["profile"] = a.profile
        for name in (
            "questioner_model",
            "answerer_model",
            "attribution_model",
            "answer_template",
            "questioner_json_mode",
        ):
            if getattr(a, name) is not None:
                overrides[name] = getattr(a, name)
        overrides |= attribution_overrides(a)
        settings = gate_settings(a.suite, answerer=a.answerer, **overrides)
        # under the gateway profile the Questioner is a prompted gateway model (qd only:
        # plain_rag has no Questioner and stays the trained arm id, as every RAG baseline)
        gw_qd = settings.profile == "gateway" and a.mode == "qd"
        arm = a.questioner_arm or ("prompted" if gw_qd else "trained")
        if gw_qd and arm != "prompted":
            raise GateError(
                "--profile gateway runs a prompted gateway Questioner: --questioner-arm prompted"
            )
        plan, suite = make_plan(
            a.suite,
            n_tasks=a.n_tasks,
            seeds=a.seeds,
            out=Path(a.out),
            corpus=a.corpus_dir,
            root=Path(a.root),
            split=a.split or None,
            task_offset=a.task_offset,
            instructions=a.instructions,
            answerer=a.answerer,
            mode=a.mode,
            plain_rag_k=a.plain_rag_k,
            corpus_mode=a.corpus_mode,
            context_file=Path(a.context_file) if a.context_file else None,
            questioner_arm=arm,
            exclude_tasks=a.exclude_task,
        )
        if a.dry_run:
            print(json.dumps({"dry_run": True, **plan.describe(settings)}, indent=2))
            return 0
        if llm_factory is None:
            llm_factory = make_llm_factory(settings)  # require_production + priced routes
            if not a.no_probe:
                probe = run_probe(settings, llm_factory)
                if not probe.ok:
                    raise GateError(f"the Questioner probe failed: {probe.detail}")
        summary = run_gate(
            plan,
            suite,
            settings=settings,
            llm_factory=llm_factory,
            concurrency=a.concurrency,
            root=Path(a.root),
            progress=lambda line: print(line, file=sys.stderr, flush=True),
            allow_dirty=a.allow_dirty,
            max_excluded=a.max_excluded,
        )
    except (GateError, FirewallError) as e:
        print(f"gate.py: {e}", file=sys.stderr)
        return 2
    except GateAborted as e:
        print(f"gate.py: ABORTED ({e}); the partial summary is in {a.out}", file=sys.stderr)
        return 3
    print(json.dumps(summary, indent=2, sort_keys=True))
    # 0: readable (every unit ok, or at most --max-excluded excluded; compare.py then compares
    # on the identical (task, seed) set). 1: too many units excluded to read the gate at all.
    return 0 if summary["readable"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
