"""Service configuration, read from the environment under the PINQ_SEEK_ prefix.

Secrets are never plain fields here: `llm_api_key_env` NAMES the variable that holds the gateway
key, and the one secret field, `answer_nonce_secret`, is a SecretStr, so a Settings object can
be logged or dumped without leaking either. No `.env` file is read; a
deployment sets the environment explicitly.

Loading fails loudly rather than serving a default the operator did not mean:
- an unknown `PINQ_SEEK_*` variable (a typo would otherwise be ignored) -> SettingsError;
- a malformed egress allowlist entry -> SettingsError;
- out-of-range values -> pydantic ValidationError.
Paths are made absolute against the working directory AT LOAD, so a later chdir cannot make
the service read a different store. Base URLs may not carry credentials (userinfo); the
gateway key travels in the variable named by `llm_api_key_env`.

**File descriptors.** Each open MCP session may hold up to `SOURCE_MAX_CONNECTIONS` (16)
pooled connections plus its loop's own descriptor, and `max_mcp_sessions` bounds the open
sessions, so the process needs `fd_budget()` = max_mcp_sessions x (SOURCE_MAX_CONNECTIONS + 1)
descriptors for sources at most (64 x 17 = 1,088 by default), on top of the API's own.
`pinq-seek serve` must refuse to start when RLIMIT_NOFILE is below it (cli).

The `PINQ_SEEK_` environment prefix is reserved for the server: every variable under it must
be a Settings field. Client tools and scripts that talk to the service must use another
prefix, or the server will refuse to start in an environment they configured.

**Profiles** (`PINQ_SEEK_PROFILE`, `PROFILES`): one setting that fills coherent defaults for
every role. `gateway`: every role on the OpenAI-compatible gateway (`llm_base_url`), the
Questioner prompted (Claude Haiku 5.5 with JSON mode, one re-ask and low effort: the
measured request policy), the other roles at the production defaults (gpt-oss-120b,
drafter and answerer effort low), so a gateway API key is all a deployment needs. The profile
as a whole (Haiku Questioner with the citing answerer, generic instructions and grounding)
has not yet been measured end to end. `selfhosted`: the trained adapter on a vLLM `questioner_base_url`, the
other roles on the gateway. `custom` (the default): no profile, every route as set. A
variable set explicitly always wins over its profile default; a setting that contradicts the
profile's name (a self-hosted Questioner under `gateway`, a gateway one under `selfhosted`,
a vLLM URL or adapter sha under `gateway`) is refused, so the profile recorded with every
run is true. `production_problems()` lists everything `serve` would refuse, each with the
variable to set.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings import SettingsError as EnvParseError

from pinq_service.egress import parse_allow_host
from pinq_service.sources.base import MAX_K

ENV_PREFIX = "PINQ_SEEK_"
# A gateway role's reasoning effort (gpt-oss: harmony's "Reasoning: low|medium|high").
# "none" sends nothing: the provider's default.
ReasoningEffort = Literal["none", "low", "medium", "high"]

# The roles a base URL can be given to (`role_base_urls`). The four of a plain request come
# first; the others run only when a mode or a request asks for them.
MAIN_ROLES = ("questioner", "drafter", "answerer", "router")
# the dossier's roles -> the role their backup model is called as (`Settings.dossier_backup`)
BACKUP_OF = {
    "planner": "planner_backup",
    "assessor": "assessor_backup",
    "screener": "screener_backup",
}
ROLES = (
    *MAIN_ROLES,
    "attributor",
    "anticipator",
    "reader",
    *BACKUP_OF,
    *BACKUP_OF.values(),
)
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")  # RFC 9110 field-name


class ModelRates(BaseModel):
    """A model's price in USD per million tokens (`model_prices`)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(None, ge=0)  # None: the input rate, never a silent 0
    reasoning: float | None = Field(None, ge=0)  # None: the output rate


# free: costs nothing. unknown: its calls are left out of `cost_usd`, counted in
# `usage.cost_unknown_calls` and named in a warning; `max_cost_usd` cannot bound them.
ModelPrice = Literal["free", "unknown"] | ModelRates

_GATEWAY_MODEL = "openai/aws/gpt-oss-120b"
# The profiles' Questioners. Model ids are those of the gateway the service was measured on
# (a LiteLLM proxy serving `aws/...` names through litellm's `openai/` provider prefix);
# another gateway sets its own names (PINQ_SEEK_<ROLE>_MODEL) and, if they are not in the
# packaged table, a PINQ_SEEK_PRICE_TABLE.
PROMPTED_QUESTIONER = "openai/aws/claude-haiku-5-5"
# The trained Questioner every Seek measurement used: adapter s1,
# published on Hugging Face as
# dolev31/ProactiveInquirer-Qwen3-8B (seed 1 at the repository root). The served LoRA name
# (deploy/) and sha256(adapter_model.safetensors), which the probe requires in its served path.
TRAINED_QUESTIONER = "qwen3-8b-dpo-stacked-notdone-both-s1"
TRAINED_ADAPTER_SHA = (
    "c33d3e6e0b7fd666ef99f102e4714849367d55dcbbfc3862a906caf3ec59f5b0"  # pragma: allowlist secret
)
Profile = Literal["custom", "gateway", "selfhosted"]
_GATEWAY_ROLE_DEFAULTS: dict[str, Any] = {
    "drafter_model": _GATEWAY_MODEL,
    "answerer_model": _GATEWAY_MODEL,
    "router_model": _GATEWAY_MODEL,
    "drafter_reasoning_effort": "low",
    "answerer_reasoning_effort": "low",
    "router_reasoning_effort": "none",
}
# What each profile sets for a field that is not given. `selfhosted` also defaults
# self_hosted_models to the resolved Questioner, and the adapter sha to the measured one
# whenever the Questioner is the measured one, named or defaulted (Settings._apply_profile).
PROFILES: dict[str, dict[str, Any]] = {
    "custom": {},
    "gateway": {
        "questioner_model": PROMPTED_QUESTIONER,
        "self_hosted_models": (),
        "questioner_reasoning_effort": "auto",  # low on the gateway
        "questioner_json_mode": "auto",  # on on the gateway
        "questioner_reask": True,
        **_GATEWAY_ROLE_DEFAULTS,
    },
    "selfhosted": {
        "questioner_model": TRAINED_QUESTIONER,
        "questioner_reasoning_effort": "auto",  # none: thinking off on vLLM
        "questioner_json_mode": "auto",  # off: called exactly as trained
        **_GATEWAY_ROLE_DEFAULTS,
    },
}
# Context grounding asks come ON TOP of the Questioner's max_questions, so a run resolves at
# most models.MAX_QUESTIONS + MAX_GROUNDING_ASKS questions (16 + 2).
MAX_GROUNDING_ASKS = 2
# Gateway routes measured to accept response_format json_object (measured: Claude Haiku
# 5.5 as the Questioner in JSON mode). attribution_json_mode "auto" turns JSON mode on for
# these only; "on" forces it (the readiness probe then sends the attributor's probe in JSON
# mode, so a route that refuses it keeps the service not ready).
JSON_MODE_MODELS: tuple[str, ...] = ("openai/aws/claude-haiku-5-5",)
# A fixed value for development and tests ONLY: require_production() refuses it.
DEV_NONCE_SECRET = "seek-dev-nonce-secret-not-for-production"  # pragma: allowlist secret


# The environment a Settings is read from: os.environ, unless `Settings.from_env` names one.
_ENV: ContextVar[Mapping[str, str] | None] = ContextVar("pinq_seek_settings_env", default=None)


class SettingsError(ValueError):
    """The configuration is valid as data but unusable for the requested mode."""


def env_name(field: str) -> str:
    """The environment variable that sets `field`."""
    return f"{ENV_PREFIX}{field.upper()}"


def describe_invalid(e: ValidationError) -> str:
    """A Settings ValidationError as one line: each variable and what is wrong with it, never
    the value (it may be a credential)."""
    out = []
    for err in e.errors(include_input=False, include_url=False, include_context=False):
        loc = [str(p) for p in err["loc"]]
        where = env_name(loc[0]) + "".join(f".{p}" for p in loc[1:]) if loc else ""
        msg = str(err["msg"]).removeprefix("Value error, ")
        out.append(f"{where}: {msg}" if where else msg)
    return "; ".join(out)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        extra="forbid",
        frozen=True,
        # A rejected base URL may carry the credential it was rejected for.
        hide_input_in_errors=True,
    )

    # --- model routes (one per role)
    # Defaults for every role at once (PROFILES); an explicit variable overrides its default.
    profile: Profile = "custom"
    questioner_model: str = ""
    questioner_adapter_sha: str = ""
    questioner_base_url: str = ""
    drafter_model: str = _GATEWAY_MODEL
    answerer_model: str = _GATEWAY_MODEL
    router_model: str = _GATEWAY_MODEL
    # citing: per-claim [E#] citations (answerer.CitingAnswerer). frozen: the paper's
    # FrozenLLMAnswerer exactly, for parity runs; its citations are "all evidence shown".
    # attributed: the frozen answer, unchanged, then one attribution call that adds [E#]
    # markers after the sentences the evidence supports (attribution.AttributingAnswerer).
    # brief: verbatim source findings, a computed status and a labelled answer, one call plus
    # at most one repair (brief.BriefAnswerer).
    answerer_mode: Literal["citing", "frozen", "attributed", "brief"] = "citing"
    # The citing answerer's template, by name (answerer.TEMPLATES). citing_v1: an earlier
    # measured template (898268a4...), kept selectable for measurement. citing_v2:
    # v1 plus the caller-context rules; the default
    # (docs/SEEK.md, "Request and response").
    answer_template: Literal["citing_v1", "citing_v2"] = "citing_v2"
    # Per gateway role: sent as `reasoning_effort` (in the request's extra_body, llm.py) only
    # when not "none". Drafter and answerer default to "low", after a measurement
    # (musique, 100 units: no metric decided worse; p50 latency 23.6 -> 15.9 s); the router
    # keeps the provider's default (docs/SEEK.md, "Latency").
    drafter_reasoning_effort: ReasoningEffort = "low"
    answerer_reasoning_effort: ReasoningEffort = "low"
    router_reasoning_effort: ReasoningEffort = "none"
    # The attribution call of answerer_mode "attributed": its model ("" = answerer_model)
    # and reasoning effort
    attribution_model: str = ""
    attributor_reasoning_effort: ReasoningEffort = "low"
    # Verified attribution (attribution.py, seek-attribution-v5): ONE re-ask listing only the
    # claims still unresolved after the first reply, deadline-bounded, counted and charged;
    # JSON mode (response_format json_object) on the attribution calls: auto = on only for
    # an attribution model in JSON_MODE_MODELS (the gateway was measured to take it).
    attribution_reask: bool = True
    attribution_json_mode: Literal["auto", "on", "off"] = "auto"
    # answerer_mode "brief": JSON mode on its calls (auto: the answerer model is in
    # JSON_MODE_MODELS, as attribution_json_mode), and the MCP text's rendering of the
    # gathered sources (rendering only: not in run identity).
    brief_json_mode: Literal["auto", "on", "off"] = "auto"
    # answerer_mode "brief": its answer rule, the prompt pair it renders (brief.ANSWER_RULES;
    # run identity). strict: "answer" is null unless the evidence supports an answer (the
    # original rule of the brief mode). best: the best answer whenever any evidence item bears on
    # the task, null only when none does.
    brief_answer_rule: Literal["strict", "best"] = "strict"
    brief_source_chars: int = Field(240, ge=0)
    brief_sources_budget_chars: int = Field(6000, ge=0)
    # Result format `evidence` (docs/SEEK_EVIDENCE_FORMAT.md), named per request
    # or per MCP connection, never an `answerer_mode`: the most characters of passage text its
    # digest returns (evidence_digest.py). The operator's bound, not the agent's; rendering
    # only, so not in run identity. 6000 is the offline measurement's default (that note, "The
    # size bound"); a bound under `unit_chars` can return an empty digest over a full pack.
    evidence_digest_chars: int = Field(6000, ge=1)
    # `also_needed` (anticipate.py), opt-in per request (want.anticipate) or
    # per MCP connection (/mcp?anticipate=on|control); nothing here runs unless a request asks.
    # The two roles' models ("" = answerer_model, as attribution_model) and reasoning efforts;
    # the most questions the anticipator may propose (m); the time that must be left before
    # the deadline, after the answer, for the phase to start (else skipped_deadline).
    anticipator_model: str = ""
    reader_model: str = ""
    anticipator_reasoning_effort: ReasoningEffort = "low"
    reader_reasoning_effort: ReasoningEffort = "low"
    anticipate_questions: int = Field(3, ge=1, le=5)
    anticipate_min_s: float = Field(12.0, ge=0)
    # `linked` (linked.py, docs/SEEK_LINKED.md "Volume"), opt-in per request
    # (want.linked) or per MCP connection (/mcp?linked=on); nothing here is read unless a
    # request asks, and no request field can raise them. The most links shown, the most
    # characters of cue, title and quote over all of them, the longest single quote, the
    # results read per lookup, and the time that must be left before the deadline, after the
    # answer, for lookups to start (else the references come back `not_searched`).
    linked_max_links: int = Field(3, ge=1, le=10)
    linked_max_chars: int = Field(2000, ge=200, le=20000)
    linked_quote_chars: int = Field(600, ge=80, le=1200)
    linked_k: int = Field(10, ge=1, le=50)
    linked_min_s: float = Field(8.0, ge=0)
    # Result format `dossier` (dossier.py, docs/SEEK_DOSSIER.md "Controls"), named per
    # request (want.format) or per MCP connection (/mcp?format=dossier); nothing here is read
    # otherwise, and no request field or tool argument can change any of it. The two roles'
    # models ("" = the Questioner's on a gateway, else the answerer's) and reasoning efforts: the planner names the follow-up
    # searches, the assessor reads the passages and gives each a verdict.
    dossier_planner_model: str = ""
    dossier_assessor_model: str = ""
    # The model that is asked once when a role's own model fails or sends an empty reply (which is
    # what a provider's content filter sends): "" = the answerer's, "none" = no second model. It
    # runs at the role's effort; it is not used where it is the role's own model.
    dossier_backup_model: str = ""
    # The model that sorts the passages the lookups find beyond the first ("" = the assessor's).
    # When it and its backup fail, the passages the search ranked first are read.
    dossier_screener_model: str = ""
    dossier_planner_reasoning_effort: ReasoningEffort = "low"
    dossier_screener_reasoning_effort: ReasoningEffort = "low"
    dossier_assessor_reasoning_effort: ReasoningEffort = "low"
    # When the Questioner asks in this format. "auto", the default before: the passages of the first
    # lookups and the follow-up are judged first, and it asks only when they do not settle the
    # request; then all that was found is judged again. "always": it asks first, and all is judged
    # once. "directed": what the first reading says is missing is searched for at once, and one last
    # call reads what that found beside what may matter. It asks only when something that a document
    # would state is missing after that too, there is no answer, or that call failed; then one more
    # such call reads what it found.
    # With no questions (below), "directed" takes three steps of model calls in a row at most, one
    # more with `dossier_screen_passages`, one more with `dossier_how_to_pages`, and one more for each
    # of `dossier_missing_rounds` over the first.
    dossier_questioner: Literal["auto", "always", "directed"] = "directed"
    # With "directed", how often what is missing may be searched for, each time with one more last call
    # that reads what was found: a fact behind two others can only be named when both are known. Each
    # round over the first adds one step to those. It ends when the request is settled, when nothing
    # is missing that was not searched for, when nothing new is found, or at a limit, which is named.
    dossier_missing_rounds: int = Field(1, ge=1, le=4)
    # The most questions it asks (0: none, and no first question from the situation either; unset: 0
    # with "directed", 8 with the others). The request's own limit binds too.
    dossier_max_questions: int | None = Field(None, ge=0, le=16)
    # The most sentences of the caller's situation looked up in the applicability index (0: no
    # such lookup), the most follow-up searches (0: no planner call), the most passages the
    # assessor reads (at 100 or fewer without a sort, each search asks for only its first few) and
    # the most checks returned. Between the lookups and the assessor, the most passages that the
    # screener sorts first (0: no sort, all that was found is judged): for an assessor that is dear
    # to run, with `dossier_max_passages` lowered to what it should read.
    dossier_situation_queries: int = Field(12, ge=0, le=24)
    dossier_follow_ups: int = Field(6, ge=0, le=10)
    dossier_screen_passages: int = Field(0, ge=0, le=400)
    dossier_max_passages: int = Field(300, ge=5, le=400)
    # The most of those one verdict call reads: more are judged by several calls side by side (0:
    # always one call).
    dossier_assess_part: int = Field(40, ge=0, le=150)
    dossier_max_checks: int = Field(10, ge=1, le=20)
    # Characters of passage text returned: the passages the result cites, then (0: none) the
    # others it found.
    dossier_passage_chars: int = Field(8000, ge=0, le=100000)
    dossier_other_chars: int = Field(0, ge=0, le=100000)
    # The most pages added after the result, in a part of their own, that tell how to do a step it requires (0:
    # none, and no call): how_to.py. One call of the planner's model.
    dossier_how_to_pages: int = Field(0, ge=0, le=10)
    # A draft in mode "ask" (ask.py): the most queries of its Questioner, the most passages that its
    # Drafter reads, how often the documents are searched (2: once more for what the Drafter says is
    # missing, with a second call of it), and whose model drafts. Askers, 2: the planner of the other modes asks at
    # the same time, without the reply before it: the same subject in other words finds other pages.
    dossier_ask_askers: int = Field(1, ge=1, le=2)
    dossier_ask_questions: int = Field(8, ge=1, le=16)
    dossier_ask_passages: int = Field(60, ge=1, le=100)
    dossier_ask_looks: int = Field(1, ge=1, le=2)
    dossier_ask_drafter: Literal["assessor", "drafter"] = "assessor"
    # What a draft leaves out goes out only after a check, sentence by sentence, against the page that each rests on
    # (check.py): one more call of the assessor's model, which leaves a sentence, corrects it or drops it. Without its
    # reply no point is given.
    dossier_check_points: bool = True
    # Time kept for the format's own steps, each at most half of the deadline: the questions stop
    # this long before it, and the first reading's follow-up and sort this long before it, for the
    # assessor (half of `dossier_reserve_s` at most when they come after questions).
    dossier_reserve_s: float = Field(25.0, ge=0)
    dossier_assess_reserve_s: float = Field(25.0, ge=0)
    # One planner or assessor call's own timeout. The assessor writes a verdict per passage, so
    # it runs longer than `llm_timeout_s` allows; cutting it there would only start it over.
    dossier_llm_timeout_s: float = Field(45.0, gt=0)
    # A GATEWAY Questioner's reasoning effort (one not in self_hosted_models, e.g. Claude
    # Haiku as the paper's prompted comparator). A self-hosted Questioner runs with thinking
    # off on vLLM and refuses one. "auto" (the default): low for a gateway Questioner
    # (measured: fewer malformed replies), none for the
    # self-hosted one (`questioner_effort`).
    questioner_reasoning_effort: Literal["auto", "none", "low", "medium", "high"] = "auto"
    # A GATEWAY Questioner's request policy (questioner.GatewayQuestionerLLM; measured:
    # prompted Haiku replied with prose instead of the JSON action on 19.25% of MuSiQue
    # runs). json mode: response_format json_object on its calls; auto = on for a gateway
    # Questioner, and never for the self-hosted one ("on" is refused there). re-ask: ONE
    # re-ask with a fixed correction on a malformed reply, counted and charged; gateway only.
    # Both are on by default (measured: malformed
    # 19.25% -> 2.25% on MuSiQue, neither answer_correct nor coverage decided negative).
    questioner_json_mode: Literal["auto", "on", "off"] = "auto"
    questioner_reask: bool = True
    llm_base_url: str = ""
    llm_api_key_env: str = "LITELLM_API_KEY"
    # Any OpenAI-compatible provider (docs/SEEK_CONTROLS.md, "Models and the provider"). Each is
    # empty by default, and then every request is what it was without it.
    # The HTTP header that carries the gateway key, for a provider that does not read
    # `Authorization: Bearer` ("" = the bearer token).
    llm_api_key_header: str = ""
    # role (ROLES) -> its base URL, for a provider that serves each model at a URL of its own; a
    # role not named uses llm_base_url. The gateway key is sent to these URLs too.
    role_base_urls: dict[str, str] = Field(default_factory=dict)
    # model id -> its price, over the price table: "free", "unknown", or rates (ModelRates).
    model_prices: dict[str, ModelPrice] = Field(default_factory=dict)
    # model id -> fields that every request to it carries, over the role's own reasoning effort. For
    # what a provider wants said in its own way: a model that thinks unless it is told not to
    # ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": false}}).
    model_extra_body: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # The questioner's own host (questioner_base_url) gets ITS key, named here, never the
    # gateway's. "" (the default): the questioner host gets no credential (a self-hosted vLLM
    # needs none). A questioner routed through the gateway (no questioner_base_url) uses the
    # gateway key, since the gateway is then its host.
    questioner_api_key_env: str = ""
    # "" -> the table shipped in the package (pinq_service/data/price_table.json, the
    # 2026-09 table); a path overrides it (absolute at load). The served Questioner is
    # usually absent from the gateway's table: list it in self_hosted_models.
    price_table: str = ""
    # Models we serve ourselves (the Questioner on vLLM), priced at zero for cost accounting.
    # Only the Questioner route may be self-hosted (llm.load_price_table refuses a gateway
    # model here: zero-pricing it would make its spend a silent $0).
    self_hosted_models: tuple[str, ...] = ()
    # Keys the citing answerer's per-item fence nonce (HMAC). The one secret on Settings: a
    # SecretStr, so a dump or repr shows "**********". require_production() refuses the dev
    # default.
    answer_nonce_secret: SecretStr = SecretStr(DEV_NONCE_SECRET)

    # --- time
    call_timeout_s: float = Field(8.0, gt=0)
    llm_timeout_s: float = Field(25.0, gt=0)
    llm_max_attempts: int = Field(2, ge=1)  # per model call (the research client's is 8)
    llm_retry_initial_wait_s: float = Field(0.5, ge=0)  # exponential backoff start (research: 4)
    answer_reserve_s: float = Field(6.0, ge=0)
    answer_grace_s: float = Field(2.0, ge=0)  # the answer call may end this far past the deadline
    # The citation repair call is sent only with at least this much time left (and at least
    # as long as this run's first answer call took): answerer.CitingAnswerer.
    answer_repair_min_s: float = Field(3.0, ge=0)
    # Model-call worker threads alive per process, running or abandoned at their deadline; at
    # the bound new calls are refused (a degraded run, or 503 before the first question):
    # deadline.AbandonedCalls. At least pool_size, so live runs alone never reach it; the calls
    # a dossier has at once beyond the first are allowed for on top (dossier.sort_calls - 1 per run).
    llm_max_abandoned_calls: int = Field(64, ge=1)
    turn_estimate_s: float = Field(6.0, ge=0)  # one turn, until this run has measured one
    # When a request names no deadline. 60 s comes from a load measurement: with 30 s too many
    # runs were stopped by the deadline (docs/SEEK.md, "Latency"). The floor is
    # answer_reserve_s + turn_estimate_s.
    default_deadline_ms: int = Field(60000, ge=2000, le=300000)  # Limits.deadline_ms bounds

    # --- loop shape
    pool_size: int = Field(32, ge=1)
    max_runs_per_tenant: int = Field(8, ge=1)  # of pool_size, so one tenant cannot hold them all
    io_threads: int = Field(16, ge=1)  # store and tenants-file I/O, off the default executor
    default_max_questions: int = Field(8, ge=1)
    # Repeats of one (normalised) question the guard lets the loop execute before it stops
    # the run "repeat_guard" (guards.GuardedInquirer). 0 = stop on the first repeat (v1),
    # the default: allowance 1 was measured and NOT adopted, since the
    # StrategyQA parity gap persists without the repeat-guard units (docs/SEEK.md).
    repeat_allowance: int = Field(0, ge=0)
    # Context grounding (grounding.py): with caller context, the service issues its own
    # deterministic ask(s) derived from the context before the policy's first act, resolved
    # and charged like any question but on top of max_questions (the policy keeps its
    # questions) and reported as usage.grounding_asks. Why:
    # the trained Questioner skips the hop a context covers and the citing answerer then
    # cannot cite it. On by default
    # (measured: gate 2 passes on all three suites; the 2Wiki gain is the grounding's).
    context_grounding: bool = True
    context_grounding_max_asks: int = Field(1, ge=1, le=MAX_GROUNDING_ASKS)
    max_questions_limit: int = Field(16, ge=1, le=16)  # Limits.max_questions bound
    unit_chars: int = Field(1200, ge=1)
    k: int = Field(5, ge=1, le=MAX_K)  # a search tool's k is at most MAX_K (sources.base)
    router_calls: int = Field(1, ge=0)
    max_tool_output_bytes: int = Field(65536, ge=1)
    max_mcp_sessions: int = Field(64, ge=1)  # open MCP sessions per process
    max_mcp_sessions_per_tenant: int = Field(16, ge=1)  # of those, per tenant
    max_inflight_per_tenant: int = Field(64, ge=1)  # running tool calls per tenant (of 256)
    # Loaded collections, in ESTIMATED INDEX BYTES (sources.hosted.INDEX_BYTES_PER_DOC_BYTE x
    # docs bytes): 1.5 GiB fits a 4 GiB pod with headroom for runs and one index build.
    hosted_cache_bytes: int = Field(int(1.5 * 2**30), ge=1)
    # One collection's docs, at register: 64 MiB docs is about 1 GiB of index, which fits.
    hosted_max_collection_bytes: int = Field(64 * 2**20, ge=1)

    # --- storage
    runstore_dir: Path = Path("var/seek/runs")
    collections_dir: Path = Path("var/seek/collections")
    tenants_file: Path = Path("var/seek/tenants.json")
    run_ttl_s: float = Field(30 * 86400.0, gt=0)  # stored runs are deleted after this
    idempotency_ttl_s: float = Field(86400.0, gt=0)  # then the same key runs again
    sweep_interval_s: float = Field(3600.0, gt=0)
    # A superseded hosted-collection docs file is kept this long for readers still holding
    # the old manifest, then collected by the sweeper (sources.hosted).
    hosted_gc_grace_s: float = Field(600.0, ge=0)

    # --- egress (SSRF policy for caller-supplied source URLs)
    egress_allow_hosts: list[str] = Field(default_factory=list)
    egress_allow_private: bool = False
    egress_allow_ports: tuple[Annotated[int, Field(ge=1, le=65535)], ...] = ()
    # dnspython: bounded, thread-free lookups (default). system: getaddrinfo (reads /etc/hosts)
    # on a small thread pool; a hung OS lookup holds a thread. See egress module docstring.
    dns_resolver: Literal["dnspython", "system"] = "dnspython"

    # --- the HTTP/MCP edge
    max_body_bytes: int = Field(262144, ge=1024)  # request bodies, enforced before parsing
    body_read_timeout_s: float = Field(10.0, gt=0)  # a body must arrive within this (408)
    max_header_bytes: int = Field(16384, ge=1024)  # uvicorn h11_max_incomplete_event_size
    keep_alive_timeout_s: float = Field(5.0, gt=0)
    # Concurrent connections uvicorn accepts (limit_concurrency). None: 1024, lowered at
    # serve time to what RLIMIT_NOFILE leaves (cli.fd_plan). At the cap uvicorn answers 503
    # to everything, /healthz included: keep it well above pool_size + the requests expected
    # to wait (duplicates, streams), or a liveness probe can kill a merely busy replica.
    # uvicorn has no header-read timeout: a fronting proxy with header and body timeouts is
    # required.
    max_connections: int | None = Field(None, ge=1)
    # The readiness check (api.app.probe_loop). Every `probe_interval_s` it reads the model hosts'
    # free `/models` listing; it calls the models only when that changed, after a run whose model
    # call failed, and every `probe_completion_interval_s`: an idle service costs next to nothing.
    probe_interval_s: float = Field(60.0, gt=0)
    probe_completion_interval_s: float = Field(3600.0, gt=0)
    probe_failures_to_unready: int = Field(3, ge=1)  # consecutive, after the first pass
    # On shutdown, runs in flight get this long to finish, from their own start (> the longest
    # run, 300 s deadline + answer_grace_s + closing sources), and their callers their answers;
    # then their idempotency claims are released (such a run may still complete while a retry runs
    # elsewhere). uvicorn waits as long for the open requests: together about this, not twice it.
    shutdown_grace_s: float = Field(330.0, ge=0)
    # When set, GET /metrics needs `Authorization: Bearer <metrics_token>`. Either way the
    # endpoint must be reachable only from the monitoring network (tenant ids are labels).
    metrics_token: SecretStr | None = None
    # Latency (docs/SEEK.md, "Latency"): send a turn's drafter calls, resolve and draft,
    # together (events.EventDrafter). Both read the same evidence and neither reads the other's
    # reply, so the requests are the serial path's; the ledger keeps the serial order. Off (the
    # default): one after the other, as the research loop sends them.
    overlap_drafter: bool = False

    # --- hybrid retrieval (opt-in per collection, recorded in its manifest: docs/SEEK_HYBRID.md)
    # The embedder spec `pinq-seek index` uses when `--embed` is not given (fastembed,
    # fastembed:<model>, litellm:<model>@<dimension>); None: BM25 only, unless `--embed` says.
    embedder: str | None = None
    # Where fastembed keeps its model files, for `index --embed` and for embedding the queries
    # of hybrid collections (None: fastembed's own default, a temporary directory).
    embed_cache_dir: Path | None = None
    # The threads fastembed computes with, for the index and for the queries. None: as many as the
    # cores this process may use (cores.py), and onnxruntime's own number when nothing limits it.
    embed_threads: int | None = Field(None, ge=1)
    # A litellm embedder's endpoint, and the variable that holds its key (never the key).
    embed_api_base: str | None = None
    embed_api_key_env: str | None = None

    # --- applicability index (opt-in per collection, recorded in its manifest:
    # docs/SEEK_APPLIES.md). Read by `pinq-seek index` only: no model is called at question time.
    # The model that writes whom each passage applies to when `--applies-to` is not given, at
    # llm_base_url with the gateway key, priced by price_table; "" or "none": no index.
    applies_model: str = ""
    applies_reasoning_effort: ReasoningEffort = "low"
    applies_concurrency: int = Field(4, ge=1, le=64)  # its calls in flight at once

    @classmethod
    def from_env(cls, env: Mapping[str, str], **values: Any) -> Self:
        """Settings read from `env` instead of os.environ (nothing of os.environ's is read):
        `pinq-seek doctor` checks the environment it is given."""
        token = _ENV.set(env)
        try:
            return cls(**values)
        finally:
            _ENV.reset(token)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        env = _ENV.get()
        if env is not None and isinstance(env_settings, EnvSettingsSource):
            # the same source (prefix, JSON parsing of complex fields), over the given mapping;
            # case-insensitive like the default source (Settings is not case_sensitive)
            env_settings.env_vars = {k.lower(): v for k, v in env.items()}
        return (init_settings, env_settings, dotenv_settings, file_secret_settings)

    def __init__(self, **values: Any) -> None:
        environ = _ENV.get()
        environ = os.environ if environ is None else environ
        unknown = sorted(
            k
            for k in environ
            if k.upper().startswith(ENV_PREFIX)
            and k[len(ENV_PREFIX) :].lower() not in type(self).model_fields
        )
        if unknown:
            raise SettingsError(f"unknown {ENV_PREFIX}* variable(s): {', '.join(unknown)}")
        try:
            super().__init__(**values)
        except EnvParseError as e:  # a list or a mapping that is not JSON
            named = re.search(r'field "(\w+)"', str(e))
            var = env_name(named.group(1)) if named else f"a {ENV_PREFIX}* variable"
            raise SettingsError(
                f'{var} is not valid JSON: a list is written ["a", "b"] and a mapping '
                '{"a": "b"} (in single quotes in a shell)'
            ) from None
        bad = []
        for entry in self.egress_allow_hosts:
            try:
                parse_allow_host(entry)
            except ValueError as e:
                bad.append(str(e))
        if bad:
            raise SettingsError("; ".join(bad))

    @field_validator("llm_api_key_header", mode="after")
    @classmethod
    def _a_header_name(cls, name: str) -> str:
        if name and not _HEADER_NAME.fullmatch(name):
            raise ValueError("not an HTTP header name (the NAME of the header, not the key)")
        return name

    @field_validator("model_extra_body", mode="after")
    @classmethod
    def _no_field_of_ours(cls, bodies: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        ours = {"model", "messages", "stream", "max_tokens", "temperature"}
        for model, body in bodies.items():
            if taken := sorted(ours & set(body)):
                raise ValueError(
                    f"model_extra_body of {model!r} has {', '.join(taken)}, set by the service"
                )
        return bodies

    @field_validator("role_base_urls", mode="after")
    @classmethod
    def _role_urls(cls, urls: dict[str, str]) -> dict[str, str]:
        unknown = sorted(set(urls) - set(ROLES))
        if unknown:
            raise ValueError(f"unknown role(s) {', '.join(unknown)}; the roles: {', '.join(ROLES)}")
        for role, url in urls.items():
            cls._no_url_credentials(url)
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"the {role}'s URL must start with http:// or https://")
        return urls

    @field_validator("questioner_base_url", "llm_base_url", mode="after")
    @classmethod
    def _no_url_credentials(cls, url: str) -> str:
        try:
            parts = urlsplit(url)
            has_userinfo = parts.username is not None or parts.password is not None
        except ValueError:
            raise ValueError("malformed base URL") from None
        if has_userinfo or "@" in parts.netloc:
            raise ValueError("credentials in a base URL are not allowed; use llm_api_key_env")
        return url

    @field_validator("answer_nonce_secret", "metrics_token", mode="after")
    @classmethod
    def _strip_secret(cls, secret: SecretStr | None) -> SecretStr | None:
        # `echo x > file` and `kubectl create secret --from-file` keep a trailing newline;
        # a secret that differs from the configured one by it fails every comparison.
        return None if secret is None else SecretStr(secret.get_secret_value().strip())

    @field_validator("metrics_token", mode="after")
    @classmethod
    def _real_metrics_token(cls, token: SecretStr | None) -> SecretStr | None:
        # An empty token (an env file's `PINQ_SEEK_METRICS_TOKEN=`) would be matched by a
        # request with no credentials: /metrics would look guarded and be open.
        if token is not None and not token.get_secret_value():
            raise ValueError("metrics_token is empty: set a token or unset the variable")
        return token

    @field_validator("runstore_dir", "collections_dir", mode="after")
    @classmethod
    def _absolute(cls, path: Path) -> Path:
        return path.expanduser().resolve()

    @field_validator("tenants_file", mode="after")
    @classmethod
    def _absolute_tenants(cls, path: Path) -> Path:
        # Its links are not followed here: Kubernetes mounts a Secret as links and swaps them when it
        # changes, and the file must be found again after that.
        return Path(os.path.abspath(path.expanduser()))

    @field_validator("embed_cache_dir", mode="after")
    @classmethod
    def _absolute_cache(cls, path: Path | None) -> Path | None:
        return path.expanduser().resolve() if path is not None else None

    @field_validator("price_table", mode="after")
    @classmethod
    def _absolute_table(cls, path: str) -> str:
        return str(Path(path).expanduser().resolve()) if path else path

    @property
    def questioner_on_gateway(self) -> bool:
        """The Questioner is a gateway model (not in self_hosted_models): it goes to the
        gateway with the gateway key, never gets vLLM's thinking switch, and is probed with
        one tiny completion. `questioner_base_url` is then not used."""
        return self.questioner_model not in self.self_hosted_models

    def base_url_for(self, role: str) -> str:
        """The base URL a gateway role is called at: its own (`role_base_urls`), else
        `llm_base_url`. A role that runs on the answerer's model because it names none
        (attributor, anticipator, reader) runs at the answerer's URL; the dossier's roles
        (planner, assessor) at that of the role whose model they take (`_dossier_model`), and
        its screener at the assessor's; the pages that tell how (`how_to`) at the planner's."""
        if role == "how_to":
            return self.base_url_for("planner")
        if role == "screener" and not self.dossier_screener_model:
            return self.role_base_urls.get(role) or self.base_url_for("assessor")
        url = self.role_base_urls.get(role)
        if url is None and role in ("attributor", "anticipator", "reader"):
            named = "attribution_model" if role == "attributor" else f"{role}_model"
            if not getattr(self, named):
                url = self.role_base_urls.get("answerer")
        elif url is None and role in ("planner", "assessor"):
            if not getattr(self, f"dossier_{role}_model"):
                owner = "questioner" if self.questioner_on_gateway else "answerer"
                url = self.role_base_urls.get(owner)
        elif role in BACKUP_OF.values() and not self.dossier_backup_model:
            url = self.role_base_urls.get("answerer")
        return url or self.llm_base_url

    @property
    def questioner_effort(self) -> str:
        """The Questioner's effective reasoning effort: "auto" is low on the gateway and
        none (nothing sent) for the self-hosted Questioner."""
        if self.questioner_reasoning_effort == "auto":
            return "low" if self.questioner_on_gateway else "none"
        return self.questioner_reasoning_effort

    @property
    def questioner_json(self) -> bool:
        """JSON mode on the Questioner's calls (gateway Questioner only)."""
        if self.questioner_json_mode == "auto":
            return self.questioner_on_gateway
        return self.questioner_json_mode == "on" and self.questioner_on_gateway

    @property
    def attribution_json(self) -> bool:
        """JSON mode on the attribution calls (answerer_mode "attributed")."""
        if self.attribution_json_mode == "auto":
            return (self.attribution_model or self.answerer_model) in JSON_MODE_MODELS
        return self.attribution_json_mode == "on"

    @property
    def brief_json(self) -> bool:
        """JSON mode on the brief answerer's calls (answerer_mode "brief")."""
        if self.brief_json_mode == "auto":
            return self.answerer_model in JSON_MODE_MODELS
        return self.brief_json_mode == "on"

    @property
    def anticipator_route(self) -> str:
        """The anticipator's model (`also_needed`): anticipator_model, else answerer_model."""
        return self.anticipator_model or self.answerer_model

    @property
    def reader_route(self) -> str:
        """The reader's model (`also_needed`): reader_model, else answerer_model."""
        return self.reader_model or self.answerer_model

    @property
    def _dossier_model(self) -> str:
        """The dossier roles' default: the Questioner's model when it runs on the gateway (the
        `gateway` profile's Claude Haiku 5.5 keeps far more of what applies than its gpt-oss-120b
        answerer: docs/SEEK_DOSSIER.md), else the answerer's (a self-hosted Questioner is
        trained to ask, not to judge)."""
        return self.questioner_model if self.questioner_on_gateway else self.answerer_model

    @property
    def planner_route(self) -> str:
        """The planner's model (`dossier`): dossier_planner_model, else `_dossier_model`."""
        return self.dossier_planner_model or self._dossier_model

    @property
    def assessor_route(self) -> str:
        """The assessor's model (`dossier`): dossier_assessor_model, else `_dossier_model`."""
        return self.dossier_assessor_model or self._dossier_model

    @property
    def screener_route(self) -> str:
        """The screener's model (`dossier`): dossier_screener_model, else the assessor's."""
        return self.dossier_screener_model or self.assessor_route

    @property
    def how_to_route(self) -> str:
        """The model that names the pages which tell how (`dossier_how_to_pages`): the planner's; "": off."""
        return self.planner_route if self.dossier_how_to_pages else ""

    def dossier_backup(self, role: str) -> str:
        """The model that is asked when the `planner`, the `screener` or the `assessor` cannot reply;
        "": none."""
        if self.dossier_backup_model == "none":
            return ""
        model = self.dossier_backup_model or self.answerer_model
        own = {"planner": self.planner_route, "screener": self.screener_route}
        return "" if model == own.get(role, self.assessor_route) else model

    def dossier_questions(self) -> int:
        """The most questions a `dossier` run asks: `dossier_max_questions`, else the order's own default."""
        if self.dossier_max_questions is not None:
            return self.dossier_max_questions
        return 0 if self.dossier_questioner == "directed" else 8

    def dossier_cutoff_reserve_s(self, deadline_s: float) -> float:
        """How long before a `dossier` run's deadline its questions stop: `dossier_reserve_s`,
        at most half of the deadline, never under `answer_reserve_s`."""
        return max(self.answer_reserve_s, min(self.dossier_reserve_s, deadline_s / 2))

    def dossier_lookups_reserve_s(self, deadline_s: float, *, asked: bool = False) -> float:
        """How long before the deadline the format's own searches and its sort stop:
        `dossier_assess_reserve_s`, which is the verdicts' time, within the same bounds. After
        questions (`asked`) at most half of the time that the questions left."""
        kept = self.dossier_assess_reserve_s
        if asked:
            kept = min(kept, self.dossier_cutoff_reserve_s(deadline_s) / 2)
        return max(self.answer_reserve_s, min(kept, deadline_s / 2))

    @property
    def questioner_reasks_enabled(self) -> bool:
        """One re-ask on a malformed Questioner reply (gateway Questioner only)."""
        return self.questioner_reask and self.questioner_on_gateway

    @model_validator(mode="before")
    @classmethod
    def _apply_profile(cls, data: Any) -> Any:
        """Fill the profile's defaults for the fields not given (by argument or variable)."""
        if not isinstance(data, Mapping):
            return data
        profile = data.get("profile", "custom")
        defaults = PROFILES.get(profile) if isinstance(profile, str) else None
        if not defaults:
            return data  # custom, or an unknown name the field's own validation refuses
        out = dict(data)
        for key, value in defaults.items():
            out.setdefault(key, value)
        if profile == "selfhosted":
            out.setdefault("self_hosted_models", (out["questioner_model"],))
            if out["questioner_model"] == TRAINED_QUESTIONER:  # another adapter's is not it
                out.setdefault("questioner_adapter_sha", TRAINED_ADAPTER_SHA)
        return out

    @model_validator(mode="after")
    def _profile_is_true(self) -> Self:
        """The profile names what runs: a setting that contradicts it is refused."""
        if self.profile == "gateway":
            if not self.questioner_on_gateway:
                raise ValueError(
                    "PINQ_SEEK_PROFILE=gateway runs the Questioner on the gateway, but "
                    f"{env_name('self_hosted_models')} lists it: remove it there, or use "
                    "PINQ_SEEK_PROFILE=selfhosted"
                )
            for field in ("questioner_base_url", "questioner_adapter_sha"):
                if getattr(self, field):
                    raise ValueError(
                        f"{env_name(field)} is set, but PINQ_SEEK_PROFILE=gateway sends the "
                        f"Questioner to {env_name('llm_base_url')}: unset it, or use "
                        "PINQ_SEEK_PROFILE=selfhosted"
                    )
        if self.profile == "selfhosted" and self.questioner_on_gateway:
            raise ValueError(
                "PINQ_SEEK_PROFILE=selfhosted serves the Questioner on vLLM, but "
                f"{env_name('self_hosted_models')} does not list "
                f"{env_name('questioner_model')}: list it there (or leave it unset), or use "
                "PINQ_SEEK_PROFILE=gateway"
            )
        return self

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if "questioner" in self.role_base_urls and not self.questioner_on_gateway:
            raise ValueError(
                f"{env_name('role_base_urls')} names the questioner, but it is self-hosted: its "
                f"URL is {env_name('questioner_base_url')} (the gateway key is not sent to it)"
            )
        if self.questioner_json_mode == "on" and not self.questioner_on_gateway:
            raise ValueError(
                "questioner_json_mode on applies to a gateway Questioner only; the self-hosted "
                "one is called exactly as trained"
            )
        if (
            self.questioner_reasoning_effort not in ("none", "auto")
            and not self.questioner_on_gateway
        ):
            raise ValueError(
                "questioner_reasoning_effort applies to a gateway Questioner only; the "
                "self-hosted one runs with thinking off"
            )
        if self.default_max_questions > self.max_questions_limit:
            raise ValueError(
                f"default_max_questions ({self.default_max_questions}) exceeds "
                f"max_questions_limit ({self.max_questions_limit})"
            )
        if self.llm_max_abandoned_calls < self.pool_size:
            raise ValueError(
                f"llm_max_abandoned_calls ({self.llm_max_abandoned_calls}) is below pool_size "
                f"({self.pool_size}): runs making one call each would be refused with no "
                "call abandoned"
            )
        if self.overlap_drafter and self.llm_max_abandoned_calls < 2 * self.pool_size:
            raise ValueError(
                f"overlap_drafter holds two model-call slots per run while a drafter pair is in "
                f"flight, so llm_max_abandoned_calls ({self.llm_max_abandoned_calls}) must be at "
                f"least 2 * pool_size ({2 * self.pool_size}): a smaller bound refuses the second "
                "call of a pair under load with no call abandoned"
            )
        floor = self.deadline_floor_ms()
        if self.default_deadline_ms <= floor:
            raise ValueError(
                f"default_deadline_ms ({self.default_deadline_ms}) must exceed "
                f"(answer_reserve_s + turn_estimate_s) * 1000 ({floor:.0f}): a run needs time "
                "for at least one turn before the answer reserve"
            )
        return self

    def deadline_floor_ms(self) -> float:
        """A deadline must exceed this: the answer reserve plus one estimated turn."""
        return (self.answer_reserve_s + self.turn_estimate_s) * 1000

    def fd_budget(self) -> int:
        """File descriptors the sources may need at most (see module docstring)."""
        from pinq_service.sources.net import SOURCE_MAX_CONNECTIONS

        return self.max_mcp_sessions * (SOURCE_MAX_CONNECTIONS + 1)

    def api_key(self, env: Mapping[str, str]) -> str | None:
        """The gateway key from the variable `llm_api_key_env` names, stripped of the
        whitespace a file or `echo` adds; None when unset or blank."""
        return (env.get(self.llm_api_key_env) or "").strip() or None

    def questioner_api_key(self, env: Mapping[str, str]) -> str | None:
        """The key for the questioner's host: its own (`questioner_api_key_env`) when it has
        its own base URL, None when that names nothing; the gateway's when it is the gateway.
        (A gateway Questioner, `questioner_on_gateway`, is called with the gateway key by
        llm.build_client and never reaches this.)"""
        if not self.questioner_base_url:
            return self.api_key(env)
        if not self.questioner_api_key_env:
            return None
        return (env.get(self.questioner_api_key_env) or "").strip() or None

    def profile_overrides(self) -> dict[str, str]:
        """Each field the profile sets whose effective value is not the profile's: what ran
        differently from the profile's name, as field -> value. {} under `custom`."""
        defaults = dict(PROFILES[self.profile])
        if self.profile == "selfhosted":
            defaults["self_hosted_models"] = (self.questioner_model,)
            if self.questioner_model == TRAINED_QUESTIONER:
                defaults["questioner_adapter_sha"] = TRAINED_ADAPTER_SHA
        out = {}
        for field, default in defaults.items():
            value = getattr(self, field)
            if isinstance(value, (list, tuple)):
                value, default = list(value), list(default)
            if value != default:
                out[field] = json.dumps(value) if isinstance(value, list) else str(value)
        return out

    def production_problems(self) -> list[tuple[str, str]]:
        """Everything `serve` would refuse, as (the variable to set, why), in a fixed order."""
        out: list[tuple[str, str]] = []
        if not self.questioner_model:
            out.append(
                (
                    env_name("questioner_model"),
                    "PINQ_SEEK_QUESTIONER_MODEL is empty: the service has no Questioner to call "
                    "(PINQ_SEEK_PROFILE=gateway sets the prompted one, selfhosted the trained "
                    "adapter)",
                )
            )
        secret = self.answer_nonce_secret.get_secret_value()
        if not secret or secret == DEV_NONCE_SECRET:
            out.append(
                (
                    env_name("answer_nonce_secret"),
                    "PINQ_SEEK_ANSWER_NONCE_SECRET is unset or the development default: set a "
                    "deployment secret (it keys the answerer's evidence fences), e.g. the "
                    "output of python -c 'import secrets; print(secrets.token_urlsafe(48))'",
                )
            )
        homeless = [
            role
            for role in MAIN_ROLES
            if not self.base_url_for(role) and (role != "questioner" or self.questioner_on_gateway)
        ]
        if homeless and self.role_base_urls:
            out.append(
                (
                    env_name("llm_base_url"),
                    f"PINQ_SEEK_LLM_BASE_URL is empty and {env_name('role_base_urls')} gives no "
                    f"URL for: {', '.join(homeless)}",
                )
            )
        elif homeless:
            # The drafter and the answerer (and the router) always go to the gateway; with no
            # URL litellm would choose a provider endpoint nobody configured.
            why = (
                "the gateway profile runs every role on an OpenAI-compatible endpoint (a "
                "LiteLLM proxy or a provider's /v1 URL)"
                if self.profile == "gateway"
                else "the drafter and answerer routes need the gateway"
            )
            out.append((env_name("llm_base_url"), f"PINQ_SEEK_LLM_BASE_URL is empty: {why}"))
        if self.questioner_model in self.self_hosted_models and not self.questioner_base_url:
            out.append(
                (
                    env_name("questioner_base_url"),
                    "PINQ_SEEK_QUESTIONER_BASE_URL is empty but the Questioner is self-hosted: "
                    "name the vLLM server that serves it, e.g. http://vllm:8000/v1 (it would "
                    "otherwise be sent to the gateway)",
                )
            )
        return out

    def require_production(self) -> Self:
        """Refuse to serve without explicit routes and a real secret, naming every problem
        and its variable in one message; returns self."""
        problems = self.production_problems()
        if problems:
            raise SettingsError("; ".join(why for _, why in problems))
        return self
