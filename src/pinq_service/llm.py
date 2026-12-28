"""Model clients per role, over the research `MeteredClient`.

Roles and routes:
  inquirer  -> settings.questioner_model. Self-hosted (in self_hosted_models, the trained
               Questioner on vLLM): at questioner_base_url (else llm_base_url), with
               thinking OFF: `extra_body = {"chat_template_kwargs": {"enable_thinking":
               False}}`, the setting the Questioner was trained and measured with. A
               gateway Questioner (any other model, e.g. Claude Haiku as the prompted
               comparator): at llm_base_url with the gateway key, never the vLLM switch,
               with `questioner_reasoning_effort` (auto: low; `Settings.questioner_effort`).
               Its JSON mode and malformed re-ask are applied by the driver
               (`questioner.GatewayQuestionerLLM`), not here;
  attributor-> settings.attribution_model (else answerer_model), answerer_mode "attributed";
  drafter   -> settings.drafter_model  \
  answerer  -> settings.answerer_model  > at llm_base_url (the gateway), thinking untouched
  router    -> settings.router_model   /
  anticipator, reader -> settings.anticipator_route / reader_route (each the answerer's model
               unless named): the `also_needed` phase (anticipate.py), at llm_base_url, each
               with its own `*_reasoning_effort`, on clients of their own so the clients of
               the roles above are built exactly as before the phase existed. Their efforts
               are `anticipate_efforts`, apart from `reasoning_efforts` (whose keys are in
               the gate's and agent_eval's run identity).

A gateway role whose `settings.<role>_reasoning_effort` is not "none" gets
`extra_body = {"reasoning_effort": <effort>}` on its own client (the defaults: drafter and
answerer "low", router "none"); with every effort "none" the three gateway roles share one
client and their requests are byte-identical to what they were before the setting existed. Why extra_body and not litellm's top-level
`reasoning_effort`: the gateway model (`openai/aws/gpt-oss-120b`) is unknown to litellm's
`openai` provider, whose supported params omit reasoning_effort, and MeteredClient sends
`drop_params=True`, so the top-level parameter is dropped SILENTLY (a test pins both).
The effort is inside the request bytes, so it is inside every cache key.

`MeteredClient` applies `extra_body` and `base_url` to every request it sends, so the
questioner gets its own client; `RoleRouterLLM` dispatches by role and satisfies
`pinq.protocols.LLM`. Both clients record into the ONE ledger of the run, so usage per role
is read from the ledger's calls (`CallTelemetry.actor`).

Every route is explicit: each client is built with an empty environment, so none of
MeteredClient's environment fallbacks (LITELLM_BASE_URL, LITELLM_API_KEY, PI_MODEL_*,
PI_LLM_*) can choose a model, a URL or a key the operator did not configure here. The
gateway key is read from the variable NAMED by `settings.llm_api_key_env`, at build time, and
is never stored on Settings; it goes to the gateway only. The questioner's own host gets the
key `settings.questioner_api_key_env` names, or the non-secret `QUESTIONER_NO_KEY`
placeholder when none is configured (the client requires one). Requests decode at temperature 0, time out after
`settings.llm_timeout_s` and are tried at most `settings.llm_max_attempts` times (2).

Both clients are `ServiceMeteredClient`s: a MeteredClient whose every provider attempt is
bounded by the time left of the current deadline-bounded call (`deadline.call_until`), so
`deadline.DeadlineLLM` can keep each role inside its limit. MeteredClient is not modified;
the subclass makes `_timeout` a property that narrows the configured timeout to the current
call's time left, without writing it: a call abandoned by DeadlineLLM may still be running
on the same client (a test pins the attribute it relies on).

`applies_client` is the client of `pinq-seek index --applies-to` (applicability.py): the same
gateway, key and price table, and a role of its own that no request uses. Nobody waits for
its calls, so it is patient (`APPLIES_TIMEOUT_S`, `APPLIES_ATTEMPTS`: backoff across a
per-minute rate limit) where the request's roles are not.

`make_llm_factory` is the boot-time constructor: it refuses a server without a Questioner
route, loads the price table once and checks that every routed model has a price (an
unpriced model is a silent $0 in every cost figure, so `PriceTable` raises).
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from http.cookiejar import CookieJar, DefaultCookiePolicy
from importlib.resources import as_file, files
from typing import Any

import httpx

from pinq.budget import BudgetLedger
from pinq.protocols import LLM
from pinq.types import CallTelemetry, ModelPin
from pinq_adapters.llm.litellm_client import (
    DEFAULT_REASONING_HEADROOM,
    DEFAULT_RETRY_INITIAL_WAIT,
    LLMConfigError,
    MeteredClient,
)
from pinq_adapters.llm.pricing import PriceTable
from pinq_service import applicability, how_to
from pinq_service.deadline import DeadlineExceeded, call_until
from pinq_service.settings import BACKUP_OF, Settings, env_name

QUESTIONER_ROLE = "inquirer"
# "answerer_repair": the brief answerer's repair call, a role of its own (its cuts, tokens and
# latency are reported apart) served by the answerer's route, model and reasoning effort
REPAIR_ROLE = "answerer_repair"
# "attributor": the attribution call of answerer_mode "attributed", on the answerer's model
GATEWAY_ROLES = ("drafter", "answerer", "router", "attributor")
# The also_needed phase's two roles (anticipate.ANTICIPATOR_ROLE, anticipate.READER_ROLE)
ANTICIPATE_ROLES = ("anticipator", "reader")
# the dossier format's (dossier.py); likewise clients of their own
DOSSIER_ROLES = ("planner", "screener", "assessor", *BACKUP_OF.values(), how_to.ROLE)
THINKING_OFF: Mapping[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
NO_EFFORT = "none"

LLMFactory = Callable[[BudgetLedger], LLM]
# The OpenAI-compatible client litellm drives requires SOME api key and sends it as a bearer
# token. A questioner host configured without a credential (a self-hosted vLLM, which checks
# none) receives this fixed, non-secret placeholder, never the gateway key.
QUESTIONER_NO_KEY = "no-questioner-credential"
# What the bearer token holds when `llm_api_key_header` carries the key: the client sends one.
HEADER_KEY_PLACEHOLDER = "key-is-in-its-own-header"
PACKAGED_PRICE_TABLE = "price_table.json"  # a copy of scripts/price_tables/2026-09.json
APPLIES_TIMEOUT_S = 180.0
APPLIES_ATTEMPTS = 5


MIN_PROVIDER_TIMEOUT_S = 0.001  # litellm reads `timeout or 600`: never hand it 0.0
_LITELLM_IMPORT = threading.Lock()
IDLE_CONNECTIONS = 100  # to the providers, kept for the next call


def preload_litellm() -> None:
    """Import litellm now, on this thread, once. MeteredClient imports it lazily inside a
    call; with calls on DeadlineLLM's worker threads, two threads could race the first import
    of a module with circular imports ("partially initialized module"). Idempotent.

    It fetches a price list from GitHub at import and prints a banner around every failed call:
    neither here. The service has its own prices, and reports its own failures.

    Its calls share their connections (`shared_session`), unless the process has a session set."""
    with _LITELLM_IMPORT:
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        try:
            import litellm
        except ImportError:  # pragma: no cover - installs without the run extra
            return
        litellm.suppress_debug_info = True
        if getattr(litellm, "client_session", False) is None:
            litellm.client_session = shared_session()


def shared_session() -> httpx.Client:
    """The HTTP client of all model calls. The library keeps one client for each
    distinct timeout, and here a call's timeout is the time that its run has left: every call
    opened a connection of its own, over TLS with a handshake each. Verified and redirected as the
    library's own; its timeouts are each call's. A connection is given up after 3 idle seconds,
    before a gateway's (5 in uvicorn, which vLLM and the LiteLLM proxy run on), and no cookie is
    kept: one of a load balancer would hold every call at one replica."""
    from litellm.llms.custom_httpx.http_handler import get_ssl_configuration

    return httpx.Client(
        verify=get_ssl_configuration(),
        follow_redirects=True,
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
        limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=IDLE_CONNECTIONS, keepalive_expiry=3.0
        ),
    )


def sent_as(model: str) -> str | None:
    """The model name the provider receives for the route `model`, None when no request can be
    made. A name without "/" is sent as it is. In any other, the part before the first "/" names
    a protocol of the model library (`openai/`: any OpenAI-compatible URL) and is not sent, so
    `openai/gpt-oss-120b` is sent as `gpt-oss-120b` and `Qwen/Qwen3-8B` is no route at all."""
    if "/" not in model:
        return model
    preload_litellm()
    import litellm

    try:
        return str(litellm.get_llm_provider(model)[0])
    except Exception:
        return None


class ServiceMeteredClient(MeteredClient):
    """MeteredClient whose provider timeout is at most the time left (`call_until`).

    MeteredClient reads `self._timeout` when it dispatches. Here that attribute is a
    property: the configured timeout, narrowed to the time left of the CURRENT call (a
    context variable, so each call's own; never below `MIN_PROVIDER_TIMEOUT_S`), and never
    written per call. A call abandoned by `DeadlineLLM` keeps running on its worker thread
    while the run makes its next call on the same client: a per-call write on the shared
    client would leak into that call. For the same reason the call-id sequence step is
    serialized, and litellm is imported when the client is built (`preload_litellm`), never
    first on a worker.
    """

    def __init__(self, *args: Any, key_header: str = "", **kw: Any) -> None:
        """`key_header`: the header that carries `api_key` instead of the bearer token
        (`Settings.llm_api_key_header`). It is added when a request is sent, after the request
        was hashed, so no key is ever part of a cache key or a request sha."""
        self._seq_lock = threading.Lock()
        preload_litellm()
        self._key_headers: dict[str, str] = {}
        if key_header and kw.get("api_key"):
            self._key_headers = {key_header: kw["api_key"]}
            kw["api_key"] = HEADER_KEY_PLACEHOLDER
        super().__init__(*args, **kw)

    @property
    def _timeout(self) -> float:
        until = call_until()
        if until is None:
            return self._configured_timeout
        left = until - time.monotonic()
        return min(self._configured_timeout, max(left, MIN_PROVIDER_TIMEOUT_S))

    @_timeout.setter
    def _timeout(self, value: float) -> None:  # MeteredClient.__init__ sets it once
        self._configured_timeout = value

    def _next_call_id(self, req_sha: str) -> str:
        with self._seq_lock:
            return super()._next_call_id(req_sha)

    def _dispatch(self, payload: Any) -> Any:
        until = call_until()
        if until is not None and until - time.monotonic() <= 0:
            raise DeadlineExceeded("llm", "no time left for another attempt")
        if self._key_headers:
            payload = {**payload, "extra_headers": dict(self._key_headers)}
        return super()._dispatch(payload)


class RoleRouterLLM:
    """One `LLM` over several, chosen by `role`. Unknown roles raise LLMConfigError."""

    def __init__(self, by_role: Mapping[str, LLM]) -> None:
        self._by_role = dict(by_role)

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        llm = self._by_role.get(role)
        if llm is None:
            raise LLMConfigError(f"no model route for role {role!r}")
        return llm.complete(role=role, messages=messages, seed=seed, max_tokens=max_tokens, **kw)

    def pin(self, role: str) -> ModelPin:
        """The role's `ModelPin`, from the client that serves it (`MeteredClient.pin`): what
        `pi_run.worker.collect_pins` records in a research manifest (the gate-1 harness)."""
        llm = self._by_role.get(role)
        if llm is None:
            raise LLMConfigError(f"no model route for role {role!r}")
        return llm.pin(role)  # type: ignore[attr-defined]


def reasoning_efforts(settings: Settings) -> dict[str, str]:
    """gateway role -> its reasoning effort ("none": nothing is sent)."""
    return {
        "drafter": settings.drafter_reasoning_effort,
        "answerer": settings.answerer_reasoning_effort,
        "router": settings.router_reasoning_effort,
        "attributor": settings.attributor_reasoning_effort,
    }


def anticipate_efforts(settings: Settings) -> dict[str, str]:
    """The also_needed roles -> their reasoning effort ("none": nothing is sent)."""
    return {
        "anticipator": settings.anticipator_reasoning_effort,
        "reader": settings.reader_reasoning_effort,
    }


def dossier_efforts(settings: Settings) -> dict[str, str]:
    """The dossier roles -> their reasoning effort ("none": nothing is sent)."""
    return {
        "planner": settings.dossier_planner_reasoning_effort,
        "screener": settings.dossier_screener_reasoning_effort,
        "assessor": settings.dossier_assessor_reasoning_effort,
        "planner_backup": settings.dossier_planner_reasoning_effort,
        "screener_backup": settings.dossier_screener_reasoning_effort,
        "assessor_backup": settings.dossier_assessor_reasoning_effort,
    } | ({how_to.ROLE: settings.dossier_planner_reasoning_effort} if settings.how_to_route else {})


def extra_body(settings: Settings, model: str, effort: str) -> dict[str, Any] | None:
    """What a request to `model` carries besides the call: the role's reasoning effort, and the
    model's own fields over it (`Settings.model_extra_body`)."""
    body = {} if effort == NO_EFFORT else {"reasoning_effort": effort}
    return body | settings.model_extra_body.get(model, {}) or None


def routes(settings: Settings) -> dict[str, str]:
    """role -> model id."""
    return {
        QUESTIONER_ROLE: settings.questioner_model,
        "drafter": settings.drafter_model,
        "answerer": settings.answerer_model,
        "router": settings.router_model,
        "attributor": settings.attribution_model or settings.answerer_model,
        "anticipator": settings.anticipator_route,
        "reader": settings.reader_route,
        "planner": settings.planner_route,
        "screener": settings.screener_route,
        "assessor": settings.assessor_route,
        **{BACKUP_OF[r]: settings.dossier_backup(r) for r in BACKUP_OF},  # "": none
        how_to.ROLE: settings.how_to_route,  # "": off
    }


_ZERO_RATES: Mapping[str, float] = {"input": 0.0, "output": 0.0, "cached_input": 0.0}


RATE_KEYS = ("input", "output", "cached_input", "reasoning")


def check_rates(settings: Settings, prices: PriceTable) -> None:
    """Refuse a routed model whose row in a configured table `PriceTable.usd` would read as 0: a
    key it does not know (a misspelt rate), or no input or output rate."""
    if not settings.price_table:
        return
    for model in sorted(set(routes(settings).values()) & set(prices.models)):
        row = prices.models[model]
        where = f"price table {prices.path}: {model!r}"
        unknown = sorted(set(row) - set(RATE_KEYS))
        if unknown:
            raise LLMConfigError(
                f"{where} has {', '.join(unknown)}, which is not a rate ({', '.join(RATE_KEYS)}, "
                "in USD per million tokens)"
            )
        missing = [k for k in ("input", "output") if row.get(k) is None]
        if missing:
            raise LLMConfigError(f"{where} has no {' or '.join(missing)} rate: it would count as 0")


def _declared(settings: Settings) -> dict[str, Mapping[str, float | None]]:
    """`settings.model_prices` as rows of a price table. A model declared "unknown" has a row
    of zeros so that its calls can be recorded at all; `unknown_cost_calls` is what keeps that
    zero from being read as a price."""
    rows: dict[str, Mapping[str, float | None]] = {}
    for model, price in settings.model_prices.items():
        if isinstance(price, str):
            rows[model] = _ZERO_RATES
        else:
            cached = price.input if price.cached_input is None else price.cached_input
            rows[model] = {
                "input": price.input,
                "output": price.output,
                "cached_input": cached,
                "reasoning": price.reasoning,
            }
    return rows


def load_price_table(settings: Settings) -> PriceTable:
    """The configured table (the packaged one by default), with
    `settings.self_hosted_models` priced at zero and `settings.model_prices` over it.

    Raises LLMConfigError when a self-hosted model is also a gateway route (drafter,
    answerer, router): those are billed per token, and a zero price there is a silent $0.
    """
    if settings.price_table:
        table = PriceTable.load(settings.price_table)
    else:  # the package's own table: no dependence on the working directory
        with as_file(files("pinq_service") / "data" / PACKAGED_PRICE_TABLE) as path:
            table = PriceTable.load(path)
    if settings.self_hosted_models:
        gateway = {
            routes(settings)[r] for r in GATEWAY_ROLES + ANTICIPATE_ROLES + DOSSIER_ROLES
        } - {""}
        clash = sorted(set(settings.self_hosted_models) & gateway)
        if clash:
            raise LLMConfigError(
                f"self_hosted_models names gateway route(s) {', '.join(clash)}: only the "
                "Questioner is self-hosted; a gateway model priced at zero hides its spend"
            )
    extra = {m: _ZERO_RATES for m in settings.self_hosted_models} | _declared(settings)
    if not extra:
        return table
    return dataclasses.replace(table, models={**table.models, **extra})


def unpriced(settings: Settings, prices: PriceTable | None = None) -> dict[str, str]:
    """role -> model, for every route whose model has no price (`serve` refuses to start)."""
    table = prices or load_price_table(settings)
    return {role: m for role, m in routes(settings).items() if m and m not in table.models}


def price_fix(models: Iterable[str]) -> str:
    """What to set for models without a price, ready to paste."""
    value = json.dumps(dict.fromkeys(models, "unknown"))
    return (
        f"PINQ_SEEK_MODEL_PRICES='{value}' (\"free\" if it costs nothing; or its USD per million "
        'tokens, {"input": 0.5, "output": 2}), or the role\'s MODEL variable, or '
        "PINQ_SEEK_PRICE_TABLE"
    )


def unknown_cost_calls(settings: Settings, calls: Iterable[CallTelemetry]) -> tuple[int, str]:
    """(how many of these calls ran on a model whose price is declared unknown, a warning that
    names those models or "")."""
    seen = [c.model for c in calls if settings.model_prices.get(c.model) == "unknown"]
    if not seen:
        return 0, ""
    return len(seen), (
        f"the price of {', '.join(sorted(set(seen)))} is declared unknown: {len(seen)} model "
        "call(s) are not in cost_usd, and max_cost_usd does not bound them"
    )


def build_client(
    ledger: BudgetLedger,
    settings: Settings,
    env: Mapping[str, str] | None = None,
    *,
    price_table: PriceTable | None = None,
) -> RoleRouterLLM:
    env = os.environ if env is None else env
    models = routes(settings)
    common: dict[str, Any] = dict(
        price_table=price_table or load_price_table(settings),
        temperature=0.0,
        timeout=settings.llm_timeout_s,
        max_attempts=settings.llm_max_attempts,
        retry_initial_wait=settings.llm_retry_initial_wait_s,
        reasoning_headroom=DEFAULT_REASONING_HEADROOM,
        env={},
    )
    if settings.questioner_on_gateway:  # a gateway model: the gateway's route, no vLLM switch
        model = models[QUESTIONER_ROLE]
        questioner = ServiceMeteredClient(
            ledger,
            models={QUESTIONER_ROLE: model},
            base_url=settings.base_url_for("questioner") or None,
            extra_body=extra_body(settings, model, settings.questioner_effort),
            api_key=settings.api_key(env),
            key_header=settings.llm_api_key_header,
            **common,
        )
    else:  # the trained Questioner on its own vLLM: thinking off, its own key
        questioner = ServiceMeteredClient(
            ledger,
            models={QUESTIONER_ROLE: models[QUESTIONER_ROLE]},
            base_url=settings.questioner_base_url or settings.llm_base_url or None,
            extra_body=THINKING_OFF,
            api_key=settings.questioner_api_key(env) or QUESTIONER_NO_KEY,
            **common,
        )
    # One gateway client per distinct (reasoning effort, base URL, model with fields of its own):
    # one client when none of the three is set.
    efforts = reasoning_efforts(settings)

    def clients(
        roles: tuple[str, ...],
        effort_of: Mapping[str, str],
        timeout: float | None = None,
        attempts: int | None = None,
    ) -> dict[str, LLM]:
        def route(role: str) -> tuple[str, str, str]:
            own = models[role] if models[role] in settings.model_extra_body else ""
            return effort_of[role], settings.base_url_for(role), own

        built: dict[tuple[str, str, str], LLM] = {}
        for effort, url, own in dict.fromkeys(route(r) for r in roles):
            served = {r: models[r] for r in roles if route(r) == (effort, url, own)}
            if "answerer" in served:
                served[REPAIR_ROLE] = models["answerer"]
            built[effort, url, own] = ServiceMeteredClient(
                ledger,
                models=served,
                base_url=url or None,
                api_key=settings.api_key(env),
                key_header=settings.llm_api_key_header,
                extra_body=extra_body(settings, own, effort),
                **common
                | ({"timeout": timeout} if timeout else {})
                | ({"max_attempts": attempts} if attempts else {}),
            )
        return {r: built[route(r)] for r in roles}

    by_role = clients(GATEWAY_ROLES, efforts)
    # The opt-in phases' roles (also_needed, dossier): clients of their own.
    by_role |= clients(ANTICIPATE_ROLES, anticipate_efforts(settings))
    dossier = tuple(r for r in DOSSIER_ROLES if models[r])
    # A role with a backup model tries its own once: the backup is the second attempt.
    once = tuple(r for r in dossier if r in BACKUP_OF and settings.dossier_backup(r))
    short = tuple(r for r in dossier if r == how_to.ROLE)
    rest = tuple(r for r in dossier if r not in once + short)
    limit = settings.dossier_llm_timeout_s
    by_role |= clients(once, dossier_efforts(settings), limit, attempts=1)
    by_role |= clients(rest, dossier_efforts(settings), limit)
    by_role |= clients(short, dossier_efforts(settings), how_to.TIMEOUT_S, attempts=1)
    return RoleRouterLLM(
        {
            QUESTIONER_ROLE: questioner,
            **by_role,
            REPAIR_ROLE: by_role["answerer"],
        }
    )


def applies_client(
    ledger: BudgetLedger,
    settings: Settings,
    model: str,
    env: Mapping[str, str] | None = None,
    *,
    price_table: PriceTable | None = None,
) -> tuple[LLM, Callable[[str], float]]:
    """The client that writes an applicability index with `model`, and the most one call can
    cost given its prompt (each byte a token, the whole reply budget used). LLMConfigError,
    before anything is sent, when the gateway, its key or the model's price is missing."""
    env = os.environ if env is None else env
    if not settings.llm_base_url:
        raise LLMConfigError(f"{env_name('llm_base_url')} is empty: name the gateway to send to")
    key = settings.api_key(env)
    if key is None:
        raise LLMConfigError(
            f"{settings.llm_api_key_env} is empty ({env_name('llm_api_key_env')} names it): set "
            "the gateway's key (any value for a gateway that checks none)"
        )
    if model in settings.self_hosted_models:
        raise LLMConfigError(
            f"{model!r} is in self_hosted_models, which prices it at zero, but it is called at the "
            "gateway: its spend would be a silent $0"
        )
    prices = price_table or load_price_table(settings)
    if model not in prices.models:
        raise LLMConfigError(
            f"no price for {model!r} (its calls would count as USD 0): set {price_fix([model])}"
        )
    client = ServiceMeteredClient(
        ledger,
        models={applicability.ROLE: model},
        base_url=settings.llm_base_url,
        api_key=key,
        key_header=settings.llm_api_key_header,
        extra_body=extra_body(settings, model, settings.applies_reasoning_effort),
        price_table=prices,
        temperature=0.0,
        timeout=APPLIES_TIMEOUT_S,
        max_attempts=APPLIES_ATTEMPTS,
        retry_initial_wait=DEFAULT_RETRY_INITIAL_WAIT,
        reasoning_headroom=DEFAULT_REASONING_HEADROOM,
        env={},
    )
    reply = int(applicability.MAX_TOKENS * DEFAULT_REASONING_HEADROOM)

    def most(prompt: str) -> float:
        size = len(prompt.encode("utf-8"))
        return max(
            prices.usd(model, tok_prompt=size, tok_completion=reply, tok_reasoning=reasoning)
            for reasoning in (0, reply)
        )

    return client, most


def make_llm_factory(settings: Settings, env: Mapping[str, str] | None = None) -> LLMFactory:
    """Validate the routes and prices once; return `ledger -> LLM` for each run."""
    settings.require_production()
    prices = load_price_table(settings)
    missing = unpriced(settings, prices)
    if missing:
        named = list(dict.fromkeys(missing.values()))
        raise LLMConfigError(
            f"no price for {', '.join(named)} (an unpriced model would be a silent $0 in every cost "
            f"figure): set {price_fix(named)}"
        )
    check_rates(settings, prices)

    def factory(ledger: BudgetLedger) -> LLM:
        return build_client(ledger, settings, env, price_table=prices)

    return factory
