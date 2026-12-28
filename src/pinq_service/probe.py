"""The Questioner readiness probe: the service is not ready until it passes.

`run_probe(settings, llm_factory)`:
1. when `questioner_base_url` is set, GET `<base>/v1/models` (with the gateway key, if any)
   and require the served name: the model id with or without its litellm provider prefix
   (`hosted_vllm/qwen3-8b-qd` is served as `qwen3-8b-qd`). When `questioner_adapter_sha` is
   set, that model's entry must mention it (vLLM reports a LoRA module's path as `root`, so
   a deployment mounts the adapter under a path that carries its sha);
2. one Questioner call through the TRAINED components on a fixed tiny task, compiled like
   any request: the reply must parse as an action (not malformed) and use fewer than
   `MAX_PROBE_COMPLETION_TOKENS` completion tokens. A thinking model spends hundreds on its
   reasoning, so this is the check that thinking is off, the setting the Questioner was
   trained and measured with;
A GATEWAY Questioner (`settings.questioner_on_gateway`: not in self_hosted_models, e.g.
Claude Haiku as the prompted comparator) skips 1 and 2: one tiny completion on its route,
no /v1/models list and no thinking check, then 3. With its JSON mode on
(`settings.questioner_json`) that completion is sent in JSON mode
(`questioner.GatewayQuestionerLLM`, never re-asked) with a message that names JSON, so a
gateway that refuses `response_format` keeps the service not ready.
3. one tiny completion per gateway role actually configured (drafter and answerer always,
   the router when `router_calls > 0`, the attributor in answerer_mode "attributed", in
   JSON mode with a message naming JSON when `settings.attribution_json`): a name the gateway does not serve (403/404), an
   unpriced route or a dead gateway keeps the service not ready, naming the role and the
   model id. The questioner alone passing is not enough: every request needs the drafter
   and the answerer too.

The probe is paid for, so the service does not run it every minute: `listing_state` reads the model
hosts' free listings, and the probe runs when they change (`api.app.probe_loop`).

Failures name the step, the role and model id, the exception class and an HTTP status when
the exception carries one; never upstream text (it can carry URLs and credentials) and never
a key.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from pinq.budget import BudgetLedger
from pinq.types import State
from pinq_service import compiler
from pinq_service.driver import trained_components
from pinq_service.llm import QUESTIONER_ROLE, LLMFactory, routes, sent_as
from pinq_service.models import ANSWER_FORMATS, SeekRequest
from pinq_service.questioner import JSON_OBJECT, GatewayQuestionerLLM
from pinq_service.settings import Settings

MAX_PROBE_COMPLETION_TOKENS = 200
PROBE_HTTP_TIMEOUT_S = 5.0
PROBE_NEED = "Which river flows through the capital of the country where the Eiffel Tower is?"


@dataclass(frozen=True, slots=True)
class ProbeResult:
    ok: bool
    detail: str


def served_names(model: str) -> set[str]:
    """The names a server may list for `model`: as configured, and without the provider."""
    names = {model}
    if "/" in model:
        names.add(model.split("/", 1)[1])
    return names


def models_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"


def get_models(
    base_url: str,
    key: str | None,
    transport: httpx.BaseTransport | None = None,
    *,
    key_header: str = "",
) -> httpx.Response:
    """A model host's listing, `GET <base>/models`: free, and it needs the key."""
    headers = {}
    if key:
        headers = {key_header: key} if key_header else {"Authorization": f"Bearer {key}"}
    with httpx.Client(
        transport=transport, timeout=PROBE_HTTP_TIMEOUT_S, follow_redirects=False
    ) as client:
        return client.get(models_url(base_url), headers=headers)


def listing_state(
    settings: Settings,
    env: Mapping[str, str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """What the model hosts' listings say now, as one string to compare with an earlier one: per
    URL, the HTTP status and which of the models used there are listed. No model is called. It is
    a reason to run the probe, never a verdict: some providers have no listing."""
    env = os.environ if env is None else env
    models = routes(settings) | {"questioner": settings.questioner_model}
    said = []
    roles = gateway_roles(settings)
    if settings.questioner_on_gateway:
        roles = ("questioner", *roles)
    elif settings.questioner_base_url:
        said.append(_check_models(settings, env, transport))
    used: dict[str, set[str | None]] = {}
    for role in roles:
        if url := settings.base_url_for(role):
            used.setdefault(url, set()).add(sent_as(models[role]))
    for url, names in used.items():
        try:
            resp = get_models(
                url, settings.api_key(env), transport, key_header=settings.llm_api_key_header
            )
        except Exception:  # which one can differ from one try to the next
            said.append(f"{url}: no answer")
            continue
        try:
            listed = names & {d["id"] for d in resp.json()["data"]}
        except Exception:
            listed = set()
        said.append(f"{url}: {resp.status_code} {sorted(map(str, listed))}")
    return "; ".join(said)


def _check_models(
    settings: Settings, env: Mapping[str, str], transport: httpx.BaseTransport | None
) -> str:
    """'' when the served name (and adapter sha) is listed, else why not."""
    key = settings.questioner_api_key(env)  # never the gateway key
    try:
        resp = get_models(settings.questioner_base_url, key, transport)
    except Exception as e:
        return f"the questioner's /v1/models is unreachable ({type(e).__name__})"
    if resp.status_code != 200:
        return f"the questioner's /v1/models returned HTTP {resp.status_code}"
    try:
        data = resp.json().get("data")
        entries = [d for d in data if isinstance(d, dict) and isinstance(d.get("id"), str)]
    except Exception as e:
        return f"the questioner's /v1/models is not a model list ({type(e).__name__})"
    names = served_names(settings.questioner_model)
    mine = [d for d in entries if d.get("id") in names]
    if not mine:
        return f"the questioner route does not serve {sorted(names)[-1]!r}"
    sha = settings.questioner_adapter_sha
    if sha and not any(sha in json.dumps(d) for d in mine):
        return f"/v1/models does not report adapter sha {sha!r} for the served questioner"
    return ""


def run_probe(
    settings: Settings,
    llm_factory: LLMFactory,
    *,
    env: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    env = os.environ if env is None else env
    if settings.questioner_on_gateway:
        return _probe_gateway_questioner(settings, llm_factory)
    if settings.questioner_base_url:
        why = _check_models(settings, env, transport)
        if why:
            return ProbeResult(False, why)
    ledger = BudgetLedger(cap=1)
    try:
        llm = llm_factory(ledger)
        comps = trained_components(llm, ledger, settings.unit_chars)
        view, _ = compiler.compile(
            SeekRequest(need=PROBE_NEED),
            settings=settings,
            run_id="probe",
            corpus_id="probe/search",
            corpus_hash="probe",
        )
        comps.inquirer.reset(view, 0)
        comps.inquirer.act(State(view=view))
    except Exception as e:
        return ProbeResult(False, f"the questioner call failed ({type(e).__name__})")
    if ledger.spent.get("malformed"):
        return ProbeResult(False, "the questioner's reply was not a valid action (malformed)")
    calls: list[Any] = [c for c in ledger.calls if c.actor == QUESTIONER_ROLE]
    if not calls:
        return ProbeResult(False, "the questioner made no call")
    completion = max(c.tok_completion for c in calls)
    if completion >= MAX_PROBE_COMPLETION_TOKENS:
        return ProbeResult(
            False,
            f"the questioner used {completion} completion tokens on the probe "
            f"(< {MAX_PROBE_COMPLETION_TOKENS} expected): thinking appears to be on",
        )
    why = _check_gateway_roles(settings, llm)
    if why:
        return ProbeResult(False, why)
    roles = ", ".join(gateway_roles(settings))
    return ProbeResult(True, f"questioner ok ({completion} completion tokens); {roles} ok")


GATEWAY_PROBE_MESSAGE = "Reply with the single word OK."
GATEWAY_JSON_PROBE_MESSAGE = 'Reply with exactly this JSON object: {"action": "stop"}'
GATEWAY_PROBE_MAX_TOKENS = 16


def _probe_gateway_questioner(settings: Settings, llm_factory: LLMFactory) -> ProbeResult:
    """A gateway Questioner (not self-hosted): one tiny completion on its route, then the
    gateway roles. No /v1/models list or adapter sha (the gateway serves it) and no
    thinking check (a gateway model runs as it runs: the prompted comparator)."""
    ledger = BudgetLedger(cap=1)
    try:
        llm = llm_factory(ledger)
        route: Any = llm
        message = GATEWAY_PROBE_MESSAGE
        if settings.questioner_json:
            route = GatewayQuestionerLLM(llm, ledger, json_mode=True, reask=False)
            message = GATEWAY_JSON_PROBE_MESSAGE
        route.complete(
            role=QUESTIONER_ROLE,
            messages=[{"role": "user", "content": message}],
            seed=0,
            max_tokens=GATEWAY_PROBE_MAX_TOKENS,
        )
    except Exception as e:
        return ProbeResult(
            False,
            f"the gateway questioner route ({settings.questioner_model}) failed ({describe(e)})",
        )
    why = _check_gateway_roles(settings, llm)
    if why:
        return ProbeResult(False, why)
    roles = ", ".join(gateway_roles(settings))
    return ProbeResult(True, f"gateway questioner ok; {roles} ok")


def gateway_roles(settings: Settings) -> tuple[str, ...]:
    """The gateway roles a request can use on this server."""
    return (
        ("drafter", "answerer")
        + (("router",) if settings.router_calls > 0 else ())
        + (("attributor",) if settings.answerer_mode == "attributed" else ())
    )


def describe(e: BaseException) -> str:
    """A failed model call for a log: its class and HTTP status, never the provider's words."""
    status = getattr(e, "status_code", None)
    return f"{type(e).__name__}, HTTP {status}" if isinstance(status, int) else type(e).__name__


def _check_gateway_roles(settings: Settings, llm: Any) -> str:
    """'' when every configured gateway role answers one tiny completion, else why not."""
    models = {"drafter": settings.drafter_model, "answerer": settings.answerer_model}
    models["router"] = settings.router_model
    models["attributor"] = settings.attribution_model or settings.answerer_model
    for role in gateway_roles(settings):
        # the attribution calls in JSON mode: probed in it (a message that names JSON); so is
        # the answerer wherever a brief can run (a citing server serves one on want.format)
        json_mode = (role == "attributor" and settings.attribution_json) or (
            role == "answerer" and settings.answerer_mode in ANSWER_FORMATS and settings.brief_json
        )
        kw: dict[str, Any] = {"response_format": dict(JSON_OBJECT)} if json_mode else {}
        message = GATEWAY_JSON_PROBE_MESSAGE if json_mode else GATEWAY_PROBE_MESSAGE
        try:
            llm.complete(
                role=role,
                messages=[{"role": "user", "content": message}],
                seed=0,
                max_tokens=GATEWAY_PROBE_MAX_TOKENS,
                **kw,
            )
        except Exception as e:
            return f"the {role} route ({models[role]}) failed ({describe(e)})"
    return ""
