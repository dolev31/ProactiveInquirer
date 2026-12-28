"""Role clients: one ledger, per-role model routes, thinking OFF on the questioner route only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from pinq.budget import BudgetLedger
from pinq.protocols import LLM
from pinq_adapters.llm.litellm_client import LLMConfigError, MeteredClient, _Response
from pinq_adapters.llm.pricing import PriceTable
from pinq_service import applicability
from pinq_service.llm import (
    APPLIES_ATTEMPTS,
    APPLIES_TIMEOUT_S,
    QUESTIONER_NO_KEY,
    THINKING_OFF,
    RoleRouterLLM,
    ServiceMeteredClient,
    applies_client,
    build_client,
    make_llm_factory,
    unpriced,
)
from pinq_service.settings import Settings

PRICES = PriceTable(
    version="test",
    models={
        m: {"input": 1.0, "output": 2.0, "cached_input": 0.0}
        for m in ("qwen3-8b-qd", "gw/drafter", "gw/answerer", "gw/router", "gw/haiku")
    },
    fallback={"input": 0.0, "output": 0.0, "cached_input": 0.0},
)
KEY_ENV = "PINQ_TEST_GATEWAY_KEY"


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        questioner_model="qwen3-8b-qd",
        questioner_base_url="https://vllm.internal/v1",
        drafter_model="gw/drafter",
        answerer_model="gw/answerer",
        router_model="gw/router",
        llm_base_url="https://gateway.example/v1",
        llm_api_key_env=KEY_ENV,
        llm_timeout_s=17.0,
        answer_nonce_secret="unit-test-secret",  # pragma: allowlist secret
        self_hosted_models=("qwen3-8b-qd",),  # the trained Questioner on its own vLLM
    )
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def dispatched(monkeypatch: pytest.MonkeyPatch) -> list[tuple[MeteredClient, dict[str, Any]]]:
    seen: list[tuple[MeteredClient, dict[str, Any]]] = []

    def fake_dispatch(self: MeteredClient, payload: Any) -> _Response:
        seen.append((self, dict(payload)))
        return _Response(
            text="ok",
            tok_prompt=10,
            tok_completion=5,
            tok_reasoning=0,
            tok_cached=0,
            http_status=200,
        )

    monkeypatch.setattr(MeteredClient, "_dispatch", fake_dispatch)
    return seen


def _call(llm: LLM, role: str) -> None:
    llm.complete(role=role, messages=[{"role": "user", "content": "hi"}], seed=0, max_tokens=10)


def test_role_routing_hits_the_right_model_names(dispatched: list) -> None:
    led = BudgetLedger(cap=4)
    llm = build_client(led, _settings(), env={KEY_ENV: "k"}, price_table=PRICES)
    for role in ("inquirer", "drafter", "answerer", "router"):
        _call(llm, role)
    assert [p["model"] for _, p in dispatched] == [
        "qwen3-8b-qd",
        "gw/drafter",
        "gw/answerer",
        "gw/router",
    ]
    assert all(p["temperature"] == 0.0 for _, p in dispatched)


def test_thinking_off_only_on_the_questioner_route(dispatched: list) -> None:
    llm = build_client(BudgetLedger(cap=4), _settings(), env={}, price_table=PRICES)
    for role in ("inquirer", "drafter", "answerer", "router"):
        _call(llm, role)
    bodies = {p["model"]: p.get("extra_body") for _, p in dispatched}
    assert bodies["qwen3-8b-qd"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert THINKING_OFF == {"chat_template_kwargs": {"enable_thinking": False}}
    for gw in ("gw/drafter", "gw/answerer", "gw/router"):  # never the thinking switch
        assert "chat_template_kwargs" not in (bodies[gw] or {})
    assert bodies["gw/router"] is None


def test_questioner_and_gateway_use_their_own_base_urls_and_the_named_key(dispatched: list) -> None:
    llm = build_client(
        BudgetLedger(cap=4), _settings(), env={KEY_ENV: "sekret"}, price_table=PRICES
    )
    _call(llm, "inquirer")
    _call(llm, "drafter")
    (q, _), (g, _) = dispatched
    assert q is not g
    assert isinstance(q, ServiceMeteredClient) and isinstance(g, ServiceMeteredClient)
    assert q._base_url == "https://vllm.internal/v1"
    assert g._base_url == "https://gateway.example/v1"
    # The gateway key never goes to the questioner's own host (found in review).
    assert g._api_key == "sekret"  # pragma: allowlist secret
    assert q._api_key == QUESTIONER_NO_KEY
    assert q._timeout == g._timeout == 17.0
    assert q._max_attempts == g._max_attempts == 2


def test_questioner_falls_back_to_the_gateway_url(dispatched: list) -> None:
    llm = build_client(
        BudgetLedger(cap=4), _settings(questioner_base_url=""), env={}, price_table=PRICES
    )
    _call(llm, "inquirer")
    assert dispatched[0][0]._base_url == "https://gateway.example/v1"


def test_no_other_environment_leaks_into_the_clients(dispatched: list) -> None:
    """MeteredClient falls back to LITELLM_* and PI_MODEL_* variables; the service names
    every route explicitly and gives it none of them."""
    env = {
        "LITELLM_BASE_URL": "https://wrong.example",
        "LITELLM_API_KEY": "wrong",  # pragma: allowlist secret
    }
    llm = build_client(BudgetLedger(cap=4), _settings(llm_base_url=""), env=env, price_table=PRICES)
    _call(llm, "drafter")
    client = dispatched[0][0]
    assert client._base_url is None
    assert client._api_key is None


def test_one_ledger_records_every_role(dispatched: list) -> None:
    led = BudgetLedger(cap=4)
    llm = build_client(led, _settings(), env={}, price_table=PRICES)
    for role in ("inquirer", "drafter", "router"):
        _call(llm, role)
    assert [c.actor for c in led.calls] == ["inquirer", "drafter", "router"]
    assert led.usage.tok_total == 45


def test_unknown_role_is_refused() -> None:
    llm = RoleRouterLLM({"drafter": object()})  # type: ignore[dict-item]
    with pytest.raises(LLMConfigError, match="judge"):
        _call(llm, "judge")


def test_role_router_satisfies_the_llm_protocol() -> None:
    assert isinstance(
        build_client(BudgetLedger(cap=1), _settings(), env={}, price_table=PRICES), LLM
    )


def test_factory_loads_the_price_table_once_and_checks_every_route(tmp_path: Path) -> None:
    table = tmp_path / "prices.json"
    table.write_text(
        json.dumps(
            {"version": "t", "models": {m: {"input": 1, "output": 1} for m in PRICES.models}}
        )
    )
    factory = make_llm_factory(_settings(price_table=str(table)), env={})
    a, b = factory(BudgetLedger(cap=1)), factory(BudgetLedger(cap=1))
    assert a is not b
    assert a._by_role["inquirer"]._prices is b._by_role["inquirer"]._prices  # type: ignore[attr-defined]

    unpriced = tmp_path / "unpriced.json"
    unpriced.write_text(json.dumps({"version": "t", "models": {"gw/drafter": {"input": 1}}}))
    with pytest.raises(LLMConfigError, match="qwen3-8b-qd"):  # not declared self-hosted
        make_llm_factory(_settings(price_table=str(unpriced), self_hosted_models=()), env={})


def test_factory_refuses_a_server_without_a_questioner(tmp_path: Path) -> None:
    from pinq_service.settings import SettingsError

    with pytest.raises(SettingsError):
        make_llm_factory(_settings(questioner_model=""), env={})


# ----------------------------------------------------------------- self-hosted pricing


def _table(tmp_path: Path, models: dict[str, Any]) -> str:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"version": "t", "models": models}))
    return str(path)


def test_self_hosted_models_are_priced_at_zero_so_boot_accepts_them(tmp_path: Path) -> None:
    from pinq_service.llm import load_price_table

    gateway_only = {
        m: {"input": 1, "output": 1} for m in ("gw/drafter", "gw/answerer", "gw/router")
    }
    cfg = _settings(price_table=_table(tmp_path, gateway_only), self_hosted_models=())
    with pytest.raises(LLMConfigError, match="qwen3-8b-qd"):
        make_llm_factory(cfg, env={})  # the served name is not in the gateway table

    cfg = _settings(price_table=_table(tmp_path, gateway_only), self_hosted_models=("qwen3-8b-qd",))
    make_llm_factory(cfg, env={})
    prices = load_price_table(cfg)
    assert prices.usd("qwen3-8b-qd", tok_prompt=10_000, tok_completion=10_000) == 0.0
    assert prices.usd("gw/drafter", tok_prompt=1_000_000, tok_completion=0) == 1.0


def test_a_self_hosted_model_may_not_be_a_gateway_route(tmp_path: Path) -> None:
    # Zero-pricing a gateway model would make every drafter dollar a silent $0.
    cfg = _settings(
        price_table=_table(tmp_path, dict(PRICES.models)), self_hosted_models=("gw/drafter",)
    )
    with pytest.raises(LLMConfigError, match="gw/drafter"):
        make_llm_factory(cfg, env={})


def test_the_role_router_pins_each_role_by_its_own_client() -> None:
    """The gate records a ModelPin per role, as `pi run` does (collect_pins)."""
    llm = build_client(BudgetLedger(cap=1), _settings(), env={}, price_table=PRICES)
    q, d, a = (llm.pin(r) for r in ("inquirer", "drafter", "answerer"))
    assert (q.role, q.model_id) == ("inquirer", "qwen3-8b-qd")
    assert (d.model_id, a.model_id) == ("gw/drafter", "gw/answerer")
    assert q.base_url_sha != d.base_url_sha == a.base_url_sha  # two routes, two base URLs
    with pytest.raises(LLMConfigError):
        llm.pin("nobody")


def test_attempts_and_retry_wait_come_from_settings() -> None:
    """The gate runs the research client's ladder (8 attempts, 4 s); the service keeps 2."""
    default = build_client(BudgetLedger(cap=1), _settings(), env={}, price_table=PRICES)
    tuned = build_client(
        BudgetLedger(cap=1),
        _settings(llm_max_attempts=8, llm_retry_initial_wait_s=4.0),
        env={},
        price_table=PRICES,
    )
    for role in ("inquirer", "drafter"):
        assert default._by_role[role]._max_attempts == 2
        assert default._by_role[role]._retry_initial_wait == 0.5
        assert tuned._by_role[role]._max_attempts == 8
        assert tuned._by_role[role]._retry_initial_wait == 4.0


def test_the_questioner_has_its_own_credential(dispatched: list) -> None:
    env = {KEY_ENV: "sekret", "PINQ_TEST_Q_KEY": "q-key\n"}  # pragma: allowlist secret
    llm = build_client(
        BudgetLedger(cap=4),
        _settings(questioner_api_key_env="PINQ_TEST_Q_KEY"),
        env=env,
        price_table=PRICES,
    )
    _call(llm, "inquirer")
    _call(llm, "drafter")
    (q, _), (g, _) = dispatched
    assert (q._api_key, g._api_key) == ("q-key", "sekret")  # pragma: allowlist secret


def test_a_questioner_routed_through_the_gateway_uses_the_gateway_key(dispatched: list) -> None:
    llm = build_client(
        BudgetLedger(cap=4),
        _settings(questioner_base_url=""),
        env={KEY_ENV: "sekret"},  # pragma: allowlist secret
        price_table=PRICES,
    )
    _call(llm, "inquirer")
    assert dispatched[0][0]._api_key == "sekret"  # pragma: allowlist secret


# ----------------------------------------------------------------- reasoning effort per role


def test_the_default_efforts_are_low_for_drafter_and_answerer_only(dispatched: list) -> None:
    """Low is the measured default; the router keeps the provider's default."""
    llm = build_client(BudgetLedger(cap=4), _settings(), env={}, price_table=PRICES)
    for role in ("inquirer", "drafter", "answerer", "router"):
        _call(llm, role)
    bodies = {p["model"]: p.get("extra_body") for _, p in dispatched}
    assert bodies["gw/drafter"] == bodies["gw/answerer"] == {"reasoning_effort": "low"}
    assert bodies["gw/router"] is None


def test_with_no_effort_set_the_requests_are_unchanged(dispatched: list) -> None:
    s = _settings(drafter_reasoning_effort="none", answerer_reasoning_effort="none")
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    for role in ("inquirer", "drafter", "answerer", "router"):
        _call(llm, role)
    for _, p in dispatched:
        assert "reasoning_effort" not in json.dumps(p)
    assert {id(c) for c, _ in dispatched[1:]} == {id(dispatched[1][0])}  # one gateway client


def test_a_set_reasoning_effort_reaches_its_role_only(dispatched: list) -> None:
    s = _settings(
        drafter_reasoning_effort="none",
        answerer_reasoning_effort="low",
        router_reasoning_effort="high",
    )
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    for role in ("inquirer", "drafter", "answerer", "router"):
        _call(llm, role)
    bodies = {p["model"]: p.get("extra_body") for _, p in dispatched}
    assert bodies["gw/answerer"] == {"reasoning_effort": "low"}
    assert bodies["gw/router"] == {"reasoning_effort": "high"}
    assert bodies["gw/drafter"] is None
    assert bodies["qwen3-8b-qd"] == {"chat_template_kwargs": {"enable_thinking": False}}
    for _, p in dispatched:
        assert "reasoning_effort" not in p  # never top-level: litellm drops it (next test)


def test_the_effort_is_in_the_request_bytes_so_the_cache_key_changes(dispatched: list) -> None:
    from pinq.ids import request_sha

    for effort in ("none", "low"):
        llm = build_client(
            BudgetLedger(cap=4),
            _settings(drafter_reasoning_effort=effort),
            env={},
            price_table=PRICES,
        )
        _call(llm, "drafter")
    (_, a), (_, b) = dispatched
    assert request_sha(a) != request_sha(b)


def test_litellm_keeps_the_effort_for_the_gateway_route() -> None:
    """Why extra_body: the gateway model `openai/aws/gpt-oss-120b` is an unknown model to
    litellm's `openai` provider, whose supported params do not list reasoning_effort, and the
    client sends drop_params=True: a top-level reasoning_effort is dropped SILENTLY. In
    extra_body it reaches the gateway. Run in a fresh interpreter: other tests install a fake
    `litellm` module in this one."""
    probe = (
        "import json\n"
        "from litellm.utils import get_optional_params as g\n"
        "kw = dict(model='aws/gpt-oss-120b', custom_llm_provider='openai', drop_params=True,"
        " temperature=0.0)\n"
        "top = g(reasoning_effort='low', **kw)\n"
        "body = g(extra_body={'reasoning_effort': 'low'}, **kw)\n"
        "print(json.dumps({'top': top, 'body': body}, default=str))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"  # no network at import
    r = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=120
    )
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert "reasoning_effort" not in json.dumps(got["top"])  # the silent drop this avoids
    assert got["body"]["extra_body"] == {"reasoning_effort": "low"}


# ----------------------------------------------------------------- a gateway questioner


def test_a_gateway_questioner_gets_the_gateway_route_and_no_thinking_switch(
    dispatched: list,
) -> None:
    """A Questioner that is not self-hosted (a gateway model, e.g. Claude Haiku) is called
    like any gateway role: the gateway URL and key, and never vLLM's chat_template_kwargs
    (a gateway model would reject or ignore it). A questioner_base_url set for the trained
    Questioner's vLLM is not used for it."""
    s = _settings(
        questioner_model="gw/haiku", self_hosted_models=(), questioner_reasoning_effort="none"
    )
    llm = build_client(BudgetLedger(cap=4), s, env={KEY_ENV: "sekret"}, price_table=PRICES)
    _call(llm, "inquirer")
    (client, payload) = dispatched[0]
    assert payload["model"] == "gw/haiku"
    assert client._base_url == "https://gateway.example/v1"
    assert client._api_key == "sekret"  # pragma: allowlist secret
    assert "extra_body" not in payload


def test_a_gateway_questioner_defaults_to_low_reasoning_effort(dispatched: list) -> None:
    s = _settings(questioner_model="gw/haiku", self_hosted_models=())
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    _call(llm, "inquirer")
    assert dispatched[0][1]["extra_body"] == {"reasoning_effort": "low"}


def test_a_gateway_questioner_takes_its_reasoning_effort(dispatched: list) -> None:
    s = _settings(
        questioner_model="gw/haiku", self_hosted_models=(), questioner_reasoning_effort="low"
    )
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    _call(llm, "inquirer")
    assert dispatched[0][1]["extra_body"] == {"reasoning_effort": "low"}


def test_the_self_hosted_questioner_keeps_thinking_off_and_its_own_host(dispatched: list) -> None:
    llm = build_client(BudgetLedger(cap=4), _settings(), env={}, price_table=PRICES)
    _call(llm, "inquirer")
    (client, payload) = dispatched[0]
    assert payload["extra_body"] == THINKING_OFF
    assert client._base_url == "https://vllm.internal/v1"


def test_the_gateway_receives_the_upstream_name_of_a_prefixed_model() -> None:
    """`openai/aws/claude-haiku-5-5` is configured as `openai/aws/gpt-oss-120b` is: litellm
    strips the `openai/` provider prefix, so the gateway's request body names
    `aws/claude-haiku-5-5` (the name it serves). Run
    through the service's own client stack in a fresh interpreter, against a fake transport;
    the reasoning effort travels in the body."""
    probe = (
        "import json, httpx, litellm\n"
        "seen = []\n"
        "def handler(req):\n"
        "    seen.append(json.loads(req.content))\n"
        "    return httpx.Response(200, json={'id': 'x', 'object': 'chat.completion', 'created': 0,"
        " 'model': 'aws/claude-haiku-5-5', 'choices': [{'index': 0, 'message': {'role':"
        " 'assistant', 'content': 'OK'}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens':"
        " 3, 'completion_tokens': 1, 'total_tokens': 4}})\n"
        "litellm.client_session = httpx.Client(transport=httpx.MockTransport(handler))\n"
        "from pinq.budget import BudgetLedger\n"
        "from pinq_service.settings import Settings\n"
        "from pinq_service.llm import build_client\n"
        "M = 'openai/aws/claude-haiku-5-5'\n"
        "s = Settings(questioner_model=M, answerer_model=M, llm_base_url='http://gw.test/v1',"
        " llm_max_attempts=1, questioner_reasoning_effort='medium')\n"
        "llm = build_client(BudgetLedger(cap=2), s, env={'LITELLM_API_KEY': 'k'})\n"
        "for role in ('inquirer', 'answerer'):\n"
        "    llm.complete(role=role, messages=[{'role': 'user', 'content': 'hi'}], seed=0,"
        " max_tokens=5)\n"
        "print(json.dumps([(b['model'], b.get('reasoning_effort'),"
        " 'chat_template_kwargs' in b) for b in seen]))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    r = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=120
    )
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == [
        ["aws/claude-haiku-5-5", "medium", False],
        ["aws/claude-haiku-5-5", "low", False],
    ]


def test_the_attribution_route_is_the_attribution_model(dispatched: list) -> None:
    s = _settings(answerer_mode="attributed", attribution_model="gw/haiku")
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    _call(llm, "answerer")
    _call(llm, "attributor")
    assert [p["model"] for _, p in dispatched] == ["gw/answerer", "gw/haiku"]
    default = build_client(BudgetLedger(cap=4), _settings(), env={}, price_table=PRICES)
    _call(default, "attributor")
    assert dispatched[-1][1]["model"] == "gw/answerer"  # attribution_model "" = answerer_model


def test_r8_the_brief_repair_role_is_served_by_the_answerers_route(dispatched: list) -> None:
    llm = build_client(BudgetLedger(cap=4), _settings(), env={KEY_ENV: "k"}, price_table=PRICES)
    _call(llm, "answerer")
    _call(llm, "answerer_repair")
    assert [p["model"] for _, p in dispatched] == ["gw/answerer", "gw/answerer"]
    assert llm.pin("answerer_repair").model_id == llm.pin("answerer").model_id


def test_the_dossier_roles_have_their_own_model_effort_and_timeout(dispatched: list) -> None:
    s = _settings(
        dossier_planner_model="gw/router",
        dossier_assessor_model="gw/haiku",
        dossier_assessor_reasoning_effort="medium",
        dossier_llm_timeout_s=33.0,
    )
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    for role in ("planner", "assessor", "reader"):
        _call(llm, role)
    (planner, p), (assessor, a), (reader, _) = dispatched
    assert (p["model"], a["model"]) == ("gw/router", "gw/haiku")
    assert p["extra_body"] == {"reasoning_effort": "low"}
    assert a["extra_body"] == {"reasoning_effort": "medium"}
    assert planner._timeout == assessor._timeout == 33.0
    assert reader._timeout == 17.0  # the other opt-in phase keeps llm_timeout_s


def test_the_dossier_backup_is_the_answerers_model_at_the_role_s_effort(dispatched: list) -> None:
    s = _settings(
        dossier_planner_model="gw/router",
        dossier_assessor_model="gw/haiku",
        dossier_assessor_reasoning_effort="medium",
        dossier_llm_timeout_s=33.0,
        role_base_urls={"answerer": "http://answers/v1"},
    )
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    for role in ("planner_backup", "assessor_backup"):
        _call(llm, role)
    (planner, p), (_, a) = dispatched
    assert p["model"] == a["model"] == "gw/answerer"
    assert p["extra_body"] == {"reasoning_effort": "low"}
    assert a["extra_body"] == {"reasoning_effort": "medium"}
    assert planner._timeout == 33.0
    assert s.base_url_for("assessor_backup") == "http://answers/v1"


def test_a_role_s_own_model_is_tried_once_when_another_can_stand_in() -> None:
    """Two attempts of 45 s are longer than the default deadline: a model that hangs would leave
    its backup no time."""
    s = _settings(dossier_planner_model="gw/router", dossier_assessor_model="gw/answerer")
    llm = build_client(BudgetLedger(cap=4), s, env={}, price_table=PRICES)
    attempts = {r: llm._by_role[r]._max_attempts for r in ("planner", "planner_backup", "assessor")}
    # the assessor's own model is the answerer's here: there is no other to fall back to
    assert attempts == {"planner": 1, "planner_backup": 2, "assessor": 2}


def test_a_role_without_a_backup_has_no_route_for_one() -> None:
    s = _settings(dossier_planner_model="gw/router", dossier_assessor_model="gw/answerer")
    assert (s.dossier_backup("planner"), s.dossier_backup("assessor")) == ("gw/answerer", "")
    off = _settings(dossier_planner_model="gw/router", dossier_backup_model="none")
    assert (off.dossier_backup("planner"), off.dossier_backup("assessor")) == ("", "")
    named = _settings(dossier_backup_model="gw/other")
    assert unpriced(named, PRICES)["assessor_backup"] == "gw/other"  # serve refuses it


# ----------------------------------------------------- the applicability index's client


def test_the_applicability_client_is_the_gateway_s_with_its_own_patience(dispatched: list) -> None:
    led = BudgetLedger(cap=1)
    llm, call_usd = applies_client(
        led,
        _settings(applies_reasoning_effort="low"),
        "gw/drafter",
        env={KEY_ENV: "sekret"},
        price_table=PRICES,
    )
    _call(llm, "applicability")
    ((client, payload),) = dispatched
    assert isinstance(client, ServiceMeteredClient)
    assert client._base_url == "https://gateway.example/v1"
    assert client._api_key == "sekret"  # pragma: allowlist secret
    assert payload["model"] == "gw/drafter" and payload["temperature"] == 0.0
    assert payload["extra_body"] == {"reasoning_effort": "low"}
    assert client._configured_timeout == APPLIES_TIMEOUT_S > 17.0  # nobody waits for this call
    assert client._max_attempts == APPLIES_ATTEMPTS > 2
    assert led.spent["usd"] == pytest.approx((10 * 1.0 + 5 * 2.0) / 1e6)
    # the most a call can cost: every byte of the prompt a token, the whole reply used
    most = call_usd("héllo")
    assert most == pytest.approx((6 * 1.0 + 3 * applicability.MAX_TOKENS * 2.0) / 1e6)


def test_the_applicability_client_sends_no_effort_when_none(dispatched: list) -> None:
    llm, _ = applies_client(
        BudgetLedger(cap=1),
        _settings(applies_reasoning_effort="none"),
        "gw/drafter",
        env={KEY_ENV: "k"},
        price_table=PRICES,
    )
    _call(llm, "applicability")
    assert "extra_body" not in dispatched[0][1]


@pytest.mark.parametrize(
    ("kw", "env", "model", "names"),
    [
        ({"llm_base_url": ""}, {KEY_ENV: "k"}, "gw/drafter", "PINQ_SEEK_LLM_BASE_URL"),
        ({}, {}, "gw/drafter", KEY_ENV),
        ({}, {KEY_ENV: " "}, "gw/drafter", KEY_ENV),
        ({}, {KEY_ENV: "k"}, "gw/unpriced", "no price for 'gw/unpriced'"),
        ({}, {KEY_ENV: "k"}, "qwen3-8b-qd", "self_hosted_models"),
    ],
)
def test_the_applicability_client_is_refused_before_anything_is_sent(
    kw: dict[str, Any], env: dict[str, str], model: str, names: str
) -> None:
    with pytest.raises(LLMConfigError, match=names):
        applies_client(BudgetLedger(cap=1), _settings(**kw), model, env=env, price_table=PRICES)
