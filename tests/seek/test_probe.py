"""The Questioner readiness probe: served name listed, a parseable action, thinking off."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import httpx
import pytest

from pinq.budget import BudgetLedger
from pinq.types import CallTelemetry
from pinq_service.probe import (
    MAX_PROBE_COMPLETION_TOKENS,
    listing_state,
    models_url,
    run_probe,
    served_names,
)
from pinq_service.settings import Settings

KEY_ENV = "PINQ_TEST_PROBE_KEY"
ASK = json.dumps({"action": "ask", "question": "Which city?", "rationale": "r", "parent_uids": []})


class ProbeLLM:
    def __init__(
        self,
        ledger: BudgetLedger,
        reply: str | Exception,
        completion: int,
        fail: Mapping[str, Exception] | None = None,
    ) -> None:
        self.ledger, self.reply, self.completion = ledger, reply, completion
        self.fail = dict(fail or {})
        self.roles: list[str] = []
        self.prompts: list[str] = []
        self.kwargs: list[dict[str, Any]] = []

    def complete(
        self, *, role: str, messages: list[Mapping[str, Any]], seed: int, **kw: Any
    ) -> tuple[str, CallTelemetry]:
        self.roles.append(role)
        self.prompts.append("\n".join(str(m["content"]) for m in messages))
        self.kwargs.append(dict(kw))
        if role in self.fail:
            raise self.fail[role]
        if isinstance(self.reply, Exception) and role == "inquirer":
            raise self.reply
        tel = CallTelemetry(
            call_id="p",
            actor=kw.get("actor", role),
            model="q",
            provider="fake",
            request_sha="r",
            response_sha="s",
            tok_prompt=900,
            tok_completion=self.completion,
        )
        self.ledger.record_call(tel)
        return self.reply, tel


def factory(
    reply: str | Exception = ASK,
    completion: int = 40,
    fail: Mapping[str, Exception] | None = None,
) -> tuple[Callable[[BudgetLedger], ProbeLLM], list[ProbeLLM]]:
    built: list[ProbeLLM] = []

    def make(ledger: BudgetLedger) -> ProbeLLM:
        llm = ProbeLLM(ledger, reply, completion, fail)
        built.append(llm)
        return llm

    return make, built


def cfg(**kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        questioner_model="hosted_vllm/qwen3-8b-qd",
        llm_api_key_env=KEY_ENV,
        self_hosted_models=("hosted_vllm/qwen3-8b-qd",),  # the trained Questioner on vLLM
    )
    base.update(kw)
    return Settings(**base)


def models_transport(
    ids: list[dict[str, Any]] | None = None,
    status: int = 200,
    seen: list[httpx.Request] | None = None,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json={"object": "list", "data": ids or []})

    return httpx.MockTransport(handler)


def test_a_valid_action_with_few_completion_tokens_passes() -> None:
    make, built = factory()
    result = run_probe(cfg(), make)
    assert result.ok, result.detail
    (llm,) = built
    # the trained Questioner's route, then one tiny call per gateway role configured
    assert llm.roles == ["inquirer", "drafter", "answerer", "router"]
    assert "Which city" not in llm.prompts[0]  # the prompt is the probe task, not the reply


def test_many_completion_tokens_mean_thinking_is_on() -> None:
    make, _ = factory(completion=MAX_PROBE_COMPLETION_TOKENS)
    result = run_probe(cfg(), make)
    assert not result.ok and "thinking" in result.detail


def test_a_malformed_reply_fails() -> None:
    make, _ = factory(reply="<think>hmm</think> I would ask about cities")
    result = run_probe(cfg(), make)
    assert not result.ok and "malformed" in result.detail


def test_a_failed_call_reports_the_exception_class_only() -> None:
    make, _ = factory(reply=ConnectionError("https://user:pw@vllm.internal/v1?key=sk-abc"))
    result = run_probe(cfg(), make)
    assert not result.ok and "ConnectionError" in result.detail
    assert "pw" not in result.detail and "sk-abc" not in result.detail


def test_served_names_strip_the_provider_prefix() -> None:
    assert served_names("hosted_vllm/qwen3-8b-qd") == {"hosted_vllm/qwen3-8b-qd", "qwen3-8b-qd"}
    assert served_names("qwen3-8b-qd") == {"qwen3-8b-qd"}
    assert models_url("https://vllm.internal/v1") == "https://vllm.internal/v1/models"
    assert models_url("http://vllm:8000/") == "http://vllm:8000/v1/models"


def test_the_served_name_must_be_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "probe-key-value")
    seen: list[httpx.Request] = []
    make, built = factory()
    s = cfg(questioner_base_url="https://vllm.internal/v1")
    ok = run_probe(s, make, transport=models_transport([{"id": "qwen3-8b-qd"}], seen=seen))
    assert ok.ok, ok.detail
    assert str(seen[0].url) == "https://vllm.internal/v1/models"
    # the gateway key never reaches the questioner's host; it has no credential by default
    assert "authorization" not in seen[0].headers
    assert all("probe-key-value" not in str(r.headers) for r in seen)

    missing = run_probe(s, make, transport=models_transport([{"id": "base-qwen3-8b"}]))
    assert not missing.ok and "qwen3-8b-qd" in missing.detail
    assert len(built) == 1  # no LLM call when the route does not serve the adapter

    down = run_probe(s, make, transport=models_transport(status=503))
    assert not down.ok and "503" in down.detail


def test_the_adapter_sha_must_be_reported_when_configured() -> None:
    make, _ = factory()
    s = cfg(questioner_base_url="https://vllm.internal/v1", questioner_adapter_sha="abc1234")
    listed = [{"id": "qwen3-8b-qd", "root": "/adapters/qd-abc1234def", "parent": "Qwen/Qwen3-8B"}]
    assert run_probe(s, make, transport=models_transport(listed)).ok
    other = [{"id": "qwen3-8b-qd", "root": "/adapters/qd-0000000"}]
    result = run_probe(s, make, transport=models_transport(other))
    assert not result.ok and "abc1234" in result.detail


def test_an_unreachable_models_endpoint_names_the_class_only() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect to https://vllm.internal:443 failed")

    make, _ = factory()
    s = cfg(questioner_base_url="https://vllm.internal/v1")
    result = run_probe(s, make, transport=httpx.MockTransport(refuse))
    assert not result.ok and result.detail.endswith("(ConnectError)")


def test_the_models_check_sends_the_questioner_s_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "gateway-key-value")
    monkeypatch.setenv("PINQ_TEST_Q_KEY", "questioner-key-value")
    seen: list[httpx.Request] = []
    make, _ = factory()
    s = cfg(
        questioner_base_url="https://vllm.internal/v1",
        questioner_api_key_env="PINQ_TEST_Q_KEY",  # pragma: allowlist secret
    )
    ok = run_probe(s, make, transport=models_transport([{"id": "qwen3-8b-qd"}], seen=seen))
    assert ok.ok, ok.detail
    assert seen[0].headers["authorization"] == "Bearer questioner-key-value"


def test_the_free_check_reads_each_host_once_with_its_own_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_ENV, "gateway-key-value")
    monkeypatch.setenv("PINQ_TEST_Q_KEY", "questioner-key-value")
    models = dict(drafter_model="openai/m1", answerer_model="openai/m2", router_model="openai/m1")
    s = cfg(
        questioner_base_url="https://vllm.internal/v1",
        questioner_api_key_env="PINQ_TEST_Q_KEY",  # pragma: allowlist secret
        llm_base_url="https://gw.example/v1",
        llm_api_key_header="X-Api-Key",
        role_base_urls={"answerer": "https://two.example/v1"},
        **models,
    )
    seen: list[httpx.Request] = []
    listed = models_transport([{"id": "qwen3-8b-qd"}, {"id": "m1"}, {"id": "other"}], seen=seen)
    state = listing_state(s, transport=listed)
    assert state == (
        "; https://gw.example/v1: 200 ['m1']; https://two.example/v1: 200 []"
    )  # the first part: nothing is wrong at the questioner's own server
    keys = {r.url.host: (r.headers.get("authorization"), r.headers.get("x-api-key")) for r in seen}
    assert keys == {
        "vllm.internal": ("Bearer questioner-key-value", None),
        "gw.example": (None, "gateway-key-value"),
        "two.example": (None, "gateway-key-value"),
    }
    assert len(seen) == 3


@pytest.mark.parametrize(
    "answer", [httpx.Response(503), httpx.Response(200, text="<html>"), httpx.ConnectError("down")]
)
def test_the_free_check_never_raises_and_tells_a_broken_host_from_a_working_one(
    answer: httpx.Response | Exception,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    s = cfg(
        questioner_model="m1",
        self_hosted_models=(),
        llm_base_url="https://gw.example/v1",
        **dict.fromkeys(("drafter_model", "answerer_model", "router_model"), "m1"),
    )
    works = listing_state(s, transport=models_transport([{"id": "m1"}]))
    assert listing_state(s, transport=httpx.MockTransport(handler)) != works
    assert listing_state(cfg()) == ""  # no URL is configured: nothing to read


class Forbidden(Exception):
    """What litellm raises for a 403 (a name miss on the gateway); carries the status."""

    status_code = 403


def test_every_configured_gateway_role_is_probed_and_a_failure_names_role_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_ENV, "gateway-key-value")
    make, built = factory(fail={"answerer": Forbidden("key gateway-key-value is not allowed")})
    s = cfg(answerer_model="gw/answerer-typo")
    result = run_probe(s, make)
    assert not result.ok
    assert "answerer" in result.detail and "gw/answerer-typo" in result.detail
    assert "403" in result.detail and "Forbidden" in result.detail
    assert "gateway-key-value" not in result.detail  # never upstream text


def test_the_router_is_probed_only_when_routing_is_on() -> None:
    make, built = factory(fail={"router": Forbidden()})
    assert run_probe(cfg(router_calls=0), make).ok
    assert built[-1].roles == ["inquirer", "drafter", "answerer"]
    assert not run_probe(cfg(router_calls=1), make).ok


def test_the_attribution_route_is_probed_only_in_attributed_mode() -> None:
    from pinq_service.probe import gateway_roles

    assert "attributor" not in gateway_roles(Settings())
    assert gateway_roles(Settings(answerer_mode="attributed"))[-1] == "attributor"


# ----------------------------------------------------------------- a gateway questioner


def no_models_list() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("a gateway questioner has no /v1/models to check")

    return httpx.MockTransport(handler)


def test_a_gateway_questioner_is_probed_with_one_tiny_completion() -> None:
    """No /v1/models list, no adapter sha, no thinking check (a gateway model thinks by
    default; the prompted comparator is measured as it runs): one tiny completion, as for
    every gateway role."""
    from pinq_service.probe import GATEWAY_PROBE_MESSAGE

    make, built = factory(reply="OK", completion=MAX_PROBE_COMPLETION_TOKENS * 3)
    s = cfg(
        questioner_model="openai/aws/claude-haiku-5-5",
        self_hosted_models=(),
        questioner_base_url="https://vllm.internal/v1",  # the trained one's: not used
        questioner_adapter_sha="abc",
        questioner_json_mode="off",
    )
    result = run_probe(s, make, transport=no_models_list())
    assert result.ok, result.detail
    (llm,) = built
    assert llm.roles == ["inquirer", "drafter", "answerer", "router"]
    assert llm.prompts[0] == GATEWAY_PROBE_MESSAGE
    assert "response_format" not in llm.kwargs[0]
    assert "gateway questioner" in result.detail


def test_a_failing_gateway_questioner_keeps_the_service_not_ready() -> None:
    make, _ = factory(fail={"inquirer": RuntimeError("403")})
    s = cfg(questioner_model="openai/aws/claude-haiku-5-5", self_hosted_models=())
    result = run_probe(s, make, transport=no_models_list())
    assert not result.ok and "questioner" in result.detail and "RuntimeError" in result.detail


def test_a_json_mode_gateway_questioner_is_probed_in_json_mode() -> None:
    """The probe sends the questioner's request shape: a gateway that refuses
    response_format keeps the service not ready instead of failing every run. The message
    names JSON (OpenAI-compatible json_object mode requires the word) and the reply is not
    re-asked (the probe checks the route, not the reply)."""
    from pinq_service.probe import GATEWAY_JSON_PROBE_MESSAGE

    make, built = factory(reply="OK")
    s = cfg(questioner_model="openai/aws/claude-haiku-5-5", self_hosted_models=())
    assert s.questioner_json
    result = run_probe(s, make, transport=no_models_list())
    assert result.ok, result.detail
    (llm,) = built
    assert llm.roles == ["inquirer", "drafter", "answerer", "router"]  # no re-ask
    assert llm.prompts[0] == GATEWAY_JSON_PROBE_MESSAGE and "JSON" in GATEWAY_JSON_PROBE_MESSAGE
    assert llm.kwargs[0]["response_format"] == {"type": "json_object"}
    assert all("response_format" not in k for k in llm.kwargs[1:])


@pytest.mark.parametrize(
    ("attribution_model", "json_mode"),
    [("", False), ("openai/aws/claude-haiku-5-5", True)],
)
def test_the_attributor_is_probed_in_the_mode_it_will_be_called_in(
    attribution_model: str, json_mode: bool
) -> None:
    """With JSON mode on for the attribution calls, its route is probed with
    response_format and a message naming JSON: a route that refuses it is not ready."""
    from pinq_service.probe import GATEWAY_JSON_PROBE_MESSAGE, GATEWAY_PROBE_MESSAGE

    make, built = factory(reply="OK")
    s = cfg(
        questioner_model="openai/aws/claude-haiku-5-5",
        self_hosted_models=(),
        questioner_json_mode="off",
        answerer_mode="attributed",
        attribution_model=attribution_model,
    )
    assert s.attribution_json is json_mode
    result = run_probe(s, make, transport=no_models_list())
    assert result.ok, result.detail
    (llm,) = built
    i = llm.roles.index("attributor")
    assert ("response_format" in llm.kwargs[i]) is json_mode
    assert llm.prompts[i] == (GATEWAY_JSON_PROBE_MESSAGE if json_mode else GATEWAY_PROBE_MESSAGE)


@pytest.mark.parametrize(
    ("mode", "json_mode"), [("citing", True), ("brief", True), ("frozen", False)]
)
def test_the_answerer_is_probed_in_json_mode_wherever_a_brief_can_be_requested(
    mode: str, json_mode: bool
) -> None:
    """A citing server serves a brief on request (`want.format`), and the brief's answer call
    is in JSON mode (`brief_json`): its route must accept response_format before the service
    is ready, not on the first brief request. A research-mode server serves no brief."""
    from pinq_service.probe import GATEWAY_JSON_PROBE_MESSAGE, GATEWAY_PROBE_MESSAGE
    from pinq_service.settings import JSON_MODE_MODELS

    make, built = factory(reply="OK")
    s = cfg(
        questioner_model="openai/aws/claude-haiku-5-5",
        self_hosted_models=(),
        questioner_json_mode="off",
        answerer_mode=mode,
        answerer_model=JSON_MODE_MODELS[0],
    )
    assert s.brief_json
    result = run_probe(s, make, transport=no_models_list())
    assert result.ok, result.detail
    (llm,) = built
    i = llm.roles.index("answerer")
    assert ("response_format" in llm.kwargs[i]) is json_mode
    assert llm.prompts[i] == (GATEWAY_JSON_PROBE_MESSAGE if json_mode else GATEWAY_PROBE_MESSAGE)
