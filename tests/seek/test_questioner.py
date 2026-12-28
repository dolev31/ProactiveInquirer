"""A gateway Questioner's request policy (measured: prompted Haiku wrote an answer-like
sentence instead of the JSON action on 19.25% of MuSiQue runs): JSON mode and ONE re-ask on
a malformed reply, for the gateway Questioner only; the trained self-hosted path unchanged."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from typing import Any

import pytest

from pinq.budget import BudgetLedger
from pinq.types import CallTelemetry, State
from pinq.view import make_view
from pinq_expt.policies.base import parse_or_none
from pinq_expt.policies.prompted import PromptedInquirer
from pinq_service.questioner import CORRECTION, GatewayQuestionerLLM, is_action

ASK = json.dumps({"action": "ask", "question": "Who founded Tesla?", "rationale": "r"})
STOP = json.dumps({"action": "stop", "rationale": "enough"})
PROSE = "Tesla was founded by Martin Eberhard and Marc Tarpenning."


class Scripted:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        self.calls.append(
            {"role": role, "messages": [dict(m) for m in messages], "seed": seed,
             "max_tokens": max_tokens, **kw}
        )  # fmt: skip
        tel = CallTelemetry(
            call_id=str(len(self.calls)), actor=role, model="m", provider="p",
            request_sha="r", response_sha="s",
        )  # fmt: skip
        return self.replies.pop(0), tel

    def pin(self, role: str) -> str:
        return f"pin:{role}"


def _wrap(*replies: str, json_mode: bool = True, reask: bool = True):  # type: ignore[no-untyped-def]
    inner, ledger = Scripted(*replies), BudgetLedger(cap=1)
    return GatewayQuestionerLLM(inner, ledger, json_mode=json_mode, reask=reask), inner, ledger


def _ask(llm: Any) -> str:
    text, _ = llm.complete(
        role="inquirer",
        messages=[{"role": "user", "content": "PROMPT"}],
        seed=7,
        max_tokens=400,
        actor="inquirer",
    )
    return text


@pytest.mark.parametrize(
    ("reply", "ok"),
    [
        (ASK, True),
        (STOP, True),
        ("```json\n" + ASK + "\n```", True),
        (json.dumps({"action": "ASK", "question": "  q  "}), True),
        (PROSE, False),
        (json.dumps({"action": "ask", "question": "   "}), False),
        (json.dumps({"action": "answer", "text": "x"}), False),
        ('{"action": "ask", "question": "q"', False),  # unbalanced
        ("", False),
    ],
)
def test_is_action_is_the_policy_s_own_contract(reply: str, ok: bool) -> None:
    view = make_view(
        task_id="t", suite_id="s", question="q?", instructions="", corpus_id="c",
        corpus_hash="h", word_cap=30,
    )  # fmt: skip
    policy = PromptedInquirer(Scripted())
    assert is_action(reply) is ok
    assert (policy._action_from(parse_or_none(reply), State(view=view)) is not None) is ok


def test_json_mode_asks_for_a_json_object_on_every_questioner_call() -> None:
    llm, inner, _ = _wrap(ASK)
    assert _ask(llm) == ASK
    (call,) = inner.calls
    assert call["response_format"] == {"type": "json_object"}
    assert call["seed"] == 7 and call["max_tokens"] == 400 and call["actor"] == "inquirer"


def test_without_json_mode_the_request_is_unchanged() -> None:
    llm, inner, _ = _wrap(ASK, json_mode=False)
    _ask(llm)
    assert "response_format" not in inner.calls[0]


def test_a_malformed_reply_is_re_asked_once_with_the_fixed_correction() -> None:
    llm, inner, ledger = _wrap(PROSE, ASK)
    assert _ask(llm) == ASK
    first, second = inner.calls
    assert second["messages"] == [
        {"role": "user", "content": "PROMPT"},
        {"role": "assistant", "content": PROSE},
        {"role": "user", "content": CORRECTION},
    ]
    assert CORRECTION == "Reply with exactly one JSON object as specified."
    assert second["seed"] == first["seed"] and second["max_tokens"] == first["max_tokens"]
    assert second["response_format"] == {"type": "json_object"}
    assert ledger.spent["questioner_reasks"] == 1


def test_only_one_re_ask_the_second_reply_goes_to_the_policy_whatever_it_is() -> None:
    llm, inner, ledger = _wrap(PROSE, "still prose")
    assert _ask(llm) == "still prose"
    assert len(inner.calls) == 2 and ledger.spent["questioner_reasks"] == 1


def test_a_valid_reply_is_never_re_asked() -> None:
    llm, inner, ledger = _wrap(STOP)
    assert _ask(llm) == STOP
    assert len(inner.calls) == 1 and "questioner_reasks" not in ledger.spent


def test_re_ask_off_passes_a_malformed_reply_through() -> None:
    llm, inner, ledger = _wrap(PROSE, reask=False)
    assert _ask(llm) == PROSE and len(inner.calls) == 1
    assert "questioner_reasks" not in ledger.spent


def test_other_roles_pass_through_untouched() -> None:
    llm, inner, ledger = _wrap(PROSE)
    text, _ = llm.complete(role="drafter", messages=[{"role": "user", "content": "d"}], seed=1)
    assert text == PROSE and len(inner.calls) == 1
    assert "response_format" not in inner.calls[0]
    assert "questioner_reasks" not in ledger.spent
    assert llm.pin("drafter") == "pin:drafter"  # every other attribute is the inner LLM's


def test_litellm_keeps_response_format_for_the_gateway_routes() -> None:
    """The gateway models are `openai/` routes unknown to litellm; the client sends
    drop_params=True, which silently drops what the provider does not support (the reason
    reasoning_effort travels in extra_body). response_format survives. Run in a fresh
    interpreter: other tests install a fake `litellm` module in this one."""
    probe = (
        "import json\n"
        "from litellm.utils import get_optional_params as g\n"
        "out = {}\n"
        "for m in ('aws/claude-haiku-5-5', 'aws/gpt-oss-120b'):\n"
        "    out[m] = g(response_format={'type': 'json_object'}, model=m,"
        " custom_llm_provider='openai', drop_params=True, temperature=0.0)\n"
        "print(json.dumps(out, default=str))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    r = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=120
    )
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    for params in got.values():
        assert params["response_format"] == {"type": "json_object"}


def test_the_gateway_body_carries_response_format_through_the_service_client() -> None:
    """Through the service's own client stack (build_client, the wrapper, litellm) against a
    fake transport: the gateway Questioner's body carries response_format json_object and
    its low effort; the re-ask after a prose reply is a second body with the correction."""
    probe = (
        "import json, httpx, litellm\n"
        "seen = []\n"
        "replies = ['Paris is the answer.', '{\"action\": \"stop\"}']\n"
        "def handler(req):\n"
        "    seen.append(json.loads(req.content))\n"
        "    return httpx.Response(200, json={'id': 'x', 'object': 'chat.completion', 'created': 0,"
        " 'model': 'aws/claude-haiku-5-5', 'choices': [{'index': 0, 'message': {'role':"
        " 'assistant', 'content': replies.pop(0)}, 'finish_reason': 'stop'}], 'usage':"
        " {'prompt_tokens': 3, 'completion_tokens': 1, 'total_tokens': 4}})\n"
        "litellm.client_session = httpx.Client(transport=httpx.MockTransport(handler))\n"
        "from pinq.budget import BudgetLedger\n"
        "from pinq_service.settings import Settings\n"
        "from pinq_service.llm import build_client\n"
        "from pinq_service.questioner import GatewayQuestionerLLM\n"
        "M = 'openai/aws/claude-haiku-5-5'\n"
        "s = Settings(questioner_model=M, llm_base_url='http://gw.test/v1', llm_max_attempts=1)\n"
        "led = BudgetLedger(cap=2)\n"
        "llm = GatewayQuestionerLLM(build_client(led, s, env={'LITELLM_API_KEY': 'k'}), led,"
        " json_mode=s.questioner_json, reask=s.questioner_reasks_enabled)\n"
        "text, _ = llm.complete(role='inquirer', messages=[{'role': 'user', 'content':"
        " 'Reply in JSON'}], seed=0, max_tokens=50)\n"
        "print(json.dumps({'text': text, 'reasks': led.spent.get('questioner_reasks'),"
        " 'bodies': [(b.get('response_format'), b.get('reasoning_effort'),"
        " [m['role'] for m in b['messages']]) for b in seen]}))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    r = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=120
    )
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["text"] == '{"action": "stop"}' and got["reasks"] == 1
    assert got["bodies"] == [
        [{"type": "json_object"}, "low", ["user"]],
        [{"type": "json_object"}, "low", ["user", "assistant", "user"]],
    ]


# ----------------------------------------------------------------- review fix: re-ask timing


def test_a_re_ask_with_less_time_left_than_a_turn_is_skipped_and_counted_apart() -> None:
    inner, ledger = Scripted(PROSE, ASK), BudgetLedger(cap=1)
    llm = GatewayQuestionerLLM(
        inner, ledger, json_mode=True, reask=True, time_left=lambda: 4.0, estimate=lambda: 6.0
    )
    assert _ask(llm) == PROSE and len(inner.calls) == 1  # the policy's malformed STOP follows
    assert ledger.spent["questioner_reasks_skipped"] == 1
    assert "questioner_reasks" not in ledger.spent  # counted only when sent


def test_a_re_ask_with_time_for_a_turn_is_sent_and_counted() -> None:
    inner, ledger = Scripted(PROSE, ASK), BudgetLedger(cap=1)
    llm = GatewayQuestionerLLM(
        inner, ledger, json_mode=True, reask=True, time_left=lambda: 9.0, estimate=lambda: 6.0
    )
    assert _ask(llm) == ASK and len(inner.calls) == 2
    assert ledger.spent["questioner_reasks"] == 1
    assert "questioner_reasks_skipped" not in ledger.spent


def test_an_unbounded_call_is_always_re_asked() -> None:
    inner, ledger = Scripted(PROSE, ASK), BudgetLedger(cap=1)
    llm = GatewayQuestionerLLM(
        inner, ledger, json_mode=True, reask=True, time_left=lambda: None, estimate=lambda: 6.0
    )
    assert _ask(llm) == ASK and ledger.spent["questioner_reasks"] == 1
