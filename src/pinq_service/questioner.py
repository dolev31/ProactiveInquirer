"""A GATEWAY Questioner's request policy: JSON output and one re-ask on a malformed reply.

Measured: Claude Haiku 5.5 as the prompted
Questioner wrote an answer-like sentence instead of the JSON action on 19.25% of MuSiQue
runs (2.0% StrategyQA, 0.25% 2Wiki), and each such reply ends the run (the policy's
malformed rule: count it, STOP). `GatewayQuestionerLLM` wraps the LLM the Questioner calls,
for the GATEWAY Questioner only (`Settings.questioner_on_gateway`): the trained self-hosted
Questioner is used exactly as trained and measured, its requests byte-identical, its
malformed policy the paper's. Both parts are
defaults (measured: malformed 19.25% -> 2.25% with JSON mode and the
re-ask, 0% with low effort; neither answer_correct nor coverage decided negative).

- **JSON mode** (`Settings.questioner_json`: `questioner_json_mode` on, or auto for a
  gateway Questioner): every Questioner request carries
  `response_format = {"type": "json_object"}` (litellm keeps it for the gateway's `openai/`
  routes and sends it in the body: a test pins both). It is in the request bytes, so in
  every cache key. The prompt already says "Reply with exactly one JSON object".
- **One re-ask** (`Settings.questioner_reask`): when the reply is not a valid action under
  the policy's own contract (`is_action`: the first JSON object of the reply, `action`
  "stop", or "ask" with a non-empty `question`, as `LLMPolicy._action_from` reads it), the
  same request is sent once more with the reply and a fixed correction appended
  (`CORRECTION`, as a user turn after the reply as an assistant turn), same seed and token
  cap. The policy receives the second reply, whatever it is: a reply still malformed is the
  policy's malformed STOP, as before. Each re-ask is counted in the ledger
  (`questioner_reasks`), charged (both calls are metered calls of the run) and recorded
  (the stored run's `seek_questioner_reasks`, the gate's status.json, a metric).
  The re-ask is SENT only when the time left before the Questioner's limit
  (`time_left`, the driver's DeadlineLLM) exceeds one turn's estimate (`estimate`, the
  GuardedInquirer's `turn_estimate`, the same the guard stops on); otherwise it is skipped
  and counted as `questioner_reasks_skipped`, and the policy gets the malformed reply (its
  clean malformed STOP) instead of a re-ask the deadline would refuse or cut.

The wrapper sits OUTSIDE the deadline wrapper (`deadline.DeadlineLLM`), so each call is
bounded by the run's cutoff on its own: a re-ask with no time left is never sent (the
guard stops the run "deadline"). Only role "inquirer" calls are touched; every other role
passes through unchanged. `act(s)` still takes the State only: nothing here reaches the
policy's prompt but the correction of a reply it already wrote.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from pinq.types import CallTelemetry
from pinq_expt.components import parse_json_object

QUESTIONER_ROLE = "inquirer"
CORRECTION = "Reply with exactly one JSON object as specified."
JSON_OBJECT: Mapping[str, str] = {"type": "json_object"}
REASKS = "questioner_reasks"  # the ledger counter: re-asks SENT
REASKS_SKIPPED = "questioner_reasks_skipped"  # re-asks not sent: no time for one more turn


def is_action(text: str) -> bool:
    """The reply parses as an action under the prompted policy's contract
    (`pinq_expt.policies.base.LLMPolicy._action_from`): a JSON object whose `action` is
    "stop", or "ask" with a non-empty `question`."""
    obj = parse_json_object(text)
    if not isinstance(obj, dict):
        return False
    kind = str(obj.get("action", "")).strip().lower()
    if kind == "stop":
        return True
    return kind == "ask" and bool(str(obj.get("question", "")).strip())


class GatewayQuestionerLLM:
    """An `LLM` whose role-"inquirer" calls get JSON mode and one re-ask (module docstring);
    every other attribute is the wrapped LLM's."""

    def __init__(
        self,
        inner: Any,
        recorder: Any,
        *,
        json_mode: bool,
        reask: bool,
        time_left: Callable[[], float | None] = lambda: None,
        estimate: Callable[[], float] = lambda: 0.0,
    ) -> None:
        self._inner = inner
        self._recorder = recorder
        self.json_mode = json_mode
        self.reask = reask
        self._time_left = time_left
        self._estimate = estimate

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        if role != QUESTIONER_ROLE:
            return self._inner.complete(
                role=role, messages=messages, seed=seed, max_tokens=max_tokens, **kw
            )
        if self.json_mode:
            kw = {**kw, "response_format": dict(JSON_OBJECT)}
        text, tel = self._inner.complete(
            role=role, messages=messages, seed=seed, max_tokens=max_tokens, **kw
        )
        if not self.reask or is_action(text):
            return text, tel
        left = self._time_left()
        if left is not None and left <= max(self._estimate(), 0.0):
            # Not sent: the deadline would refuse or cut it, turning a clean malformed STOP
            # into a cut "deadline" run. Counted apart from the sent re-asks.
            self._recorder.record(REASKS_SKIPPED, 1)
            return text, tel
        self._recorder.record(REASKS, 1)
        again = [
            *messages,
            {"role": "assistant", "content": text},
            {"role": "user", "content": CORRECTION},
        ]
        return self._inner.complete(
            role=role, messages=again, seed=seed, max_tokens=max_tokens, **kw
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
