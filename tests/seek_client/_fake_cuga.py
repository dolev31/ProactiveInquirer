"""CUGA's hook contract, copied as far as the review needs it, for tests without CUGA.

Copied from cuga 0.4.7:
- `HookResult`, `AgentHooks`: src/cuga/backend/hooks/registry.py, lines 32 to 98;
- how a hook's return value is read: `HookRegistry._call`, the same file, lines 254 to 298;
- the loop of `invoke()`: `CugaAgent._invoke_with_hooks`, src/cuga/sdk.py, lines 2999 to 3029.
  A run that waits for an approval gets no `before_reply` (3015);
- the time limits: `advanced_features` in src/cuga/settings.toml, lines 90, 101 and 129;
- the tool calls of a thread, in `result.tool_calls` when asked for: tracking/tracker.py, `record_call`, and
  adapter/sandbox_node.py, 506 (`accumulated_tool_calls`: those of the turns before are in it too);
- the state of a thread, as far as it is read or changed: `final_answer`, `chat_messages`, `messages`
  (`CugaAgent._save_rewritten_answer`, sdk.py, 2894), `tool_calls`, `cuga_lite_metadata`, `error`;
- `stream()`, which gives LangGraph's updates `(namespace, {node: what it changed})`: sdk.py, 3801. It calls neither
  `on_user_message` nor `before_reply`, and the last node, `FinalAnswerAgent`, gives its whole state;
- the knowledge client and engine: backend/knowledge/client.py (`allowed_scopes`, `_scoped_collections_for_all`),
  engine.py (`search_multi`, `SearchResult`).

cuga 0.4.5 and 0.4.6 have no hooks: no `cuga.backend.hooks`, no `hooks=`, no `hook_events` in the result
(`install(with_hooks=False)`, `FakeCuga(agent)`).

tests/seek_client/test_cuga_real.py runs the same in the real CugaAgent, where installed.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

HOOK_NAMES = (
    "session_start",
    "on_user_message",
    "before_llm_call",
    "after_llm_call",
    "after_plan",
    "before_tool_call",
    "after_tool_call",
    "before_reply",
    "on_task_end",
)


@dataclass
class HookResult:
    message: str | None = None
    details: list[dict[str, Any]] = field(default_factory=list)
    answer: str | None = None


class AgentHooks:
    def session_start(self, thread_id: str | None) -> Any: ...
    def on_user_message(self, message: str, thread_id: str | None) -> Any: ...
    def before_llm_call(self, thread_id: str | None) -> Any: ...
    def after_llm_call(self, text: str) -> Any: ...
    def after_plan(self, code: str) -> Any: ...
    def before_tool_call(self, tool: str, args: dict[str, Any]) -> Any: ...
    def after_tool_call(self, tool: str, args: dict[str, Any], result: Any) -> Any: ...
    def before_reply(self, answer: str) -> Any: ...
    def on_task_end(self, answer: str) -> Any: ...


# (message, tools) -> the agent's answer; `call(tool, args, result)` tells the hooks of a tool call
Agent = Callable[[str, Callable[[str, dict[str, Any], Any], None]], Awaitable[str]]


PAUSED = "Execution paused for approval"  # an agent that answers this waits for the person's yes


@dataclass(frozen=True)
class Message:
    """A langchain message of a thread."""

    type: str
    content: Any

    def model_copy(self, *, update: dict[str, Any]) -> Message:
        return replace(self, **update)


class Result:
    """CUGA's `InvokeResult`: a field that this version does not have cannot be set."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self.__dict__:
            raise ValueError(f'"InvokeResult" object has no field "{name}"')
        self.__dict__[name] = value


class FakeCuga:
    """`invoke()` around `agent`, a coroutine that answers a message; with `hooks`, as 0.4.7 calls them."""

    def __init__(self, agent: Agent, hooks: list[Any] | None = None, knowledge: Any = None) -> None:
        self.agent, self.hooks, self.knowledge = agent, hooks, knowledge
        self.turns: list[str] = []
        self.calls: dict[str | None, list[dict[str, Any]]] = {}  # of a thread, all its turns
        self.waiting: set[str | None] = set()
        self.decisions: list[Any] = []
        self.values: dict[str | None, dict[str, Any]] = {}  # of a thread
        self.running: Counter[str | None] = Counter()
        self.options: list[dict[str, Any]] = []  # of each run
        self.closed = False
        self.graph = SimpleNamespace(aget_state=self._state, aupdate_state=self._update)

    async def _state(self, config: dict[str, Any]) -> Any:
        thread = config["configurable"]["thread_id"]
        await asyncio.sleep(0)
        waits = thread in self.waiting or self.running[thread]  # so says LangGraph during a run too
        values = dict(self.values.get(thread) or {})
        return SimpleNamespace(next=("approval",) if waits else (), values=values)

    async def _update(self, config: dict[str, Any], update: dict[str, Any]) -> None:
        await asyncio.sleep(0)
        self.values[config["configurable"]["thread_id"]].update(update)

    async def aclose(self) -> None:
        self.closed = True

    def _saved(self, thread_id: str | None, message: str, answer: str) -> dict[str, Any]:
        """The thread after a run that ended: the chat has the citation marks that the reply lost."""
        values = self.values.setdefault(thread_id, {"chat_messages": [], "messages": []})
        chat = [Message("human", message), Message("ai", f"{answer} [s1]")]
        node = [Message("ai", json.dumps({"thoughts": [], "final_answer": answer}))]
        decisions = [vars(d) for d in self.decisions]
        values |= {
            "final_answer": answer,
            "chat_messages": [*values["chat_messages"], *chat],
            "messages": [*values["messages"], *node],
            "tool_calls": list(self.calls.get(thread_id, [])),
            "cuga_lite_metadata": {"policy_decisions": decisions},
            "error": None if answer else "the run failed",
        }
        return values

    async def stream(
        self,
        message: Any = None,
        thread_id: str | None = None,
        config: dict[str, Any] | None = None,
        action_response: Any = None,
        **options: Any,
    ) -> Any:
        thread_id = thread_id or "a thread that the caller is not told"
        self.options.append({"config": config, "action_response": action_response} | options)
        tracked = ((config or {}).get("configurable") or {}).get("track_tool_calls")
        calls = self.calls.setdefault(thread_id, [])

        def called(tool: str, args: dict[str, Any], result: Any) -> None:
            if tracked:
                record = {"name": tool, "arguments": args, "result": result}
                calls.append(record | {"timestamp": datetime.now().isoformat()})

        self.turns.append(str(message))
        yield (("CugaLiteSubgraph:1",), {"call_model": {"script": "", "final_answer": None}})
        self.running[thread_id] += 1
        try:
            answer = await self.agent(str(message), called)
        finally:
            self.running[thread_id] -= 1
        if answer == PAUSED:
            self.waiting.add(thread_id)
            yield ((), {"SuggestHumanActions": {"final_answer": ""}})
            return
        values = self._saved(thread_id, str(message), answer)
        yield ((), {"SDKCallback": {"final_answer": answer}})
        yield ((), {"FinalAnswerAgent": dict(values, sources=[{"n": 1}])})

    def _call(self, events: list[dict[str, Any]], name: str, *args: Any) -> HookResult:
        messages, details = [], []
        for hook in self.hooks or []:  # an exception is the hook's fault here: CUGA only logs it
            res = getattr(hook, name)(*args)
            res = res if isinstance(res, HookResult) else HookResult(message=res)
            messages += [res.message] if res.message else []
            details += res.details
        events.append({"hook": name, "details": details})
        return HookResult("\n\n".join(messages) or None, details)

    async def invoke(
        self,
        message: str | list[Any] | None = None,
        thread_id: str | None = None,
        *,
        track_tool_calls: bool = False,
        **options: Any,
    ) -> Result:
        events: list[dict[str, Any]] = []
        given, thread_id = thread_id, thread_id or f"new-{len(self.turns) + 1}"
        calls = self.calls.setdefault(thread_id, [])
        self.options.append(options)

        def called(tool: str, args: dict[str, Any], result: Any) -> None:
            self._call(events, "after_tool_call", tool, args, result)
            record = {"name": tool, "arguments": args, "result": result}
            if track_tool_calls:
                calls.append(record | {"timestamp": datetime.now().isoformat()})

        async def run(turn: str) -> str:
            self.turns.append(turn)
            self.running[thread_id] += 1
            try:
                return await self.agent(turn, called)
            finally:
                self.running[thread_id] -= 1

        def result(answer: str) -> Result:
            if answer != PAUSED:
                self._saved(thread_id, asked, answer)
            hooked = {} if self.hooks is None else {"hook_events": events if self.hooks else []}
            return Result(
                answer=answer,
                thread_id=thread_id,
                error=None if answer else "the run failed",
                tool_calls=list(calls) if track_tool_calls else [],
                policy_decisions=self.decisions,
                **hooked,
            )

        if isinstance(message, str):  # a list of messages gets no on_user_message: sdk.py, 3003
            self._call(events, "on_user_message", message, given)
        asked = message if isinstance(message, str) else str(message and message[-1])
        answer = await run(asked)
        for attempt in range(3):
            if answer == PAUSED:
                self.waiting.add(thread_id)
                return result(answer)
            reply = self._call(events, "before_reply", answer)
            if reply.message and attempt < 2:
                answer = await run(reply.message)
                continue
            break
        self._call(events, "on_task_end", answer)
        return result(answer)


# ----------------------------------------------------------------------------- the knowledge base


def piece(text: str, filename: str, page: int | None = None, section: str = "") -> SimpleNamespace:
    """`SearchResult`, as far as it is read."""
    return SimpleNamespace(
        text=text, filename=filename, page=page, section_path=section, scope="", score=0.5
    )


class FakeKnowledge:
    """`agent.knowledge`: `held` is what each collection has. A search returns all of it, up to `limit`."""

    def __init__(self, **held: list[Any]) -> None:
        self.held, self._engine = held, self
        self.searches: list[dict[str, Any]] = []
        self.failing: set[str] = set()
        self.takes_s = 0.0
        self.running = self.most = 0
        self.enabled = True
        self.loaded = (
            threading.Event()
        )  # the embedding model, which CUGA loads for the first search
        self.broken = False

    def allowed_scopes(self) -> tuple[str, ...]:
        return ("agent", "session", "all") if self.enabled else ()

    def _scoped_collections_for_all(self, thread_id: str | None) -> list[tuple[str, str]]:
        session = [("session", f"kb_sess_{thread_id.strip()}")] if thread_id else []
        return [("agent", "kb_agent"), *session]

    def _ensure_embeddings(self) -> None:
        if self.broken:
            raise RuntimeError("no model file")
        self.loaded.set()

    async def search_multi(
        self,
        scoped_collections: list[tuple[str, str]],
        query: str,
        limit: int = 10,
        score_threshold: float = 0.0,
        per_scope_limit: bool = True,
    ) -> tuple[list[Any], Any]:
        self.searches.append({"in": [c for _, c in scoped_collections], "query": query, "k": limit})
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await asyncio.to_thread(
                lambda: None
            )  # as CUGA's own: it needs a thread of the loop's pool
            await asyncio.sleep(self.takes_s)
        finally:
            self.running -= 1
        found = [
            SimpleNamespace(**(vars(p) | {"scope": scope}))
            for scope, name in scoped_collections
            if scope not in self.failing
            for p in self.held.get(name, [])
        ]
        failed = [scope for scope, _ in scoped_collections if scope in self.failing]
        return found if per_scope_limit else found[:limit], SimpleNamespace(failed_scopes=failed)


def install(
    monkeypatch: pytest.MonkeyPatch, *, with_hooks: bool = True, **limits: Any
) -> SimpleNamespace:
    """`cuga` in sys.modules with this contract and the release's limits; returns its settings.
    `with_hooks=False`: a version before 0.4.7."""
    features = {
        "sandbox_execution_timeout": 30,
        "tool_call_timeout": 30,
        "execd_execution_timeout": 120,
        "e2b_sandbox": False,
    } | limits
    settings = SimpleNamespace(advanced_features=SimpleNamespace(**features))
    hooks, config = ModuleType("cuga.backend.hooks"), ModuleType("cuga.config")
    hooks.AgentHooks, hooks.HookResult = AgentHooks, HookResult  # type: ignore[attr-defined]
    hooks.HOOK_NAMES = HOOK_NAMES  # type: ignore[attr-defined]
    config.settings = settings  # type: ignore[attr-defined]
    for name, module in {
        "cuga": ModuleType("cuga"),
        "cuga.backend": ModuleType("cuga.backend"),
        "cuga.backend.hooks": hooks if with_hooks else None,  # None: the import fails
        "cuga.config": config,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return settings
