"""CUGA: one line that makes an agent proactive (docs/SEEK_CUGA.md).

    from pinq_seek_client.adapters.cuga import proactive

    agent = proactive(CugaAgent(tools=my_tools, enable_knowledge=True))
    result = await agent.invoke(text, thread_id=thread_id)   # nothing else changes

The agent answers as always. Then Seek searches the agent's own documents for what decides this
person's case and the reply does not say. `cuga_review.py` does that; here is what happens with it.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import aclosing, asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from pinq_seek_client.adapters.cuga_knowledge import DEFAULT_PORT, AgentKnowledge
from pinq_seek_client.adapters.cuga_review import (
    KNOWLEDGE_SEARCH,
    Answered,
    SeekReview,
    calls_since,
    record_of,
    reviewable,
    state_of,
)
from pinq_seek_client.addition import (
    Addition,
    addition_text,
    check_show,
    most_decisive,
    settled,
)
from pinq_seek_client.client import SeekClient
from pinq_seek_client.review import DEFAULT_TIMEOUT_S

log = logging.getLogger("pinq_seek_client")

DELIVER = ("add", "rewrite", "watch")
MODES = ("review", "questions", "ask")
SAVE_WAITS_S = 600.0  # for the end of a turn that began before the addition was there


def proactive(
    agent: Any,
    *,
    deliver: str = "add",
    on_addition: Callable[[Addition], Any] | None = None,
    on_review: Callable[[dict[str, Any]], Any] | None = None,
    seek: SeekClient | None = None,
    port: int = DEFAULT_PORT,
    host: str = "127.0.0.1",
    url: str = "",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    send_draft: bool = True,
    mode: str | None = None,
    check_unsearched: bool = True,
    drafter: bool = False,
    show: str | None = None,
) -> Any:
    """`agent` (a `CugaAgent` with `enable_knowledge=True`), whose `invoke` and `stream` review each reply.
    Everything else is the agent's own: no tool, no prompt and no model of it changes.

    `deliver`: what happens when the documents say something that the reply should have said.
    "add": the reply stays word for word, and at most three points go below it, with their sources.
    "rewrite": the agent gets the points and writes its whole reply again. "watch": nothing but a call
    of `on_addition`. The reply stays as it is whenever there is nothing to say, and on any failure.

    `on_addition(addition)`, a coroutine or a function: the reply is returned at once, and the addition
    goes to this function when it is there, instead of below the reply. With "add" it is saved in the
    conversation, either way, so the agent knows of it in the next turn.
    `on_review(record)`: after every review, the silent ones too, its record without any text; with
    `outcome` "spoke" an addition follows. The record is also in `result.hook_events`.
    `seek`: the service; without it SEEK_URL and SEEK_API_KEY of the environment. `port`, `host`,
    `url`: where Seek searches the agent's documents (`AgentKnowledge`), on this machine only unless
    you say otherwise; each process needs a port of its own. `mode`: "ask", two model calls and the search
    between them; "review", the whole search with about eight; "questions", where one call decides first, and
    cannot know of a rule that nobody mentioned. Left open it is "ask", and "review" with "rewrite", `drafter` or
    `send_draft=False`.
    `check_unsearched`, `send_draft`, `timeout_s`: as in `SeekReview`. `drafter`: one model call more
    writes the addition, in the person's language, a sentence for each point; for one that loses or adds
    a value the point stays as Seek has it. `show`: "page", the page's own words, copied by code (with mode
    "ask", and its default), or "sentence", a sentence of the model about them. `aclose()`, at the end, waits for
    the reviews under way."""
    if deliver not in DELIVER:
        raise ValueError(f"deliver must be one of {', '.join(DELIVER)}")
    mode, show = settled(mode, show, copied=deliver != "rewrite" and send_draft and not drafter)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    check_show(show, mode)
    if show == "page" and (deliver == "rewrite" or drafter):
        raise ValueError("show='page' is for an addition that no model writes")
    if deliver == "rewrite" and on_addition is not None:
        raise ValueError("with deliver='rewrite' the agent writes its reply again: no addition")
    if drafter and (deliver == "rewrite" or not send_draft):
        raise ValueError("drafter=True writes an addition, and reads the reply for it")
    if deliver == "watch" and on_addition is None and on_review is None:
        raise ValueError("deliver='watch' shows nobody anything: give it on_addition or on_review")
    review = SeekReview(
        seek or _from_environment(),
        mode,
        after=[KNOWLEDGE_SEARCH],
        check_unsearched=check_unsearched,
        send_draft=send_draft,
        timeout_s=timeout_s,
        knowledge=(docs := AgentKnowledge(agent, port=port, host=host, url=url)),
    )
    return _Proactive(agent, review, docs, deliver, on_addition, on_review, drafter, show)


def _from_environment() -> SeekClient:
    url, key = os.environ.get("SEEK_URL"), os.environ.get("SEEK_API_KEY")
    if not url or not key:
        raise ValueError("set SEEK_URL and SEEK_API_KEY, which the service prints, or give seek=")
    return SeekClient(url, key)


class _Line:
    """The turns of one conversation: an addition is saved between two of them, never during one."""

    def __init__(self) -> None:
        self.users = self.runs = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.saving = asyncio.Lock()


class _Proactive:
    """The agent, with two methods of its own and an `aclose` that waits for them."""

    def __init__(
        self,
        agent: Any,
        review: Any,
        docs: AgentKnowledge,
        deliver: str,
        on_addition: Callable[[Addition], Any] | None,
        on_review: Callable[[dict[str, Any]], Any] | None,
        drafter: bool,
        show: str,
    ) -> None:
        self.__dict__.update(
            _agent=agent,
            _review=review,
            _docs=docs,
            _deliver=deliver,
            _on_addition=on_addition,
            _on_review=on_review,
            _drafter=drafter,
            _show=show,
            # the reply does not wait: the addition has a way of its own, or nobody is to see it
            _beside_it=on_addition is not None or deliver == "watch",
            _tasks=set(),
            _lines={},
        )

    def __getattr__(self, name: str) -> Any:
        if name == "_agent":  # while it is copied
            raise AttributeError(name)
        return getattr(self._agent, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._agent, name, value)

    @property  # type: ignore[misc]
    def __class__(self) -> Any:
        """For `isinstance(agent, CugaAgent)` in the application."""
        return type(self._agent)

    def __repr__(self) -> str:
        return f"proactive({self._agent!r}, deliver={self._deliver!r})"

    async def invoke(
        self,
        message: Any = None,
        thread_id: str | None = None,
        config: Any = None,
        action_response: Any = None,
        **options: Any,
    ) -> Any:
        """`CugaAgent.invoke`, and the review of its reply."""
        options = _given(options, config, action_response)
        if not reviewable(message, options):
            async with self._turn(thread_id):
                return await self._agent.invoke(message, thread_id=thread_id, **options)
        async with self._turn(thread_id):
            turn = await self._review.reply(self._agent, message, thread_id, **options)
            if self._deliver == "rewrite":
                review = await self._review.look(turn)
                again = await self._review.again(self._agent, turn.result, review, **options)
                await self._tell(self._on_review, record_of(turn.result))
                return again
        if self._beside_it:
            self._later(self._add(turn))
        elif addition := await self._add(turn):
            turn.result.answer = _below(addition)
        return turn.result

    async def stream(
        self,
        message: Any = None,
        thread_id: str | None = None,
        config: Any = None,
        action_response: Any = None,
        **options: Any,
    ) -> AsyncIterator[Any]:
        """`CugaAgent.stream`: each of its updates as it is. Its reply is reviewed when it has been read to
        its end. An addition without `on_addition` is one more update, in the form of the one that
        had the reply; with "rewrite" the agent's second turn follows."""
        options = _given(options, config, action_response)
        if not reviewable(message, options):
            async for update in self._updates(message, thread_id, options):
                yield update
            return
        thread_id = thread_id or f"sdk_{uuid.uuid4().hex[:8]}"  # as CUGA names a new one
        began, answered = datetime.now().isoformat(), None
        async with self._turn(thread_id):
            tracked = {**options, "config": _tracked(config)}
            async for update in self._updates(message, thread_id, tracked):
                if _node_with_answer(update):
                    answered = update
                yield update
            turn = _streamed(message, thread_id, began, await state_of(self._agent, thread_id))
        if self._beside_it:
            self._later(self._add(turn))
        elif self._deliver == "add":
            addition = await self._add(turn)
            if addition is not None and answered is not None:
                yield _with_answer(answered, _below(addition))
        else:
            review = await self._review.look(turn)
            await self._tell(self._on_review, record_of(turn.result))
            if review.message is not None:
                async for update in self._updates(review.message, thread_id, options):
                    yield update

    async def aclose(self) -> None:
        """Waits for the reviews that are still under way, stops the search and closes the agent."""
        while self._tasks:
            await asyncio.wait(set(self._tasks))
        self._docs.close()
        await self._agent.aclose()

    # ------------------------------------------------------------------------- the addition

    async def _add(self, turn: Answered) -> Addition | None:
        """The review of a reply that stays: what goes below it, told and saved. Never raises."""
        try:
            review = await self._review.look(
                turn, choose=most_decisive, write=self._drafter, show=self._show
            )
            await self._tell(self._on_review, review.record())
            if not review.points:
                return None
            addition = Addition(
                addition_text(
                    review.points,
                    searched=review.searched,
                    sentences=review.sentences,
                    show=self._show,
                ),
                review.points,
                turn.result.thread_id,
                turn.message,
                turn.result.answer,
                review.run_id,
            )
            if not await self._tell(self._on_addition, addition) or self._deliver == "watch":
                return None  # nobody has read it: the agent must not think so
            await self._save(turn, addition)
            return addition
        except Exception as e:  # there is a reply already
            log.warning("no addition: %s", type(e).__name__)
            return None

    async def _tell(self, to: Callable[[Any], Any] | None, what: Any) -> bool:
        """Calls a function of the caller; False when it failed."""
        try:
            made = to(what) if to is not None else None
            if inspect.isawaitable(made):
                await made
            return True
        except Exception:
            log.exception("a function given to proactive() failed")
            return False

    def _later(self, work: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------------------- the conversation

    @asynccontextmanager
    async def _line(self, thread_id: str | None) -> AsyncIterator[_Line]:
        line = self._lines.setdefault(thread_id, _Line()) if thread_id else _Line()
        line.users += 1
        try:
            yield line
        finally:
            line.users -= 1
            if not line.users and thread_id:
                self._lines.pop(thread_id, None)

    @asynccontextmanager
    async def _turn(self, thread_id: str | None) -> AsyncIterator[None]:
        """A turn of the agent: nobody else writes in its conversation meanwhile."""
        async with self._line(thread_id) as line:
            async with line.saving:
                line.runs += 1
                line.idle.clear()
            try:
                yield
            finally:
                line.runs -= 1
                if not line.runs:
                    line.idle.set()

    async def _updates(
        self, message: Any, thread_id: str | None, options: dict[str, Any]
    ) -> AsyncIterator[Any]:
        updates = self._agent.stream(message, thread_id=thread_id, **options)
        async with aclosing(updates):
            async for update in updates:
                yield update

    async def _save(self, turn: Answered, addition: Addition) -> None:
        """The addition becomes a part of the reply that CUGA saved."""

        async def between_turns(line: _Line) -> None:
            while True:
                await line.idle.wait()
                async with line.saving:
                    if not line.runs:
                        return await _append(self._agent, turn, addition)

        try:
            async with self._line(addition.thread_id) as line:
                await asyncio.wait_for(between_turns(line), SAVE_WAITS_S)
        except Exception as e:
            log.warning("an addition is not in the saved conversation: %s", type(e).__name__)


def _given(options: dict[str, Any], config: Any, action_response: Any) -> dict[str, Any]:
    named = {"config": config, "action_response": action_response}
    return options | {k: v for k, v in named.items() if v is not None}


def _tracked(config: Any) -> dict[str, Any]:
    """`config` with the switch by which `invoke` keeps the tool calls of a turn (sdk.py, 3219)."""
    config = dict(config or {})
    return config | {"configurable": {**config.get("configurable", {}), "track_tool_calls": True}}


def _below(addition: Addition) -> str:
    return f"{addition.reply}\n\n{addition.text}"


# ----------------------------------------------------------------------------- CUGA's updates and state


def _node_with_answer(update: Any) -> tuple[str, dict[str, Any]] | None:
    """The node of an update `(namespace, {node: changes})` that has the reply, and its changes."""
    nodes = update[1] if isinstance(update, tuple) and len(update) == 2 else update
    for name, changes in nodes.items() if isinstance(nodes, dict) else ():
        if isinstance(changes, dict) and changes.get("final_answer"):
            return name, changes
    return None


def _with_answer(update: Any, answer: str) -> Any:
    name, changes = _node_with_answer(update) or ("", {})
    kept = {k: changes[k] for k in ("sources",) if k in changes}
    nodes = {name: {"final_answer": answer} | kept}
    return (update[0], nodes) if isinstance(update, tuple) else nodes


def _streamed(message: str, thread_id: str, began: str, state: Any) -> Answered:
    """What `invoke` would have returned, from the conversation's state."""
    values = (state.values if state is not None else None) or {}
    answer = values.get("final_answer") or ""
    result = SimpleNamespace(
        answer=answer,
        error=None if answer else values.get("error"),
        thread_id=thread_id,
        policy_decisions=(values.get("cuga_lite_metadata") or {}).get("policy_decisions"),
        hook_events=[],
    )
    return Answered(message, result, calls_since(began, values.get("tool_calls")), state)


async def _append(agent: Any, turn: Answered, addition: Addition) -> None:
    """Puts the addition below the saved reply, in the three places where CUGA saves a changed one
    (`CugaAgent._save_rewritten_answer`, sdk.py, 2894). Other turns may have followed since."""
    config = {"configurable": {"thread_id": addition.thread_id}}
    values, then = (await agent.graph.aget_state(config)).values or {}, turn.state.values
    update: dict[str, Any] = {}

    said = then.get("chat_messages") or [None]
    chat = list(values.get("chat_messages") or [])
    at = _place(chat, len(said) - 1, lambda m: m == said[-1] and _field(m, "type") == "ai")
    if at is not None:
        chat[at] = _with_content(chat[at], f"{_field(chat[at], 'content')}\n\n{addition.text}")
        update["chat_messages"] = chat
    if values.get("final_answer") == addition.reply and at in (None, len(chat) - 1):
        update["final_answer"] = _below(addition)

    nodes = list(values.get("messages") or [])
    last = len(then.get("messages") or []) - 1
    at = _place(nodes, last, lambda m: _payload(m).get("final_answer") == addition.reply)
    if at is not None:
        payload = _payload(nodes[at]) | {"final_answer": _below(addition)}
        nodes[at] = _with_content(nodes[at], json.dumps(payload))
        update["messages"] = nodes
    if update:
        await agent.graph.aupdate_state(config, update)


def _place(messages: list[Any], then: int, mine: Callable[[Any], bool]) -> int | None:
    """Where the message is that stood at `then`. The same words can stand in the conversation twice, and
    a long one can lose its oldest messages: the nearest."""
    places = [n for n, m in enumerate(messages) if mine(m)]
    return min(places, key=lambda n: abs(n - then), default=None)


def _payload(message: Any) -> dict[str, Any]:
    """What the final-answer node says in a message of its own, as JSON."""
    try:
        said = json.loads(_field(message, "content"))
    except (TypeError, ValueError):
        return {}
    return said if isinstance(said, dict) else {}


def _field(message: Any, name: str) -> Any:
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)


def _with_content(message: Any, content: str) -> Any:
    if isinstance(message, dict):
        return {**message, "content": content}
    return message.model_copy(update={"content": content})
