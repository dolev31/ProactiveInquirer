"""CUGA: the review of an agent's reply (`pinq_seek_client.review` says when it speaks). `cuga.py` has
the way in, `cuga_proactive.py` the one line that uses it."""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from typing import Any

from pinq_seek_client.adapters import require
from pinq_seek_client.adapters.cuga_knowledge import AgentKnowledge
from pinq_seek_client.client import SeekClient
from pinq_seek_client.page_words import laid_out
from pinq_seek_client.review import (
    DEFAULT_MODE,
    DEFAULT_TIMEOUT_S,
    MAX_CONTEXT,
    Point,
    Review,
    ReviewTurn,
    SeekReviewer,
    _beside,
    told_in,
)
from pinq_seek_client.review import message as message_of
from pinq_seek_client.tool import TOOL_NAME

log = logging.getLogger("pinq_seek_client")

KNOWLEDGE_SEARCH = "knowledge_search_knowledge"  # CUGA's own (backend/knowledge/sources.py, 322)
MAX_THREADS = 1000  # conversations whose earlier messages are remembered, the oldest dropped first


def SeekReview(
    client: SeekClient,
    mode: str = DEFAULT_MODE,
    *,
    after: Sequence[str] = (),
    check_unsearched: bool = True,
    send_draft: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    knowledge: AgentKnowledge | None = None,
) -> _Review:
    """Before a reply goes out, Seek says what the sources require in this person's situation and the
    draft leaves out, and the agent gets one more turn. Otherwise it is quiet, and on any failure the
    reply goes out unchanged (`pinq_seek_client.review` says when it speaks).

        review = SeekReview(client)
        result = await review.invoke(agent, "text", thread_id="t1")   # in place of agent.invoke

    `mode`: "review", "questions" (a model decides first whether anything in the draft is worth
    looking up) or "again" (the control: no request, one fixed sentence). `after`: the names of your
    search tools. In a turn that called none of them, nor CUGA's knowledge search, nor Seek, a model
    first decides whether the reply needs a source at all, so a greeting ends after one short call;
    `check_unsearched=False`: such a turn is not reviewed. Without names every turn is reviewed as if
    it had searched. The person's messages and the draft are sent to Seek;
    `send_draft=False` keeps the draft here and compares words only. `timeout_s`:
    the longest that the reply is held up. `knowledge`: search the agent's own documents and the
    conversation's files, in place of the service's sources.

    What it did is in `result.hook_events`: the event of `before_reply` has one record in its
    `details` (`outcome`, `seconds`, `waited_s`, `tokens`, `run_id`, ...; no text).

    **As a hook.** From cuga 0.4.7 on it is an `AgentHooks` too: `CugaAgent(hooks=[review])` reviews
    what `agent.invoke("text")` replies, without a call of its own. The hook is for `invoke` with one
    text: with `knowledge`, for `stream()` and for several conversations at once, call `review.invoke`.
    """
    require("cuga", "cuga", "cuga")
    try:
        hooks: Any = importlib.import_module("cuga.backend.hooks")
    except ImportError:  # before 0.4.7: `review.invoke` needs none
        kind, hook_result = _Review, None
    else:
        kind = type("SeekReview", (_Review, hooks.AgentHooks), {})
        hook_result = hooks.HookResult
    after = (*after, KNOWLEDGE_SEARCH) if after else ()
    reviewer = SeekReviewer(
        client,
        mode=mode,
        after=after,
        check_unsearched=check_unsearched,
        send_draft=send_draft,
        timeout_s=timeout_s,
    )
    return kind(reviewer, hook_result, knowledge)


@dataclass
class _Talk:
    """One conversation: the person's messages, and what the reviews have told in it, word for word."""

    said: str = ""
    told: list[str] = field(default_factory=list)


class Talks(OrderedDict[str, _Talk]):
    """What is kept of each conversation, by its thread id."""

    def of(self, thread_id: str | None) -> _Talk:
        """What is kept of this one, from now on the latest."""
        if not thread_id:
            return _Talk()
        talk = self[thread_id] = self.pop(thread_id, None) or _Talk()
        while len(self) > MAX_THREADS:
            self.popitem(last=False)
        return talk


async def compared(
    reviewer: SeekReviewer,
    said: Sequence[str],
    calls: Sequence[Any],
    reply: str,
    source: AbstractContextManager[dict[str, Any] | None],
    talk: _Talk,
    choose: Callable[[Sequence[Point]], tuple[Point, ...]] = tuple,
    pieces: Sequence[str] = (),
    show: str = "sentence",
) -> Review:
    """The review of one reply: the person's messages `said`, the tool `calls` of the turn, the documents of
    `source`, and what was found in them (`pieces`: the service's text is flat, theirs has lines). `choose`:
    which points are told. A point is told once in a conversation, unless the reply contradicts it; with `show`
    "page" (`addition_text`) the person has read the whole passage. Never raises."""
    try:
        with source as documents:
            turn = reviewer.begin(said, sources=[documents] if documents else None)
            for c in calls:
                turn.called(str(c.get("name", "")), str(c.get("result") or ""))
            # a thread of its own: the loop's own pool has few, and one is held for seconds
            review = await asyncio.wrap_future(_beside(lambda: turn.review(reply)))
    except Exception as e:  # a review must not break the agent it reviews
        return Review("failed", mode=reviewer.mode, error=type(e).__name__)
    if not review.points:
        return review
    points = choose([p for p in review.points if p.verdict == "wrong" or not _told(p, talk.told)])
    points = tuple(replace(p, page_words=laid_out(p.page_words, pieces)) for p in points)
    talk.told += [(show == "page" and p.page_words) or p.quote or p.text for p in points]
    text = message_of(points, searched=review.searched) if points else None
    outcome = review.outcome if points else "told_already"
    return replace(review, outcome=outcome, points=points, message=text)


@dataclass(frozen=True)
class Answered:
    """A turn of the person that has its reply. `state`: the conversation as CUGA saved it at the end of
    that turn, read before the next one can begin; None when it could not be read."""

    message: str
    result: Any  # CUGA's `InvokeResult`, or as much of it as a stream leaves
    calls: list[Any]
    state: Any


class _Review:
    """`invoke`, and the hooks that `SeekReview` overrides; `reviewer` does the work."""

    def __init__(
        self, reviewer: SeekReviewer, hook_result: Any, knowledge: AgentKnowledge | None
    ) -> None:
        self.reviewer = reviewer
        self._result = hook_result
        self._knowledge = knowledge
        # One agent serves many conversations at once. CUGA runs an invocation in one context, and
        # its tool calls in copies of it, which share the turn.
        self._turn: ContextVar[ReviewTurn | None] = ContextVar("seek_review_turn", default=None)
        self._invoked: ContextVar[bool] = ContextVar("seek_review_invoked", default=False)
        self._talks = Talks()

    async def invoke(
        self, agent: Any, message: Any, thread_id: str | None = None, **options: Any
    ) -> Any:
        """`agent.invoke(message, thread_id=..., **options)`, and the review after it, while the event
        loop is free. The result is the agent's last one. When its second turn fails, the first reply
        stands. Not reviewed: a list of messages, the answer to an approval, a run that waits for one,
        a run that failed, a reply that one of CUGA's guards wrote, and one that an Output Formatter
        gave its form."""
        if not reviewable(message, options):
            return await agent.invoke(message, thread_id=thread_id, **options)
        turn = await self.reply(agent, message, thread_id, **options)
        review = await self.look(turn)
        return await self.again(agent, turn.result, review, **options)

    async def reply(
        self, agent: Any, message: str, thread_id: str | None, **options: Any
    ) -> Answered:
        """The agent's own turn."""
        token = self._invoked.set(True)  # the hooks of this same review keep out of it
        try:
            began = datetime.now().isoformat()
            tracked = {**options, "track_tool_calls": True}
            result = await agent.invoke(message, thread_id=thread_id, **tracked)
        finally:
            self._invoked.reset(token)
        calls = calls_since(began, result.tool_calls)
        if not options.get("track_tool_calls"):
            result.tool_calls = []  # as the caller asked
        result.thread_id = result.thread_id or thread_id
        _events(result)  # the caller may read it before the review is over
        return Answered(message, result, calls, await state_of(agent, result.thread_id))

    async def look(
        self,
        turn: Answered,
        *,
        choose: Callable[[Sequence[Point]], tuple[Point, ...]] = tuple,
        write: bool = False,
        show: str = "sentence",
    ) -> Review:
        """The review of a reply (`compared`), and its record in `result.hook_events`. `write`: the
        Drafter writes the points that are told for the person (`SeekReviewer.write`). `show`: as for
        `compared`."""
        result, talk = turn.result, self._talks.of(turn.result.thread_id)
        said = [talk.said, turn.message]
        talk.said = f"{talk.said}\n{turn.message}".strip()[-MAX_CONTEXT:]
        why = _not_reviewed(turn)
        if why is not None:
            review = Review(why, mode=self.reviewer.mode)
        else:
            known = self._knowledge if self.reviewer.mode != "again" else None
            pieces: list[str] = []
            source = known.source(result.thread_id, pieces) if known else nullcontext()
            review = await compared(
                self.reviewer, said, turn.calls, result.answer, source, talk, choose, pieces, show
            )
            if review.points and write:
                review = await self._write(said, result.answer, review, result.thread_id)
        _note(result, review.record())
        return review

    async def again(self, agent: Any, result: Any, review: Review, **options: Any) -> Any:
        """The agent's second turn, when the review has something to say to it."""
        if review.message is None:
            return result
        again, why = None, ""
        token = self._invoked.set(True)
        try:
            again = await agent.invoke(review.message, thread_id=result.thread_id, **options)
        except Exception as e:  # there is a reply already
            why = f": {type(e).__name__}"
        finally:
            self._invoked.reset(token)
        if again is None or again.error or not again.answer:
            record_of(result)["error"] = f"the agent's second turn failed{why}"
            return result
        again.__dict__["hook_events"] = [*_events(result), *_events(again)]
        return again

    async def _write(
        self, messages: Sequence[str], reply: str, review: Review, thread_id: str | None
    ) -> Review:
        try:
            with self._knowledge.source(thread_id) if self._knowledge else nullcontext() as docs:
                sources = [docs] if docs else None
                write = partial(self.reviewer.write, messages, reply, review, sources=sources)
                return await asyncio.wrap_future(_beside(write))
        except Exception as e:  # the points are there
            return replace(review, writer=type(e).__name__)

    # ------------------------------------------------------------------------- the hooks

    def on_user_message(self, message: str, thread_id: str | None) -> None:
        if self._invoked.get():
            return
        self._turn.set(None)  # whatever happens below, never the turn before
        talk = self._talks.of(thread_id)
        self._turn.set(self.reviewer.begin([talk.said, message]))
        talk.said = f"{talk.said}\n{message}".strip()[-MAX_CONTEXT:]

    def after_tool_call(self, tool: str, args: Mapping[str, Any], result: Any) -> None:
        turn = self._turn.get()
        if turn is not None:
            turn.called(tool, str(result) if tool.endswith(TOOL_NAME) else "")

    def before_reply(self, answer: str) -> Any:
        turn = self._turn.get()
        if turn is None or self._invoked.get():
            return None
        if self._knowledge is not None and self.reviewer.mode != "again":
            why = "with the agent's own knowledge call `await review.invoke(agent, ...)`"
            review = Review("failed", mode=self.reviewer.mode, error=why)
            return self._result(details=[review.record()])
        review = turn.review(answer)
        if review.outcome == "reviewed_already":  # the reply of the turn that this review asked for
            return None
        return self._result(message=review.message, details=[review.record()])

    def on_task_end(self, answer: str) -> None:
        self._turn.set(None)


def _events(result: Any) -> list[dict[str, Any]]:
    """`result.hook_events`, which CUGA's result has from 0.4.7 on; before, one of our own."""
    return result.__dict__.setdefault("hook_events", [])


def _note(result: Any, record: dict[str, Any]) -> None:
    """Puts the record where the hook would: in the details of the reply's last event."""
    events = _events(result)
    for event in reversed(events):
        if event["hook"] == "before_reply":
            event["details"].append(record)
            return
    events.append({"hook": "before_reply", "details": [record]})


def record_of(result: Any) -> dict[str, Any]:
    """The record that `_note` put there."""
    return next(e for e in reversed(_events(result)) if e["hook"] == "before_reply")["details"][-1]


def _told(point: Point, texts: Sequence[str]) -> bool:
    return told_in(point.quote or point.text, texts)


def reviewable(message: Any, options: Mapping[str, Any]) -> bool:
    """One message of the person, and not the answer to an approval."""
    return isinstance(message, str) and options.get("action_response") is None


def calls_since(began: str, calls: Any) -> list[Any]:
    """CUGA keeps the tool calls of a conversation: those of this turn."""
    return [c for c in calls or [] if str(c.get("timestamp", "")) >= began]


async def state_of(agent: Any, thread_id: str | None) -> Any:
    """The saved state of a conversation, as CUGA reads it (`CugaAgent._approval_pending`)."""
    try:
        return await agent.graph.aget_state({"configurable": {"thread_id": thread_id}})
    except Exception as e:
        log.warning("the state of a run cannot be read (%s)", type(e).__name__)
        return None


def _not_reviewed(turn: Answered) -> str | None:
    """Why this reply must go out as it is, whatever the documents say; None when it may be reviewed."""
    if turn.result.error:
        return "run_failed"
    if turn.state is None:  # a message now could be taken for the approval that the run waits for
        return "state_unknown"
    if turn.state.next:
        return "waits_for_approval"
    decisions, events = turn.result.policy_decisions or [], _events(turn.result)
    refused = any(_of(d, "outcome") in ("blocked", "denied") for d in decisions)
    if refused or (events and all(e["hook"] != "before_reply" for e in events)):
        return "guarded"  # by a policy, or by a hook that answered itself
    if any(_of(d, "policy_type") == "output_formatter" for d in decisions):
        return "formatted"
    return None


def _of(decision: Any, name: str) -> Any:
    """A field of CUGA's `PolicyDecision`, which a stored state has as a dict."""
    value = decision.get(name) if isinstance(decision, dict) else getattr(decision, name, None)
    return getattr(value, "value", value)
