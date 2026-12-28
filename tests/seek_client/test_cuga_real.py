"""The CUGA adapter in the real CugaAgent (cuga 0.4.7), with a scripted model and no network.

Skipped where CUGA is not installed: it is too large for the repository's environment. As run:
`python -m pytest -q --noconftest -p no:cacheprovider tests/seek_client/test_cuga_real.py` from the
root of this repository, PYTHONPATH `.:clients/python/src`, in an environment with `cuga==0.4.7`
and `pytest`. The scripted model follows CUGA's own tests/unit/hooks/test_agent_loop.py.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Callable
from typing import Any

import httpx
import pytest

cuga = pytest.importorskip("cuga", reason="cuga is not installed (pinq-seek-client[cuga])")

from cuga.backend.hooks import AgentHooks  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, SystemMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from pinq_seek_client import SeekClient  # noqa: E402
from pinq_seek_client.adapters.cuga import SeekReview, seek_tools  # noqa: E402
from tests.seek_client import _fake_cuga  # noqa: E402
from tests.seek_client._dossier import (  # noqa: E402
    ASKED,
    FLOOR,
    FLOOR_CHECK,
    FLOOR_QUOTE,
    dossier,
    left,
    point,
)
from tests.seek_client._helpers import BASE, KEY, Recorder, ok  # noqa: E402

FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK))))
NOTHING_LEFT = ok(dossier(FLOOR_CHECK, left_out=left()))
DRAFT = "File form R-204 before the work starts."
FULL = f"{DRAFT} {FLOOR}"
MARKER = "SCRIPTED-MODEL-MARKER"
MODES = ("codeact", "function_calling")


class Scripted(BaseChatModel):
    """Answers a step of the agent with `reply(last message)`; other calls of CUGA get a filler."""

    reply: Callable[[str], AIMessage]
    seen: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Scripted:
        return (
            self.model_copy()
        )  # another object: function calling refuses a model that is not bound

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> Any:
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        if MARKER not in str(system):
            message = AIMessage(content="helper reply")
        else:
            self.seen.append(str(messages[-1].content))
            message = self.reply(self.seen[-1])
        return ChatResult(generations=[ChatGeneration(message=message)])


class Mark(AgentHooks):
    def before_llm_call(self, thread_id: Any) -> str:
        return MARKER


def seek(*answers: Any) -> tuple[SeekClient, Recorder]:
    rec = Recorder(*answers)
    return SeekClient(BASE, KEY, transport=httpx.MockTransport(rec)), rec


def says(text: str) -> AIMessage:
    return AIMessage(content=text)


def calls(mode: str, name: str, *args: str) -> AIMessage:
    """One tool call as the model writes it in this mode; code gets positional arguments."""
    if mode == "codeact":
        inside = ", ".join(repr(a) for a in args)
        return says(f"```python\nprint(await {name}({inside}))\n```")
    named = dict(zip(("need", "context"), args, strict=False))
    return AIMessage(content="", tool_calls=[{"name": name, "args": named, "id": "c1"}])


@pytest.fixture
def features(monkeypatch: pytest.MonkeyPatch) -> Any:
    from cuga.config import settings

    monkeypatch.setenv("OPENAI_API_KEY", "scripted-run-no-calls")  # built by CUGA, never called
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/unused")
    f = settings.advanced_features
    before = (f.sandbox_execution_timeout, f.tool_call_timeout)
    f.sandbox_execution_timeout = 120
    yield f
    f.sandbox_execution_timeout, f.tool_call_timeout = before


def agent(reply: Any, hooks: Any = (), **options: Any) -> tuple[Any, Scripted]:
    model = Scripted(reply=reply, seen=[])
    made = cuga.CugaAgent(
        model=model,
        hooks=[Mark(), *hooks],
        auto_load_policies=False,
        filesystem_sync=False,
        **options,
    )
    return made, model


def reviews(result: Any) -> list[dict[str, Any]]:
    return [d for e in result.hook_events if e["hook"] == "before_reply" for d in e["details"]]


@tool
async def slow(need: str) -> str:
    """Answers after two seconds."""
    await asyncio.sleep(2)
    return "SLOW-ANSWER"


# ----------------------------------------------------------------------------- the review


@pytest.mark.parametrize("mode", MODES)
def test_the_review_gives_the_real_agent_one_more_turn(features: Any, mode: str) -> None:
    c, rec = seek(FLOOR_LEFT)
    made, model = agent(
        lambda last: says(FULL if FLOOR in last else DRAFT),
        [SeekReview(c)],
        tools=[slow],  # function calling does not start without a tool
    )
    result = asyncio.run(made.invoke(ASKED, thread_id="t-1", execution_mode=mode))
    assert result.answer == FULL and not result.error
    assert len(model.seen) == 2 and FLOOR_QUOTE in model.seen[1]
    assert [(r["outcome"], r["points_told"]) for r in reviews(result)] == [("spoke", 1)]
    assert [(b["need"], b["draft"]["text"]) for b in rec.bodies()] == [(ASKED, DRAFT)]


def test_a_quiet_review_changes_nothing(features: Any) -> None:
    c, _ = seek(NOTHING_LEFT)
    made, model = agent(lambda last: says(FULL), [SeekReview(c)])
    result = asyncio.run(made.invoke(ASKED))  # without a thread id
    assert (result.answer, len(model.seen)) == (FULL, 1)
    assert [r["outcome"] for r in reviews(result)] == ["nothing_left_out"]


@pytest.mark.parametrize("mode", MODES)
def test_the_tool_works_and_the_review_knows_what_it_told(features: Any, mode: str) -> None:
    c, rec = seek(FLOOR_LEFT)

    def reply(last: str) -> AIMessage:
        if FLOOR_QUOTE in last:
            return says(DRAFT)  # the agent read it, and leaves it out all the same
        return calls(mode, "seek_information", "Which form?", "Next to the river.")

    made, model = agent(reply, [SeekReview(c)], tools=seek_tools(c))
    result = asyncio.run(made.invoke(ASKED, thread_id="t-2", execution_mode=mode))
    assert result.answer == DRAFT and len(model.seen) == 2
    assert {b["need"] for b in rec.bodies()} == {ASKED, "Which form?"}
    assert [r["outcome"] for r in reviews(result)] == ["told_already"]


# ----------------------------------------------------------------------------- two conversations at once


@tool
async def look(need: str) -> str:
    """Looks a thing up."""
    return "File form R-204."


@pytest.mark.parametrize("mode", MODES)
def test_a_second_conversation_while_the_first_ones_reply_waits_for_seek(
    features: Any, mode: str
) -> None:
    """One agent, two threads, one event loop. Seek answers when the second conversation is over, or after 10 s."""
    over, waited = threading.Event(), []

    def slowly(request: httpx.Request) -> httpx.Response:
        waited.append(over.wait(10))
        return FLOOR_LEFT

    c, rec = seek(slowly)

    def reply(last: str) -> AIMessage:
        if "flat" in last:
            return says("Nothing to file.")  # the second person; nothing is looked up
        if FLOOR in last:
            return says(FULL)
        return says(DRAFT) if "File form" in last else calls(mode, "look", "Which form?")

    review = SeekReview(c, after=["look"], check_unsearched=False)
    made, model = agent(reply, [review], tools=[look])

    async def second() -> Any:
        while not rec.requests:
            await asyncio.sleep(0.01)
        result = await made.invoke("I rent a flat.", thread_id="b", execution_mode=mode)
        over.set()
        return result

    async def both() -> list[Any]:
        first = review.invoke(made, ASKED, "a", execution_mode=mode)
        return await asyncio.gather(first, second())

    river, flat = asyncio.run(both())
    assert (river.answer, flat.answer) == (FULL, "Nothing to file.")
    assert waited == [True]
    assert [(r["outcome"], r["points_told"]) for r in reviews(river)] == [("spoke", 1)]
    assert [r["outcome"] for r in reviews(flat)] == ["nothing_looked_up"]
    assert [(b["context"], b["draft"]["text"]) for b in rec.bodies()] == [(ASKED, DRAFT)]


# ----------------------------------------------------------------------------- the time limits


def test_the_default_limit_is_refused_and_the_setting_named_works(features: Any) -> None:
    features.sandbox_execution_timeout = 30
    c, _ = seek(ok())
    with pytest.raises(ValueError, match="SANDBOX_EXECUTION_TIMEOUT=120"):
        seek_tools(c)
    features.sandbox_execution_timeout = 120  # as the message says
    assert [t.name for t in seek_tools(c)] == ["seek_information"]


# ----------------------------------------------------------------------------- the copied contract


def test_the_fake_has_the_real_contract() -> None:
    from cuga.backend import hooks as real

    assert _fake_cuga.HOOK_NAMES == real.HOOK_NAMES
    for name in real.HOOK_NAMES:
        ours = list(inspect.signature(getattr(_fake_cuga.AgentHooks, name)).parameters)
        assert ours == list(inspect.signature(getattr(real.AgentHooks, name)).parameters), name
    fields = {"message", "details", "answer"}
    assert set(real.HookResult.__dataclass_fields__) == fields
    assert set(_fake_cuga.HookResult.__dataclass_fields__) == fields
