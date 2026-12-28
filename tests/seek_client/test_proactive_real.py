"""`proactive(agent)` in the real CugaAgent (cuga 0.4.7 and 0.4.5), with a scripted model, CUGA's own knowledge
base and a stand-in for Seek that searches it.

Skipped where CUGA is not installed. As run: `python -m pytest -q --noconftest -p no:cacheprovider
tests/seek_client/test_proactive_real.py`, PYTHONPATH `.:clients/python/src`, HOME, CUGA_DBS_DIR and
CUGA_LOGGING_DIR on temporary folders, FASTEMBED_CACHE_PATH on a folder that has CUGA's embedding model.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

cuga = pytest.importorskip("cuga", reason="cuga is not installed (pinq-seek-client[cuga])")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, SystemMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from pinq_seek_client.adapters.cuga import proactive  # noqa: E402
from pinq_seek_client.addition import Addition  # noqa: E402
from tests.seek_client._dossier import (  # noqa: E402
    ASKED,
    FLOOR,
    FLOOR_CHECK,
    FLOOR_QUOTE,
    dossier,
    left,
    point,
)
from tests.seek_client._helpers import ok  # noqa: E402
from tests.seek_client.test_cuga_knowledge import Seek  # noqa: E402

DRAFT = "File form R-204 before the work starts."
MARKER = "SCRIPTED-MODEL-MARKER"
FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK), questions=["q"])))
ADDED = f"What the documents also say for your case:\n- {FLOOR} (Fluvial Inundation Areas)"
MODES = ("codeact", "function_calling")


class Scripted(BaseChatModel):
    """The agent searches its documents once for each message that has "form", and then answers."""

    mode: str = "codeact"
    seen: list[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Scripted:
        return self.model_copy()

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> Any:
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        if MARKER not in str(system):
            return _says("helper reply")
        said = [str(m.content) for m in messages if not isinstance(m, SystemMessage)]
        self.seen.append(said)
        last = said[-1].splitlines()[0]  # CUGA lists the variables of earlier turns below a message
        if "Before your reply goes out" in last:
            return _says(f"{DRAFT} {FLOOR}")
        if last.startswith("Hello"):
            return _says("Hello!")
        if "Case " in last and "form" in last:
            if self.mode == "codeact":
                call = 'r = await knowledge_search_knowledge(query="form")'
                return _says(f"```python\n{call}\nprint(r)\n```")
            args = {"query": "form"}
            asks = {"name": "knowledge_search_knowledge", "args": args, "id": "c1"}
            return _made(AIMessage(content="", tool_calls=[asks]))
        if "remove" in last:
            return _says('```python\nr = await remove_it(name="x")\nprint(r)\n```')
        case = next(s for s in reversed(said) if "Case " in s)
        return _says(f"{DRAFT} {case.split('.')[0]}.")


def _made(message: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=message)])


def _says(text: str) -> ChatResult:
    return _made(AIMessage(content=text))


@tool
async def remove_it(name: str) -> str:
    """Removes a thing."""
    return "removed"


@pytest.fixture
def made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """`made(answer of Seek, ...)` -> (the proactive agent, Seek)."""
    from cuga.config import settings

    monkeypatch.setenv("OPENAI_API_KEY", "scripted-run-no-calls")  # built by CUGA, never called
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/unused")
    monkeypatch.chdir(tmp_path)
    before = (settings.knowledge.enabled, settings.policy.enabled)
    settings.knowledge.enabled, settings.policy.enabled = True, False

    def make(
        answer: Any = FLOOR_LEFT, mode: str = "codeact", tools: Any = (), **options: Any
    ) -> Any:
        seek = Seek(answer)
        options.setdefault("mode", "review")  # the sentences of FLOOR_LEFT
        agent = cuga.CugaAgent(
            model=Scripted(mode=mode, seen=[]),
            tools=list(tools),
            enable_knowledge=True,
            special_instructions=MARKER,
            auto_load_policies=False,
            filesystem_sync=False,
        )
        return proactive(agent, seek=seek.client(), port=0, **options), seek

    yield make
    settings.knowledge.enabled, settings.policy.enabled = before


async def fill(agent: Any, folder: Path) -> None:
    path = folder / "river.md"
    path.write_text(f"# Building\n\n## Near water\n\n{FLOOR_QUOTE} File form R-204.\n")
    done = await agent.knowledge.ingest(str(path), scope="agent")
    assert done["status"] == "completed", done


def outcomes(result: Any) -> list[str]:
    return [d["outcome"] for e in result.hook_events for d in e["details"] if "outcome" in d]


async def state(agent: Any, thread: str) -> Any:
    return await agent.graph.aget_state({"configurable": {"thread_id": thread}})


def shape(updates: list[Any]) -> list[tuple[int, list[str]]]:
    return [(len(ns), list(nodes)) for ns, nodes in updates]


@pytest.mark.parametrize("mode", MODES)
def test_the_reply_stays_and_the_next_turn_knows_what_was_added(
    made: Any, tmp_path: Path, mode: str
) -> None:
    only_floor = left(point(FLOOR_CHECK), questions=["q"])
    agent, seek = made(ok(dossier(FLOOR_CHECK, answer="", left_out=only_floor)), mode)

    async def run() -> Any:
        await fill(agent, tmp_path)
        try:
            one = await agent.invoke(f"Case 1. {ASKED}", thread_id="a", execution_mode=mode)
            then = await state(agent, "a")
            two = await agent.invoke("Case 2. Why that?", thread_id="a", execution_mode=mode)
            return one, then, two
        finally:
            await agent.aclose()

    one, then, two = asyncio.run(run())
    assert one.answer == f"{DRAFT} Case 1.\n\n{ADDED}" and outcomes(one) == ["spoke"]
    assert not then.next and then.values["final_answer"] == one.answer
    # told once: the documents say the same about the second reply, and the person has read it
    assert two.answer == f"{DRAFT} Case 2." and outcomes(two) == ["told_already"]
    assert any(
        ADDED in said for said in agent._model.seen[-1]
    )  # the model of the second turn read it
    assert [r["draft"].get("searched") for r in seek.requests] == [None, False]
    assert seek.got[0][0] == 200 and FLOOR_QUOTE in seek.got[0][1]["results"][0]["text"]


@pytest.mark.parametrize("mode", MODES)
def test_the_stream_is_cugas_own_and_one_update_more(made: Any, tmp_path: Path, mode: str) -> None:
    agent, seek = made(mode=mode)
    asked = f"Case 1. {ASKED}"

    async def run() -> Any:
        await fill(agent, tmp_path)
        inner = agent._agent
        try:
            own = [u async for u in inner.stream(asked, thread_id="own", execution_mode=mode)]
            mine = [u async for u in agent.stream(asked, thread_id="a", execution_mode=mode)]
            return own, mine, await state(agent, "a")
        finally:
            await agent.aclose()

    own, mine, then = asyncio.run(run())
    assert shape(mine[:-1]) == shape(own)
    (name, last), (_, reply) = (next(iter(u[1].items())) for u in (mine[-1], own[-1]))
    assert reply["final_answer"] == f"{DRAFT} Case 1."
    assert last["final_answer"] == f"{DRAFT} Case 1.\n\n{ADDED}" == then.values["final_answer"]
    assert name == next(iter(own[-1][1])) and last["sources"] == reply["sources"]
    assert "searched" not in seek.requests[0]["draft"]  # it knows of the look-up


def test_ten_conversations_at_once(made: Any, tmp_path: Path) -> None:
    """Each with its own rule. Half are streamed."""

    def answer(request: httpx.Request) -> httpx.Response:
        said = json.loads(request.content)
        n = said["need"].split(".")[0].split()[-1]
        assert said["draft"]["text"] == f"{DRAFT} Case {n}." and said["context"] == said["need"]
        threading.Event().wait(0.05 * (int(n) % 3))
        mine = FLOOR_CHECK | {"instruction": f"Rule {n}-X.", "quote": f"The quote of {n}-X."}
        return ok(dossier(mine, left_out=left(point(mine), questions=["q"])))

    got: dict[str, Addition] = {}
    mode = "function_calling"
    agent, _ = made(answer, mode, on_addition=lambda a: got.__setitem__(a.thread_id, a))

    async def one(n: int) -> str:
        text, thread = f"Case {n}. Which form?", f"t{n}"
        if n % 2:
            async for u in agent.stream(text, thread_id=thread, execution_mode=mode):
                last = u
            return next(iter(last[1].values()))["final_answer"]
        return (await agent.invoke(text, thread_id=thread, execution_mode=mode)).answer

    async def run() -> Any:
        await fill(agent, tmp_path)
        replies = await asyncio.gather(*(one(n) for n in range(10)))
        while agent._tasks:
            await asyncio.wait(set(agent._tasks))
        states = [await state(agent, f"t{n}") for n in range(10)]
        await agent.aclose()
        return replies, states

    replies, states = asyncio.run(run())
    for n in range(10):
        assert replies[n] == f"{DRAFT} Case {n}." == got[f"t{n}"].reply
        assert [p.text for p in got[f"t{n}"].points] == [f"Rule {n}-X."]
        chat = str(states[n].values["chat_messages"])
        assert f"Rule {n}-X." in chat and chat.count("What the documents also say") == 1


def test_a_reply_that_an_output_formatter_made_is_left_alone(made: Any, tmp_path: Path) -> None:
    from cuga.config import settings

    settings.policy.enabled = True
    agent, seek = made()

    async def run() -> Any:
        await fill(agent, tmp_path)
        await agent.policies.add_output_formatter(
            name="A fixed form", format_config="FORM 7: SEE DESK", format_type="direct"
        )
        try:
            result = await agent.invoke(f"Case 1. {ASKED}", thread_id="a")
            async for u in agent.stream(f"Case 1. {ASKED}", thread_id="b"):
                last = u
            return result, last
        finally:
            await agent.aclose()

    result, last = asyncio.run(run())
    assert result.answer == "FORM 7: SEE DESK" and outcomes(result) == ["formatted"]
    assert next(iter(last[1].values()))["final_answer"] == "FORM 7: SEE DESK"
    assert not seek.requests


def test_a_run_that_waits_for_an_approval_is_left_alone(made: Any, tmp_path: Path) -> None:
    from cuga.config import settings

    settings.policy.enabled = True
    records: list[Any] = []
    agent, seek = made(tools=[remove_it], on_review=records.append)

    async def run() -> None:
        await fill(agent, tmp_path)
        await agent.policies.add_tool_approval(name="Ask first", required_tools=["remove_it"])
        try:
            await agent.invoke("Please remove it.", thread_id="a")
            assert (await state(agent, "a")).next
            async for _ in agent.stream("Please remove it.", thread_id="b"):
                pass
            assert (await state(agent, "b")).next
        finally:
            await agent.aclose()

    asyncio.run(run())
    assert [r["outcome"] for r in records] == ["waits_for_approval"] * 2 and not seek.requests


def test_a_greeting_is_one_short_question(made: Any, tmp_path: Path) -> None:
    nothing = dossier(answer="", status="no_evidence", settled=False, left_out=left(judged=0))
    agent, seek = made(ok(nothing))

    async def run() -> Any:
        await fill(agent, tmp_path)
        try:
            return await agent.invoke("Hello there", thread_id="a")
        finally:
            await agent.aclose()

    result = asyncio.run(run())
    assert result.answer == "Hello!" and outcomes(result) == ["nothing_to_ask"]
    assert [r["draft"]["searched"] for r in seek.requests] == [False]
