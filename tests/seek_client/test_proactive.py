"""`proactive(agent)` over the copy of CUGA's contract (`_fake_cuga`): the reply stays word for word, what is
added to it, what is saved, and when nothing happens. The real CugaAgent is in test_proactive_real.py."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pinq_seek_client import SeekClient
from pinq_seek_client.adapters.cuga import AgentKnowledge, proactive
from pinq_seek_client.addition import Addition
from tests.seek_client import _fake_cuga
from tests.seek_client._dossier import (
    ASKED,
    FLOOR,
    FLOOR_CHECK,
    FLOOR_QUOTE,
    dossier,
    left,
    point,
)
from tests.seek_client._fake_cuga import FakeCuga, FakeKnowledge, piece
from tests.seek_client._helpers import BASE, KEY, Recorder, err, ok
from tests.seek_client.test_cuga_knowledge import Seek

DRAFT = "File form R-204 before the work starts."
ASKS = left(point(FLOOR_CHECK), questions=["What holds near a river?"])
FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=ASKS))
NOTHING = ok(dossier(answer="", status="no_evidence", settled=False, left_out=left(judged=0)))
ADDED = f"What the documents also say for your case:\n- {FLOOR} (Fluvial Inundation Areas)"


async def looks_up(turn: str, called: Any) -> str:
    called("knowledge_search_knowledge", {"query": "form"}, "a page")
    return f"{DRAFT} {FLOOR}" if FLOOR in turn else DRAFT


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """`made(answers, ...)` -> (the proactive agent, CUGA's own, Seek's requests)."""
    _fake_cuga.install(monkeypatch, sandbox_execution_timeout=120)
    monkeypatch.delenv("SEEK_URL", raising=False)
    monkeypatch.delenv("SEEK_API_KEY", raising=False)
    opened: list[Any] = []

    def make(*answers: Any, agent: Any = looks_up, cuga: Any = FakeCuga, **options: Any) -> Any:
        rec = Recorder(*(answers or (FLOOR_LEFT,)))
        seek = SeekClient(BASE, KEY, transport=httpx.MockTransport(rec))
        options.setdefault(
            "mode", "review"
        )  # the sentences of FLOOR_LEFT; None: as when nobody names a mode
        inner = cuga(agent, knowledge=FakeKnowledge(kb_agent=[piece(FLOOR_QUOTE, "river.pdf", 3)]))
        opened.append(proactive(inner, seek=seek, port=0, **options))
        return opened[-1], inner, rec

    yield make
    for agent in opened:
        agent._docs.close()


def outcomes(result: Any) -> list[str]:
    return [d["outcome"] for e in result.hook_events for d in e["details"] if "outcome" in d]


def saved(cuga: FakeCuga, thread: str = "t") -> tuple[str, str, str]:
    """The last reply in the three places where CUGA keeps it."""
    values = cuga.values[thread]
    node = json.loads(values["messages"][-1].content)["final_answer"]
    return values["final_answer"], values["chat_messages"][-1].content, node


# ----------------------------------------------------------------------------- "add"


def test_the_reply_stays_word_for_word_and_the_point_comes_below(made: Any) -> None:
    agent, cuga, rec = made()
    result = asyncio.run(agent.invoke(ASKED, thread_id="t"))
    assert result.answer == f"{DRAFT}\n\n{ADDED}"
    assert cuga.turns == [ASKED] and outcomes(result) == ["spoke"]
    # the decision comes after the search: before it, no model knows of a rule that nobody mentioned
    assert [b["draft"] for b in rec.bodies()] == [{"text": DRAFT, "mode": "review"}]
    # the agent knows of it in the next turn: its reply is saved with the addition below
    assert saved(cuga) == (
        f"{DRAFT}\n\n{ADDED}",
        f"{DRAFT} [s1]\n\n{ADDED}",
        f"{DRAFT}\n\n{ADDED}",
    )


def test_with_nothing_to_add_nothing_changes(made: Any) -> None:
    agent, cuga, rec = made(NOTHING, mode="questions")
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert result.answer == DRAFT and saved(cuga) == (DRAFT, f"{DRAFT} [s1]", DRAFT)
    assert outcomes(result) == ["nothing_to_ask"]
    assert [b["draft"]["mode"] for b in rec.bodies()] == ["questions"]


@pytest.mark.parametrize("answer", [err(500, "internal"), httpx.ConnectError("down")])
def test_when_seek_fails_the_reply_is_the_agents(made: Any, answer: Any) -> None:
    def fails(request: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    agent, cuga, _ = made(fails)
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert (result.answer, outcomes(result)) == (DRAFT, ["failed"]) and saved(cuga)[0] == DRAFT


@pytest.mark.parametrize("how", ["guarded", "formatted", "waits_for_approval", "run_failed"])
@pytest.mark.parametrize("stream", [False, True])
def test_the_silent_cases(made: Any, how: str, stream: bool) -> None:
    async def works(turn: str, called: Any) -> str:
        return {"waits_for_approval": _fake_cuga.PAUSED, "run_failed": ""}.get(how, DRAFT)

    records: list[Any] = []
    agent, cuga, rec = made(agent=works, on_review=records.append)
    if how in ("guarded", "formatted"):
        outcome = "blocked" if how == "guarded" else "applied"
        kind = "intent_guard" if how == "guarded" else "output_formatter"
        cuga.decisions = [SimpleNamespace(outcome=outcome, policy_type=kind)]

    async def run() -> None:
        if stream:
            seen = [u async for u in agent.stream(ASKED, "t")]
            assert len(seen) == (2 if how == "waits_for_approval" else 3)
        else:
            await agent.invoke(ASKED, "t")

    asyncio.run(run())
    assert not rec.requests and [r["outcome"] for r in records] == [how]
    assert ADDED not in str(cuga.values.get("t"))


def test_a_reply_from_memory_gets_an_opening_that_says_so(made: Any) -> None:
    async def from_memory(turn: str, called: Any) -> str:
        return DRAFT

    asks = left(questions=["Which form?"], judged=0)
    agent, _, rec = made(
        ok(dossier(FLOOR_CHECK, answer="", left_out=asks, status="ok")), agent=from_memory
    )
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert rec.bodies()[0]["draft"]["searched"] is False
    assert f"{DRAFT}\n\nI wrote that without the documents. They say:\n- {FLOOR}" in (result.answer)


def test_the_check_of_replies_from_memory_can_be_turned_off(made: Any) -> None:
    async def from_memory(turn: str, called: Any) -> str:
        return DRAFT

    agent, _, rec = made(agent=from_memory, check_unsearched=False)
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert (result.answer, outcomes(result)) == (DRAFT, ["nothing_looked_up"]) and not rec.requests


def test_a_message_that_is_none_goes_straight_to_the_agent(made: Any) -> None:
    agent, cuga, rec = made()

    async def run() -> list[Any]:
        await agent.invoke(["a message object"], "t", user_context="u")
        await agent.invoke(None, "t", action_response="yes")
        return [u async for u in agent.stream(None, "t", action_response="yes")]

    assert len(asyncio.run(run())) == 3 and not rec.requests
    assert cuga.options[0] == {"user_context": "u"}
    assert cuga.options[1] == {"action_response": "yes"}
    assert cuga.options[2] == {"config": None, "action_response": "yes"}


# ----------------------------------------------------------------------------- the addition by itself


def test_with_on_addition_the_reply_is_there_at_once(made: Any) -> None:
    gate, got, records = threading.Event(), [], []

    def slowly(request: httpx.Request) -> httpx.Response:
        assert gate.wait(10)
        return FLOOR_LEFT

    async def on_addition(addition: Addition) -> None:
        await asyncio.sleep(0)
        got.append(addition)

    agent, cuga, _ = made(slowly, on_addition=on_addition, on_review=records.append)

    async def run() -> Any:
        result = await agent.invoke(ASKED, "t")
        assert result.answer == DRAFT and not got and outcomes(result) == []
        gate.set()
        await agent.aclose()  # it waits for the review
        return result

    result = asyncio.run(run())
    (a,) = got
    assert (a.text, a.thread_id, a.message, a.reply) == (ADDED, "t", ASKED, DRAFT)
    assert [p.text for p in a.points] == [FLOOR] and a.run_id == dossier()["run_id"]
    assert str(a) == ADDED  # what a person reads
    assert result.answer == DRAFT and saved(cuga)[0] == f"{DRAFT}\n\n{ADDED}" and cuga.closed
    assert outcomes(result) == ["spoke"] and [r["outcome"] for r in records] == ["spoke"]
    assert FLOOR not in str(records)


def test_an_addition_that_comes_during_the_next_turn_is_saved_under_its_own_reply(
    made: Any,
) -> None:
    second_runs, first_told = asyncio.Event(), asyncio.Event()

    def slowly(request: httpx.Request) -> httpx.Response:
        if ASKED not in json.loads(request.content)["need"]:
            return NOTHING
        while not second_runs.is_set():
            threading.Event().wait(0.01)
        return FLOOR_LEFT

    async def works(turn: str, called: Any) -> str:
        called("knowledge_search_knowledge", {}, "a page")
        if turn == "And the fee?":
            second_runs.set()
            await first_told.wait()
            await asyncio.sleep(0.05)  # the addition could be saved now, and must not be
            assert ADDED not in str(cuga.values["t"])
        return DRAFT if turn == ASKED else "The fee is 45 EUR."

    agent, cuga, _ = made(slowly, agent=works, on_addition=lambda a: first_told.set())

    async def run() -> None:
        await agent.invoke(ASKED, "t")
        await agent.invoke("And the fee?", "t")
        await agent.aclose()

    asyncio.run(run())
    chat = [m.content for m in cuga.values["t"]["chat_messages"]]
    assert chat == [
        ASKED,
        f"{DRAFT} [s1]\n\n{ADDED}",
        "And the fee?",
        "The fee is 45 EUR. [s1]",
    ]
    assert cuga.values["t"]["final_answer"] == "The fee is 45 EUR."
    assert not agent._lines


@pytest.mark.parametrize("turn", [0, 1])
def test_the_same_words_twice_in_a_conversation(made: Any, turn: int) -> None:
    """The addition belongs to one "Yes.", and is there when both have been said."""
    gate = asyncio.Event()

    async def works(turn: str, called: Any) -> str:
        called("knowledge_search_knowledge", {}, "a page")
        return "Yes."

    async def late(addition: Addition) -> None:
        await gate.wait()

    def answers(request: httpx.Request) -> Any:  # the two reviews run at once, in any order
        return FLOOR_LEFT if (b"Really?" in request.content) == (turn == 1) else NOTHING

    agent, cuga, _ = made(answers, answers, agent=works, on_addition=late)

    async def run() -> None:
        await agent.invoke("May I?", "t")
        await agent.invoke("Really?", "t")
        gate.set()
        await agent.aclose()

    asyncio.run(run())
    values, below = cuga.values["t"], ["", ""]
    below[turn] = f"\n\n{ADDED}"
    chat = [m.content for m in values["chat_messages"]]
    assert chat == ["May I?", f"Yes. [s1]{below[0]}", "Really?", f"Yes. [s1]{below[1]}"]
    nodes = [json.loads(m.content)["final_answer"] for m in values["messages"]]
    assert nodes == [f"Yes.{below[0]}", f"Yes.{below[1]}"]
    assert values["final_answer"] == f"Yes.{below[1]}"


def test_a_reply_that_cuga_has_dropped_meanwhile_gets_nothing(made: Any) -> None:
    """A long conversation can lose its oldest messages: the addition goes below no other reply."""

    async def later(addition: Addition) -> None:
        values = cuga.values["t"]
        for name, own in (
            ("chat_messages", "Tuesday. [s1]"),
            ("messages", '{"final_answer": "Tuesday."}'),
        ):
            values[name] = [_fake_cuga.Message("ai", own)]
        values["final_answer"] = "Tuesday."

    agent, cuga, _ = made(on_addition=later)

    async def run() -> None:
        await agent.invoke(ASKED, "t")
        await agent.aclose()

    asyncio.run(run())
    assert saved(cuga) == ("Tuesday.", "Tuesday. [s1]", "Tuesday.")


GERMAN = {
    "point": 1,
    "heading": "Was die Unterlagen für Sie auch sagen:",
    "text": "Legen Sie den Boden 60 cm über den Hochwasserstand.",
    "quote": FLOOR_QUOTE,
}
WRITTEN = f"{GERMAN['heading']}\n- {GERMAN['text']} (Fluvial Inundation Areas)"


@pytest.mark.parametrize("writes", [True, False])
def test_the_drafter_writes_the_addition_or_the_points_stand(made: Any, writes: bool) -> None:
    """One request more, after the review; the review's record has its cost, and the conversation the text."""
    wrote = ok(dossier(left_out=left(addition=[GERMAN]))) if writes else err(400, "invalid_request")
    records: list[Any] = []
    agent, cuga, rec = made(FLOOR_LEFT, wrote, drafter=True, on_review=records.append)
    result = asyncio.run(agent.invoke(ASKED, "t"))
    text = WRITTEN if writes else ADDED
    assert result.answer == f"{DRAFT}\n\n{text}" == saved(cuga)[0]
    review, write = rec.bodies()
    assert review["draft"]["mode"] == "review" and write["draft"]["mode"] == "addition"
    assert [p["text"] for p in write["draft"]["points"]] == [FLOOR]
    assert review["sources"][0]["url"] == write["sources"][0]["url"]
    assert [(r["outcome"], r["sentences"]) for r in records] == [("spoke", int(writes))]
    assert (records[0]["writer"] == "ok") == writes


def test_without_a_point_the_drafter_is_not_asked(made: Any) -> None:
    agent, _, rec = made(NOTHING, drafter=True)
    asyncio.run(agent.invoke(ASKED, "t"))
    assert len(rec.requests) == 1


def test_the_drafter_is_for_additions(made: Any) -> None:
    for options in ({"deliver": "rewrite"}, {"send_draft": False}):
        with pytest.raises(ValueError, match="drafter"):
            made(drafter=True, **options)


def test_a_function_that_fails_does_no_harm_and_the_agent_does_not_think_it_was_read(
    made: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def fails(what: Any) -> None:
        raise RuntimeError("the chat is gone")

    agent, cuga, _ = made(on_addition=fails, on_review=fails)

    async def run() -> Any:
        result = await agent.invoke(ASKED, "t")
        await agent.aclose()
        return result

    assert asyncio.run(run()).answer == DRAFT and saved(cuga)[0] == DRAFT
    assert "a function given to proactive() failed" in caplog.text


def test_watch_shows_and_saves_nothing(made: Any) -> None:
    got: list[Addition] = []
    agent, cuga, _ = made(deliver="watch", on_addition=got.append)

    async def run() -> Any:
        result = await agent.invoke(ASKED, "t")
        streamed = [u async for u in agent.stream(ASKED, "u")]
        await agent.aclose()
        return result, streamed

    result, streamed = asyncio.run(run())
    assert result.answer == DRAFT and len(streamed) == 3
    assert sorted((a.thread_id or "", a.text) for a in got) == [("t", ADDED), ("u", ADDED)]
    assert saved(cuga)[0] == saved(cuga, "u")[0] == DRAFT


def test_rewrite_gives_the_agent_one_more_turn(made: Any) -> None:
    records: list[Any] = []
    agent, cuga, _ = made(deliver="rewrite", on_review=records.append)
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert result.answer == f"{DRAFT} {FLOOR}" and len(cuga.turns) == 2
    assert outcomes(result) == ["spoke"] and records[0]["outcome"] == "spoke"


# ----------------------------------------------------------------------------- stream


def test_every_update_of_the_stream_is_cugas_own_and_the_addition_is_one_more(made: Any) -> None:
    agent, cuga, rec = made()
    mine = {"configurable": {"user": "u"}}

    async def run() -> list[Any]:
        return [u async for u in agent.stream(ASKED, "t", config=mine, shortlister="s")]

    *own, last = asyncio.run(run())
    assert [(ns, list(nodes)) for ns, nodes in own] == [
        (("CugaLiteSubgraph:1",), ["call_model"]),
        ((), ["SDKCallback"]),
        ((), ["FinalAnswerAgent"]),
    ]
    assert own[-1][1]["FinalAnswerAgent"]["final_answer"] == DRAFT
    # whoever takes the last `final_answer` of a stream, as CUGA itself does, gets the whole reply
    whole = {"final_answer": f"{DRAFT}\n\n{ADDED}", "sources": [{"n": 1}]}
    assert last == ((), {"FinalAnswerAgent": whole})
    assert saved(cuga)[0] == whole["final_answer"]
    assert "searched" not in rec.bodies()[0]["draft"]  # it knows of the look-up
    assert mine == {"configurable": {"user": "u"}}
    (options,) = cuga.options
    assert options["shortlister"] == "s" and options["config"]["configurable"]["user"] == "u"


def test_a_stream_without_a_conversation_gets_a_new_one(made: Any) -> None:
    got: list[Addition] = []
    agent, cuga, _ = made(on_addition=got.append)

    async def run() -> int:
        n = len([u async for u in agent.stream(ASKED)])
        await agent.aclose()
        return n

    assert asyncio.run(run()) == 3  # the addition does not come in the stream
    (thread,) = cuga.values
    assert got[0].thread_id == thread and thread.startswith("sdk_")


def test_a_stream_with_rewrite_goes_on_with_the_second_turn(made: Any) -> None:
    agent, _, _ = made(deliver="rewrite")

    async def run() -> list[Any]:
        return [u async for u in agent.stream(ASKED, "t")]

    updates = asyncio.run(run())
    assert len(updates) == 6
    assert updates[-1][1]["FinalAnswerAgent"]["final_answer"] == f"{DRAFT} {FLOOR}"


def test_a_stream_that_is_left_early_does_not_hold_the_conversation(made: Any) -> None:
    agent, cuga, rec = made()

    async def run() -> Any:
        updates = agent.stream(ASKED, "t")
        await updates.__anext__()
        await updates.aclose()
        return await asyncio.wait_for(agent.invoke(ASKED, "t"), 5)

    assert asyncio.run(run()).answer.startswith(DRAFT) and len(rec.requests) == 1


# ----------------------------------------------------------------------------- many at once


@pytest.mark.parametrize("how", ["invoke", "on_addition", "stream"])
def test_ten_conversations_at_once_do_not_mix(made: Any, how: str) -> None:
    def seek(request: httpx.Request) -> httpx.Response:
        said = json.loads(request.content)
        n = int(said["need"].split()[-1])
        assert said["draft"]["text"] == f"Reply {n}." and said["context"] == f"Case {n}"
        threading.Event().wait(0.02 * (n % 3))
        if n % 5 == 4:
            return NOTHING
        mine = FLOOR_CHECK | {"instruction": f"Rule {n}-X.", "quote": f"The quote of {n}-X."}
        return ok(dossier(mine, left_out=left(point(mine), questions=["q"])))

    async def works(turn: str, called: Any) -> str:
        await asyncio.sleep(0.01 * (int(turn.split()[-1]) % 4))
        called("knowledge_search_knowledge", {}, "a page")
        return f"Reply {turn.split()[-1]}."

    got: dict[str, str] = {}

    def on_addition(a: Addition) -> None:
        got[a.thread_id or ""] = f"{a.reply}\n\n{a.text}"

    options = {"on_addition": on_addition} if how == "on_addition" else {}
    agent, cuga, _ = made(seek, agent=works, **options)

    async def one(n: int) -> str:
        if how == "stream":
            last = [u async for u in agent.stream(f"Case {n}", f"t{n}")][-1]
            return last[1]["FinalAnswerAgent"]["final_answer"]
        return (await agent.invoke(f"Case {n}", f"t{n}")).answer

    async def run() -> list[str]:
        replies = await asyncio.gather(*(one(n) for n in range(10)))
        await agent.aclose()
        return replies

    replies = asyncio.run(run())
    for n in range(10):
        whole = f"Reply {n}." + (
            ""
            if n % 5 == 4
            else "\n\nWhat the documents also say for your case:\n"
            f"- Rule {n}-X. (Fluvial Inundation Areas)"
        )
        assert saved(cuga, f"t{n}")[0] == whole
        shown = got.get(f"t{n}", f"Reply {n}.") if how == "on_addition" else replies[n]
        assert shown == whole


# ----------------------------------------------------------------------------- the object


def test_seek_searches_the_agents_own_documents_and_no_tool_is_added(made: Any) -> None:
    seek = Seek(FLOOR_LEFT)
    agent, cuga, _ = made(seek)
    cuga.add_tools = lambda tools: pytest.fail("no tool is added")
    asyncio.run(agent.invoke(ASKED, "t"))
    ((status, found),) = seek.got
    assert status == 200 and [r["text"] for r in found["results"]] == [FLOOR_QUOTE]
    assert cuga.knowledge.searches[0]["in"] == ["kb_agent", "kb_sess_t"]


def test_the_address_that_seek_searches_at_is_yours_to_choose(made: Any) -> None:
    c, inner, rec = made(host="127.0.0.1", url="https://agent.example/search")
    asyncio.run(c.invoke(ASKED, "t"))
    assert rec.bodies()[0]["sources"][0]["url"] == "https://agent.example/search"
    assert c._docs.allow == "agent.example:443"


def test_everything_else_is_the_agents(made: Any) -> None:
    agent, cuga, _ = made()
    assert isinstance(agent, FakeCuga) and agent.graph is cuga.graph and agent.turns == []
    agent.hooks = ["mine"]
    assert cuga.hooks == ["mine"] and "deliver='add'" in repr(agent)
    with pytest.raises(AttributeError):
        _ = agent.nothing_of_this_name


def test_the_service_is_named_in_the_environment(
    made: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuga = FakeCuga(looks_up, knowledge=FakeKnowledge())
    with pytest.raises(ValueError, match="SEEK_URL and SEEK_API_KEY"):
        proactive(cuga, port=0)
    monkeypatch.setenv("SEEK_URL", BASE)
    monkeypatch.setenv("SEEK_API_KEY", KEY)
    agent = proactive(cuga, port=0)
    assert isinstance(agent._docs, AgentKnowledge)
    agent._docs.close()


@pytest.mark.parametrize(
    ("options", "says"),
    [
        ({"deliver": "later"}, "deliver must be one of add, rewrite, watch"),
        ({"mode": "again"}, "mode must be one of review, questions"),
        ({"deliver": "rewrite", "on_addition": print}, "no addition"),
        ({"deliver": "watch"}, "on_addition or on_review"),
    ],
)
def test_it_refuses_what_cannot_work(made: Any, options: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=says):
        made(**options)


def test_an_agent_without_documents_is_refused_with_what_to_do(made: Any) -> None:
    cuga = FakeCuga(looks_up)
    with pytest.raises(ValueError, match="DYNACONF_KNOWLEDGE__ENABLED=true"):
        proactive(cuga, seek=SeekClient(BASE, KEY), port=0)


# ----------------------------------------------------------------------------- the page's own words

RULES = "Near water\nFloors shall be 60 cm above the flood level:\n- living rooms\n- offices"
IN_ITS_WORDS = point(FLOOR_CHECK) | {
    "page_words": "Floors shall be 60 cm above the flood level: - living rooms - offices",
    "told_by": "The house is next to the river.",
}


def rules_left(*points: dict[str, Any]) -> httpx.Response:
    return ok(dossier(FLOOR_CHECK, left_out=left(*points, questions=["q"])))


def test_the_pages_words_of_a_point_have_the_lines_that_the_document_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The service's evidence is flat; the adapter has given it the piece, and still has its lines."""
    _fake_cuga.install(monkeypatch, sandbox_execution_timeout=120)
    inner = FakeCuga(looks_up, knowledge=FakeKnowledge(kb_agent=[piece(RULES, "river.pdf", 3)]))
    told: list[Addition] = []
    seek = Seek(rules_left(IN_ITS_WORDS)).client()
    agent = proactive(inner, seek=seek, port=0, mode="ask", on_addition=told.append)

    async def run() -> None:
        await agent.invoke(ASKED, "t")
        await agent.aclose()

    asyncio.run(run())
    (only,) = told[0].points
    assert (
        only.page_words == "Floors shall be 60 cm above the flood level:\n- living rooms\n- offices"
    )
    assert (only.told_by, only.text) == ("The house is next to the river.", FLOOR)


IN_FORM = (
    "Also in your documents, and not in the answer above:\n"
    "- Fluvial Inundation Areas  \n"
    "  You wrote: “The house is next to the river.”\n"
    "  > Floors shall be 60 cm above the flood level: - living rooms - offices"
)


@pytest.mark.parametrize(("show", "text"), [("sentence", ADDED), ("page", IN_FORM)])
def test_the_page_or_a_sentence_about_it(made: Any, show: str, text: str) -> None:
    agent, cuga, _ = made(rules_left(IN_ITS_WORDS), mode="ask", show=show)
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert result.answer == f"{DRAFT}\n\n{text}" and saved(cuga)[0] == result.answer


def test_where_nobody_names_a_mode_it_is_the_version_of_the_last_check(made: Any) -> None:
    """Two model calls, and the page's own words."""
    agent, cuga, rec = made(rules_left(IN_ITS_WORDS), mode=None)
    result = asyncio.run(agent.invoke(ASKED, "t"))
    assert result.answer == f"{DRAFT}\n\n{IN_FORM}" and saved(cuga)[0] == result.answer
    assert [b["draft"] for b in rec.bodies()] == [{"text": DRAFT, "mode": "ask"}]


@pytest.mark.parametrize(
    ("options", "mode", "show"),
    [
        ({"mode": None}, "ask", "page"),
        ({"mode": None, "deliver": "watch", "on_addition": print}, "ask", "page"),
        ({"mode": "ask"}, "ask", "page"),
        ({"mode": None, "show": "sentence"}, "ask", "sentence"),
        ({"mode": "review"}, "review", "sentence"),
        ({"mode": "questions"}, "questions", "sentence"),
        # what the page's words cannot do: the agent writes, the Drafter writes, the reply stays here
        ({"mode": None, "deliver": "rewrite"}, "review", "sentence"),
        ({"mode": None, "drafter": True}, "review", "sentence"),
        ({"mode": None, "send_draft": False}, "review", "sentence"),
        ({"mode": "ask", "drafter": True}, "ask", "sentence"),
    ],
)
def test_what_is_left_open_fits_what_is_named(
    made: Any, options: dict[str, Any], mode: str, show: str
) -> None:
    agent, _, _ = made(**options)
    assert (agent._review.reviewer.mode, agent._show) == (mode, show)


def test_what_has_been_shown_of_a_page_is_not_shown_again(made: Any) -> None:
    """The second point rests on another sentence of the same passage: with sentences it is news, but the person has
    read the whole passage."""
    offices = IN_ITS_WORDS | {
        "text": "It holds for offices too.",
        "quote": "living rooms - offices",
    }
    for show, again in (("sentence", ["spoke"]), ("page", ["told_already"])):
        agent, _, _ = made(rules_left(IN_ITS_WORDS), rules_left(offices), mode="ask", show=show)

        async def two(agent: Any = agent) -> Any:
            await agent.invoke(ASKED, "t")
            return await agent.invoke("And the office?", "t")

        assert outcomes(asyncio.run(two())) == again, show


@pytest.mark.parametrize(
    "options",
    [
        {"show": "pages", "mode": "ask"},
        {"show": "page"},  # the points of the other modes come from a written answer
        {"show": "page", "mode": "ask", "deliver": "rewrite"},
        {"show": "page", "mode": "ask", "drafter": True},
    ],
)
def test_the_page_is_shown_with_mode_ask_and_where_no_model_writes(
    made: Any, options: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="show"):
        made(**options)


def test_a_person_of_another_language_gets_the_sentence_with_the_original(made: Any) -> None:
    german = "Unser Haus steht am Fluss und wir möchten im Erdgeschoss Wohnräume einrichten. Was gilt für uns?"
    page = "In a Fluvial Inundation Area the floors of all rooms that are for living shall be 60 cm above the flood level."
    p = IN_ITS_WORDS | {"text": "Der Boden muss 60 cm höher liegen.", "heading": "Außerdem:"}
    agent, _, _ = made(rules_left(p | {"page_words": page}), mode="ask", show="page")
    below = asyncio.run(agent.invoke(german, "t")).answer.partition("\n\n")[2]
    assert below == (
        f"Außerdem:\n- Der Boden muss 60 cm höher liegen. (Fluvial Inundation Areas)\n  > {page}"
    )
