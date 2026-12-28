"""The CUGA adapter over a copy of CUGA's hook contract (`_fake_cuga`): the tool and its check of
CUGA's time limit, and the review in `invoke()`. The real CugaAgent is in test_cuga_real.py."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pinq_seek_client import SeekClient
from pinq_seek_client.adapters.cuga import SeekReview, seek_tools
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
from tests.seek_client._fake_cuga import AgentHooks, FakeCuga
from tests.seek_client._helpers import BASE, KEY, Recorder, err, ok

DRAFT = "File form R-204 before the work starts."
FULL = f"{DRAFT} {FLOOR}"
FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK))))
NOTHING_LEFT = ok(dossier(FLOOR_CHECK, left_out=left()))


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    return _fake_cuga.install(monkeypatch)


def client(*answers: Any) -> tuple[SeekClient, Recorder]:
    rec = Recorder(*answers)
    return SeekClient(BASE, KEY, transport=httpx.MockTransport(rec)), rec


async def agent(turn: str, called: Any) -> str:
    """Leaves the floor out, until the review names it."""
    return FULL if FLOOR in turn else DRAFT


def details(result: Any) -> list[dict[str, Any]]:
    return [d for e in result.hook_events if e["hook"] == "before_reply" for d in e["details"]]


# ----------------------------------------------------------------------------- the review


def test_the_agent_gets_one_more_turn_and_its_reply_is_complete(settings: Any) -> None:
    c, rec = client(FLOOR_LEFT)
    cuga = FakeCuga(agent, [SeekReview(c)])
    result = asyncio.run(cuga.invoke(ASKED, thread_id="t"))
    assert result.answer == FULL
    assert len(cuga.turns) == 2 and FLOOR_QUOTE in cuga.turns[1]
    assert len(rec.requests) == 1
    (record,) = details(result)  # the second before_reply adds none
    assert record["outcome"] == "spoke" and record["points_told"] == 1


def test_it_is_a_hook_of_cugas_own_class(settings: Any) -> None:
    hook = SeekReview(client(ok(dossier()))[0])
    assert isinstance(hook, AgentHooks)
    assert all(callable(getattr(hook, name)) for name in _fake_cuga.HOOK_NAMES)


def test_a_complete_reply_goes_out_after_one_turn(settings: Any) -> None:
    async def complete(turn: str, called: Any) -> str:
        return FULL

    cuga = FakeCuga(complete, [SeekReview(client(NOTHING_LEFT)[0])])
    result = asyncio.run(cuga.invoke(ASKED))
    assert (result.answer, len(cuga.turns)) == (FULL, 1)
    assert [d["outcome"] for d in details(result)] == ["nothing_left_out"]


def test_a_failure_leaves_the_reply_as_it_was_and_is_on_record(settings: Any) -> None:
    cuga = FakeCuga(agent, [SeekReview(client(err(500, "internal"))[0])])
    result = asyncio.run(cuga.invoke(ASKED))
    assert (result.answer, len(cuga.turns)) == (DRAFT, 1)
    (record,) = details(result)
    assert record["outcome"] == "failed" and record["error"]


def test_what_the_seek_tool_told_in_this_turn_is_not_told_again(settings: Any) -> None:
    async def asked_seek(turn: str, called: Any) -> str:
        # CUGA runs a tool call in a task of its own
        await asyncio.create_task(tell(called))
        return DRAFT

    async def tell(called: Any) -> None:
        called("seek_information", {"need": "n"}, f'1. Raise it. [E2] says: "{FLOOR_QUOTE}"')
        called("search", {"query": "q"}, "nothing")

    cuga = FakeCuga(asked_seek, [SeekReview(client(FLOOR_LEFT)[0])])
    result = asyncio.run(cuga.invoke(ASKED))
    assert (result.answer, len(cuga.turns)) == (DRAFT, 1)
    assert [d["outcome"] for d in details(result)] == ["told_already"]


def test_the_persons_messages_are_sent_and_each_thread_keeps_its_own(settings: Any) -> None:
    c, rec = client(NOTHING_LEFT)
    cuga = FakeCuga(agent, [SeekReview(c)])

    async def talk() -> None:
        await cuga.invoke("My house is next to the river.", thread_id="a")
        await cuga.invoke("I rent a flat.", thread_id="b")
        await cuga.invoke("Which form do I file?", thread_id="a")
        await cuga.invoke("Hello.")

    asyncio.run(talk())
    sent = [(b["need"], b["context"]) for b in rec.bodies()]
    assert sent[2:] == [
        ("Which form do I file?", "My house is next to the river.\nWhich form do I file?"),
        ("Hello.", "Hello."),
    ]
    assert sent[1] == ("I rent a flat.", "I rent a flat.")


def test_conversations_at_the_same_time_do_not_mix(settings: Any) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        return FLOOR_LEFT if b"river" in request.content else NOTHING_LEFT

    async def slow(turn: str, called: Any) -> str:
        await asyncio.sleep(0.01)
        return await agent(turn, called)

    hook = SeekReview(client(answer)[0])

    async def both() -> list[Any]:
        # an agent object each, one hook: the hook is what must keep them apart
        one, two = FakeCuga(slow, [hook]), FakeCuga(slow, [hook])
        return await asyncio.gather(
            one.invoke("My house is next to the river.", "a"), two.invoke("I rent a flat.", "b")
        )

    river, flat = asyncio.run(both())
    assert (river.answer, flat.answer) == (FULL, DRAFT)


def test_a_list_of_messages_is_not_reviewed_with_the_turn_before(settings: Any) -> None:
    c, rec = client(NOTHING_LEFT)
    cuga = FakeCuga(agent, [SeekReview(c)])

    async def talk() -> Any:
        await cuga.invoke(ASKED, "t")
        return await cuga.invoke(["a message object"], "t")

    result = asyncio.run(talk())
    assert result.answer == DRAFT and details(result) == [] and len(rec.requests) == 1


@pytest.mark.parametrize(
    ("tool", "turns"),
    [("search_documents", 2), ("knowledge_search_knowledge", 2), ("add_numbers", 1), ("", 1)],
)
def test_named_tools_start_a_review_and_so_do_cugas_knowledge_and_seek(
    settings: Any, tool: str, turns: int
) -> None:
    async def looks_up(turn: str, called: Any) -> str:
        if tool:
            called(tool, {}, "a page")
        return await agent(turn, called)

    c, rec = client(FLOOR_LEFT)
    only_after = SeekReview(c, after=("search_documents",), check_unsearched=False)
    cuga = FakeCuga(looks_up, [only_after])
    result = asyncio.run(cuga.invoke(ASKED))
    assert len(cuga.turns) == turns and len(rec.requests) == turns - 1
    assert details(result)[0]["outcome"] == ("spoke" if turns == 2 else "nothing_looked_up")


def test_the_control_arm_is_the_same_hook_with_one_fixed_sentence(settings: Any) -> None:
    c, rec = client()
    cuga = FakeCuga(agent, [SeekReview(c, mode="again", after=("search",))])

    async def looks_up(turn: str, called: Any) -> str:
        called("search", {}, "a page")
        return DRAFT

    cuga.agent = looks_up
    result = asyncio.run(cuga.invoke(ASKED))
    assert cuga.turns[1:] == [
        "Check your reply against the documents once more, and give the whole reply again."
    ]
    assert not rec.requests and details(result)[0]["outcome"] == "spoke"


# ----------------------------------------------------------------------------- outside the hook


def waits_for(event: threading.Event, waited: list[bool]) -> Any:
    """Seek, which answers when `event` is set, or after a second and a half."""

    def answer(request: httpx.Request) -> httpx.Response:
        waited.append(event.wait(1.5))
        return FLOOR_LEFT

    return answer


@pytest.mark.parametrize("outside", [True, False])
def test_only_a_review_outside_the_hook_lets_other_conversations_go_on(
    settings: Any, outside: bool
) -> None:
    other_done, waited = threading.Event(), []
    c, rec = client(waits_for(other_done, waited))
    review = SeekReview(c)
    first, other = FakeCuga(agent, [review]), FakeCuga(agent, [])

    async def second() -> Any:
        while not rec.requests:  # the first one's reply waits for Seek
            await asyncio.sleep(0.01)
        result = await other.invoke("I rent a flat.", "b")
        other_done.set()
        return result

    async def both() -> list[Any]:
        one = review.invoke(first, ASKED, "a") if outside else first.invoke(ASKED, "a")
        return await asyncio.gather(one, second())

    river, flat = asyncio.run(both())
    assert (river.answer, flat.answer) == (FULL, DRAFT)
    assert waited == [outside]


def test_outside_the_hook_the_review_is_the_same(settings: Any) -> None:
    c, rec = client(FLOOR_LEFT, NOTHING_LEFT)
    review = SeekReview(c)
    cuga = FakeCuga(agent, [review])

    async def talk() -> list[Any]:
        return [
            await review.invoke(cuga, "The house is next to the river.", "t"),
            await review.invoke(cuga, "And the fee?", "t"),
        ]

    result, later = asyncio.run(talk())
    assert result.answer == FULL and len(cuga.turns) == 3 and FLOOR_QUOTE in cuga.turns[1]
    assert [d["outcome"] for d in details(result)] == ["spoke"]
    assert [d["outcome"] for d in details(later)] == ["nothing_left_out"]
    # the text of the review was a turn of the thread, and is no message of the person
    assert rec.bodies()[1]["context"] == "The house is next to the river.\nAnd the fee?"


def test_a_new_conversation_goes_on_in_the_thread_that_cuga_gave_it(settings: Any) -> None:
    c, rec = client(FLOOR_LEFT, NOTHING_LEFT)
    review, threads = SeekReview(c), []

    class Cuga(FakeCuga):
        async def invoke(self, message: Any, thread_id: Any = None, **options: Any) -> Any:
            threads.append((thread_id, options.get("user_context")))
            return await super().invoke(message, thread_id, **options)

    cuga = Cuga(agent, [])

    async def talk() -> None:
        first = await review.invoke(cuga, ASKED, user_context="u")
        await review.invoke(cuga, "And the fee?", first.thread_id)

    asyncio.run(talk())
    assert threads == [(None, "u"), ("new-1", "u"), ("new-1", None)]
    assert rec.bodies()[1]["context"] == f"{ASKED}\nAnd the fee?"


def test_a_run_that_waits_for_an_approval_is_not_reviewed(settings: Any) -> None:
    async def waits(turn: str, called: Any) -> str:
        return _fake_cuga.PAUSED

    c, rec = client(FLOOR_LEFT)
    review = SeekReview(c)
    result = asyncio.run(review.invoke(FakeCuga(waits, [review]), ASKED, "t"))
    assert result.answer == _fake_cuga.PAUSED and not rec.requests
    assert [d["outcome"] for d in details(result)] == ["waits_for_approval"]


@pytest.mark.parametrize("fails", ["", "raises"])
def test_a_second_turn_that_fails_leaves_the_first_reply(settings: Any, fails: str) -> None:
    async def once(turn: str, called: Any) -> str:
        if FLOOR in turn and fails:
            raise RuntimeError("the model is gone")
        return "" if FLOOR in turn else DRAFT

    review = SeekReview(client(FLOOR_LEFT)[0])
    result = asyncio.run(review.invoke(FakeCuga(once, [review]), ASKED, "t"))
    assert result.answer == DRAFT and not result.error
    assert [d["outcome"] for d in details(result)] == ["spoke"]


@pytest.mark.parametrize("version", ["0.4.7", "0.4.5"])
def test_invoke_needs_no_hook(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """The same call, the same reply and the same record with a version of CUGA that has no hooks."""
    has_hooks = version == "0.4.7"
    _fake_cuga.install(monkeypatch, with_hooks=has_hooks)
    review = SeekReview(client(FLOOR_LEFT)[0])
    assert isinstance(review, AgentHooks) is has_hooks
    cuga = FakeCuga(agent, [] if has_hooks else None)
    result = asyncio.run(review.invoke(cuga, ASKED, "t"))
    assert result.answer == FULL and len(cuga.turns) == 2
    assert [d["outcome"] for d in details(result)] == ["spoke"]


def test_outside_the_hook_only_this_turns_calls_count(settings: Any) -> None:
    c, rec = client(FLOOR_LEFT)
    review = SeekReview(c, after=["search"], check_unsearched=False)

    async def looks_up_first(turn: str, called: Any) -> str:
        if turn == ASKED:
            called("search", {}, "a page")
        return DRAFT

    cuga = FakeCuga(looks_up_first)

    async def talk() -> list[Any]:
        one = await review.invoke(cuga, ASKED, "t")
        return [one, await review.invoke(cuga, "Thank you.", "t", track_tool_calls=True)]

    first, thanks = asyncio.run(talk())
    assert [d["outcome"] for d in details(first)] == ["spoke"] and first.tool_calls == []
    # the caller asked for the calls: CUGA gives those of the whole thread, the first turn's too
    assert [t["name"] for t in thanks.tool_calls] == ["search"]
    assert [d["outcome"] for d in details(thanks)] == ["nothing_looked_up"]
    assert len(rec.requests) == 1


def test_outside_the_hook_what_seek_told_is_not_told_again(settings: Any) -> None:
    async def asks_seek(turn: str, called: Any) -> str:
        called("seek_information", {"need": "x"}, f'E2 "{FLOOR_QUOTE}"')
        return DRAFT

    review = SeekReview(client(FLOOR_LEFT)[0])
    result = asyncio.run(review.invoke(FakeCuga(asks_seek), ASKED, "t"))
    assert [d["outcome"] for d in details(result)] == ["told_already"]


@pytest.mark.parametrize("how", ["policy", "hook"])
def test_the_reply_of_a_guard_is_not_reviewed(settings: Any, how: str) -> None:
    """A second turn would let the agent answer what the guard refused."""
    c, rec = client(FLOOR_LEFT)
    cuga = FakeCuga(agent, [])
    if how == "policy":
        cuga.decisions = [SimpleNamespace(outcome=SimpleNamespace(value="blocked"))]
    else:  # sdk.py, 3006: the agent did not run

        async def refuses(message: str, thread_id: Any = None, **options: Any) -> Any:
            events = [{"hook": "on_user_message", "details": []}]
            fields = {"tool_calls": [], "policy_decisions": [], "hook_events": events}
            return _fake_cuga.Result(answer="No.", error=None, thread_id="t", **fields)

        cuga.invoke = refuses  # type: ignore[method-assign]
    result = asyncio.run(SeekReview(c).invoke(cuga, ASKED, "t"))
    assert not rec.requests and len(cuga.turns) == (how == "policy")
    assert [d["outcome"] for d in details(result)] == ["guarded"]


def test_a_reply_that_an_output_formatter_gave_its_form_is_left_alone(settings: Any) -> None:
    c, rec = client(FLOOR_LEFT)
    cuga = FakeCuga(agent, [])
    applied, kind = SimpleNamespace(value="applied"), SimpleNamespace(value="output_formatter")
    cuga.decisions = [SimpleNamespace(outcome=applied, policy_type=kind)]
    result = asyncio.run(SeekReview(c).invoke(cuga, ASKED, "t"))
    assert result.answer == DRAFT and not rec.requests
    assert [d["outcome"] for d in details(result)] == ["formatted"]
    # another policy that was applied, a playbook, changes nothing for the review
    cuga.decisions = [
        SimpleNamespace(outcome=applied, policy_type=SimpleNamespace(value="playbook"))
    ]
    assert asyncio.run(SeekReview(c).invoke(cuga, ASKED, "u")).answer == FULL


def test_a_point_is_told_once_in_a_conversation_unless_the_reply_contradicts_it(
    settings: Any,
) -> None:
    wrong = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK, "wrong"))))
    c, _ = client(FLOOR_LEFT, FLOOR_LEFT, wrong, FLOOR_LEFT)
    review, cuga = SeekReview(c), FakeCuga(agent)

    async def talk() -> list[Any]:
        return [
            await review.invoke(cuga, ASKED, "t"),
            await review.invoke(cuga, "And the fee?", "t"),
            await review.invoke(cuga, "So 30 cm will do?", "t"),
            await review.invoke(cuga, ASKED, "another"),
        ]

    results = asyncio.run(talk())
    assert [d["outcome"] for r in results for d in details(r)] == [
        "spoke",
        "told_already",
        "spoke",
        "spoke",
    ]
    assert details(results[1])[0]["points_told"] == 0


def test_a_turn_without_a_lookup_is_judged_by_a_model_first(settings: Any) -> None:
    asks = left(questions=["Which form?"], judged=0)
    nothing = ok(dossier(answer="", status="no_evidence", settled=False, left_out=left(judged=0)))
    c, rec = client(nothing, ok(dossier(FLOOR_CHECK, left_out=asks)))
    review, cuga = SeekReview(c, after=["search"]), FakeCuga(agent)

    async def talk() -> list[Any]:
        return [
            await review.invoke(cuga, "Hello!", "t"),
            await review.invoke(cuga, ASKED, "t"),
        ]

    hello, form = asyncio.run(talk())
    assert [d["outcome"] for r in (hello, form) for d in details(r)] == ["nothing_to_ask", "spoke"]
    assert [b["draft"]["searched"] for b in rec.bodies()] == [False, False]
    assert form.answer == FULL and "without looking anything up" in cuga.turns[-1]


def test_a_run_whose_state_cannot_be_read_is_not_reviewed(settings: Any) -> None:
    c, rec = client(FLOOR_LEFT)
    cuga = FakeCuga(agent)
    cuga.graph = None
    result = asyncio.run(SeekReview(c).invoke(cuga, ASKED, "t"))
    assert result.answer == DRAFT and not rec.requests
    assert [d["outcome"] for d in details(result)] == ["state_unknown"]


def test_it_forgets_the_oldest_conversations(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pinq_seek_client.adapters.cuga_review.MAX_THREADS", 2)
    hook: Any = SeekReview(client(ok(dossier()))[0])
    for thread in "abc":
        hook.on_user_message("x" * 20000, thread)
    assert list(hook._talks) == ["b", "c"]
    assert all(len(talk.said) == 16000 for talk in hook._talks.values())


# ----------------------------------------------------------------------------- the tool


def test_a_limit_too_short_for_seek_is_refused_with_the_setting_to_change(settings: Any) -> None:
    with pytest.raises(ValueError) as e:
        seek_tools(client(ok())[0])
    text = str(e.value)
    assert "after 30 s" in text and "may take 95 s" in text
    assert "DYNACONF_ADVANCED_FEATURES__SANDBOX_EXECUTION_TIMEOUT=120" in text
    assert "settings.advanced_features.sandbox_execution_timeout = 120" in text


def test_the_limit_follows_the_deadline(settings: Any) -> None:
    c, _ = client(ok())
    settings.advanced_features.sandbox_execution_timeout = 120
    with pytest.raises(ValueError, match="may take 215 s.*TIMEOUT=215"):
        seek_tools(c, limits={"deadline_ms": 180000})


def test_the_tool_takes_positional_arguments_and_asks_for_a_dossier(settings: Any) -> None:
    pytest.importorskip("langchain_core", reason="langchain-core is not installed")
    settings.advanced_features.sandbox_execution_timeout = 120
    c, rec = client(ok(dossier(FLOOR_CHECK)))
    (tool,) = seek_tools(c)
    assert tool.name == "seek_information"
    assert list(tool.args_schema.model_fields) == ["need", "context"]
    text = asyncio.run(tool.coroutine("Which form?", "Next to the river."))  # as CUGA calls it
    assert FLOOR_QUOTE in text and tool.func("Which form?") and tool.invoke({"need": "n"})
    body = rec.bodies()[0]
    assert (body["need"], body["context"]) == ("Which form?", "Next to the river.")
    assert body["want"] == {"format": "dossier"}
