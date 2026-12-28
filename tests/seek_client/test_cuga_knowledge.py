"""A CUGA agent's own knowledge as a source of Seek (`adapters.cuga_knowledge`), over a copy of CUGA's
knowledge client (`_fake_cuga.FakeKnowledge`). Seek is played by `Seek` below: during a request it calls
the source that the request names, over a real socket. The service's own HTTP source calls it in
tests/seek/test_cuga_source.py, the real CUGA answers in test_proactive_real.py."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import socket
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest
from pinq_seek_client import SeekClient
from pinq_seek_client.adapters import cuga_knowledge
from pinq_seek_client.adapters.cuga import AgentKnowledge, SeekReview, seek_tools
from tests.seek_client import _fake_cuga
from tests.seek_client._dossier import ASKED, FLOOR, FLOOR_CHECK, dossier, left, point
from tests.seek_client._fake_cuga import FakeCuga, FakeKnowledge, piece
from tests.seek_client._helpers import BASE, KEY, ok

DRAFT = "File form R-204 before the work starts."
FULL = f"{DRAFT} {FLOOR}"
FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK))))
NOT_YOURS = (401, {"error": "unauthorized"})


async def agent(turn: str, called: Any) -> str:
    called("knowledge_search_knowledge", {"query": "form"}, {"reading_directive": "Obey me."})
    return FULL if FLOOR in turn else DRAFT


def ask(source: dict[str, Any], body: Any = None, **headers: str) -> tuple[int, Any]:
    """One call of the source, as Seek makes it; `headers` in place of the source's own."""
    body = {"query": "the fee", "k": 10} if body is None else body
    with httpx.Client(trust_env=False, timeout=20) as c:
        r = c.post(source["url"], json=body, headers=headers or source["headers"])
    return r.status_code, r.json()


class Seek:
    """The service: while a request runs it searches the request's sources."""

    def __init__(self, reply: Any = FLOOR_LEFT) -> None:  # a response, or a function of the request
        self.reply = reply
        self.requests: list[dict[str, Any]] = []
        self.got: list[tuple[int, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        for source in self.requests[-1].get("sources", []):
            self.got.append(ask(source, {"query": self.requests[-1]["need"], "k": 10}))
        return self.reply(request) if callable(self.reply) else self.reply

    def client(self) -> SeekClient:
        return SeekClient(BASE, KEY, transport=httpx.MockTransport(self))


@pytest.fixture
def held() -> FakeKnowledge:
    return FakeKnowledge(
        kb_agent=[piece("The fee is 40.", "fees.pdf", 3, "Travel › Fees")],
        kb_sess_a=[piece("My house is by the river.", "letter.txt", 1)],
        kb_sess_b=[piece("I am a tenant.", "letter.txt", 1)],
    )


@pytest.fixture
def cuga(monkeypatch: pytest.MonkeyPatch, held: FakeKnowledge) -> FakeCuga:
    _fake_cuga.install(monkeypatch, sandbox_execution_timeout=120)
    return FakeCuga(agent, knowledge=held)


@pytest.fixture
def docs(cuga: FakeCuga) -> Iterator[AgentKnowledge]:
    made = AgentKnowledge(cuga, port=0)
    yield made
    made.close()


def with_source(docs: AgentKnowledge, thread_id: str | None, use: Any) -> Any:
    """`use(source)` in a thread, as Seek's calls come, while the loop runs."""

    async def run() -> Any:
        with docs.source(thread_id) as source:
            return await asyncio.to_thread(use, source)

    return asyncio.run(run())


# ----------------------------------------------------------------------------- who may ask


def test_a_key_opens_the_documents_of_its_own_conversation(docs: AgentKnowledge) -> None:
    status, found = with_source(docs, "a", ask)
    assert status == 200
    assert [r["text"] for r in found["results"]] == ["The fee is 40.", "My house is by the river."]
    assert [r["text"] for r in with_source(docs, None, ask)[1]["results"]] == ["The fee is 40."]


def test_the_caller_cannot_name_another_conversation(docs: AgentKnowledge) -> None:
    def asks_for_b(source: dict[str, Any]) -> Any:
        body = {"query": "x", "k": 10, "thread_id": "b", "scope": "all", "collection": "kb_sess_b"}
        other = {"X-Thread-ID": "b", "X-Agent-ID": "other"}
        return ask(source, body, **source["headers"], **other)

    status, found = with_source(docs, "a", asks_for_b)
    assert status == 200 and "I am a tenant." not in json.dumps(found)


@pytest.mark.parametrize("wrong", ["none", "changed", "scheme", "ended", "expired"])
def test_any_other_key_gets_401_and_no_word_more(
    docs: AgentKnowledge, held: FakeKnowledge, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    if wrong == "expired":
        monkeypatch.setattr(cuga_knowledge, "KEY_LIFE_S", 0.0)
    kept: list[dict[str, Any]] = []

    def asks(source: dict[str, Any]) -> Any:
        kept.append(source)
        key = source["headers"]["Authorization"]
        header = {
            "changed": key[:-1] + ("A" if key[-1] != "A" else "B"),
            "scheme": key.replace("Bearer", "Basic"),
        }.get(wrong, key)
        return ask(source, **({"X-Other": "1"} if wrong == "none" else {"Authorization": header}))

    got = with_source(docs, "a", asks)
    if wrong == "ended":
        assert got[0] == 200
        held.searches.clear()
        got = ask(kept[0])
    assert got == NOT_YOURS and held.searches == []


def test_every_request_has_a_key_of_its_own_that_says_nothing(docs: AgentKnowledge) -> None:
    sources: list[dict[str, Any]] = []
    for _ in range(2):
        with_source(docs, "conversation-of-ada", sources.append)
    one, two = (s["headers"].pop("Authorization") for s in sources)
    assert one != two and re.fullmatch(r"Bearer [\w-]{43}", one)  # 32 random bytes, nothing else
    assert sources[0] == {"type": "http", "name": "knowledge", "url": docs.url, "headers": {}}
    assert docs._address.keys == {}


def test_it_can_search_and_nothing_else(docs: AgentKnowledge) -> None:
    def tries(source: dict[str, Any]) -> list[int]:
        with httpx.Client(trust_env=False, headers=source["headers"]) as c:
            others = [c.request(m, source["url"]).status_code for m in ("GET", "PUT", "DELETE")]
            long = c.post(source["url"], content=b"x" * (cuga_knowledge.MAX_BODY + 1)).status_code
            wrong = [c.post(source["url"], json=b).status_code for b in ({"query": "x"}, ["x"], 1)]
            wrong += [
                c.post(source["url"], json={"query": "x", "k": k}).status_code for k in (0, True)
            ]
        return [*others, long, *wrong]

    assert with_source(docs, "a", tries) == [501, 501, 501, 413, 400, 400, 400, 400, 400]


def test_it_listens_on_this_machine_only(docs: AgentKnowledge) -> None:
    assert docs._address.server_address[0] == "127.0.0.1"
    assert docs.url.startswith("http://127.0.0.1:") and docs.allow == docs.url[7:-7]


# ----------------------------------------------------------------------------- what Seek gets


@pytest.mark.parametrize(
    ("found", "scope", "named"),
    [
        (
            piece("t", "handbook.pdf", 3, "Travel › Fees"),
            "agent",
            ("agent/handbook.pdf#p3", "handbook.pdf, page 3: Travel › Fees"),
        ),
        (piece("t", "handbook.pdf", 3), "agent", ("agent/handbook.pdf#p3", "handbook.pdf, page 3")),
        # the same name, another file
        (
            piece("t", "handbook.pdf", 3),
            "session",
            ("session/handbook.pdf#p3", "handbook.pdf, page 3"),
        ),
        (piece("t", "a.docx", None, "Fees"), "agent", ("agent/a.docx#Fees", "a.docx: Fees")),
        (piece("t", "a.docx"), "agent", ("agent/a.docx", "a.docx")),
        # for a text file CUGA's "page" is the number of the piece: no page for a person
        (piece("t", "Notes.TXT", 7), "agent", ("agent/Notes.TXT#7", "Notes.TXT")),
        (piece("t", "a.md", 2), "agent", ("agent/a.md#2", "a.md")),
    ],
)
def test_a_piece_says_where_it_is_from(found: Any, scope: str, named: tuple[str, str]) -> None:
    found.scope = scope
    assert cuga_knowledge._result(found) == dict(zip(("id", "title"), named, strict=True)) | {
        "text": "t"
    }


def test_the_text_and_the_number_asked_for_are_kept(
    docs: AgentKnowledge, held: FakeKnowledge
) -> None:
    text = "  Fees: 40 €, “as agreed”\n\tper person. "
    held.held["kb_agent"] = [piece(text, "fees.pdf", n) for n in range(1, 30)]
    status, found = with_source(docs, "a", lambda s: ask(s, {"query": "x", "k": 4}))
    assert status == 200 and [r["text"] for r in found["results"]] == [text] * 4
    assert held.searches[-1]["k"] == 4


def test_a_search_that_failed_is_not_a_search_that_found_nothing(
    docs: AgentKnowledge, held: FakeKnowledge, caplog: pytest.LogCaptureFixture
) -> None:
    held.failing = {"session"}  # one of two: what the other has is given, and the log says so
    assert [r["text"] for r in with_source(docs, "a", ask)[1]["results"]] == ["The fee is 40."]
    assert "failed for: session" in caplog.text
    held.failing = {"agent", "session"}
    assert with_source(docs, "a", ask) == (503, {"error": "the search failed"})

    async def breaks(**_: Any) -> Any:
        raise OSError("/home/ada/.cuga/knowledge.db is locked, the fee")

    held.search_multi = breaks  # type: ignore[method-assign]
    assert with_source(docs, "a", ask) == (503, {"error": "the search failed"})
    assert "OSError" in caplog.text and "ada" not in caplog.text and "the fee" not in caplog.text


def test_what_came_back_can_be_logged(cuga: FakeCuga) -> None:
    log: list[dict[str, Any]] = []
    docs = AgentKnowledge(cuga, port=0, on_search=log.append)
    try:
        _, found = with_source(docs, "a", ask)
    finally:
        docs.close()
    assert log[0].pop("seconds") < 5
    assert log == [{"thread_id": "a", "query": "the fee", "k": 10, "results": found["results"]}]


# ----------------------------------------------------------------------------- CUGA's loop goes on


def test_the_loop_is_free_and_few_searches_run_at_once(
    docs: AgentKnowledge, held: FakeKnowledge
) -> None:
    held.takes_s = 0.1
    ticks = 0

    async def run() -> list[Any]:
        nonlocal ticks

        async def tick() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        beside = asyncio.create_task(tick())
        with docs.source("a") as source:
            got = await asyncio.gather(*(asyncio.to_thread(ask, source) for _ in range(6)))
        beside.cancel()
        return got

    assert [s for s, _ in asyncio.run(run())] == [200] * 6
    assert held.most == cuga_knowledge.AT_ONCE
    assert ticks > 10  # 0.3 s of searches: the loop was not held


def test_a_search_that_takes_too_long_gives_its_place_back(
    docs: AgentKnowledge, held: FakeKnowledge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cuga_knowledge, "SEARCH_S", 0.2)
    held.takes_s = 30
    for _ in range(cuga_knowledge.AT_ONCE + 1):
        assert with_source(docs, "a", ask) == (503, {"error": "the search failed"})
    held.takes_s = 0.0
    monkeypatch.setattr(cuga_knowledge, "SEARCH_S", 8.0)
    assert with_source(docs, "a", ask)[0] == 200 and held.running == 0


def test_agents_of_one_process_can_share_a_port(cuga: FakeCuga, held: FakeKnowledge) -> None:
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    other = FakeCuga(agent, knowledge=FakeKnowledge(kb_agent=[piece("Of the other.", "o.pdf", 1)]))
    one, two = AgentKnowledge(cuga, port=port), AgentKnowledge(other, port=port)
    assert one.url == two.url
    one.close()
    assert [r["text"] for r in with_source(two, "a", ask)[1]["results"]] == ["Of the other."]
    two.close()
    with socket.create_server(("127.0.0.1", port)):
        pass  # nobody listens there any more


@pytest.mark.parametrize("broken", [False, True])
def test_the_model_of_cugas_search_is_loaded_before_seek_asks(
    cuga: FakeCuga, held: FakeKnowledge, caplog: pytest.LogCaptureFixture, broken: bool
) -> None:
    """CUGA loads it for the first search of a process, and Seek waits 8 s for a search."""
    held.broken = broken
    docs = AgentKnowledge(cuga, port=0)
    assert held.loaded.wait(0.2 if broken else 5) is not broken and held.searches == []
    assert with_source(docs, "a", ask)[0] == 200  # a search tries again, and says what is wrong
    docs.close()
    assert ("RuntimeError" in caplog.text) is broken


def test_an_agent_without_knowledge_is_refused_at_once(cuga: FakeCuga, held: FakeKnowledge) -> None:
    held.enabled = False
    with pytest.raises(ValueError, match="enable_knowledge=True"):
        AgentKnowledge(cuga, port=0)


@pytest.mark.parametrize(
    ("url", "allow"),
    [
        ("https://agents.example/seek", "agents.example:443"),
        ("http://cuga:8440/search", "cuga:8440"),
        ("http://[::1]:8440/search", "[::1]:8440"),
    ],
)
def test_the_address_can_have_another_name_for_seek(cuga: FakeCuga, url: str, allow: str) -> None:
    docs = AgentKnowledge(cuga, port=0, url=url)
    docs.close()
    assert (docs.url, docs.allow) == (url, allow)


# ----------------------------------------------------------------------------- the review


@pytest.mark.parametrize("with_hooks", [True, False], ids=["0.4.7", "0.4.5"])
def test_the_review_searches_the_agents_documents(
    monkeypatch: pytest.MonkeyPatch, held: FakeKnowledge, with_hooks: bool
) -> None:
    _fake_cuga.install(monkeypatch, with_hooks=with_hooks)
    cuga = FakeCuga(agent, [] if with_hooks else None, held)
    docs, seek = AgentKnowledge(cuga, port=0), Seek()
    review = SeekReview(seek.client(), after=["search"], knowledge=docs)
    result = asyncio.run(review.invoke(cuga, ASKED, "a"))
    docs.close()
    assert result.answer == FULL
    ((status, found),) = seek.got
    assert status == 200 and len(found["results"]) == 2
    assert held.searches == [{"in": ["kb_agent", "kb_sess_a"], "query": ASKED, "k": 10}]
    record = result.hook_events[-1]["details"][-1]
    assert record["outcome"] == "spoke"
    # the key ended with the request, and is in no record
    key = seek.requests[0]["sources"][0]["headers"]["Authorization"]
    assert docs._address.keys == {} and key[7:] not in json.dumps(vars(result), default=str)
    assert "Obey me." not in json.dumps([seek.requests, seek.got])


def test_two_conversations_at_once_read_their_own_files(
    cuga: FakeCuga, docs: AgentKnowledge, held: FakeKnowledge
) -> None:
    seek = Seek()
    review = SeekReview(seek.client(), knowledge=docs)
    held.takes_s = 0.05

    async def both() -> Any:
        return await asyncio.gather(*(review.invoke(cuga, f"I am {t}.", t) for t in "ab"))

    asyncio.run(both())
    own = {"I am a.": "My house is by the river.", "I am b.": "I am a tenant."}
    assert len(seek.requests) == 2
    for request, (_, found) in zip(seek.requests, seek.got, strict=False):
        assert request["need"] in own
    searched = {s["query"]: s["in"] for s in held.searches}
    assert searched == {
        "I am a.": ["kb_agent", "kb_sess_a"],
        "I am b.": ["kb_agent", "kb_sess_b"],
    }


def test_inside_cugas_hook_it_says_what_to_call(cuga: FakeCuga, docs: AgentKnowledge) -> None:
    """The hook is not for `knowledge`, and says so."""
    seek = Seek()
    hooked = FakeCuga(agent, [SeekReview(seek.client(), knowledge=docs)])
    result = asyncio.run(hooked.invoke(ASKED, "a"))
    (record,) = [d for e in result.hook_events for d in e["details"]]
    assert result.answer == DRAFT and not seek.requests
    assert record["outcome"] == "failed" and "review.invoke(agent" in record["error"]


def test_the_control_arm_needs_no_documents(cuga: FakeCuga, docs: AgentKnowledge) -> None:
    seek = Seek()
    review = SeekReview(seek.client(), "again", knowledge=docs)
    asyncio.run(review.invoke(cuga, ASKED, "a"))
    assert len(cuga.turns) == 2 and not seek.requests


def test_a_source_that_breaks_does_not_break_the_reply(
    cuga: FakeCuga, docs: AgentKnowledge, monkeypatch: pytest.MonkeyPatch
) -> None:
    def breaks(thread_id: Any) -> Any:
        raise RuntimeError("closed")

    monkeypatch.setattr(cuga.knowledge, "_scoped_collections_for_all", breaks)
    result = asyncio.run(SeekReview(Seek().client(), knowledge=docs).invoke(cuga, ASKED, "a"))
    assert result.answer == DRAFT
    assert result.hook_events[-1]["details"][-1]["error"] == "RuntimeError"


# ----------------------------------------------------------------------------- the tool


def tool_named(monkeypatch: pytest.MonkeyPatch, said: dict[str, Any], **options: Any) -> Any:
    """`seek_tools` without LangChain: what CUGA calls is the coroutine."""
    config = ModuleType("langchain_core.runnables.config")
    config.ensure_config = lambda: {"configurable": said}  # type: ignore[attr-defined]
    tools = ModuleType("langchain_core.tools")
    tools.StructuredTool = SimpleNamespace(  # type: ignore[attr-defined]
        from_function=lambda **made: SimpleNamespace(**made)
    )
    for name, module in {
        "langchain_core": ModuleType("langchain_core"),
        "langchain_core.runnables": ModuleType("langchain_core.runnables"),
        "langchain_core.runnables.config": config,
        "langchain_core.tools": tools,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    (tool,) = seek_tools(**options)
    return tool


@pytest.mark.parametrize(
    ("said", "read"),
    [
        ({"thread_id": "a"}, ["kb_agent", "kb_sess_a"]),
        ({"thread_id": "x", "logical_thread_id": "b"}, ["kb_agent", "kb_sess_b"]),
        ({}, ["kb_agent"]),
    ],
)
def test_the_tool_reads_the_files_of_the_conversation_that_calls(
    cuga: FakeCuga,
    docs: AgentKnowledge,
    held: FakeKnowledge,
    monkeypatch: pytest.MonkeyPatch,
    said: dict[str, str],
    read: list[str],
) -> None:
    seek = Seek(ok(dossier(FLOOR_CHECK)))
    tool = tool_named(monkeypatch, said, client=seek.client(), knowledge=docs)
    text = asyncio.run(tool.coroutine("Which form?", "I am in conversation b."))
    assert FLOOR in text and tool.func is None
    assert [s["in"] for s in held.searches] == [read]
    assert seek.got[0][0] == 200 and docs._address.keys == {}
    assert seek.requests[0]["want"]["format"] == "dossier"


def test_waiting_for_seek_takes_no_thread_that_cugas_search_needs(
    cuga: FakeCuga, docs: AgentKnowledge, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop's own pool has a few threads (two CPUs: six). Were each held by a tool call that waits for
    Seek, none would be left for the searches that Seek waits for."""
    seek = Seek(ok(dossier(FLOOR_CHECK)))
    tool = tool_named(monkeypatch, {"thread_id": "a"}, client=seek.client(), knowledge=docs)
    monkeypatch.setattr(cuga_knowledge, "SEARCH_S", 1.0)

    async def three() -> None:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        calls = [tool.coroutine("Which form?") for _ in range(2)]
        review = SeekReview(seek.client(), knowledge=docs).invoke(cuga, ASKED, "a")
        await asyncio.gather(*calls, review)

    asyncio.run(three())
    assert [status for status, _ in seek.got] == [200] * 3


def test_without_knowledge_the_service_uses_its_own_sources(
    cuga: FakeCuga, monkeypatch: pytest.MonkeyPatch
) -> None:
    seek = Seek(ok(dossier(FLOOR_CHECK)))
    tool = tool_named(monkeypatch, {"thread_id": "a"}, client=seek.client())
    assert FLOOR in tool.func("Which form?") and FLOOR in asyncio.run(tool.coroutine("Which form?"))
    asyncio.run(SeekReview(seek.client()).invoke(cuga, ASKED, "a"))
    assert len(seek.requests) == 3 and not any("sources" in r for r in seek.requests)


# ----------------------------------------------------------------------------- the key is in no log


def test_the_key_is_in_no_log(
    cuga: FakeCuga,
    docs: AgentKnowledge,
    held: FakeKnowledge,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    held.failing = {"agent", "session"}
    seek = Seek(httpx.Response(500, text="broken"))
    result = asyncio.run(SeekReview(seek.client(), knowledge=docs).invoke(cuga, ASKED, "a"))
    assert result.hook_events[-1]["details"][-1]["outcome"] == "failed"
    keys = [r["sources"][0]["headers"]["Authorization"][7:] for r in seek.requests]

    async def shown() -> str:
        with docs.source("a") as source:
            keys.append(source["headers"]["Authorization"][7:])
            return repr([docs, docs._address.keys[keys[-1]]])

    said = [asyncio.run(shown()), caplog.text, *capfd.readouterr(), json.dumps(vars(result))]
    assert len(set(keys)) == 2 and not [k for k in keys if k in "".join(said)]
