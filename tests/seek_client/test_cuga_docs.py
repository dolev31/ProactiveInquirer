"""docs/SEEK_CUGA.md: its Python is run, against the copies of CUGA's agent and knowledge client (`_fake_cuga`); what it says about
settings and outcomes is compared with the code. The review of any agent's reply in clients/python/README.md is run here
too, with a stand-in for the OpenAI Agents SDK's `Runner`."""

from __future__ import annotations

import asyncio
import functools
import inspect
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest
from pinq_seek_client import SeekClient, review
from pinq_seek_client.adapters import cuga as adapter
from pinq_seek_client.adapters import cuga_knowledge, cuga_review
from pinq_seek_client.addition import settled
from pinq_seek_client.page_words import _LINES, page_text
from pinq_seek_client.review import Point
from tests.seek_client import _fake_cuga
from tests.seek_client._dossier import FLOOR, FLOOR_CHECK, FLOOR_QUOTE, dossier, left, point
from tests.seek_client._helpers import BASE, KEY, Recorder, ok
from tests.seek_client.test_cuga_knowledge import Seek

DOC = Path(__file__).resolve().parents[2] / "docs" / "SEEK_CUGA.md"
PAGE = DOC.read_text()
README = DOC.parents[1] / "clients" / "python" / "README.md"
FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK))))


def test_the_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's Python as it stands, then its way for a chat."""
    _fake_cuga.install(monkeypatch)
    mine = [object()]
    made: list[_fake_cuga.FakeCuga] = []

    async def works(turn: str, called: Any) -> str:
        called("knowledge_search_knowledge", {"query": "form"}, "File form R-204.")
        return "File form R-204."

    def cuga_agent(*, tools: list[Any], enable_knowledge: bool) -> _fake_cuga.FakeCuga:
        assert tools is mine and enable_knowledge
        held = _fake_cuga.FakeKnowledge(
            kb_agent=[_fake_cuga.piece(FLOOR_QUOTE, "river.pdf", 3)],
            kb_sess_a=[_fake_cuga.piece("I rent the house.", "letter.txt", 1)],
        )
        made.append(_fake_cuga.FakeCuga(works, knowledge=held))
        return made[-1]

    asked = left(point(FLOOR_CHECK), questions=["What holds near a river?"])
    seek = Seek(ok(dossier(FLOOR_CHECK, left_out=asked)))
    monkeypatch.setattr(sys.modules["cuga"], "CugaAgent", cuga_agent, raising=False)
    at_any_port = functools.partial(adapter.proactive, seek=seek.client(), port=0)
    monkeypatch.setattr(adapter, "proactive", at_any_port)
    (block,) = re.findall(r"```python\n(.*?)\n```", PAGE, re.DOTALL)
    names: dict[str, Any] = {"my_tools": mine}
    exec(compile(block, str(DOC), "exec"), names)
    answer = asyncio.run(names["reply"]("Which form do I file?", "a"))
    names["agent"]._docs.close()
    assert answer.startswith(
        "File form R-204.\n\nAlso in your documents, and not in the answer above:"
    )
    assert f"> {FLOOR_QUOTE}" in answer and FLOOR not in answer  # the sentence: `addition.points`
    ((status, found),) = seek.got
    assert status == 200
    assert [r["text"] for r in found["results"]] == [FLOOR_QUOTE, "I rent the house."]

    posted: list[tuple[str, str]] = []

    async def post(thread_id: str, text: str) -> None:
        posted.append((thread_id, text))

    (send,) = re.findall(r"`(await chat\.post\(.*?\))`", PAGE)
    assert "`async def\nsend(addition)`" in PAGE and "on_addition=send" in PAGE
    names["chat"] = SimpleNamespace(post=post)
    exec(f"async def send(addition):\n    {send}", names)

    async def chat() -> str:
        agent = adapter.proactive(
            cuga_agent(tools=mine, enable_knowledge=True), on_addition=names["send"]
        )
        reply = await agent.invoke("Which form do I file?", thread_id="b")
        await agent.aclose()
        return reply.answer

    assert asyncio.run(chat()) == "File form R-204."
    ((thread, text),) = posted
    assert thread == "b" and FLOOR_QUOTE in text


def test_the_port_of_the_page_is_the_clients() -> None:
    (port,) = re.findall(r"\| (\d+) on 127\.0\.0\.1 \|", PAGE)
    assert int(port) == cuga_knowledge.DEFAULT_PORT


def test_the_readmes_review_of_any_agents_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    async def run(agent: Any, messages: list[dict[str, str]]) -> Any:
        asked.append(messages)
        text = FLOOR if FLOOR_QUOTE in messages[-1]["content"] else "File form R-204."
        history = [*messages, {"role": "assistant", "content": text}]
        return SimpleNamespace(final_output=text, to_input_list=lambda: history)

    agents = ModuleType("agents")
    agents.Runner = SimpleNamespace(run=run)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agents", agents)
    rec = Recorder(FLOOR_LEFT)
    monkeypatch.setattr(
        "pinq_seek_client.SeekClient",
        lambda url, key: SeekClient(url, key, transport=httpx.MockTransport(rec)),
    )
    monkeypatch.setenv("SEEK_URL", BASE)
    monkeypatch.setenv("SEEK_API_KEY", KEY)
    (block,) = re.findall(
        r"test_cuga_docs\.py runs it [^\n]*-->\n```python\n(.*?)\n```",
        README.read_text(),
        re.DOTALL,
    )
    names: dict[str, Any] = {}
    exec(compile(block, str(README), "exec"), names)
    messages = [{"role": "user", "content": "Which form do I file?"}]
    assert asyncio.run(names["reply"](None, messages)) == FLOOR
    assert [len(m) for m in asked] == [1, 3] and len(rec.requests) == 1


def test_its_table_has_every_choice_with_its_default() -> None:
    choices = {
        k: p.default
        for k, p in inspect.signature(adapter.proactive).parameters.items()
        if k != "agent"
    }
    table = PAGE.split("## What to change, and why")[1].split("\n\n")[1]
    named = set(re.findall(r"`(\w+)=", "\n".join(r.split("|")[1] for r in table.splitlines())))
    in_the_text = {"on_addition", "on_review", "seek"}
    assert named | in_the_text == set(choices) and not named & in_the_text
    assert "`on_addition=send" in PAGE or "on_addition=send)`" in PAGE
    assert "`on_review(record)`" in PAGE and "`SEEK_URL`, `SEEK_API_KEY`" in PAGE
    assert re.search(r'^\| `deliver="rewrite"` \| `"add"` ', PAGE, re.MULTILINE)
    assert re.search(r'^\| `show="sentence"` \| `"page"` ', PAGE, re.MULTILINE)
    assert re.search(r'^\| `mode="review"` \| `"ask"` ', PAGE, re.MULTILINE)
    assert settled(None, None) == ("ask", "page")
    defaults = {"deliver": "add", "mode": None, "drafter": False, "timeout_s": 60.0}
    defaults |= {"show": None}
    defaults |= {"check_unsearched": True, "send_draft": True, "host": "127.0.0.1", "url": ""}
    assert {k: choices[k] for k in defaults} == defaults


def test_its_example_of_the_pages_own_words_is_what_a_person_reads() -> None:
    section = PAGE.split("## A sentence, or the page's own words")[1].split("\n## ")[0]
    (block,) = re.findall(r"```text\n(.*?)\n```", section, re.DOTALL)
    page = "The excess is covered if:\n\n- the car is hired for more than three days\n- nobody under 25 drives it"
    p = Point("Cover.", "travel-policy.pdf, page 4: Hired cars › Insurance", "q", "holds")
    p = replace(p, page_words=page, told_by="I pick up a hired car in Lyon")
    assert [x.rstrip() for x in page_text([p]).split("\n")] == block.split("\n")
    lines = _LINES["en"]
    assert f'"{lines["wrong"]}"' in section and f'"{lines["if"]}"' in section
    assert (
        set(_LINES) == {"en", "de", "fr", "es"} and "English, German, French or Spanish" in section
    )


def test_its_outcomes_are_the_codes() -> None:
    quiet = re.search(r"`spoke`, or why it was quiet: (.*?)\.\n", PAGE, re.DOTALL)
    assert quiet
    named = set(re.findall(r"`(\w+)`", quiet[1]))
    codes = set(re.findall(r'"outcome": "(\w+)"', inspect.getsource(review)))
    codes |= set(re.findall(r'Review\("(\w+)"', inspect.getsource(review)))
    ours = inspect.getsource(cuga_review._not_reviewed)
    codes |= set(re.findall(r'return "(\w+)"', ours))
    codes |= {"told_already", "nothing_left_out"}
    # an empty reply is not sent for review, and nobody asks twice
    assert named == codes - {"spoke", "nothing_to_review", "reviewed_already"}
    assert "@" not in PAGE  # no number is left to fill in
