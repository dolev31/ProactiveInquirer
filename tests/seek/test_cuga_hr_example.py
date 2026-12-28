"""examples/cuga_hr: seven questions fixed before any model saw them, and the script that asks them.
CUGA and the review are stand-ins here: `proactive` as the design has it."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parents[2] / "examples" / "cuga_hr"
FIXED = (
    "67beffa0d3ebc79cdf49adf65ac06a7a523961e8f2b90fbd77bb3b3fb85c5e69"  # pragma: allowlist secret
)
SPEAKS_ON = ("married", "notice on Monday")


def test_the_questions_are_those_fixed_before_the_first_run() -> None:
    """A change to them after a run would choose the results: it has to be seen."""
    raw = (HERE / "questions.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXED
    items = json.loads(raw)
    assert len(items) == 7
    assert [i["unasked"] == "nothing" for i in items] == [False] * 3 + [True] * 4


class Agent:
    def __init__(self, **options: Any) -> None:
        self.options, self.ingested, self.threads, self.closed = options, [], [], False
        self.knowledge = SimpleNamespace(ingest=self.ingest)
        made.append(self)

    async def ingest(self, path: str, scope: str) -> dict[str, str]:
        self.ingested.append((Path(path).name, scope))
        return {"status": "completed"}

    async def invoke(self, text: str, thread_id: str) -> Any:
        self.threads.append(thread_id)
        return SimpleNamespace(answer=f"Reply to | {text[:12]}\nsecond line", error=None)

    async def aclose(self) -> None:
        self.closed = True


made: list[Agent] = []


def proactive(agent: Agent, *, on_addition: Any, on_review: Any) -> Any:
    """The reply at once; the review later. It speaks on two questions, the record first in one
    and the addition first in the other."""
    invoke, later = agent.invoke, []

    async def review(text: str) -> None:
        await asyncio.sleep(0.01)
        speaks = any(word in text for word in SPEAKS_ON)
        record = {"outcome": "spoke" if speaks else "nothing_left_out"}
        if "married" in text:
            on_review(record)
            await asyncio.sleep(0.01)
            await on_addition("Only 30 days.")
            return
        if speaks:
            await on_addition("The match is lost.")
        on_review(record)

    async def reviewed(text: str, thread_id: str) -> Any:
        result = await invoke(text, thread_id)
        later.append(asyncio.create_task(review(text)))
        return result

    agent.invoke = reviewed  # type: ignore[method-assign]
    return agent


def test_it_asks_all_seven_and_shows_every_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    made.clear()
    cuga = ModuleType("cuga")
    cuga.CugaAgent = Agent  # type: ignore[attr-defined]
    adapter = ModuleType("pinq_seek_client.adapters.cuga")
    adapter.proactive = proactive  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cuga", cuga)
    monkeypatch.setitem(sys.modules, "pinq_seek_client.adapters.cuga", adapter)
    monkeypatch.setenv("DYNACONF_KNOWLEDGE__ENABLED", "true")
    spec = importlib.util.spec_from_file_location("cuga_hr_run", HERE / "run.py")
    assert spec is not None and spec.loader is not None
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    for name in ("02_b.md", "01_a.md", "notes.txt"):
        (tmp_path / name).write_text("# x\n")

    asyncio.run(run.main(str(tmp_path)))

    (agent,) = made
    assert agent.options == {"enable_knowledge": True} and agent.closed
    assert agent.ingested == [("01_a.md", "agent"), ("02_b.md", "agent")]
    assert len(set(agent.threads)) == 7  # a conversation of its own for each
    rows = [x for x in capsys.readouterr().out.splitlines() if x.startswith("| ")][1:]
    assert len(rows) == 7, rows
    assert "Reply to \\| I have been " in rows[0] and "| The match is lost. |" in rows[0]
    assert "| Only 30 days. |" in rows[1]
    assert all("(silent: nothing_left_out)" in row for row in rows[2:])


def test_a_folder_without_documents_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuga, adapter = ModuleType("cuga"), ModuleType("pinq_seek_client.adapters.cuga")
    cuga.CugaAgent, adapter.proactive = Agent, proactive  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cuga", cuga)
    monkeypatch.setitem(sys.modules, "pinq_seek_client.adapters.cuga", adapter)
    monkeypatch.setenv("DYNACONF_KNOWLEDGE__ENABLED", "true")
    spec = importlib.util.spec_from_file_location("cuga_hr_run", HERE / "run.py")
    assert spec is not None and spec.loader is not None
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    with pytest.raises(SystemExit, match="no .md documents"):
        asyncio.run(run.main(str(tmp_path)))
