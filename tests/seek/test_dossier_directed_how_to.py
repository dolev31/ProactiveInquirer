"""Both options of the `dossier` format at once: `dossier_questioner` "directed" (one last call reads what a
direct search found for what was missing) and `dossier_how_to_pages` (the pages that tell how to do a step). The
pages come after everything else, so a request without questions makes four model calls in a row at most."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.seek.test_api import asgi_stream, body, cfg, until_ready, write_tenants
from tests.seek.test_dossier_directed import ASKED, MISSING, QUESTION, WHERE, WHO, reads
from tests.seek.test_dossier_how_to import FIRST, REGISTER, picks
from tests.seek.test_dossier_run import Clock, Run, boom, searches
from tests.seek.test_driver import STOP, FakeFactory, FakeSource, LLMs, ask

from pinq_service import dossier as d
from pinq_service import how_to
from pinq_service.api.app import create_app
from pinq_service.driver import SeekDriver
from pinq_service.probe import ProbeResult
from pinq_service.runstore import FileRunStore
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult

DIRECTED = {"dossier_questioner": "directed", "dossier_backup_model": "none"}
NEVER_ASKS = Settings(**DIRECTED, dossier_max_questions=0, dossier_how_to_pages=6)  # type: ignore[arg-type]
MAY_ASK = Settings(**DIRECTED, dossier_max_questions=8, dossier_how_to_pages=6)  # type: ignore[arg-type]
NOT_LOOKED_FOR = "the pages that tell how to do a step were not looked for: "


def library(found_by: str) -> Callable[..., ToolResult]:
    """The request finds who the warden is and a page that no assessor keeps; `found_by` finds where she works."""
    table = {ASKED: (("who", WHO), ("register", FIRST)), found_by: (("where", WHERE),)}

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        found = () if call.arguments.get(APPLIES_ARG) else table.get(call.arguments["query"], ())
        title = {"register": REGISTER}
        items = [ResultItem(text=x, doc_id=i, title=title.get(i, i)) for i, x in found]
        return ToolResult(call=call, items=tuple(items))

    return behaviour


def judges(prompt: str) -> str:
    """`reads`, with a verdict on every passage: the page that tells how is no rule."""
    said = json.loads(reads(prompt))
    return json.dumps(said if WHERE in prompt else said | {"no": ["E2"]})


def script(assessor: Callable[[str], str] = judges, how: Any = None) -> dict[str, Any]:
    return {
        d.PLANNER_ROLE: [searches()],
        d.ASSESSOR_ROLE: assessor,
        "inquirer": [ask(QUESTION), STOP],
        how_to.ROLE: how or picks(REGISTER),
    }


def run(settings: Settings = NEVER_ASKS, **kw: Any) -> Run:
    kw = {"found_by": MISSING if settings.dossier_max_questions == 0 else QUESTION} | kw
    behaviour, says = library(kw.pop("found_by")), script(kw.pop("assessor", judges))
    return Run(says, settings=settings, behaviour=behaviour, need=ASKED, context="", **kw)


def without(settings: Settings, **kw: Any) -> Run:
    return run(settings.model_copy(update={"dossier_how_to_pages": 0}), **kw)


def pages(r: Run) -> list[str]:
    assert r.r.dossier is not None and r.r.dossier.how_to is not None
    return [p.doc_id for p in r.r.dossier.how_to.pages]


def last_fails(prompt: str) -> str:
    return boom(prompt) if "NOT JUDGED YET" in prompt else judges(prompt)


def test_without_questions_a_request_makes_four_calls_in_a_row_at_most() -> None:
    stopped: dict[str, Any] = {"clock": lambda: 1000.0}  # a reading's record holds its time
    r, was = run(**stopped), without(NEVER_ASKS, **stopped)
    assert was.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE, d.ASSESSOR_ROLE]
    assert r.roles == [*was.roles, how_to.ROLE]
    assert r.r.answer.text == was.r.answer.text == "In Lund [E1] [E2]."
    assert r.r.dossier is not None and was.r.dossier is not None and r.r.dossier.complete
    assert r.r.dossier.checks == was.r.dossier.checks and pages(r) == ["register"]
    assert [e.doc_id for e in r.r.evidence] == ["who", "where", "register"]
    hashes = r.out.prompt_hashes
    assert {d.LAST_TEMPLATE.name, d.HOW_TO_TEMPLATE.name} <= set(hashes)
    stored = r.out.persistence_record()["seek_dossier"]
    assert stored["readings"] == was.out.persistence_record()["seek_dossier"]["readings"]
    assert stored["calls"] == {d.PLANNER_ROLE: 1, d.ASSESSOR_ROLE: 2, how_to.ROLE: 1}


def test_when_every_model_fails_once_four_steps_are_seven_calls() -> None:
    """Every model's own call fails and its backup replies. The pages' call has no backup."""
    says = script(boom) | {
        d.PLANNER_ROLE: boom,
        d.PLANNER_BACKUP_ROLE: [searches()],
        d.ASSESSOR_BACKUP_ROLE: judges,
    }
    settings = NEVER_ASKS.model_copy(update={"dossier_backup_model": ""})
    r = Run(says, settings=settings, behaviour=library(MISSING), need=ASKED, context="")
    reading = [d.ASSESSOR_ROLE, d.ASSESSOR_BACKUP_ROLE]
    assert r.roles == [d.PLANNER_ROLE, d.PLANNER_BACKUP_ROLE, *reading, *reading, how_to.ROLE]
    assert pages(r) == ["register"] and r.r.dossier is not None and r.r.dossier.complete


def test_a_malformed_reply_is_asked_for_again_so_four_steps_are_fourteen_calls_at_most() -> None:
    """A step is asked for twice of its model and twice of the backup; the pages' step twice of its model."""

    calls = iter(range(99))

    def second_time(prompt: str) -> str:
        return judges(prompt) if next(calls) % 2 else "nonsense"

    says = script(lambda p: "nonsense", how=["nonsense", picks(REGISTER)("")]) | {
        d.PLANNER_ROLE: lambda p: "nonsense",
        d.PLANNER_BACKUP_ROLE: ["nonsense", searches()],
        d.ASSESSOR_BACKUP_ROLE: second_time,
    }
    settings = NEVER_ASKS.model_copy(update={"dossier_backup_model": ""})
    r = Run(says, settings=settings, behaviour=library(MISSING), need=ASKED, context="")
    planner = [d.PLANNER_ROLE] * 2 + [d.PLANNER_BACKUP_ROLE] * 2
    reading = [d.ASSESSOR_ROLE] * 2 + [d.ASSESSOR_BACKUP_ROLE] * 2
    assert r.roles == [*planner, *reading, *reading, how_to.ROLE, how_to.ROLE]
    assert len(r.roles) == 14
    assert pages(r) == ["register"] and r.r.dossier is not None and r.r.dossier.complete


def test_the_model_that_names_the_pages_reads_what_the_last_call_answered_from() -> None:
    (prompt,) = run().llms.llm.prompts[how_to.ROLE]
    have, others = prompt.split("OTHER PAGES THAT WERE FOUND")
    assert WHO in have and WHERE in have and FIRST in others and FIRST not in have


def test_after_questions_it_is_asked_once_and_last() -> None:
    r, was = run(MAY_ASK), without(MAY_ASK)
    assert "inquirer" in r.roles and r.roles == [*was.roles, how_to.ROLE]
    assert r.r.answer.text == "In Lund [E1] [E2]." and pages(r) == ["register"]
    assert r.r.stop_reason == was.r.stop_reason


@pytest.mark.parametrize("settings", [NEVER_ASKS, MAY_ASK])
def test_after_a_last_call_that_fails_the_model_is_not_asked_again(settings: Settings) -> None:
    r, was = run(settings, assessor=last_fails), without(settings, assessor=last_fails)
    assert r.roles == was.roles and how_to.ROLE not in r.roles
    a, b = r.r.dossier, was.r.dossier
    assert a is not None and b is not None and a.status == "ok" and pages(r) == []
    assert (r.r.answer, r.r.evidence, a.checks) == (was.r.answer, was.r.evidence, b.checks)
    assert a.not_done == (*b.not_done, NOT_LOOKED_FOR + "the last reading failed")


def test_a_fallback_gets_no_pages() -> None:
    r = run(assessor=boom)
    assert how_to.ROLE not in r.roles
    assert r.r.dossier is not None and r.r.dossier.status == "fallback"
    assert r.r.dossier.how_to is None


def test_with_too_little_time_after_the_last_call_the_result_stands_without_them() -> None:
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += 14.0 if role == d.ASSESSOR_ROLE else 0.0

    kw: dict[str, Any] = {"clock": clock, "on_call": tick, "limits": {"deadline_ms": 31_000}}
    r = run(NEVER_ASKS.model_copy(update={"answer_reserve_s": 1.0}), **kw)
    assert r.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE, d.ASSESSOR_ROLE]
    assert r.r.dossier is not None and r.r.dossier.settled and pages(r) == []
    assert r.r.dossier.not_done == (NOT_LOOKED_FOR + "too little time was left",)


def test_once_the_cost_limit_is_reached_it_is_not_asked() -> None:
    r = run(limits={"max_cost_usd": 0.003})  # what the three calls before it cost
    assert r.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE, d.ASSESSOR_ROLE]
    assert r.r.dossier is not None
    assert r.r.dossier.not_done == (NOT_LOOKED_FOR + "the cost limit was reached",)


def test_a_client_that_leaves_does_not_change_the_run(tmp_path: Path) -> None:
    """A run goes on when its client leaves, as in every format: it ends once, with both options' steps, and is
    stored whole. The client leaves during the last call, before the pages are asked for."""
    s = cfg(tmp_path, **NEVER_ASKS.model_dump(include=NEVER_ASKS.model_fields_set))
    write_tenants(s.tenants_file)
    inside, go_on = threading.Event(), threading.Event()

    def assessor(prompt: str) -> str:
        if "NOT JUDGED YET" in prompt:
            inside.set()
            assert go_on.wait(10)
        return judges(prompt)

    llms = LLMs(script(assessor))
    source = FakeSource("hosted:wiki", behaviour=library(MISSING))
    factory = FakeFactory(**{"hosted:wiki": lambda n: source})
    app = create_app(
        s,
        driver=SeekDriver(s, source_factory=factory, llm_factory=llms),
        probe=lambda: ProbeResult(True, "ok"),
    )
    request = json.dumps(body(need=ASKED, want={"format": "dossier"})).encode()

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            gone = asyncio.Event()

            async def leave() -> None:
                assert await asyncio.to_thread(inside.wait, 5)
                gone.set()

            leaving = asyncio.create_task(leave())
            sent = await asgi_stream(app, request, lambda m: None, gone)
            await leaving
            assert not any(b"event: answer" in m.get("body", b"") for m in sent)
            go_on.set()  # only now may the last call end, with nobody listening
            for _ in range(300):
                if list((tmp_path / "runs").rglob("run.json")):
                    break
                await asyncio.sleep(0.02)

    asyncio.run(scenario())
    (path,) = list((tmp_path / "runs").rglob("run.json"))
    stored = FileRunStore(tmp_path / "runs").get("acme", path.parent.name)
    assert stored is not None and stored["response"]["stop_reason"] == "done"
    assert [p["doc_id"] for p in stored["seek_dossier"]["how_to"]["pages"]] == ["register"]
    assert [k["role"] for k in llms.llm.kwargs].count(how_to.ROLE) == 1
