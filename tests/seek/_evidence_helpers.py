"""Fakes and builders for the `evidence` result format's tests (docs/SEEK_EVIDENCE_FORMAT.md).

Imports of names the feature adds are made inside the functions that need them, so a test that
does not need one fails (or passes) on its own merits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from tests.seek.test_driver import HAPPY, FakeFactory, FakeSource

from pinq_service.models import (
    AnswerOut,
    EvidenceOut,
    SeekResponse,
    ToolCallOut,
    TrailOut,
    UsageOut,
)
from pinq_service.sources.base import ResultItem, ToolCall, ToolResult

Q1 = "Which company makes the Model S?"
Q2 = "Who founded Tesla?"
# The questioner and drafter only: a call to the answerer would find no script for it
# (FakeLLM raises KeyError, and records the role first), so a test sees the call.
NO_ANSWERER: dict[str, Any] = {"inquirer": HAPPY["inquirer"], "drafter": HAPPY["drafter"]}
EVIDENCE: dict[str, Any] = {"format": "evidence"}


def ranked_hits(per_call: int = 5, size: int = 100) -> Callable[[ToolCall, float], ToolResult]:
    """A search that returns `per_call` passages of exactly `size` characters for every
    question: passage i of question q is `[q|i] www...`, its doc id `doc:q:i`. The Resolver keeps
    at most `k` (5) per question and merges calls by rank."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        q = str(call.arguments.get("query"))
        items = []
        for i in range(per_call):
            head = f"[{q}|{i}] "
            items.append(
                ResultItem(
                    text=head + "w" * (size - len(head)),
                    doc_id=f"doc:{q}:{i}",
                    title=f"Title {i} of {q}",
                    uri=f"https://d/{q}/{i}",
                )
            )
        return ToolResult(call=call, items=tuple(items))

    return behaviour


def nothing(call: ToolCall, t: float) -> ToolResult:
    return ToolResult(call=call, items=())


def factory_of(behaviour: Callable[[ToolCall, float], ToolResult]) -> FakeFactory:
    return FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=behaviour)})


def make_response(
    groups: Sequence[Sequence[str]],
    *,
    questions: Sequence[str] | None = None,
    keep: Callable[[int, int], bool] = lambda qi, rank: True,
    budget: int = 6000,
    complete: bool = True,
    cause: str | None = None,
    stop: str = "done",
    warnings: Sequence[str] = (),
    titles: bool = True,
    run_id: str = "run-1",
) -> SeekResponse:
    """A response of the evidence format built by hand: `groups[i]` are the passage texts the
    i-th question found, in the order the search returned them; `keep(i, rank)` says which of
    them the digest returned (the response's `evidence`, in trail order). `retrieval` states the
    sizes the way the digest does."""
    from pinq_service.models import RetrievalOut

    qs = list(questions or [f"question {i + 1}?" for i in range(len(groups))])
    ids = {(qi, r): f"c/doc{qi}-{r}" for qi, g in enumerate(groups) for r in range(len(g))}
    trail = tuple(
        TrailOut(
            index=qi,
            question=qs[qi],
            tool_calls=(ToolCallOut(source="wiki", tool="search", status="ok"),),
            new_evidence_ids=tuple(ids[(qi, r)] for r in range(len(g))),
        )
        for qi, g in enumerate(groups)
    )
    shown = [
        EvidenceOut(
            id=ids[(qi, r)],
            source="wiki",
            doc_id=f"doc{qi}-{r}",
            title=f"Title {qi}-{r}" if titles else "",
            uri=None,
            text=text,
            found_by_question=qi,
        )
        for qi, g in enumerate(groups)
        for r, text in enumerate(g)
        if keep(qi, r)
    ]
    total = sum(len(g) for g in groups)
    return SeekResponse(
        run_id=run_id,
        answer=AnswerOut(text="", citations=(), hedged=True, produced=False),
        evidence=tuple(shown),
        trail=trail,
        open_questions=tuple(qs[qi] for qi, g in enumerate(groups) if not g),
        stop_reason=stop,  # type: ignore[arg-type]
        usage=UsageOut(
            questions=len(groups),
            tool_calls=len(groups),
            tokens_by_role={},
            cost_usd=0.0,
            latency_ms_by_stage={},
            models={},
        ),
        warnings=tuple(warnings),
        retrieval=RetrievalOut(
            complete=complete,
            incomplete_cause=cause,
            items_available=total,
            items_returned=len(shown),
            chars_available=sum(len(t) for g in groups for t in g),
            chars_returned=sum(len(e.text) for e in shown),
            budget_chars=budget,
        ),
    )


def served_with(
    tmp_path: Any,
    scenario: Callable[[Any, Any, Any], Any],
    *,
    behaviour: Callable[[ToolCall, float], ToolResult] | None = None,
    script: Any = None,
    **settings_kw: Any,
) -> Any:
    """`test_mcp_server.served`, with the sources' behaviour and the fake model's script
    chosen: the real app, the real SeekDriver, fake sources and models. Returns the
    ScriptedDriver (its `calls` counts the runs that reached the driver)."""
    import asyncio

    from tests.seek.test_api import ScriptedDriver, cfg, until_ready, write_tenants
    from tests.seek.test_driver import LLMs

    from pinq_service.api import create_app
    from pinq_service.driver import SeekDriver
    from pinq_service.probe import ProbeResult

    script = HAPPY if script is None else script
    s = cfg(tmp_path, **settings_kw)
    write_tenants(s.tenants_file, rpm=1000)
    drv = ScriptedDriver(s, script=script)
    if behaviour is not None:
        drv.inner = SeekDriver(s, source_factory=factory_of(behaviour), llm_factory=LLMs(script))
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "probe"))

    async def go() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            await scenario(app, s, drv)

    asyncio.run(go())
    return drv
