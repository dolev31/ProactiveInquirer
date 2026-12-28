"""Fixtures for the `linked` tests: a fake document source that answers a query from a small
catalog (so a title query finds the document with that title), the evidence units such a source
gives, and a real `Resolver` over it with a fake clock, as the driver builds one. No model is
involved anywhere: the feature calls none, and neither does a test of it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from tests.seek.test_driver import FakeSource

from pinq.budget import BudgetLedger
from pinq.types import EvidenceUnit
from pinq_service.evidence import units_from
from pinq_service.resolver import Resolver
from pinq_service.sources.base import (
    ResultItem,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
    search_spec,
)

DEADLINE = 60.0
CUTOFF = 54.0  # deadline - answer_reserve_s: the Resolver's bound, as the driver builds it
SOURCE = "wiki"
_STOP = frozenset({"the", "and", "for", "who", "that", "with", "was", "are", "not", "its", "has"})


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"\w+", s.lower()) if len(w) >= 3 and w not in _STOP}


def catalog_behaviour(
    docs: Sequence[Doc], on_call: Callable[[ToolCall], None] | None = None
) -> Callable[[ToolCall, float], ToolResult]:
    """A search over `docs`: a document scores twice per query token in its title and once per
    token in its text; the best `k` (score > 0) come back, ties by id."""

    def behaviour(call: ToolCall, timeout: float) -> ToolResult:
        if on_call is not None:
            on_call(call)
        q = _tokens(str(call.arguments.get("query")))
        k = int(call.arguments.get("k", 5))
        scored = [(2 * len(q & _tokens(d.title)) + len(q & _tokens(d.text)), d.id, d) for d in docs]
        top = sorted((t for t in scored if t[0] > 0), key=lambda t: (-t[0], t[1]))[:k]
        return ToolResult(
            call=call,
            items=tuple(
                ResultItem(text=d.text, doc_id=d.id, title=d.title, uri=f"https://d/{d.id}")
                for _, _, d in top
            ),
        )

    return behaviour


def catalog_source(
    name: str, docs: Sequence[Doc], on_call: Callable[[ToolCall], None] | None = None
) -> FakeSource:
    return FakeSource(name, behaviour=catalog_behaviour(docs, on_call))


def units_for(docs: Iterable[Doc], source: str = SOURCE) -> tuple[EvidenceUnit, ...]:
    """The units a run's own search of `source` would have returned for these documents (the
    resolver's mapping: same corpus id, doc id, span and text, so a later lookup of the same
    document yields the same uids)."""
    call = ToolCall(source, "search", {"query": "q"})
    items = tuple(ResultItem(text=d.text, doc_id=d.id, title=d.title) for d in docs)
    return units_from(ToolResult(call=call, items=items), unit_chars=1200)


class World:
    """Fake sources over `docs`, a Resolver as the driver builds it, and a clock."""

    def __init__(
        self,
        docs: Sequence[Doc],
        *,
        max_tool_calls: int = 8,
        behaviour: Callable[[ToolCall, float], ToolResult] | None = None,
        tools: Sequence[ToolSpec] | None = None,
        router: Any = None,
        sources: Sequence[str] = (SOURCE,),
    ) -> None:
        self.now = [0.0]
        self.ledger = BudgetLedger(cap=100)
        self.events: list[Any] = []
        self.docs = list(docs)
        self.calls: list[ToolCall] = []
        beh = behaviour or catalog_behaviour(self.docs, self.calls.append)
        self.srcs = {n: FakeSource(n, behaviour=beh) for n in sources}
        specs = list(tools) if tools is not None else [search_spec(n, "fake") for n in sources]
        self.resolver = Resolver(
            specs,
            self.srcs,
            router=router,
            need="Who founded the company that makes the Model S?",
            context="",
            max_tool_calls=max_tool_calls,
            call_timeout_s=5.0,
            unit_chars=1200,
            sink=self.events.append,
            recorder=self.ledger,
            corpus_hash="h",
            clock=self.clock,
            deadline_at=CUTOFF,
        )

    def clock(self) -> float:
        return self.now[0]

    @property
    def src(self) -> FakeSource:
        return self.srcs[SOURCE]


def failing(call: ToolCall, timeout: float) -> ToolResult:
    return error_result(call, "HTTP 500")
