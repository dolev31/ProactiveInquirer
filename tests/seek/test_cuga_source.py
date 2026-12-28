"""The service's own HTTP source and egress guard against the address that the client opens in a CUGA
process (`pinq_seek_client.adapters.cuga_knowledge`): what Seek makes of CUGA's pieces."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from pinq_seek_client.adapters.cuga_knowledge import AgentKnowledge
from pydantic import TypeAdapter
from tests.seek_client._fake_cuga import FakeCuga, FakeKnowledge, piece

from pinq_service.dossier import _names
from pinq_service.egress import EgressPolicy
from pinq_service.evidence import units_from
from pinq_service.models import SeekRequest, SourceSpec
from pinq_service.sources.base import SourceError, ToolCall, ToolResult
from pinq_service.sources.http import HttpSearchSource

RULE = "A bicycle travels free of charge."
CONDITION = "This holds outside the rush hour only."


@pytest.fixture
def docs() -> Iterator[AgentKnowledge]:
    page = [piece(t, "fares.pdf", 3, "Fares › Bicycles") for t in (RULE, CONDITION, CONDITION)]
    held = FakeKnowledge(kb_agent=page, kb_sess_a=[piece(RULE, "fares.pdf", 3)])
    made = AgentKnowledge(FakeCuga(None, knowledge=held), port=0)  # type: ignore[arg-type]
    yield made
    made.close()


def looked_up(docs: AgentKnowledge, allow: tuple[str, ...], key: str = "") -> ToolResult:
    """One look-up of the service, built from the source that the client puts into its request."""

    def call(source: dict[str, Any]) -> ToolResult:
        spec: Any = TypeAdapter(SourceSpec).validate_python(source)
        if key:
            spec.headers["Authorization"] = type(spec.headers["Authorization"])(key)
        policy = EgressPolicy(allow_hosts=allow, resolver="system")
        served = HttpSearchSource(
            spec.name, str(spec.url), spec.headers, egress=policy, max_output_bytes=65536
        )
        try:
            (tool,) = served.open()
            return served.call(
                ToolCall("knowledge", tool.name, {"query": "bicycle", "k": 10}), timeout_s=8
            )
        finally:
            served.close()

    async def run() -> ToolResult:
        with docs.source("a") as source:
            return await asyncio.to_thread(call, source)

    return asyncio.run(run())


def test_the_service_calls_it_when_its_operator_named_it(docs: AgentKnowledge) -> None:
    with pytest.raises(SourceError, match="egress denied"):
        looked_up(docs, ())
    result = looked_up(docs, (docs.allow,))
    assert not result.is_error, result.error
    assert looked_up(docs, (docs.allow,), "Bearer wrong").error == "HTTP 401"


def test_pieces_of_a_page_are_one_page_and_stay_apart(docs: AgentKnowledge) -> None:
    units = units_from(looked_up(docs, (docs.allow,)), unit_chars=1200)
    assert [(u.doc_id, u.text) for u in units] == [
        ("agent/fares.pdf#p3", RULE),
        ("agent/fares.pdf#p3", CONDITION),  # sent twice, kept once
        ("session/fares.pdf#p3", RULE),  # the person's file of the same name is another one
    ]
    assert len({u.uid for u in units}) == 3
    assert units[0].title == "fares.pdf, page 3: Fares › Bicycles"


def test_a_piece_is_known_by_the_heading_of_its_section() -> None:
    """The title holds the page and all the headings above; another text names the last one."""
    title = "handbook.pdf, page 3: Travel › 4.2 Bicycle fares"
    assert _names(title) == ("handbook.pdf", "4.2 bicycle fares", "bicycle fares")
    assert _names("handbook.pdf, page 3") == ("handbook.pdf",)
    assert _names("travel/fares.md: 4.2 Bicycle fares") == (  # Seek's own index, as before
        "fares.md",
        "4.2 bicycle fares",
        "bicycle fares",
    )


def test_a_stored_run_does_not_have_the_key(docs: AgentKnowledge) -> None:
    """The run store keeps `SeekRequest.model_dump(mode="json")`; a refusal and a log line can show the rest."""

    async def run() -> tuple[str, str]:
        with docs.source("a") as source:
            asked = SeekRequest.model_validate(
                {"need": "May I take a bicycle?", "sources": [source]}
            )
            kept = [asked.model_dump(mode="json"), asked.model_dump_json(), repr(asked), str(asked)]
            return source["headers"]["Authorization"].removeprefix("Bearer "), str(kept)

    key, kept = asyncio.run(run())
    assert docs.url in kept and key not in kept
