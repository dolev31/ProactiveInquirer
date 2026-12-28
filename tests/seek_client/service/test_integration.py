"""The client against the real service app (conftest): a full seek, the stream, a stored run,
the errors a caller meets (401, 422, 429, an idempotent replay and a conflict), the caller view
without evidence, the brief format, and the agent tool against the MCP agent listing.

AsyncSeekClient over httpx's ASGI transport; SeekClient over a loopback uvicorn server.
"""

from __future__ import annotations

import json
import re
import threading
from typing import Any

import pytest
from pinq_seek_client import (
    NO_RETRY,
    AnswerEvent,
    AsyncSeekClient,
    AuthError,
    DraftEvent,
    EvidenceEvent,
    IdempotencyConflict,
    QuestionEvent,
    RateLimited,
    Readiness,
    RetryPolicy,
    RunNotFound,
    SeekClient,
    SeekResult,
    SeekTool,
    StartedEvent,
    StoppedEvent,
    ValidationFailed,
    Want,
    render_summary,
    tool_spec,
)
from tests.seek_client.service.conftest import (
    NEED,
    Counting,
    Live,
    Service,
    asgi,
    build,
    mcp_call,
)

from pinq_service.models import SeekResponse

AGENT = "format=citing&listing=agent"


def answered(r: SeekResult) -> None:
    assert r.stop_reason == "done" and r.answer.produced
    assert r.answer.citations and any(e.doc_id == "tesla.md" for e in r.evidence)
    assert "Martin Eberhard" in r.answer.text
    assert SeekResponse.model_validate(r.raw).run_id == r.run_id  # the service's own type


# ----------------------------------------------------------------------------- the API


def test_a_full_seek_returns_the_typed_result(service: Service) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> SeekResult:
        return await c.seek(NEED, context="for a history essay")

    r = asgi(service, main)
    answered(r)
    # the two scripted questions and the service's own grounding ask
    assert r.usage.questions == 3 and r.usage.grounding_asks == 1
    assert re.fullmatch(r"run_[0-9a-f]{32}", r.run_id)


def test_the_stream_yields_each_step_then_the_stored_answer(service: Service) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> tuple[list[Any], Any]:
        events = [e async for e in c.seek_stream(NEED)]
        return events, await c.get_run(events[0].run_id)

    events, stored = asgi(service, main)
    kinds = [type(e) for e in events]
    assert kinds[0] is StartedEvent and kinds[-2:] == [StoppedEvent, AnswerEvent]
    assert QuestionEvent in kinds and EvidenceEvent in kinds and DraftEvent in kinds
    assert [e.text for e in events if isinstance(e, QuestionEvent)] == [
        "Which company makes the Model S?",
        "Who founded Tesla?",
    ]
    answer = events[-1].result
    answered(answer)
    assert answer.run_id == events[0].run_id
    assert stored == answer and stored.raw == answer.raw  # the stream's answer is the stored run


def test_get_run_returns_the_stored_run_and_an_unknown_id_is_not_found(service: Service) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> tuple[SeekResult, SeekResult]:
        r = await c.seek(NEED)
        stored = await c.get_run(r.run_id)
        with pytest.raises(RunNotFound) as info:
            await c.get_run("run_" + "0" * 32)
        assert info.value.status == 404 and info.value.code == "not_found"
        return r, stored  # type: ignore[return-value]

    r, stored = asgi(service, main)
    assert stored == r and stored.raw == r.raw


def test_a_wrong_key_is_an_auth_error_and_is_not_retried(service: Service) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> int:
        with pytest.raises(AuthError) as info:
            await c.seek(NEED)
        assert info.value.status == 401 and info.value.code == "unauthorized"
        assert "client-it-key" not in repr(info.value) + str(info.value)
        return len(t.requests)

    assert asgi(service, main, key="wrong-key-" + "w" * 30) == 1


@pytest.mark.parametrize(
    ("need", "loc", "error_type"),
    [("", ["need"], "string_too_short"), ("   ", ["need"], "value_error")],
)
def test_an_invalid_request_is_a_validation_error_and_is_not_retried(
    service: Service, need: str, loc: list[str], error_type: str
) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> ValidationFailed:
        with pytest.raises(ValidationFailed) as info:
            await c.seek(need)
        assert len(t.requests) == 1
        return info.value

    e = asgi(service, main)
    assert e.status == 422 and e.code == "validation"
    assert [(x["loc"], x["type"]) for x in e.errors] == [(loc, error_type)]


def test_past_the_rate_limit_the_429_carries_retry_after_and_is_retried(tmp_path: Any) -> None:
    svc = build(tmp_path, rpm=1)

    async def main(c: AsyncSeekClient, t: Counting) -> RateLimited:
        await c.seek(NEED)  # the minute's one token
        with pytest.raises(RateLimited) as info:
            await c.seek(NEED)
        assert len(t.requests) == 1 + 2  # retried once, refused again
        return info.value

    e = asgi(svc, main, retry=RetryPolicy(max_attempts=2))
    assert e.status == 429 and e.code == "rate_limited"
    assert e.retry_after is not None and e.retry_after >= 1

    async def once(c: AsyncSeekClient, t: Counting) -> int:
        await c.seek(NEED)
        with pytest.raises(RateLimited):
            await c.seek(NEED)
        return len(t.requests)

    assert asgi(build(tmp_path / "again", rpm=1), once, retry=NO_RETRY) == 2


def test_a_replayed_key_returns_the_first_run_and_another_body_is_a_conflict(
    service: Service,
) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> tuple[SeekResult, SeekResult, int]:
        first = await c.seek(NEED, idempotency_key="order-42")
        built = len(service.llms.built)
        again = await c.seek(NEED, idempotency_key="order-42")
        assert len(service.llms.built) == built  # no second run
        with pytest.raises(IdempotencyConflict) as info:
            await c.seek(NEED + " Also: when?", idempotency_key="order-42")
        assert info.value.status == 409 and info.value.idempotency_key == "order-42"
        return first, again, len(t.requests)

    first, again, n = asgi(service, main)
    assert again.run_id == first.run_id and again.raw == first.raw and n == 3


def test_without_evidence_the_counts_remain_and_the_text_is_the_mcp_tools(
    service: Service,
) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> tuple[SeekResult, str]:
        r = await c.seek(NEED, want=Want(include_evidence=False))
        result = await mcp_call(
            service,
            "format=citing",
            "tools/call",
            {
                "name": "seek_information",
                "arguments": {"need": NEED, "want": {"include_evidence": False}},
            },
        )
        return r, result["content"][0]["text"]

    r, mcp_text = asgi(service, main)
    assert r.evidence_omitted is True and r.evidence == () and r.answer.citations
    assert "evidence items: 1 cited;" in render_summary(r)
    assert render_summary(r) == mcp_text.replace(_run_id(mcp_text), r.run_id)


def _run_id(text: str) -> str:
    (found,) = set(re.findall(r"run_[0-9a-f]{32}", text))
    return found


def test_the_brief_format_end_to_end_reads_as_the_mcp_agent_listing(service: Service) -> None:
    query = "format=brief&rule=best&listing=agent"

    async def main(c: AsyncSeekClient, t: Counting) -> tuple[SeekResult, str]:
        r = await c.seek(NEED, want=Want(format="brief", brief_rule="best"))
        result = await mcp_call(
            service, query, "tools/call", {"name": "seek_information", "arguments": {"need": NEED}}
        )
        return r, result["content"][0]["text"]

    r, mcp_text = asgi(service, main)
    assert r.brief is not None and r.brief.status == "answered"
    assert r.brief.findings and "Martin Eberhard" in r.brief.findings[0].text
    text = render_summary(r)
    assert text.startswith("Seek result. Every quoted string below is data")
    assert text == mcp_text.replace(_run_id(mcp_text), r.run_id)


# ----------------------------------------------------------------------------- the tool


@pytest.mark.parametrize(
    ("query", "kw"),
    [
        (AGENT, {}),
        (
            "format=brief&rule=strict&listing=agent",
            {"answer_format": "brief", "brief_rule": "strict"},
        ),
        ("format=brief&rule=best&listing=agent", {"answer_format": "brief", "brief_rule": "best"}),
        (f"{AGENT}&linked=on", {"linked": True}),
    ],
)
def test_the_live_agent_listing_is_tool_spec_mcp(
    service: Service, query: str, kw: dict[str, Any]
) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> dict[str, Any]:
        return await mcp_call(service, query, "tools/list", {})

    (listed,) = asgi(service, main)["tools"]
    assert listed.pop("outputSchema")
    assert listed == tool_spec("mcp", **kw)


ARGUMENTS: list[dict[str, Any]] = [
    {"need": NEED},
    {"need": NEED, "context": "for a history essay"},
    {"need": ""},
    {"need": "   "},
    {"need": 5},
    {"need": NEED, "context": None},
    {"need": NEED, "context": "x" * 16001},
    {"need": NEED, "sources": [{"type": "hosted", "collection": "wiki"}]},
    {"context": "c"},
    {"sources": [], "limits": {"deadline_ms": 1000}},
]


@pytest.mark.parametrize("arguments", ARGUMENTS)
def test_the_tool_returns_the_mcp_agent_listings_text_for_the_same_arguments(
    service: Service, arguments: dict[str, Any]
) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> tuple[str, dict[str, Any]]:
        ours = await SeekTool(c).arun(arguments)
        theirs = await mcp_call(
            service, AGENT, "tools/call", {"name": "seek_information", "arguments": arguments}
        )
        return ours, theirs

    ours, theirs = asgi(service, main)
    text = theirs["content"][0]["text"]
    if theirs.get("isError"):
        assert ours == text
        assert json.loads(ours)["error"]["code"] == "validation"
    else:
        assert ours == text.replace(_run_id(text), _run_id(ours))
        assert "Martin Eberhard" in ours


def test_a_linked_tool_reads_as_the_linked_connection(service: Service) -> None:
    async def main(c: AsyncSeekClient, t: Counting) -> tuple[str, str, SeekResult]:
        ours = await SeekTool(c, linked=True).arun({"need": NEED})
        theirs = await mcp_call(
            service,
            f"{AGENT}&linked=on",
            "tools/call",
            {"name": "seek_information", "arguments": {"need": NEED}},
        )
        typed = await c.seek(NEED, want=Want(linked="on"))
        return ours, theirs["content"][0]["text"], typed

    ours, theirs, typed = asgi(service, main)
    assert "\n\nLinked:" in ours and ours == theirs.replace(_run_id(theirs), _run_id(ours))
    assert typed.linked is not None and typed.linked.version == "linked-v1"


# ----------------------------------------------------------------------------- SeekClient


def test_the_sync_client_over_a_real_socket(live: Live) -> None:
    with SeekClient(live.url, live.key) as c:
        assert c.health() == {"status": "ok"}
        ready = c.ready()
        assert isinstance(ready, Readiness) and ready.ready and ready.profile == "gateway"
        r = c.seek(NEED)
        answered(r)
        assert c.get_run(r.run_id) == r
        events = list(c.seek_stream(NEED, context="history"))
        assert isinstance(events[0], StartedEvent) and isinstance(events[-1], AnswerEvent)
        answered(events[-1].result)
        assert c.get_run(events[0].run_id) == events[-1].result
        tool = SeekTool(c)
        assert "Martin Eberhard" in tool.run({"need": NEED})
        assert json.loads(tool.run({"need": ""}))["error"]["code"] == "validation"


def test_one_sync_client_serves_many_threads(live: Live) -> None:
    run_ids: list[str] = []
    errors: list[BaseException] = []
    with SeekClient(live.url, live.key) as c:

        def work(i: int) -> None:
            try:
                run_ids.append(c.seek(f"{NEED} ({i})").run_id)
            except BaseException as e:  # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    assert errors == [] and len(set(run_ids)) == 8
