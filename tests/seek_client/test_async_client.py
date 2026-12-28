"""AsyncSeekClient: the same behaviour as SeekClient, awaited (MockTransport, fake clock)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

import httpx
import pytest
from pinq_seek_client import (
    AnswerEvent,
    AsyncSeekClient,
    AuthError,
    ClientTimeout,
    GatewayError,
    Limits,
    RateLimited,
    Readiness,
    RetryPolicy,
    RunInProgress,
    RunNotFound,
    SeekResult,
    StartedEvent,
    TransportError,
    UpstreamUnavailable,
    ValidationFailed,
)
from tests.seek_client._helpers import BASE, KEY, KEY_PATTERN, Recorder, err, ok
from tests.seek_client._samples import CITING
from tests.seek_client.conftest import Clock
from tests.seek_client.test_stream import RUN, STREAM, frame

T = TypeVar("T")


def run(make: Callable[[AsyncSeekClient], Awaitable[T]], rec: Recorder, **kw: Any) -> T:
    async def main() -> T:
        async with AsyncSeekClient(BASE, KEY, transport=httpx.MockTransport(rec), **kw) as c:
            return await make(c)

    return asyncio.run(main())


def test_seek_posts_the_request_and_parses_the_result() -> None:
    rec = Recorder(ok())
    result = run(lambda c: c.seek("Who founded Tesla?", limits=Limits(deadline_ms=45000)), rec)
    assert isinstance(result, SeekResult) and result.run_id == CITING["run_id"]
    (req,) = rec.requests
    assert req.url == f"{BASE}/v1/seek" and req.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(req.content)
    assert body["limits"] == {"deadline_ms": 45000} and KEY_PATTERN.fullmatch(
        body["idempotency_key"]
    )
    assert req.extensions["timeout"]["read"] == 80.0


def test_a_retry_after_a_lost_response_reuses_the_key_and_the_bytes() -> None:
    rec = Recorder(httpx.ReadTimeout("lost"), err(503, "busy", headers={"Retry-After": "1"}), ok())
    run(lambda c: c.seek("n"), rec)
    assert len(rec.requests) == 3 and len({r.content for r in rec.requests}) == 1


def test_retry_after_is_honoured_and_capped(clock: Clock) -> None:
    rec = Recorder(err(429, "rate_limited", headers={"Retry-After": "6"}), ok())
    run(lambda c: c.seek("n"), rec)
    assert len(clock.slept) == 1 and clock.slept[0] >= 6
    rec = Recorder(err(429, "rate_limited", headers={"Retry-After": "999999"}), ok())
    with pytest.raises(RateLimited):
        run(lambda c: c.seek("n"), rec, retry=RetryPolicy(total_timeout=10**7))
    assert len(rec.requests) == 1 and len(clock.slept) == 1


def test_errors_are_typed_and_not_retried_when_unsafe() -> None:
    for answer, cls in [
        (err(401, "unauthorized"), AuthError),
        (err(422, "validation", errors=[]), ValidationFailed),
    ]:
        rec = Recorder(answer, ok())
        with pytest.raises(cls):
            run(lambda c: c.seek("n"), rec)
        assert len(rec.requests) == 1


def test_a_non_json_502_is_a_gateway_error_after_the_retries() -> None:
    rec = Recorder(httpx.Response(502, text="<html>502 Bad Gateway</html>"))
    with pytest.raises(GatewayError) as info:
        run(lambda c: c.seek("n"), rec, retry=RetryPolicy(max_attempts=3))
    assert len(rec.requests) == 3 and info.value.body == "<html>502 Bad Gateway</html>"


def test_timeouts_and_broken_connections() -> None:
    rec = Recorder(httpx.ReadTimeout("t"))
    with pytest.raises(ClientTimeout) as timed_out:
        run(lambda c: c.seek("n", idempotency_key="k-t"), rec, retry=RetryPolicy(max_attempts=2))
    assert timed_out.value.idempotency_key == "k-t" and timed_out.value.__cause__ is None
    rec = Recorder(httpx.ConnectError("refused"))
    with pytest.raises(TransportError):
        run(lambda c: c.seek("n"), rec, retry=RetryPolicy(max_attempts=2))


def test_get_run_health_and_ready() -> None:
    rec = Recorder(
        ok(),
        httpx.Response(202, json={"run_id": "run_x", "status": "running"}),
        err(404, "not_found"),
        httpx.Response(200, json={"status": "ok"}),
        httpx.Response(503, json={"ready": False, "reason": "probe failed", "profile": "gateway"}),
    )

    async def calls(c: AsyncSeekClient) -> list[Any]:
        out: list[Any] = [await c.get_run("run_x"), await c.get_run("run_x")]
        with pytest.raises(RunNotFound):
            await c.get_run("run_x")
        return [*out, await c.health(), await c.ready()]

    stored, running, health, ready = run(calls, rec)
    assert isinstance(stored, SeekResult) and isinstance(running, RunInProgress)
    assert health == {"status": "ok"}
    assert ready == Readiness(ready=False, detail="probe failed", profile="gateway")
    assert all("authorization" not in r.headers for r in rec.requests[3:])


class AsyncBody(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes | Exception]) -> None:
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def asse(text: str, then: Exception | None = None) -> httpx.Response:
    raw = text.encode()
    chunks: list[bytes | Exception] = [raw[i : i + 29] for i in range(0, len(raw), 29)]
    if then is not None:
        chunks.append(then)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=AsyncBody(chunks)
    )


def collect(c: AsyncSeekClient) -> Awaitable[list[Any]]:
    async def go() -> list[Any]:
        return [e async for e in c.seek_stream("n")]

    return go()


def test_the_stream_yields_typed_events_and_the_answer(clock: Clock) -> None:
    rec = Recorder(err(503, "busy", headers={"Retry-After": "1"}), lambda r: asse(STREAM))
    got = run(collect, rec)
    assert isinstance(got[0], StartedEvent) and isinstance(got[-1], AnswerEvent)
    assert got[-1].result.run_id == RUN and len(rec.requests) == 2
    assert len(clock.slept) == 1 and clock.slept[0] >= 1  # the refusal's Retry-After


def test_the_streams_error_event_and_a_broken_stream_raise_with_the_run_id() -> None:
    failed = frame("started", {"run_id": RUN}) + frame(
        "error", {"code": "upstream_unavailable", "stage": "questioner", "message": "m"}
    )
    with pytest.raises(UpstreamUnavailable) as info:
        run(collect, Recorder(lambda r: asse(failed)))
    assert info.value.run_id == RUN and info.value.stage == "questioner"
    broken = frame("started", {"run_id": RUN})
    with pytest.raises(TransportError) as info2:
        run(collect, Recorder(lambda r: asse(broken, then=httpx.ReadError("reset"))))
    assert info2.value.run_id == RUN


def test_one_client_serves_many_tasks_and_logs_no_key(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    def answer(request: httpx.Request) -> httpx.Response:
        key = json.loads(request.content)["idempotency_key"]
        return httpx.Response(200, json=dict(CITING, run_id=f"run_{key}"))

    rec = Recorder(httpx.ConnectError("refused"), answer)

    async def many(c: AsyncSeekClient) -> list[str]:
        results = await asyncio.gather(*(c.seek(f"need {i}") for i in range(20)))
        return [r.run_id for r in results]

    run_ids = run(many, rec)
    assert len(set(run_ids)) == 20
    assert caplog.records and KEY not in caplog.text


def test_a_stream_that_ends_before_its_answer_raises_with_the_run_id() -> None:
    ended = frame("started", {"run_id": RUN}) + frame("stopped", {"reason": "done"})
    with pytest.raises(TransportError) as info:
        run(collect, Recorder(lambda r: asse(ended)))
    assert info.value.run_id == RUN and "answer" in info.value.message
