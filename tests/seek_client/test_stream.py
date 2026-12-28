"""The stream: the SSE parser on its own, and `seek_stream` over a MockTransport.

The bytes follow what the service sends (sse-starlette: CRLF line ends, `: ping - <time>`
comment heartbeats; tests/seek_client/service/test_integration.py reads the real thing).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from pinq_seek_client import (
    AnswerEvent,
    DraftEvent,
    EvidenceEvent,
    InvalidResponse,
    QuestionEvent,
    RateLimited,
    RetryPolicy,
    SeekClient,
    StartedEvent,
    StoppedEvent,
    TransportError,
    UnknownEvent,
    UpstreamUnavailable,
)
from pinq_seek_client._sse import SSEParser
from tests.seek_client._helpers import BASE, KEY, Recorder, err
from tests.seek_client._samples import CITING

RUN = CITING["run_id"]


def frame(event: str, data: Any) -> str:
    return f"event: {event}\r\ndata: {json.dumps(data)}\r\n\r\n"


PING = ": ping - 2026-12-07 08:00:00.000000+00:00\r\n\r\n"
STREAM = (
    frame("started", {"run_id": RUN})
    + frame("question", {"index": 0, "text": "Which company makes the Model S?"})
    + PING
    + frame("evidence", {"index": 0, "ids": ["unit-tesla-md-0"], "n_new": 1})
    + frame("draft", {"index": 0, "sha": "c606", "cached": False})
    + frame("question", {"index": 1, "text": "Who founded Tesla?", "grounding": True})
    + frame("evidence", {"index": 1, "ids": [], "n_new": 0})
    + frame("draft", {"index": 1, "sha": "c606", "cached": True, "cut": True})
    + frame("stopped", {"reason": "done"})
    + frame("answer", CITING)
)


def events(text: str, cuts: tuple[int, ...] = ()) -> list[tuple[str, str]]:
    parser = SSEParser()
    out: list[tuple[str, str]] = []
    bounds = [0, *cuts, len(text)]
    for a, b in zip(bounds, bounds[1:], strict=False):
        out += parser.feed(text[a:b])
    return out


# ----------------------------------------------------------------------------- the parser


def test_the_services_stream_parses_into_its_events() -> None:
    got = events(STREAM)
    assert [name for name, _ in got] == [
        "started", "question", "evidence", "draft", "question", "evidence", "draft",
        "stopped", "answer",
    ]  # fmt: skip
    assert json.loads(got[-1][1]) == CITING


def test_every_chunking_gives_the_same_events() -> None:
    whole = events(STREAM)
    for cut in range(1, len(STREAM)):
        assert events(STREAM, (cut,)) == whole, cut
    for a in range(1, 200, 7):
        for b in range(a + 1, 400, 11):
            assert events(STREAM, (a, b)) == whole, (a, b)


@pytest.mark.parametrize("end", ["\n", "\r", "\r\n"])
def test_lf_cr_and_crlf_line_ends(end: str) -> None:
    text = f"event: a{end}data: 1{end}{end}event: b{end}data: 2{end}{end}"
    assert events(text) == [("a", "1"), ("b", "2")]
    assert events(text, tuple(range(1, len(text)))) == [("a", "1"), ("b", "2")]


def test_a_crlf_split_across_chunks_is_one_line_end() -> None:
    assert events("data: x\r", ()) == []
    parser = SSEParser()
    assert parser.feed("data: x\r") == []
    assert parser.feed("\n") == []  # the LF of the CRLF: not a blank line
    assert parser.feed("\r\n") == [("message", "x")]


def test_comments_are_heartbeats_and_never_events() -> None:
    assert events(": ping\r\n\r\n:\r\n\r\n: only comments\n\n") == []
    assert events("data: 1\n: a comment inside the event\ndata: 2\n\n") == [("message", "1\n2")]


def test_data_lines_join_with_newlines_and_one_space_is_dropped() -> None:
    text = "event: e\ndata:no space\ndata:  two spaces\ndata\ndata: \n\n"
    assert events(text) == [("e", "no space\n two spaces\n\n")]


def test_id_retry_and_unknown_fields_are_ignored() -> None:
    assert events("id: 7\nretry: 1000\nfoo: bar\nevent: e\ndata: x\n\n") == [("e", "x")]


def test_an_event_without_data_is_not_dispatched_and_its_name_is_reset() -> None:
    assert events("event: lonely\n\ndata: x\n\n") == [("message", "x")]


def test_a_byte_order_mark_at_the_start_is_dropped() -> None:
    assert events("\ufeffevent: e\ndata: x\n\n") == [("e", "x")]
    assert events("\ufeffevent: e\ndata: x\n\n", (1,)) == [("e", "x")]


def test_an_event_the_stream_did_not_terminate_is_discarded() -> None:
    assert events("data: complete\n\ndata: cut off\n") == [("message", "complete")]


# ----------------------------------------------------------------------------- the client


class Body(httpx.SyncByteStream):
    """A response body in chunks, that can fail mid-way and records being closed."""

    def __init__(self, chunks: list[bytes | Exception]) -> None:
        self.chunks = chunks
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self) -> None:
        self.closed = True


def sse(text: str, *, size: int = 37, then: Exception | None = None) -> httpx.Response:
    raw = text.encode()
    chunks: list[bytes | Exception] = [raw[i : i + size] for i in range(0, len(raw), size)]
    if then is not None:
        chunks.append(then)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=Body(chunks)
    )


def streaming(*answers: Any) -> tuple[SeekClient, Recorder]:
    rec = Recorder(*[a if not isinstance(a, str) else (lambda r, t=a: sse(t)) for a in answers])
    return SeekClient(BASE, KEY, transport=httpx.MockTransport(rec)), rec


def test_seek_stream_yields_typed_events_in_order_ending_with_the_answer() -> None:
    c, rec = streaming(STREAM)
    with c:
        got = list(c.seek_stream("Who founded Tesla?", context="history"))
    kinds = [type(e) for e in got]
    assert kinds == [
        StartedEvent, QuestionEvent, EvidenceEvent, DraftEvent, QuestionEvent, EvidenceEvent,
        DraftEvent, StoppedEvent, AnswerEvent,
    ]  # fmt: skip
    assert got[0].run_id == RUN and got[1].text == "Which company makes the Model S?"
    assert got[2].ids == ("unit-tesla-md-0",) and got[2].n_new == 1
    assert got[4].grounding is True and got[6].cut is True and got[6].cached is True
    assert got[7].reason == "done"
    assert got[8].result.run_id == RUN and got[8].result.answer.text == CITING["answer"]["text"]
    (req,) = rec.requests
    assert req.url == f"{BASE}/v1/seek/stream" and req.headers["accept"] == "text/event-stream"
    body = json.loads(req.content)
    assert body["need"] == "Who founded Tesla?" and body["context"] == "history"
    assert body["idempotency_key"]


def test_an_error_event_raises_its_typed_error_with_the_run_id() -> None:
    failed = frame("started", {"run_id": RUN}) + frame(
        "error", {"code": "upstream_unavailable", "stage": "drafter", "message": "m"}
    )
    c, _ = streaming(failed)
    seen: list[Any] = []
    with c, pytest.raises(UpstreamUnavailable) as info:
        for event in c.seek_stream("n", idempotency_key="k-err"):
            seen.append(event)
    assert [type(e) for e in seen] == [StartedEvent]
    e = info.value
    assert (e.run_id, e.stage, e.status, e.idempotency_key) == (RUN, "drafter", None, "k-err")


def test_a_refusal_after_the_stream_opened_carries_its_own_run_id() -> None:
    c, _ = streaming(frame("error", {"code": "busy", "message": "m", "run_id": "run_other"}))
    with c, pytest.raises(Exception) as info:
        list(c.seek_stream("n"))
    assert info.value.code == "busy" and info.value.run_id == "run_other"


def test_a_stream_that_ends_before_its_answer_raises_with_the_run_id() -> None:
    c, _ = streaming(frame("started", {"run_id": RUN}) + frame("stopped", {"reason": "done"}))
    with c, pytest.raises(TransportError) as info:
        list(c.seek_stream("n"))
    assert info.value.run_id == RUN and "answer" in info.value.message


def test_a_stream_that_breaks_raises_a_transport_error_with_the_run_id() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        return sse(frame("started", {"run_id": RUN}), then=httpx.ReadError("reset"))

    c, _ = streaming(broken)
    with c, pytest.raises(TransportError) as info:
        list(c.seek_stream("n"))
    assert info.value.run_id == RUN and info.value.__cause__ is None


def test_a_refused_stream_is_retried_before_it_opens_with_the_same_bytes() -> None:
    c, rec = streaming(err(429, "rate_limited", headers={"Retry-After": "1"}), STREAM)
    with c:
        assert isinstance(list(c.seek_stream("n"))[-1], AnswerEvent)
    assert len(rec.requests) == 2 and rec.requests[0].content == rec.requests[1].content


def test_a_refused_stream_that_is_not_retried_raises_before_any_event() -> None:
    c, rec = streaming(err(429, "rate_limited", headers={"Retry-After": "1"}))
    c.retry = RetryPolicy(max_attempts=1)
    with c, pytest.raises(RateLimited):
        next(iter(c.seek_stream("n")))
    assert len(rec.requests) == 1


def test_a_200_that_is_not_an_event_stream_is_an_invalid_response() -> None:
    c, _ = streaming(httpx.Response(200, json=CITING))
    with c, pytest.raises(InvalidResponse):
        list(c.seek_stream("n"))


def test_an_event_whose_data_is_not_json_is_an_invalid_response() -> None:
    c, _ = streaming("event: started\r\ndata: {not json\r\n\r\n")
    with c, pytest.raises(InvalidResponse):
        list(c.seek_stream("n"))


def test_an_event_of_an_unknown_kind_is_yielded_as_unknown() -> None:
    c, _ = streaming(frame("progress", {"pct": 50}) + STREAM)
    with c:
        first = next(iter(c.seek_stream("n")))
    assert isinstance(first, UnknownEvent) and first.event == "progress"
    assert first.raw == {"pct": 50}


def test_closing_the_iterator_releases_the_response() -> None:
    bodies: list[Body] = []

    def answer(request: httpx.Request) -> httpx.Response:
        response = sse(STREAM)
        bodies.append(response.stream)  # type: ignore[arg-type]
        return response

    c, _ = streaming(answer)
    with c:
        it = c.seek_stream("n")
        assert isinstance(next(it), StartedEvent)
        it.close()  # type: ignore[attr-defined]
    assert bodies[0].closed
