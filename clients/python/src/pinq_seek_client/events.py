"""The stream's events (`POST /v1/seek/stream`), typed.

In order: `started{run_id}`; per question `question{index, text, grounding?}`,
`evidence{index, ids, n_new}`, `draft{index, sha, cached, cut?}`; then `stopped{reason}` and
`answer{...SeekResponse}`. An `error` event is not yielded: `seek_stream` raises the error it
carries, as a `SeekError` subclass. An event of a kind this client does not know is yielded as
an `UnknownEvent`. Every event keeps its parsed data on `.raw`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pinq_seek_client.errors import INVALID_RESPONSE, InvalidResponse
from pinq_seek_client.models import SeekResult


@dataclass(frozen=True, kw_only=True)
class StreamEvent:
    """Base of the stream's events: `event` is the SSE event name."""

    event: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True, kw_only=True)
class StartedEvent(StreamEvent):
    run_id: str


@dataclass(frozen=True, kw_only=True)
class QuestionEvent(StreamEvent):
    index: int
    text: str
    grounding: bool = False  # the service's own ask from the caller context


@dataclass(frozen=True, kw_only=True)
class EvidenceEvent(StreamEvent):
    index: int
    ids: tuple[str, ...]
    n_new: int


@dataclass(frozen=True, kw_only=True)
class DraftEvent(StreamEvent):
    index: int
    sha: str
    cached: bool
    cut: bool = False


@dataclass(frozen=True, kw_only=True)
class StoppedEvent(StreamEvent):
    reason: str


@dataclass(frozen=True, kw_only=True)
class AnswerEvent(StreamEvent):
    """The run's response; sent once the run is stored, so `get_run` finds it at once."""

    result: SeekResult


@dataclass(frozen=True, kw_only=True)
class UnknownEvent(StreamEvent):
    """An event of a kind this client does not know (a newer server's)."""


@dataclass(frozen=True, kw_only=True)
class ErrorEvent(StreamEvent):
    """Internal: the stream's `error` event, raised as a SeekError, never yielded."""

    error: Mapping[str, Any]


def parse_event(name: str, data: str) -> StreamEvent:
    """The typed event for one dispatched SSE event (InvalidResponse when its data is not
    the JSON object the kind carries)."""
    try:
        payload = json.loads(data)
    except ValueError:
        raise InvalidResponse(
            f"the stream's {name!r} event is not JSON", code=INVALID_RESPONSE
        ) from None
    if not isinstance(payload, Mapping):
        raise InvalidResponse(
            f"the stream's {name!r} event is not an object", code=INVALID_RESPONSE
        )
    try:
        if name == "started":
            return StartedEvent(event=name, raw=payload, run_id=payload["run_id"])
        if name == "question":
            return QuestionEvent(
                event=name,
                raw=payload,
                index=payload["index"],
                text=payload["text"],
                grounding=payload.get("grounding", False),
            )
        if name == "evidence":
            return EvidenceEvent(
                event=name,
                raw=payload,
                index=payload["index"],
                ids=tuple(payload["ids"]),
                n_new=payload["n_new"],
            )
        if name == "draft":
            return DraftEvent(
                event=name,
                raw=payload,
                index=payload["index"],
                sha=payload["sha"],
                cached=payload["cached"],
                cut=payload.get("cut", False),
            )
        if name == "stopped":
            return StoppedEvent(event=name, raw=payload, reason=payload["reason"])
        if name == "answer":
            return AnswerEvent(event=name, raw=payload, result=SeekResult.from_dict(payload))
        if name == "error":
            return ErrorEvent(event=name, raw=payload, error=payload)
    except (KeyError, TypeError):
        raise InvalidResponse(
            f"the stream's {name!r} event lacks a field it carries", code=INVALID_RESPONSE
        ) from None
    return UnknownEvent(event=name, raw=payload)
