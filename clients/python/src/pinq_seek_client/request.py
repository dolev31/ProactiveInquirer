"""The request a `seek()` sends: typed `Want` and `Limits`, and the body's bytes.

`Want` and `Limits` hold the request parts the caller sets; a field left None is not sent, so
the server applies its own default. Plain mappings are accepted too and sent as given (a
field a newer server knows needs no new client).

The body is serialised ONCE per `seek()` call, canonically (sorted keys, no spaces), and the
same bytes are sent on every retry: the service fingerprints the raw bytes of a request
under its idempotency key, so a retry replays the stored run only if its bytes are the
first attempt's. Two calls with the same arguments and the same key send the same bytes.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Union

IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")  # the service's pattern
# The service's default deadline when a request names none (Settings.default_deadline_ms).
DEFAULT_DEADLINE_MS = 60000
# How long past its deadline a run may legally take: the answer call's grace (answer_grace_s,
# 2 s), the service's allowance for closing sources and storing the run (JOIN_SLACK_S, 30 s),
# and 3 s for the network.
DEADLINE_GRACE_S = 35.0


@dataclass(frozen=True)
class Want:
    """What the answer should look like. None: the server's default."""

    answer_style: str | None = None  # short | paragraph | list
    max_words: int | None = None  # 1..400
    include_evidence: bool | None = None  # False: evidence omitted, ids still resolve
    format: str | None = None  # citing | brief | evidence | dossier
    brief_rule: str | None = None  # strict | best (brief only)
    anticipate: str | None = None  # off | on | control (also_needed; opt-in)
    linked: str | None = None  # off | on (the documents the evidence names; opt-in)


@dataclass(frozen=True)
class Limits:
    """Per-request ceilings. None: the server's default."""

    max_questions: int | None = None  # 1..16
    max_tool_calls: int | None = None  # 1..64
    deadline_ms: int | None = None  # 2000..300000, above the server's floor (12 s by default)
    max_cost_usd: float | None = None


WantLike = Union[Want, Mapping[str, Any]]
LimitsLike = Union[Limits, Mapping[str, Any]]


def _part(value: Want | Limits | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, (Want, Limits)):
        return {k: v for k, v in asdict(value).items() if v is not None}
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"expected a Want, a Limits or a mapping, got {type(value).__name__}")


def new_idempotency_key() -> str:
    return f"pinq-{uuid.uuid4().hex}"


def check_idempotency_key(key: str) -> str:
    if not isinstance(key, str) or not IDEMPOTENCY_KEY_PATTERN.fullmatch(key):
        raise ValueError(
            "idempotency_key must be 1 to 128 characters of A-Z, a-z, 0-9, '.', '_', ':' or '-'"
        )
    return key


@dataclass(frozen=True)
class SeekBody:
    """One seek's bytes, its idempotency key and the deadline its timeout derives from."""

    content: bytes
    idempotency_key: str
    deadline_ms: int


def seek_body(
    fields: Mapping[str, Any],
    *,
    want: WantLike | None = None,
    sources: Sequence[Mapping[str, Any]] | None = None,
    limits: LimitsLike | None = None,
    idempotency_key: str | None = None,
    default_deadline_ms: int = DEFAULT_DEADLINE_MS,
) -> SeekBody:
    """The body of a seek: `fields` (need, context) as given, then the parts that are set,
    and the idempotency key (`idempotency_key`, checked, or a new one)."""
    key = (
        new_idempotency_key() if idempotency_key is None else check_idempotency_key(idempotency_key)
    )
    body: dict[str, Any] = dict(fields)
    if want is not None:
        body["want"] = _part(want)
    if sources is not None:
        body["sources"] = [dict(s) for s in sources]
    limits_part = None if limits is None else _part(limits)
    if limits_part is not None:
        body["limits"] = limits_part
    body["idempotency_key"] = key
    content = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    asked = (limits_part or {}).get("deadline_ms")
    deadline_ms = (
        asked
        if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0
        else default_deadline_ms
    )
    return SeekBody(content=content, idempotency_key=key, deadline_ms=deadline_ms)
