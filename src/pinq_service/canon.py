"""Canonical forms shared by the service: text, JSON, and deep-frozen values.

Everything that enters an identity (a ToolCall key, an EvidenceUnit uid) goes through here, so
"the same thing" has exactly one spelling.
"""

from __future__ import annotations

import copy
import json
import unicodedata
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

_SCALARS = (str, int, float, bool, type(None), bytes)
MAX_DEPTH = 64  # container levels; deeper input is refused, never recursed into


def _check_key(key: Any) -> None:
    if not isinstance(key, str):
        # json.dumps would spell {1: "a"} as {"1": "a"}: two values, one identity.
        raise ValueError(f"mapping key {key!r} is not a string; JSON keys are strings")


def _too_deep() -> ValueError:
    return ValueError(f"value nested deeper than {MAX_DEPTH} containers")


def _check_json_shape(obj: Any, depth: int = 0) -> None:
    """String keys only, at most MAX_DEPTH container levels."""
    if isinstance(obj, (Mapping, list, tuple)):
        if depth >= MAX_DEPTH:
            raise _too_deep()
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                _check_key(k)
                _check_json_shape(v, depth + 1)
        else:
            for v in obj:
                _check_json_shape(v, depth + 1)


def scrub(text: str) -> str:
    """Replace code points that cannot be encoded as UTF-8 (lone surrogates) with "?".

    `json.loads('"\\ud800"')` is legal and yields such a string; hashing it would raise.
    """
    return text.encode("utf-8", "replace").decode("utf-8")


def canonical(text: str) -> str:
    """Scrubbed, NFC-normalized, whitespace runs collapsed to one space, stripped."""
    return " ".join(unicodedata.normalize("NFC", scrub(text)).split())


def freeze(obj: Any, _depth: int = 0) -> Any:
    """A deep, immutable copy: mappings -> MappingProxyType, lists/tuples -> tuple.

    New containers are built at every level, so mutating the original afterwards cannot reach
    the copy. Other leaves are deep-copied. Raises ValueError for a non-string mapping key, a
    set (no JSON spelling), or more than MAX_DEPTH container levels.
    """
    if isinstance(obj, (Mapping, list, tuple)) and _depth >= MAX_DEPTH:
        raise _too_deep()
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            _check_key(k)
            out[k] = freeze(v, _depth + 1)
        return MappingProxyType(out)
    if isinstance(obj, (list, tuple)):
        return tuple(freeze(v, _depth + 1) for v in obj)
    if isinstance(obj, (set, frozenset)):
        raise ValueError("sets are not JSON; use a list")
    if isinstance(obj, _SCALARS):
        return obj
    return copy.deepcopy(obj)


def _thaw(obj: Any) -> Any:
    if isinstance(obj, MappingProxyType):
        return dict(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def render_structured(obj: Any) -> str:
    """Canonical JSON text: sorted keys, no whitespace, UTF-8 kept, frozen values accepted.

    Raises ValueError for NaN/Infinity, a non-string mapping key or more than MAX_DEPTH
    container levels, and TypeError for anything else JSON cannot represent (sets, objects);
    callers that take untrusted input must catch both.
    """
    _check_json_shape(obj)
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=_thaw,
    )
