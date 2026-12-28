"""Tool results -> EvidenceUnits.

Identity rule (CONTRIBUTING.md): `EvidenceUnit.uid` is `(corpus_id, doc_id, span)` and nothing else,
and nothing model-produced may enter it. Here:

- `corpus_id = f"{source}/{tool}"`;
- `doc_id` = the source's own stable id, else the result's `uri`, else
  `"sha:" + sha256(canonical text)[:16]`;
- `span = f"{start}:{end}@{digest}"`: character offsets of the window in the item's canonical
  text, qualified by `digest = sha256(canonical text)[:12]`.

The digest is what keeps distinct texts apart when a source reuses one `doc_id` for them (two
windows of one hosted document, two query-dependent snippets of one search hit). Offsets alone
would give both the same uid and dedup would silently drop one. The digest is over SOURCE
output, never over the tool-call arguments, which the router (a model) may have written.

Text is windowed in its canonical form (lone surrogates replaced by "?", NFC, whitespace runs
collapsed to one space), so the offsets in `span` index exactly the text the unit carries and
every string that reaches a hash is valid UTF-8. `doc_id` and `uri` are scrubbed the same way.
"""

from __future__ import annotations

import hashlib
import unicodedata

from pinq.types import EvidenceUnit
from pinq_service.canon import canonical, render_structured, scrub
from pinq_service.sources.base import ToolResult

__all__ = ["canonical", "render_structured", "split_windows", "units_from"]

_ZWJ = "\u200d"


def _is_regional_indicator(ch: str) -> bool:
    return "\U0001f1e6" <= ch <= "\U0001f1ff"


def _breakable(text: str, i: int) -> bool:
    """May a window end between text[i-1] and text[i] without splitting a grapheme cluster?

    An approximation of UAX #29 covering what occurs in practice: combining marks and variation
    selectors, ZWJ sequences, emoji modifiers, tag sequences, regional-indicator pairs and
    surrogate pairs (only reachable when the caller did not scrub).
    """
    prev, ch = text[i - 1], text[i]
    if ch == _ZWJ or prev == _ZWJ:
        return False
    if unicodedata.category(ch) in ("Mn", "Mc", "Me"):  # includes U+FE0F and friends
        return False
    if "\U0001f3fb" <= ch <= "\U0001f3ff" or "\U000e0020" <= ch <= "\U000e007f":
        return False  # skin-tone modifier, emoji tag
    if "\udc00" <= ch <= "\udfff" and "\ud800" <= prev <= "\udbff":
        return False
    if _is_regional_indicator(ch) and _is_regional_indicator(prev):
        run = 0  # regional indicators pair up from the start of their run
        while i - 1 - run >= 0 and _is_regional_indicator(text[i - 1 - run]):
            run += 1
        return run % 2 == 0
    return True


def _hard_cut(text: str, start: int, limit: int) -> int:
    """The last cluster boundary in (start, limit]; `limit` itself when the whole window is
    one cluster (progress beats purity)."""
    i = limit
    while i > start and not _breakable(text, i):
        i -= 1
    return i if i > start else limit


def split_windows(text: str, unit_chars: int) -> list[tuple[int, int]]:
    """Consecutive `(start, end)` windows of at most `unit_chars` characters.

    Cuts fall on whitespace and windows carry no leading or trailing whitespace; a single word
    longer than the window is cut hard, at a grapheme-cluster boundary where one exists inside
    the window. Every non-whitespace character is in exactly one window.
    """
    if unit_chars < 1:
        raise ValueError(f"unit_chars must be positive, got {unit_chars}")
    out: list[tuple[int, int]] = []
    n, start = len(text), 0
    while True:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            return out
        limit = start + unit_chars
        if limit >= n:
            end = n
        else:
            # Last whitespace at or before the limit; none means one over-long word.
            end = limit
            while end > start and not text[end].isspace():
                end -= 1
            if end == start:
                end = _hard_cut(text, start, limit)
        while end > start and text[end - 1].isspace():
            end -= 1
        out.append((start, end))
        start = end


def units_from(result: ToolResult, *, unit_chars: int) -> tuple[EvidenceUnit, ...]:
    """The evidence a tool result contributes, deduplicated by uid in order of appearance.

    An error result contributes nothing, whatever partial items it carries.
    """
    if result.is_error:
        return ()
    corpus_id = f"{result.call.source}/{result.call.tool}"
    units: dict[str, EvidenceUnit] = {}
    for item in result.items:
        text = canonical(item.text)
        if not text:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc_id = scrub(item.doc_id or item.uri or "") or f"sha:{digest[:16]}"
        title = canonical(item.title)
        for start, end in split_windows(text, unit_chars):
            unit = EvidenceUnit.make(
                corpus_id=corpus_id,
                doc_id=doc_id,
                span=f"{start}:{end}@{digest[:12]}",
                title=title,
                text=text[start:end],
            )
            units.setdefault(unit.uid, unit)
    return tuple(units.values())
