"""Scripted attributor replies for the verified attribution (seek-attribution-v2) in tests.

The attribution prompt numbers the claims `C1: ...` inside the CLAIMS fence and fences each
evidence item as `<<<E# n=<nonce>` / title / text / `E# n=<nonce>>>`; these helpers read
both back to write replies whose quotes do (or do not) occur in the named item.
"""

from __future__ import annotations

import json
import re
from typing import Any

_CLAIM = re.compile(r"^C(\d+): ", re.MULTILINE)


def claim_numbers(prompt: str) -> list[int]:
    """The claim numbers the (last) request lists: the first request's CLAIMS fence, or
    the re-ask's problem lines (`- C2: ...`)."""
    if "These claims are not resolved yet" in prompt:
        tail = prompt.rsplit("These claims are not resolved yet", 1)[1]
        return sorted({int(n) for n in re.findall(r"^- C(\d+):", tail, re.MULTILINE)})
    block = prompt.split("<<<CLAIMS", 1)[1].split("CLAIMS>>>", 1)[0]
    return [int(n) for n in _CLAIM.findall(block)]


def item_text(prompt: str, label: str) -> str:
    """The text of evidence item `label` as the prompt shows it (title line excluded)."""
    m = re.search(rf"<<<{label} n=\w+\n[^\n]*\n(.*?)\n{label} n=\w+>>>", prompt, re.DOTALL)
    assert m is not None, f"{label} is not in the prompt"
    return m.group(1)


def reply(*rows: dict[str, Any]) -> str:
    return json.dumps({"claims": list(rows)})


def row(claim: int, *supports: tuple[str, str], unsupported: bool = False) -> dict[str, Any]:
    return {
        "claim": claim,
        "support": [{"label": label, "quote": quote} for label, quote in supports],
        "unsupported": unsupported,
    }


def quote_of(prompt: str, label: str, n: int = 30) -> str:
    """A verbatim quote of `label`'s text: its first `n` characters."""
    return item_text(prompt, label)[:n]


def claim_text(prompt: str, n: int) -> str:
    block = prompt.split("<<<CLAIMS", 1)[1].split("CLAIMS>>>", 1)[0]
    m = re.search(rf"^C{n}: (.*)$", block, re.MULTILINE)
    assert m is not None, f"C{n} is not in the prompt"
    return m.group(1)


def overlapping_quote(prompt: str, label: str, claim: str) -> str | None:
    """A verbatim quote of `label`'s text around a content token it shares with `claim` (a
    number, or a word of 4+ letters), or None when it shares none."""
    text = item_text(prompt, label)
    for tok in re.findall(r"[^\W_]+", claim):
        if not (any(c.isdigit() for c in tok) or len(tok) >= 4):
            continue
        if len(tok) >= 5 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]  # as attribution.content_tokens folds plurals
        at = text.lower().find(tok.lower())
        if at >= 0:
            start = max(0, at - 12)
            return text[start : at + len(tok) + 18]
    return None


def cite_all(label: str | None = None) -> Any:
    """An attributor that supports every listed claim with a verbatim quote that shares a
    content token with it: from `label` (its first 30 characters when it shares none), or
    from the first item that shares one when `label` is None."""

    def answer(prompt: str) -> str:
        labels = [label] if label else sorted(set(re.findall(r"<<<(E\d+) n=", prompt)))
        rows = []
        for n in claim_numbers(prompt):
            claim = claim_text(prompt, n)
            found = next(
                ((x, q) for x in labels if (q := overlapping_quote(prompt, x, claim))), None
            )
            rows.append(row(n, found or (labels[0], quote_of(prompt, labels[0]))))
        return reply(*rows)

    return answer
