"""Untrusted text in prompts: the one place it is folded, fenced and filled in.

Every service template (the Questioner's instructions, the router, the citing answerer)
fences untrusted text (caller context, the need, tool descriptions, evidence, drafts) between
`<<<NAME` and `NAME>>>` markers. Text inside a fence must not be able to close it or open
another, whatever disguise it uses:

- `fold`: NFKC (fullwidth `＞＞＞` becomes `>>>`), then every format character (Unicode Cf:
  zero-width spaces and joiners, bidi controls, the BOM) removed, so `>\\u200b>>` cannot
  slip past the check below;
- `defang`: `fold`, then every `<<<` / `>>>` broken up until none is left.

`fill` substitutes `{{name}}` placeholders in ONE pass (a value is never scanned again), and
`placeholders` / `require_placeholders` let each template module check its file at import.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping

PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_FENCES = (("<<<", "<< <"), (">>>", "> >>"))


_KIND_MARK = {"<super>": "^", "<sub>": "_", "<fraction>": "/"}


def _those(test: Callable[[str], bool]) -> frozenset[str]:
    """The characters that `test` picks: format characters, or those with a mark of their own. None
    of either kind lies below U+0080, or between the ideographs and the tags (U+E0000)."""
    found = (chr(i) for i in (*range(0x80, 0x323B0), *range(0xE0000, 0xE1000)))
    return frozenset(c for c in found if test(c))


# A run folds its passages many times, and nearly all their characters are ordinary: a text without
# one of these is passed over in C (measured: one Python call for each character took a third of
# the service's processor time).
_FORMAT = _those(lambda c: unicodedata.category(c) == "Cf")
_MAPPED = _those(lambda c: unicodedata.decomposition(c).startswith(tuple(_KIND_MARK)))
_DROP_FORMAT = dict.fromkeys(map(ord, _FORMAT))
_MAPPED_RUN = re.compile(f"[{''.join(sorted(_MAPPED))}]+")


def fold(text: str) -> str:
    """NFKC-folded, with format characters (Unicode category Cf) removed."""
    if text.isascii():
        return text
    text = unicodedata.normalize("NFKC", text)
    return text if _FORMAT.isdisjoint(text) else text.translate(_DROP_FORMAT)


def compat_char(c: str, prev_kind: str, prev_out: str) -> tuple[str, str]:
    """One character's compatibility mapping for the BRIEF mode, with the state
    the mapping needs: (its output, its kind). Superscripts, subscripts and vulgar fractions
    keep their meaning instead of being flattened by NFKC into plain digits: a run of
    superscripts becomes "^" and its NFKC form ("10²" -> "10^2", "10⁻¹⁹" -> "10^-19"), a run of
    subscripts "_" and its form ("H₂O" -> "H_2O"), a fraction its NFKC form with a slash
    ("½" -> "1/2"; a mixed number keeps its whole: "1½" -> "1+1/2"). Any
    other character is unchanged (NFKC folds it later)."""
    d = unicodedata.decomposition(c)
    kind = next((m for tag, m in _KIND_MARK.items() if d.startswith(tag)), "")
    if not kind:
        return c, ""
    piece = unicodedata.normalize("NFKC", c)
    if kind == "/":
        return ("+" if prev_out[-1:].isdigit() else "") + piece.replace("\u2044", "/"), kind
    return (kind if prev_kind != kind else "") + piece.replace("\u2212", "-"), kind


def compat_map(text: str) -> str:
    """`compat_char` over a text: every character outside `_MAPPED` stays as it is and ends a run."""
    if text.isascii() or _MAPPED.isdisjoint(text):
        return text

    def run(m: re.Match[str]) -> str:
        out: list[str] = []
        kind, last = "", text[max(m.start() - 1, 0) : m.start()]
        for c in m[0]:
            piece, kind = compat_char(c, kind, last)
            out.append(piece)
            last = piece or last
        return "".join(out)

    return _MAPPED_RUN.sub(run, text)


def defang(text: str) -> str:
    """`fold`, then no fence marker left: untrusted text cannot close or open a fence."""
    text = fold(text)
    for marker, safe in _FENCES:
        while marker in text:
            text = text.replace(marker, safe)
    return text


def placeholders(template: str) -> set[str]:
    return set(PLACEHOLDER.findall(template))


def require_placeholders(template: str, fields: frozenset[str], name: str) -> None:
    """Packaging guard: `template` has exactly `fields` as placeholders."""
    if placeholders(template) != fields:  # pragma: no cover - packaging guard
        raise RuntimeError(f"{name} placeholders must be exactly {sorted(fields)}")


def fill(template: str, values: Mapping[str, str]) -> str:
    """Every `{{name}}` replaced by `values[name]`, in one pass."""
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)
