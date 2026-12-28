"""The text folds the service's MCP rendering applies, ported (the client cannot import the
service). Each function names the service function it reproduces; tests/seek_client/service
checks the rendering built on them against the service's own, byte for byte.

Results match the service's on the same Python version: NFKC and the character categories
come from `unicodedata`, whose Unicode version is the interpreter's.
"""

from __future__ import annotations

import re
import unicodedata

# pinq_service.markers.OPENERS (the opener of every marker bracket pair) and ANGLE_OPENERS
OPENERS = (
    "[(\u3010\u3014\u3016\u3018\u301a\u27e6\u2983\u2985\u2987\u2989\u298b\u298d\u298f"
    "\u2997\u2772\u2774\u2045"
)
ANGLE_OPENERS = "\u27e8\u27ea\u3008\u2991\u2993\u2995"
_LABELISH = re.compile(rf"([{re.escape(OPENERS + ANGLE_OPENERS)}]\s*[Ee])(?=\s*\d)")

# pinq_service.prompt_safety._FENCES and _KIND_MARK
_FENCES = (("<<<", "<< <"), (">>>", "> >>"))
_KIND_MARK = {"<super>": "^", "<sub>": "_", "<fraction>": "/"}

# pinq_service.attribution._ASCII and _QUOTE_ENDS
_ASCII = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201b": "'", "\u2032": "'", "`": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
        "\u2015": "-", "\u2212": "-",
    }
)  # fmt: skip
_QUOTE_ENDS = " \"'.,;:"

# pinq_service.brief._DASH_KEEP, _MATCH, _HYPHEN_CHARS, _DIGIT_SEPS: en and em dashes are
# kept as private characters until matching
_DASH_KEEP = str.maketrans(
    {"\u2013": "\ue000", "\u2012": "\ue000", "\u2014": "\ue001", "\u2015": "\ue001"}
)
_MATCH = str.maketrans({"\ue000": "-", "\ue001": "-"})
_HYPHEN_CHARS = "-"
_DIGIT_SEPS = ".,^/:+"


def fold(text: str) -> str:
    """prompt_safety.fold: NFKC, then format characters (Cf) removed."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def defang(text: str) -> str:
    """prompt_safety.defang: `fold`, then no fence marker left."""
    text = fold(text)
    for marker, safe in _FENCES:
        while marker in text:
            text = text.replace(marker, safe)
    return text


def _compat_char(c: str, prev_kind: str, prev_out: str) -> tuple[str, str]:
    """prompt_safety.compat_char."""
    d = unicodedata.decomposition(c)
    kind = next((m for tag, m in _KIND_MARK.items() if d.startswith(tag)), "")
    if not kind:
        return c, ""
    piece = unicodedata.normalize("NFKC", c)
    if kind == "/":
        return ("+" if prev_out[-1:].isdigit() else "") + piece.replace("\u2044", "/"), kind
    return (kind if prev_kind != kind else "") + piece.replace("\u2212", "-"), kind


def compat_map(text: str) -> str:
    """prompt_safety.compat_map: superscripts, subscripts and fractions keep their meaning."""
    out: list[str] = []
    kind, last = "", ""
    for c in text:
        piece, kind = _compat_char(c, kind, last)
        out.append(piece)
        last = piece or last
    return "".join(out)


def neutralise(text: str) -> str:
    """markers.neutralise: `[E2]` -> `[E#2]` in untrusted text."""
    return _LABELISH.sub(r"\1#", text)


def _fold_quote(text: str) -> str:
    """attribution.fold_quote."""
    return " ".join(fold(text).casefold().translate(_ASCII).split())


def _bfold(text: str) -> str:
    """brief.bfold."""
    return _fold_quote(compat_map(text).translate(_DASH_KEEP))


def _core(text: str) -> str:
    """brief._core."""
    q = _bfold(text)
    while True:
        stripped = q.strip(_QUOTE_ENDS).removeprefix("...").removesuffix("...")
        if stripped == q:
            return q
        q = stripped


def _joins(sep: str, left: str, right: str) -> bool:
    """brief._joins."""
    if sep in _HYPHEN_CHARS:
        return left.isalnum() and right.isalnum()
    return sep in _DIGIT_SEPS and left.isdigit() and right.isdigit()


def _find(needle: str, hay: str) -> int:
    """brief._find: the first index of `needle` in `hay` at word boundaries."""
    plain, pneedle = hay.translate(_MATCH), needle.translate(_MATCH)
    i = plain.find(pneedle)
    while i >= 0:
        j = i + len(needle)
        before = False
        if needle[0].isalnum() and i > 0:
            before = hay[i - 1].isalnum() or (i > 1 and _joins(hay[i - 1], hay[i - 2], needle[0]))
        after = False
        if needle[-1].isalnum() and j < len(hay):
            after = hay[j].isalnum() or (
                j + 1 < len(hay) and _joins(hay[j], needle[-1], hay[j + 1])
            )
        if not before and not after:
            return i
        i = plain.find(pneedle, i + 1)
    return -1


def contains_answer(answer: str, shown: str) -> bool:
    """brief.contains_answer: does `shown` contain `answer` word for word, folded, at word
    boundaries?"""
    core = _core(answer)
    return bool(core) and _find(core, _bfold(shown)) >= 0
