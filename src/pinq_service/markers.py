"""Citation markers: the one place that knows what an `[E#]` marker looks like.

The citing answerer asks for `[E3]` after each supported claim; models write other forms.
gpt-oss-120b, for one, writes its native lenticular `【E4】`.
It also writes `(E2)`. Everything that reads, rewrites or strips
markers uses this module: the answerer's reply parser (`used`, `normalize`, `junk`), the
input-side label neutraliser (`neutralise`), the word counter (`MARKER`, the normalized
form) and the gate's `scored_text` (`strip`).

**Brackets.** `PAIRS` lists the bracket pairs a reader (or a model) may take for `[` `]`:
ASCII square and round brackets, and the CJK and mathematical brackets NFKC does NOT fold to
ASCII (lenticular 【】,
white lenticular 〖〗, tortoise shell 〔〕, white tortoise shell 〘〙, white square 〚〛 ⟦⟧,
and the rest below). Angle brackets (⟨⟩ ⟪⟫ 〈〉 ⦑⦒ ⦓⦔ ⦕⦖) are NOT marker brackets: in an
answer they are content (`⟨e1, e2⟩` is a basis); untrusted input still has them rewritten
before a label (`ANGLE_OPENERS`, `LABELISH`). Fullwidth ［］ and small ﹝﹞ fold by
NFKC to `[` `]` and `〔` `〕`, so they are covered by the fold. An opener and a closer need
not be a matching pair (`【E1]` is read): the reply is the model's, and a typo must not cost
a citation.

**Folding.** Markers are found in `fold(text)`, a shadow of the reply of the SAME LENGTH:
each character replaced by its NFKC form when that is one character, and each format
character (Cf: zero-width, bidi controls) by a space. Matches in the shadow are mapped back
by position, so only the marker spans are rewritten and the rest of the reply stays exactly
as written: NFKC of a whole reply would turn `10²` into `102` and `ﬁ` into `fi`.

**Forms.** A marker group is one or more openers, a label list, one or more closers:
`[E3]`, `(E3)`, `[E1, E3]`, `(E1, E3)`, `[E1; E3]`, `[E1 E3]`, `[E 1]`, `[e1]`, `[E01]`,
`[[E1]]`, `[E1, 3]`, and ranges `[E1-E3]` (at most `MAX_RANGE` labels; a longer range keeps
only its two ends); a label number has at most six digits. Junk is E-text in a marker
bracket that is not a group (`[E1 see note]`, `【E2 ibid】`): a citation in an unsupported
form, removed and counted (`junk`, `junk_spans`). Round brackets are read for groups only:
`(E2 receptor)` is prose, never junk. A bare `E2` (no bracket) is never a citation: it may be
a vitamin, a road or estradiol (`bracket_bare` is for a caller that knows it is none). Angle brackets are content (above). RESIDUAL: prose that is
exactly a round-bracketed label list (`estradiol (E2)`) is read as a citation.

**Untrusted input.** `neutralise` rewrites every label-shaped span of untrusted text (an
opener, marker or angle, then `E` and a digit) by inserting `#` after the `E`: `[E2]` becomes
`[E#2]`, `(E2)` becomes `(E#2)`. No reply-side pattern reads `E#2`, so an evidence item, the
draft, the caller context or the task can never carry a label the reply parser would accept,
even when the model copies it into the answer verbatim.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Set
from functools import lru_cache

MAX_RANGE = 20
PAIRS: tuple[tuple[str, str], ...] = (
    ("[", "]"),
    ("(", ")"),  # gpt-oss-120b also cites `(E2)`; groups only, never junk (docstring)
    ("【", "】"),  # U+3010/3011 lenticular: gpt-oss-120b's native citation bracket
    ("〔", "〕"),  # U+3014/3015 tortoise shell (also NFKC of small ﹝﹞)
    ("〖", "〗"),  # U+3016/3017 white lenticular
    ("〘", "〙"),  # U+3018/3019 white tortoise shell
    ("〚", "〛"),  # U+301A/301B white square
    ("⟦", "⟧"),  # U+27E6/27E7 mathematical white square
    ("⦃", "⦄"),
    ("⦅", "⦆"),
    ("⦇", "⦈"),
    ("⦉", "⦊"),
    ("⦋", "⦌"),
    ("⦍", "⦐"),  # U+298D pairs with U+2990 (Unicode's bidi mirroring pair)
    ("⦏", "⦎"),
    ("⦗", "⦘"),
    ("❲", "❳"),
    ("❴", "❵"),
    ("⁅", "⁆"),
)
OPENERS = "".join(o for o, _ in PAIRS)
CLOSERS = "".join(c for _, c in PAIRS)
# Angle brackets are NOT marker brackets: in a reply `⟨e1, e2⟩` is a basis and `⟨E1⟩` a
# state. They are still rewritten in untrusted INPUT (`neutralise`), where a label-shaped
# angle could read as a fence label to the model.
ANGLE_OPENERS = "⟨⟪〈⦑⦓⦕"  # U+27E8, U+27EA, U+3008 (NFKC of U+2329), U+2991, U+2993, U+2995

MARKER = re.compile(r"\[E\d+\]")  # the normalized form: what an answer's text carries
# The attributed answerer's disclosure mark after a claim no evidence supports
# (attribution.py): a marker, not a word, like [E#].
UNSUPPORTED = "[unsupported]"
_O = f"[{re.escape(OPENERS)}]"
_C = f"[{re.escape(CLOSERS)}]"
_JUNK_OPENERS = OPENERS.replace("(", "")  # round brackets hold prose: groups only
_JUNK_CLOSERS = CLOSERS.replace(")", "")
_JO = f"[{re.escape(_JUNK_OPENERS)}]"
_JC = f"[{re.escape(_JUNK_CLOSERS)}]"
# Junk never spans a bracket or a sentinel of a marker already read, so it cannot swallow a
# valid marker nested inside it (`[E1 see [E2] here]` keeps `[E2]`).
_NOT_BRACKET = f"[^{re.escape(_JUNK_OPENERS + _JUNK_CLOSERS)}\n\x00\x02\x03]"
_SEP = r"(?:\s*[,;]\s*|\s*[-–—]\s*|\s+)"
_NUM = r"\d{1,6}(?!\d)"  # a label number: at most six digits (a longer run is junk)
GROUP = re.compile(rf"{_O}+\s*([Ee]\s*{_NUM}(?:{_SEP}(?:[Ee]\s*)?{_NUM})*)\s*{_C}+")
_ITEM = re.compile(rf"(?:[Ee]\s*)?({_NUM})(?:\s*[-–—]\s*(?:[Ee]\s*)?({_NUM}))?")
_JUNK = re.compile(rf"[ \t]*{_JO}+\s*[Ee]\s*\d+{_NOT_BRACKET}{{0,60}}{_JC}+")
# Labels with no bracket where a sentence names its source ("(see E1, E2)", "listed in E47",
# "(E3 does not say)"), after what is a marker or junk already (`bracket_bare`). Anywhere else an
# "E10" is a word: petrol, a road, a form. Not a part of a longer one ("E1-X", "E1/2", "E1.5").
_NAMES_A_SOURCE = (
    r"(?i:see(?:\s+also)?|per|cf\.?|sources?|passages?|according\s+to"
    r"|(?:as|listed|stated|shown|given|named|described|found|set\s+out)\s+in)\s+"
)
_BARE_LABEL = re.compile(rf"E{_NUM}")
_BARE_LIST = (
    rf"E{_NUM}(?:(?:\s*[,;&]\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)E{_NUM})*"
    rf"(?![\w/{re.escape(_JUNK_OPENERS)}-]|\.\d)"
)
_BARE = re.compile(
    rf"{GROUP.pattern}|{_JUNK.pattern}|(?<!\w)(?P<named>{_NAMES_A_SOURCE}{_BARE_LIST})"
    rf"|(?P<says>\(\s*{_BARE_LIST}(?=\s+(?:does|do|says?|states?|gives?)\b))"
)
_GAP = re.compile(r"[ \t]*\x00")  # a removed marker and the space before it
# Input side: an opener (marker or angle), then the E of a label (`neutralise`).
_LABELISH = re.compile(rf"([{re.escape(OPENERS + ANGLE_OPENERS)}]\s*[Ee])(?=\s*\d)")


def neutralise(text: str) -> str:
    """Untrusted text, every label-shaped span made unreadable to the reply parser: `#`
    after its `E` (`[E2]` -> `[E#2]`). Expects text already folded (`prompt_safety.defang`),
    so fullwidth and format-character disguises are gone."""
    return _LABELISH.sub(r"\1#", text)


@lru_cache(maxsize=4096)
def _fold_char(c: str) -> str:
    if unicodedata.category(c) == "Cf":
        return " "
    n = unicodedata.normalize("NFKC", c)
    return n if len(n) == 1 else c


def fold(text: str) -> str:
    """The shadow markers are matched in: same length as `text` (module docstring)."""
    return "".join(_fold_char(c) for c in text)


def labels(inner: str) -> list[str]:
    """The labels of one group's inner text, ranges expanded, first-appearance order."""
    out: list[str] = []
    for m in _ITEM.finditer(inner):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        if a <= b and b - a < MAX_RANGE:
            out += [f"E{n}" for n in range(a, b + 1)]
        else:
            out += [f"E{a}", f"E{b}"]
    return list(dict.fromkeys(out))


def used(text: str) -> list[str]:
    """Every label the reply's marker groups name, in order (repeats kept)."""
    return [x for m in GROUP.finditer(fold(text)) for x in labels(m.group(1))]


def _sub(
    pattern: re.Pattern[str], text: str, shadow: str, repl: Callable[[re.Match[str]], str]
) -> tuple[str, str, list[str]]:
    """`pattern` matched in `shadow`, each match replaced in BOTH strings by `repl(m)`, so the
    two stay aligned; the rest of `text` is kept as written. Returns the replaced spans of
    `text` too."""
    out, out_shadow, pos, found = [], [], 0, []
    for m in pattern.finditer(shadow):
        r = repl(m)
        out += [text[pos : m.start()], r]
        out_shadow += [shadow[pos : m.start()], r]
        found.append(text[m.start() : m.end()])
        pos = m.end()
    out.append(text[pos:])
    out_shadow.append(shadow[pos:])
    return "".join(out), "".join(out_shadow), found


def _rewrite(text: str, valid: Set[str]) -> tuple[str, list[str]]:
    def one(m: re.Match[str]) -> str:
        kept = [x for x in labels(m.group(1)) if x in valid]
        # the ")" of "(see [E1])" closes a bracket opened before the marker: it is not the marker's
        opened, closed = m.start(1) - m.start(), m.group()[m.end(1) - m.start() :].strip()
        still_open = 0  # the ")" of "1)" closes nothing
        for c in m.string[: m.start()]:
            still_open = still_open + 1 if c == "(" else max(0, still_open - (c == ")"))
        rest = ")" * min(len(closed) - opened, still_open) if closed.endswith(")") else ""
        if not kept:
            return "\x00" + rest
        return "".join(f"\x02{x}\x03" for x in kept) + rest  # sentinels survive the junk pass

    text, shadow, _ = _sub(GROUP, text, fold(text), one)
    spans: list[str] = []
    while True:
        text, shadow, more = _sub(_JUNK, text, shadow, lambda m: "")
        spans += more
        text, shadow, _ = _sub(_GAP, text, shadow, lambda m: "")
        # What reads as a marker now was made by a removal ("[E1[E99]2]"): the reply names no such
        # label, so it goes too, also when a passage has it.
        if not GROUP.search(shadow) and not _JUNK.search(shadow):
            break
        text, shadow, _ = _sub(GROUP, text, shadow, lambda m: "\x00")
    out = text.replace("\x02", "[").replace("\x03", "]").strip()
    return out, [s.strip().replace("\x02", "[").replace("\x03", "]") for s in spans]


def normalize(text: str, valid: Set[str]) -> str:
    """Single ASCII markers (`【E1, E3】` -> `[E1][E3]`); markers outside `valid` and
    unparseable bracket-E junk removed, with the space before them; the rest as written."""
    return _rewrite(text, valid)[0]


def junk_spans(text: str) -> list[str]:
    """The E-junk spans (citations in an unsupported form) `normalize` would remove, as the
    reply wrote them."""
    return _rewrite(text, frozenset())[1]


def junk(text: str) -> int:
    """How many E-junk spans `normalize` would remove."""
    return len(junk_spans(text))


def bracket_bare(text: str, valid: Set[str]) -> str:
    """`text` with each bare label of `valid` in brackets where the sentence names its source:
    "(see E1, E2)" -> "(see [E1], [E2])". Only for a caller that knows which words are labels here."""

    def one(m: re.Match[str]) -> str:
        if not (m.group("named") or m.group("says")):
            return m.group()
        return _BARE_LABEL.sub(
            lambda x: f"[{x.group()}]" if x.group() in valid else x.group(), m.group()
        )

    return _BARE.sub(one, text)


def strip(text: str) -> str:
    """`text` without any marker, in any bracket form, or marker junk."""
    return normalize(text, frozenset())
