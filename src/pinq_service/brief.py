"""Q&D Seek evidence brief: verbatim findings, a computed status, a labelled answer.

This module holds the pure rules (locating a quote in its source, parsing a reply, judging it,
the basis of an answer, the status) and `BriefAnswerer`, which satisfies
`pinq.protocols.Answerer`. It imports nothing from `pi_eval`.

**Locating** (`locate_in_source`). The model's quote is only used to FIND a span.
What an agent is shown is the source's own text: the span `raw[start:end]` of the item's RAW
text, widened to its enclosing source sentence(s) and capped at `BRIEF_FINDING_SHOW_CHARS`.
The match is made in a shadow of the raw text folded the way `attribution.fold_quote` folds
(NFKC, format characters dropped, casefolded, curly quotes and dashes as ASCII, whitespace
runs as one space), built per raw character with an index back to it; so the offsets are the
raw ones. An NFKC expansion ("ﬁ" -> "fi", "²" -> "2") maps to its one raw character. The
span is then CHECKED: folding `raw[start:end]` as a whole must give the quote again, else
the quote is rejected as "could not locate", never shown as the model's text.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.resources import files
from typing import Any, ClassVar

from pinq.budget import BudgetLedger
from pinq.protocols import LLM
from pinq.types import Answer, Draft, Evidence, EvidenceUnit, TaskView
from pinq_service import markers
from pinq_service.abstention import is_abstention
from pinq_service.answerer import render_items, unlabel
from pinq_service.attribution import (
    _ASCII,
    _QUOTE_ENDS,
    _WORD,
    ATTRIBUTION_VERSION,
    QUOTE_MIN_CHARS,
    VERDICT_WORDS,
    fold_quote,
    parse_label,
    split_sentences,
)
from pinq_service.citations import cap_words, count_words, is_hedged_service, opens_with_meta
from pinq_service.prompt_safety import (
    _those,
    compat_char,
    compat_map,
    fill,
    fold,
    require_placeholders,
)

BRIEF_VERSION = "seek-brief-v2"
BRIEF_MAX_TOKENS = 900
BRIEF_MAX_FINDINGS = 5
BRIEF_MAX_UNKNOWN = 3
BRIEF_UNKNOWN_CHARS = 200

BRIEF_QUOTE_MAX_CHARS = 240  # folded characters of a quote
BRIEF_FINDING_SHOW_CHARS = 400  # the widened source text shown for one finding, "…" included

# The rejection reasons of a proposed finding.
R_NO_ITEM = "names no item"
R_TOO_SHORT = "too short"
R_TOO_LONG = "too long"
R_TITLE_ONLY = "only in the title"
R_ABSENT = "not in the item's text"
R_UNLOCATED = "could not locate"
# A COPY error: the model tried to copy and did not (the repair may ask again).
COPY_ERRORS = frozenset({R_ABSENT, R_TITLE_ONLY, R_TOO_LONG, R_UNLOCATED})

_ELLIPSIS = "…"


@dataclass(frozen=True, slots=True)
class Located:
    start: int  # offsets into the item's RAW text
    end: int
    shown: str  # the enclosing source sentence(s), <= BRIEF_FINDING_SHOW_CHARS, "…" at cuts


# En and em dashes are word boundaries: fold_quote would turn them into "-", which
# continues a token; they are kept as private characters until matching (`_MATCH`).
_DASH_KEEP = str.maketrans(
    {"\u2013": "\ue000", "\u2012": "\ue000", "\u2014": "\ue001", "\u2015": "\ue001"}
)
_MATCH = str.maketrans({"\ue000": "-", "\ue001": "-"})
_HYPHEN_CHARS = "-"  # what continues a token between two alphanumerics (U+2010/2011 fold to it)
_DIGIT_SEPS = ".,^/:+"  # what continues a token between two digits


def bfold(text: str) -> str:
    """The brief mode's comparison form: `prompt_safety.compat_map` (numbers keep their
    meaning), then `attribution.fold_quote`."""
    return fold_quote(compat_map(text).translate(_DASH_KEEP))


def _core(text: str) -> str:
    """`attribution._quote_core` over `bfold`: the fold without surrounding quote marks,
    ellipses and end punctuation."""
    q = bfold(text)
    while True:
        stripped = q.strip(_QUOTE_ENDS).removeprefix("...").removesuffix("...")
        if stripped == q:
            return q
        q = stripped


def _clusters(raw: str) -> list[tuple[int, int]]:
    """(start, end) of each combining sequence of `raw`: a base character and the combining
    marks after it."""
    out: list[tuple[int, int]] = []
    for i, c in enumerate(raw):
        if out and unicodedata.category(c) in ("Mn", "Mc", "Me"):
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return out


def _is_plain(c: str) -> bool:
    """Whether `c` is one character of `bfold` wherever it stands, and no whitespace."""
    folded = c.translate(_DASH_KEEP).casefold().translate(_ASCII)
    return (
        len(folded) == 1
        and not c.isspace()
        and not unicodedata.category(c).startswith(("M", "Cf", "Cs"))
        and compat_char(c, "", "1")[0] == c == unicodedata.normalize("NFKC", c)
    )


# Stretches of words that `_shadow` takes whole, in C: plain characters with single spaces between,
# up to the last one with no combining mark after it. A quote is looked for in its passage many
# times, and a call for each character was half of the service's processor time.
_PLAIN = "".join(re.escape(c) for c in map(chr, range(0x10000)) if _is_plain(c))
_MARK = "".join(sorted(_those(lambda c: unicodedata.category(c).startswith("M"))))
_STRETCH = re.compile(f"[{_PLAIN}]+(?: [{_PLAIN}]+)*(?![{_MARK}])")


def _shadow(raw: str) -> tuple[str, list[int], list[int]]:
    """`bfold(raw)`, built per combining sequence, with the raw start and end of the sequence
    each folded character comes from (a whitespace run is one space, at the run's first
    sequence)."""
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    kind, last = "", ""
    done = 0
    spaced = True  # at the beginning, or after a space
    for m in (*_STRETCH.finditer(raw), None):
        until = m.start() if m else len(raw)
        for a, b in _clusters(raw[done:until]):
            mapped = []
            for c in raw[done + a : done + b]:
                piece, kind = compat_char(c, kind, last)
                mapped.append(piece)
                last = piece or last
            piece = fold("".join(mapped))
            for ch in piece.translate(_DASH_KEEP).casefold().translate(_ASCII):
                if ch.isspace():
                    if spaced:
                        continue
                    ch = " "
                out.append(ch)
                starts.append(done + a)
                ends.append(done + b)
                spaced = ch == " "
        if m:
            out.append(m[0].translate(_DASH_KEEP).casefold().translate(_ASCII))
            starts += range(m.start(), m.end())
            ends += range(m.start() + 1, m.end() + 1)
            kind, last, done, spaced = "", m[0][-1], m.end(), False
    return "".join(out), starts, ends


def _joins(sep: str, left: str, right: str) -> bool:
    """Does `sep` between the characters `left` and `right` continue a token?"""
    if sep in _HYPHEN_CHARS:
        return left.isalnum() and right.isalnum()
    return sep in _DIGIT_SEPS and left.isdigit() and right.isdigit()


def _find(needle: str, hay: str) -> int:
    """The first index of `needle` in `hay` at word boundaries: where the needle starts or
    ends with a letter or digit, the match is not continued by one in `hay`, nor by a
    separator inside a token: "-" between alphanumerics ("Smith-Jones"), or
    one of `_DIGIT_SEPS` between digits ("1,200", "12.5", "10^2", "12/05", "3:45"). En and em
    dashes are boundaries, but still match a hyphen in the quote."""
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


# Words after which a full stop does not end a sentence; `attribution._NO_END` knows
# initials and honorifics, these are the others a citation or a date uses.
_ABBREVIATIONS = frozenset(
    {
        "vol", "vols", "approx", "no", "nos", "pp", "p", "fig", "figs", "eq", "ca", "cf", "al",
        "inc", "ltd", "co", "corp", "e.g", "i.e", "ed", "eds", "est", "dept", "ch", "sec",
    }
)  # fmt: skip
_LAST_WORD = re.compile(r"([A-Za-z.]+)\.$")


def _sentences(raw: str) -> list[tuple[int, int]]:
    """`attribution.split_sentences`, with no break after an abbreviation of `_ABBREVIATIONS`
    and none before a sentence that begins with a lowercase letter ("et al. that ...",
    "Inc. a member ..."): a negation earlier in the sentence is never cut off."""
    merged: list[tuple[int, int]] = []
    for s, e in split_sentences(raw):
        if merged:
            ps, pe = merged[-1]
            m = _LAST_WORD.search(raw[ps:pe])
            first = next((c for c in raw[s:e] if c.isalnum()), "")
            if (m is not None and m.group(1).casefold() in _ABBREVIATIONS) or (
                first.isalpha() and first.islower()
            ):
                merged[-1] = (ps, e)
                continue
        merged.append((s, e))
    return merged


sentence_spans = _sentences  # the public name (dossier.py)

_HEAD_CHARS = 160  # how much of a long sentence's START is kept before the match window
_GAP = " … "


def _trim_head(raw: str, lo: int, stop: int) -> str:
    """raw[lo:stop], cut back to a word boundary."""
    head = raw[lo:stop]
    if stop < len(raw) and not raw[stop].isspace() and " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.strip()


def _widen(raw: str, start: int, end: int) -> str | None:
    """The enclosing sentence(s) of raw[start:end], at most BRIEF_FINDING_SHOW_CHARS,
    centred on the match with "…" at each cut; None when the match itself does not fit.
    A sentence that begins with a lowercase letter is extended back to the previous
    sentence; a cut that begins inside a sentence starts with "…"."""
    cap = BRIEF_FINDING_SHOW_CHARS
    spans = _sentences(raw)
    lo, hi = start, end
    k = next((i for i, (s, e) in enumerate(spans) if s <= start < e), None)
    if k is not None:
        while k > 0 and raw[spans[k][0] : spans[k][1]].lstrip()[:1].islower():
            k -= 1  # a fragment: its sentence starts earlier
        lo = spans[k][0]
    hi = next((e for s, e in spans if s < end <= e), max(hi, end))
    if hi - lo <= cap:
        return raw[lo:hi].strip()
    match_len = end - start
    if match_len > cap - 2:
        return None
    room = cap - 2 - match_len  # keeps space for a "…" at each cut
    left = min(room // 2, start - lo)
    right = min(room - left, hi - end)
    left = min(room - right, start - lo)
    a, b = start - left, end + right
    if end - lo <= cap - 2:
        a, b = lo, max(end, min(hi, lo + cap - 1))  # the sentence start and the match both fit
    elif start - lo > _HEAD_CHARS:
        head = _trim_head(raw, lo, min(lo + _HEAD_CHARS, start))
        room = cap - len(head) - len(_GAP) - 1 - match_len
        floor = lo + len(head)
        if room >= 0 and floor < start:
            left = min(room // 2, start - floor)
            right = min(room - left, hi - end)
            left = min(room - right, start - floor)
            a, b = start - left, end + right
            while a < start and a > floor and not raw[a - 1].isspace():
                a += 1
            while b > end and b < hi and not raw[b].isspace():
                b -= 1
            return head + _GAP + raw[a:b].strip() + (_ELLIPSIS if b < hi else "")
    # trim to word boundaries, never into the match
    while a < start and a > lo and not raw[a - 1].isspace():
        a += 1
    while b > end and b < hi and not raw[b].isspace():
        b -= 1
    text = raw[a:b].strip()
    return (_ELLIPSIS if a > lo else "") + text + (_ELLIPSIS if b < hi else "")


def find_span(quote: str, raw_text: str) -> tuple[int, int] | None:
    """The offsets in `raw_text` of the text `quote` copies (compared as `locate_in_source`
    does, without its length limits and without widening), or None."""
    q = _core(quote)
    if not q:
        return None
    shadow, starts, ends = _shadow(raw_text)
    at = _find(q, shadow)
    if at < 0:
        return None
    start, end = starts[at], ends[at + len(q) - 1]
    if _core(raw_text[start:end]).translate(_MATCH) != q.translate(_MATCH):
        return None
    return start, end


def locate_in_source(quote: str, raw_text: str, title: str) -> Located | str:
    """Locate `quote` in the item's text: a `Located`, or the rejection reason
    (`R_TOO_SHORT`, `R_TOO_LONG`, `R_TITLE_ONLY`, `R_ABSENT`, `R_UNLOCATED`)."""
    q = _core(quote)
    if len(q) < QUOTE_MIN_CHARS:
        return R_TOO_SHORT
    if len(q) > BRIEF_QUOTE_MAX_CHARS:
        return R_TOO_LONG
    shadow, starts, ends = _shadow(raw_text)
    at = _find(q, shadow)
    if at < 0:
        return R_TITLE_ONLY if _find(q, bfold(title)) >= 0 else R_ABSENT
    start = starts[at]
    end = ends[at + len(q) - 1]
    # the offsets are only trusted when the span folds back to the quote as a whole
    if _core(raw_text[start:end]).translate(_MATCH) != q.translate(_MATCH):
        return R_UNLOCATED
    shown = _widen(raw_text, start, end)
    if shown is None:
        return R_UNLOCATED
    return Located(start, end, shown)


# ----------------------------------------------------------------- parsing

_MAX_REPLY_CHARS = 20000
_DECODER = json.JSONDecoder()
_KEYS = ("answer", "findings", "unknown")
_NULL_LIKE = frozenset({"null", "none", "n/a", "unknown", "unclear", "uncertain", ""})
_EDGE_PUNCT = re.compile(r"^\W+|\W+$")


@dataclass(frozen=True, slots=True)
class ParsedReply:
    answer: str | None
    findings: tuple[tuple[object, object], ...]  # (item, quote) as the model wrote them
    unknown: tuple[str, ...]
    truncated: bool
    problems: tuple[str, ...]


def _flat(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


def _objects(text: str) -> list[dict[str, Any]]:
    """Every JSON object in `text` that is not inside an earlier one, in order."""
    out, i = [], 0
    while (j := text.find("{", i)) >= 0:
        try:
            obj, end = _DECODER.raw_decode(text, j)
        except (ValueError, RecursionError):
            i = j + 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        i = end
    return out


reply_objects = _objects  # the public name (dossier.py)


def parse_reply(text: str) -> ParsedReply | None:
    """The reply as a `ParsedReply`, or None when it does not parse."""
    text = text[:_MAX_REPLY_CHARS]
    whole = next((o for o in _objects(text) if any(k in o for k in _KEYS)), None)
    if whole is None:
        # a reply cut at the token limit: every COMPLETE finding object is salvaged
        saved = tuple(
            (o["item"], o["quote"]) for o in _objects(text) if "item" in o and "quote" in o
        )
        if not saved:
            return None
        return ParsedReply(None, saved, (), True, ())
    findings, unknown = whole.get("findings") or [], whole.get("unknown") or []  # null: absent
    if not isinstance(findings, list) or not isinstance(unknown, list):
        return None
    problems: list[str] = []
    answer: str | None
    raw = whole.get("answer")
    if raw is None:
        answer = None
    elif isinstance(raw, str):
        core = _EDGE_PUNCT.sub("", raw.strip()).casefold()  # "N/A." is "n/a"
        null = core in _NULL_LIKE or re.search(r"\w", raw) is None  # "?", "…", "-": no word
        answer = None if null else raw.strip()
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        answer = str(raw) if math.isfinite(raw) else None
    else:
        answer = None
        problems.append(f"answer is a {type(raw).__name__}, not a string")
    pairs = tuple(
        (f.get("item"), f.get("quote")) if isinstance(f, dict) else (f, None) for f in findings
    )
    asks = tuple(
        u for u in (_flat(x, BRIEF_UNKNOWN_CHARS) for x in unknown if isinstance(x, str)) if u
    )
    return ParsedReply(answer, pairs, asks, False, tuple(problems))


# ----------------------------------------------------------------- judging


@dataclass(frozen=True, slots=True)
class Finding:
    label: str
    uid: str
    start: int
    end: int
    shown: str


@dataclass(frozen=True, slots=True)
class Judged:
    answer: str | None
    basis: str | None  # "stated" | "inferred" | None
    answer_dropped: str  # none | abstention | hedge | unsupported
    findings: tuple[Finding, ...]
    rejected: tuple[tuple[str, str], ...]  # (label as written, reason)
    n_proposed: int
    n_duplicate: int
    unknown: tuple[str, ...]
    warnings: tuple[str, ...]
    answer_cut: bool = False  # the word cap shortened the answer


def _label_text(item: object) -> str:
    return _flat(item, 20) if isinstance(item, str) else _flat(repr(item), 20)


def _verify(
    parsed: ParsedReply, units: Sequence[EvidenceUnit]
) -> tuple[list[Finding], list[tuple[str, str]], int, list[str]]:
    found: list[Finding] = []
    rejected: list[tuple[str, str]] = []
    spans: set[tuple[int, int, int]] = set()
    duplicates, overflow = 0, 0
    for item, quote in parsed.findings:
        n = parse_label(item)
        if n is None or n > len(units):
            rejected.append((_label_text(item), R_NO_ITEM))
            continue
        label, unit = f"E{n}", units[n - 1]
        got = locate_in_source(quote if isinstance(quote, str) else "", unit.text, unit.title)
        if isinstance(got, str):
            rejected.append((label, got))
        elif (n, got.start, got.end) in spans:
            duplicates += 1
        elif len(found) >= BRIEF_MAX_FINDINGS:
            overflow += 1
        else:
            spans.add((n, got.start, got.end))
            found.append(Finding(label, unit.uid, got.start, got.end, got.shown))
    notes = (
        [f"{overflow} verified finding(s) beyond the first {BRIEF_MAX_FINDINGS} were dropped"]
        if overflow
        else []
    )
    return found, rejected, duplicates, notes


# What a brief answer must not say about its own evidence, beyond `citations.is_hedged_service`
# and `opens_with_meta`. Applied case-insensitively, on text with ’ read as '.
BRIEF_HEDGE_VERSION = "brief-hedge-v4"  # in `brief_policy`: a change moves run identity
# Always a hedge or a statement about the evidence:
BRIEF_HEDGE_PATTERNS: tuple[str, ...] = (
    r"\b(?:don't know|do not know|no idea|hard to say|cannot say|can't say|not sure)\b",
    r"\b(?:the\s+)?(?:sources?|evidence|snippets?|passages?|E\d+)\s+"
    r"(?:indicates?|suggests?|says?|shows?|states?|don't|do not)\b",
    r"^\W*(?:per|according\s+to)\s+E\d+\b",
    r"\b(?:item\s+)?E\d+\s+(?:names|lists|mentions|says|states|shows|gives|indicates)\b",
    r"\bin\s+E\d+\s*,",
)
# Uncertainty words: hedges even after a verdict ("Yes, probably."), but not in a title
BRIEF_HEDGE_UNCERTAIN: tuple[str, ...] = (
    r"\b(?:probably|likely|possibly|perhaps|uncertain|unsure|not certain|cannot be certain|"
    r"it seems)\b",
)
# Modal markers: a hedge, except after a leading Yes/No, where the verdict commits
BRIEF_HEDGE_MODAL: tuple[str, ...] = (r"\b(?:may be|might be|could be|appears to|not clear)\b",)
# An answer that opens by saying it does not know (not for a title: "Unknown Pleasures")
BRIEF_HEDGE_OPENING: tuple[str, ...] = (r"^\W*(?:unknown|unclear|uncertain)\b",)
# A name-shaped answer with a wh-word or "whether" is a question left open, not a title
_WH = r"\b(?:who|what|when|where|which|why|how|whether)\b"
BRIEF_NAME_MAX_WORDS = 6  # a NAME-SHAPED answer: at most this many words, ...


def _name_shaped(text: str) -> bool:
    """A title or a name: at most `BRIEF_NAME_MAX_WORDS` words, no sentence punctuation inside,
    every word of 4 or more letters capitalised ("Unknown Pleasures", "It Might Be You")."""
    words = text.split()
    body = text.strip().rstrip(".!?")
    if not words or len(words) > BRIEF_NAME_MAX_WORDS or re.search(r"[.,;:!?]", body):
        return False
    return all(w[:1].isupper() for w in words if sum(c.isalpha() for c in w) >= 4)


def _search(patterns: Sequence[str], text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def _hedged(clean: str) -> bool:
    """Is this answer a hedge or a statement about the evidence?"""
    text = clean.replace("\u2019", "'")
    if _search(BRIEF_HEDGE_PATTERNS, text):
        return True
    uncertain = _search(BRIEF_HEDGE_UNCERTAIN, text) or _search(BRIEF_HEDGE_OPENING, text)
    if uncertain and _name_shaped(clean) and not re.search(_WH, text, re.IGNORECASE):
        return False  # a title keeps its words: "Perhaps Love", "The Likely Lads"
    if uncertain:
        return True
    if _name_shaped(clean):
        return False
    first = _WORD.search(clean)
    verdict = first is not None and first.group().casefold() in ("yes", "no")
    return not verdict and _search(BRIEF_HEDGE_MODAL, text)


def _answer_pipeline(
    answer: str | None, n_verified: int, max_words: int, warnings: list[str]
) -> tuple[str | None, str, str | None]:
    """(answer, why it was dropped, the UNCAPPED answer).
    The answer is a committed statement about the world or nothing: any abstention sentence,
    hedge, or statement about the evidence makes it null (why "hedge"); no verified finding
    makes it null (why "unsupported"); only then is it cut to `max_words`."""
    if answer is None:
        return None, "none", None
    clean = markers.strip(answer)
    if clean != answer.strip():
        warnings.append("citation markers were removed from the answer")
    sentences = [clean[s:e] for s, e in split_sentences(clean)]
    if (
        not clean
        or any(is_abstention(x) for x in sentences)
        or is_hedged_service(clean)
        or opens_with_meta(clean)
        or _hedged(clean)
    ):
        return None, "hedge", None
    if n_verified == 0:
        return None, "unsupported", None
    return cap_words(clean, max_words), "none", clean


def contains_answer(answer: str, shown: str) -> bool:
    """Does `shown` (a finding's source text) contain `answer` word for word, folded, at word
    boundaries? The test behind the "stated" basis; the renderer names the finding with it."""
    core = _core(answer)
    return bool(core) and _find(core, bfold(shown)) >= 0


def basis_of(answer: str, findings: Sequence[Finding]) -> str:
    """ "stated" iff the answer does not open with a verdict word and its folded form occurs
    at word boundaries inside the SHOWN text of ONE verified finding; else "inferred"."""
    first = _WORD.search(answer)
    if first is None or first.group().casefold().replace("\u2019", "'") in VERDICT_WORDS:
        return "inferred"
    if any(contains_answer(answer, f.shown) for f in findings):
        return "stated"
    return "inferred"


def judge(parsed: ParsedReply, units: Sequence[EvidenceUnit], max_words: int) -> Judged:
    """A parsed reply's whole pipeline result: verified findings, the answer (or why it was
    dropped), its basis. Pure."""
    found, rejected, duplicates, notes = _verify(parsed, units)
    warnings = list(notes)
    if parsed.truncated:
        warnings.append("the reply was cut at the token limit; complete findings were salvaged")
    warnings += [f"parse problem: {p}" for p in parsed.problems]
    answer, dropped, full = _answer_pipeline(parsed.answer, len(found), max_words, warnings)
    cut = answer is not None and full is not None and answer != full.strip()
    return Judged(
        answer=answer,
        # on the UNCAPPED answer; a cut answer is never "stated"
        basis=(
            None if answer is None or full is None else "inferred" if cut else basis_of(full, found)
        ),
        answer_cut=cut,
        answer_dropped=dropped,
        findings=tuple(found),
        rejected=tuple(rejected),
        n_proposed=len(parsed.findings),
        n_duplicate=duplicates,
        unknown=parsed.unknown[:BRIEF_MAX_UNKNOWN],
        warnings=tuple(warnings),
    )


# ----------------------------------------------------------------- status, rank, identity

ANSWERED, PARTIAL, EVIDENCE_ONLY, NOT_FOUND = "answered", "partial", "evidence_only", "not_found"


def status_of(n_verified: int, answer: str | None, n_gathered: int) -> str:
    """The status table: exactly one row holds."""
    if answer is not None:
        return ANSWERED
    if n_verified >= 1:
        return PARTIAL
    if n_gathered >= 1:
        return EVIDENCE_ONLY
    return NOT_FOUND


def rank(j: Judged) -> tuple[int, int]:
    """(status rank answered > partial > evidence_only, verified findings): which reply wins."""
    status = status_of(len(j.findings), j.answer, 1)
    return {ANSWERED: 2, PARTIAL: 1}.get(status, 0), len(j.findings)


# The rule tables a brief's behaviour depends on ("module:attribute"): their digest is in the
# run identity, so a change to any of them moves it even when the version is not bumped.
RULE_TABLES: tuple[str, ...] = (
    "pinq_service.brief:_ABBREVIATIONS",
    "pinq_service.brief:_DASH_KEEP",
    "pinq_service.brief:_HYPHEN_CHARS",
    "pinq_service.brief:_DIGIT_SEPS",
    "pinq_service.brief:_NULL_LIKE",
    "pinq_service.brief:BRIEF_HEDGE_PATTERNS",
    "pinq_service.brief:BRIEF_HEDGE_UNCERTAIN",
    "pinq_service.brief:BRIEF_HEDGE_MODAL",
    "pinq_service.brief:BRIEF_HEDGE_OPENING",
    "pinq_service.prompt_safety:_KIND_MARK",
)


def rule_tables_digest() -> str:
    """sha256 of the `RULE_TABLES`, read when called."""
    import importlib

    parts = []
    for name in RULE_TABLES:
        module, attr = name.split(":")
        value = getattr(importlib.import_module(module), attr)
        if isinstance(value, (set, frozenset)):
            value = sorted(value, key=repr)
        elif isinstance(value, dict):
            value = sorted(value.items(), key=repr)
        parts.append(f"{name}={value!r}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def brief_policy(
    json_mode: bool,
    repair: bool,
    *,
    repair_min_s: float,
    answer_grace_s: float,
    answer_rule: str = "strict",
) -> dict[str, object]:
    """Every field of run identity the brief mode adds, besides the two prompt
    hashes. The answer rule (`ANSWER_RULES`) is named only when it is not "strict", so a
    strict run's identity is what it was before the rule could be chosen."""
    policy: dict[str, object] = {
        "version": BRIEF_VERSION,
        "json_mode": json_mode,
        "max_tokens": BRIEF_MAX_TOKENS,
        "quote_min_chars": QUOTE_MIN_CHARS,
        "quote_max_chars": BRIEF_QUOTE_MAX_CHARS,
        "max_findings": BRIEF_MAX_FINDINGS,
        "finding_show_chars": BRIEF_FINDING_SHOW_CHARS,
        "max_unknown": BRIEF_MAX_UNKNOWN,
        "unknown_chars": BRIEF_UNKNOWN_CHARS,
        "repair": repair,
        # the abstention rule (abstention.py) was introduced and is versioned with this
        "abstention_rule": ATTRIBUTION_VERSION,
        # what decides whether the repair runs at all
        "answer_repair_min_s": repair_min_s,
        "answer_grace_s": answer_grace_s,
        "hedge_patterns": BRIEF_HEDGE_VERSION,
        "rule_tables": rule_tables_digest(),
    }
    if answer_rule != "strict":
        policy["answer_rule"] = answer_rule
    return policy


# ----------------------------------------------------------------- the answerer

ROLE = "answerer"
REPAIR_ROLE = "answerer_repair"  # the repair call is its own actor: its cuts, tokens and latency
JSON_OBJECT: Mapping[str, str] = {"type": "json_object"}
_FIELDS = frozenset(
    {
        "question",
        "context",
        "evidence",
        "nonce",
        "max_words",
        "max_findings",
        "max_unknown",
        "min_chars",
        "max_chars",
    }
)
_REPAIR_FIELDS = frozenset({"problems", "min_chars", "max_chars"})


def _template(file: str, fields: frozenset[str]) -> tuple[str, str]:
    raw = (files("pinq_service") / "prompts" / file).read_bytes()
    text = raw.decode("utf-8")
    require_placeholders(text, fields, file)
    return text, hashlib.sha256(raw).hexdigest()


TEMPLATE, TEMPLATE_SHA = _template("answer_brief.txt", _FIELDS)
REPAIR_TEMPLATE, REPAIR_SHA = _template("answer_brief_repair.txt", _REPAIR_FIELDS)
BEST_TEMPLATE, BEST_TEMPLATE_SHA = _template("answer_brief_best.txt", _FIELDS)
BEST_REPAIR_TEMPLATE, BEST_REPAIR_SHA = _template("answer_brief_repair_best.txt", _REPAIR_FIELDS)

# The answer rule (Settings.brief_answer_rule) -> the prompt pair the answerer renders:
# (template, its sha, repair template, its sha). The pairs differ only in the rule. strict
# (TEMPLATE, REPAIR_TEMPLATE): "answer" is null unless the evidence supports an answer (the
# original rule of the brief mode). best: the best answer whenever any evidence item bears on the task,
# null only when none does. The pair's shas are the run's prompt hashes, under the same keys.
ANSWER_RULES: Mapping[str, tuple[str, str, str, str]] = {
    "strict": (TEMPLATE, TEMPLATE_SHA, REPAIR_TEMPLATE, REPAIR_SHA),
    "best": (BEST_TEMPLATE, BEST_TEMPLATE_SHA, BEST_REPAIR_TEMPLATE, BEST_REPAIR_SHA),
}

# repair outcomes and which reply was chosen
REPAIR_NOT_NEEDED, REPAIR_SENT = "not_needed", "sent"
REPAIR_NO_TIME, REPAIR_FAILED = "skipped_no_time", "failed"


@dataclass(frozen=True, slots=True)
class BriefResult:
    status: str
    answer: str | None
    basis: str | None
    findings: tuple[Finding, ...]
    unknown: tuple[str, ...]
    rejected: tuple[tuple[str, str], ...]
    n_gathered: int
    n_proposed: int
    n_verified: int
    n_rejected: int
    n_duplicate: int
    answer_dropped: str  # none | abstention | hedge | unsupported
    repair: str  # not_needed | sent | skipped_no_time | failed
    chosen: str  # first | repair
    truncated_reply: bool  # the CHOSEN reply was cut at the token limit
    warnings: tuple[str, ...]
    answer_cut: bool = False  # the word cap shortened the answer


def _unparsed(warn: str) -> Judged:
    return Judged(None, None, "none", (), (), 0, 0, (), (warn,))


class BriefAnswerer:
    """An Answerer that returns verbatim findings and a labelled answer (module docstring).

    `answer()` makes at most one call on `llm` and at most one repair call on `repair_llm`
    (a DeadlineLLM on its own `RunHealth`, so a cut repair never marks the run cut). No
    evidence, no call. `last` is the `BriefResult` of the most recent answer."""

    llm_role: ClassVar[str] = ROLE

    def __init__(
        self,
        llm: LLM,
        *,
        repair_llm: LLM,
        max_words: int,
        unit_chars: int,
        nonce_secret: str | bytes,
        json_mode: bool = False,
        time_left: Callable[[], float | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        repair_min_s: float = 0.0,
        repair: bool = True,
        answer_rule: str = "strict",
    ) -> None:
        if max_words < 1 or unit_chars < 1:
            raise ValueError("max_words and unit_chars must be positive")
        key = nonce_secret.encode() if isinstance(nonce_secret, str) else nonce_secret
        if not key:
            raise ValueError("nonce_secret must not be empty")
        if answer_rule not in ANSWER_RULES:
            raise ValueError(
                f"answer_rule must be one of {', '.join(ANSWER_RULES)}, not {answer_rule!r}"
            )
        self.answer_rule = answer_rule
        self._template, self._sha, self._repair_template, self._repair_sha = ANSWER_RULES[
            answer_rule
        ]
        self._llm = llm
        self._repair_llm = repair_llm
        self._max_words = max_words
        self._unit_chars = unit_chars
        self._key = key
        self.json_mode = json_mode
        self._time_left = time_left
        self._clock = clock
        self._repair_min_s = max(repair_min_s, 0.0)
        self._repair_on = repair
        self.nonce = ""
        self.last: BriefResult | None = None

    @property
    def prompt_hash(self) -> str:
        return self._sha

    @property
    def prompt_hashes(self) -> dict[str, str]:
        """The answer rule's pair (`ANSWER_RULES`), under the same keys for every rule."""
        return {"seek_answer_brief": self._sha, "seek_answer_brief_repair": self._repair_sha}

    def nonce_for(self, view: TaskView, ev: Evidence) -> str:
        """The citing answerer's nonce, byte for byte (`answerer.NONCE_SCHEME`)."""
        msg = f"{view.question}\x00{ev.subset_hash}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()[:16]

    # ----------------------------------------------------------------- prompt and calls

    def _render(self, view: TaskView, ev: Evidence) -> str:
        labels = [f"E{i}" for i in range(1, len(ev.units) + 1)]
        values = {
            "question": unlabel(view.question),
            "context": unlabel(view.instructions) or "(none)",
            "evidence": render_items(labels, ev.units, self.nonce, self._unit_chars, compat=True),
            "nonce": self.nonce,
            "max_words": str(self._max_words),
            "max_findings": str(BRIEF_MAX_FINDINGS),
            "max_unknown": str(BRIEF_MAX_UNKNOWN),
            "min_chars": str(QUOTE_MIN_CHARS),
            "max_chars": str(BRIEF_QUOTE_MAX_CHARS),
        }
        return fill(self._template, values)

    def _call(self, llm: LLM, messages: list[dict[str, str]], seed: int, role: str = ROLE) -> str:
        kw: dict[str, Any] = {"response_format": dict(JSON_OBJECT)} if self.json_mode else {}
        text, _ = llm.complete(
            role=role,
            messages=messages,
            seed=seed,
            max_tokens=BRIEF_MAX_TOKENS,
            actor=role,
            **kw,
        )
        return text

    def _no_time(self, first_call_s: float) -> str:
        """Why the repair may not start ("" when it may): it needs at least as long as the
        first call took, and `repair_min_s`."""
        left = self._time_left() if self._time_left is not None else None
        if left is None:
            return ""
        need = max(first_call_s, self._repair_min_s)
        if left >= need:
            return ""
        return f"no time for the repair call ({max(left, 0.0):.1f} s left, it needs {need:.1f} s)"

    def _repair_request(self, parsed: ParsedReply | None, judged: Judged | None) -> str:
        if parsed is None or judged is None:
            problems = (
                "- the reply was not one JSON object with the keys answer, findings and unknown"
            )
        else:
            problems = "\n".join(f"- {label}: {why}" for label, why in judged.rejected)
        return fill(
            self._repair_template,
            {
                "problems": problems,
                "min_chars": str(QUOTE_MIN_CHARS),
                "max_chars": str(BRIEF_QUOTE_MAX_CHARS),
            },
        )

    @staticmethod
    def _needs_repair(parsed: ParsedReply | None, judged: Judged | None) -> bool:
        """The reply does not parse, or nothing verified and at least one finding
        was rejected for a COPY error; never for an abstention or a hedge (the answer was
        dropped for what it says, not for how it was copied), nor when a finding verified."""
        if parsed is None or judged is None:
            return True
        if judged.findings or judged.answer_dropped == "hedge":
            return False
        return any(why in COPY_ERRORS for _, why in judged.rejected)

    # ----------------------------------------------------------------- Answerer

    def answer(
        self,
        view: TaskView,
        ev: Evidence,
        draft: Draft | None,
        *,
        seed: int,
        ledger: BudgetLedger,
    ) -> Answer:
        n = len(ev.units)
        self.nonce = self.nonce_for(view, ev)
        if n == 0:
            self._record(
                Judged(None, None, "none", (), (), 0, 0, (), ()),
                0,
                REPAIR_NOT_NEEDED,
                "first",
                False,
            )
            return self._answer(ev, ())
        messages = [{"role": "user", "content": self._render(view, ev)}]
        t0 = self._clock()
        reply = self._call(self._llm, messages, seed)  # a failure here is the caller's
        first_call_s = self._clock() - t0
        parsed = parse_reply(reply)
        first = judge(parsed, ev.units, self._max_words) if parsed is not None else None
        chosen, repair, warnings = first, REPAIR_NOT_NEEDED, []
        which, chosen_parsed = "first", parsed
        if self._repair_on and self._needs_repair(parsed, first):
            if no_time := self._no_time(first_call_s):
                repair = REPAIR_NO_TIME
                warnings.append(f"repair skipped: {no_time}")
            else:
                repair = REPAIR_SENT
                again = messages + [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": self._repair_request(parsed, first)},
                ]
                try:
                    reply2 = self._call(self._repair_llm, again, seed, REPAIR_ROLE)
                except Exception as e:  # failed or cut: the first reply stands
                    repair = REPAIR_FAILED
                    warnings.append(
                        f"the repair call failed ({type(e).__name__}); first reply kept"
                    )
                else:
                    parsed2 = parse_reply(reply2)
                    second = judge(parsed2, ev.units, self._max_words) if parsed2 else None
                    if second is None:
                        warnings.append("the repair reply did not parse; first reply kept")
                    elif first is None or rank(second) > rank(first):
                        chosen, which, chosen_parsed = second, "repair", parsed2
        if chosen is None:
            chosen = _unparsed("the reply did not parse")
        chosen = replace(chosen, warnings=(*chosen.warnings, *warnings))
        self._record(chosen, n, repair, which, bool(chosen_parsed and chosen_parsed.truncated))
        return self._answer(ev, chosen.findings, chosen.answer)

    def _answer(self, ev: Evidence, findings: Sequence[Finding], text: str | None = None) -> Answer:
        uids = tuple(dict.fromkeys(f.uid for f in findings))
        return Answer(
            text=text or "",
            evidence_hash=ev.subset_hash,
            cited_unit_ids=uids,
            n_words=count_words(text or ""),
            stop_reason="policy_stop",
        )

    def _record(
        self, j: Judged, n_gathered: int, repair: str, chosen: str, truncated: bool
    ) -> None:
        self.last = BriefResult(
            status=status_of(len(j.findings), j.answer, n_gathered),
            answer=j.answer,
            basis=j.basis,
            findings=j.findings,
            unknown=j.unknown,
            rejected=j.rejected,
            n_gathered=n_gathered,
            n_proposed=j.n_proposed,
            n_verified=len(j.findings),
            n_rejected=len(j.rejected),
            n_duplicate=j.n_duplicate,
            answer_dropped=j.answer_dropped,
            repair=repair,
            chosen=chosen,
            truncated_reply=truncated,
            warnings=j.warnings,
            answer_cut=j.answer_cut,
        )
