"""linked: the other documents the evidence names (`linked-v1`; the design note
docs/SEEK_LINKED.md is the specification, and its cue list is frozen).

An OPT-IN block of the result (`want.linked = "on"`, or `/mcp?linked=on`). It finds references in
the evidence the run read ("subject to the conditions in <Title>", "see <Title>", "pursuant to
..."), looks each named document up in the run's own sources, and returns that document's text
word for word, or says that the sources do not hold it.

**What it is, and is not.** A baseline for POINTER-FOLLOWING. It surfaces a need only when a
document the run read names the document that holds it. It is not anticipation: a need implied by
the caller's situation, or by anything the text does not name, is outside it, and nothing here,
in a test or in a document may call it that.

**No model.** Nothing in this module calls a model, imports a client, or takes one (a test reads
the imports). The lookups go through `Resolver.lookup`, which never asks the router. It is a
deterministic function of the evidence units and of what the sources return for a title.

**Never changes the run.** The phase runs after the answer, on the Resolver's own tools, and adds
one block. It reads only `evidence` (the units, in the canonical order the answer numbers them),
never the question trail, the answer, the caller's context, a title, or the text of a document it
looked up: so depth is one and a cycle cannot loop.

**Resolution is exact or it is nothing.** The designator is normalised (NFKC, case-folded,
whitespace as one space, edge punctuation stripped) and compared by equality to a document id,
then to a title. No stemming, no containment, no edit distance: a wrong parse can produce a link
that resolves to nothing, never one that resolves to the wrong document.

**Volume is a property.** At most `linked_max_links` links and `linked_max_chars` characters (cue,
title and quote together); targets are ranked by cue strength, then position, before any lookup;
what is cut is counted and named (`found = shown + self_references + cut` always); a quote is a
prefix cut at a word, with `quote_cut` and a note. Operator settings, not request fields.

**Deadline.** Under `linked_min_s` left, or past the cutoff, nothing is sent: the references are
returned `not_searched` with the reason. A bug anywhere is the driver's `failed` block.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from pinq.types import Evidence, EvidenceUnit
from pinq_service.models import LinkedOut, LinkOut, TrailOut
from pinq_service.resolver import Resolver, trail_out
from pinq_service.settings import Settings

LINKED_VERSION = "linked-v1"

# The frozen `linked-v1` cue list, the lead-ins, the designator grammar's vocabulary and every
# limit: the object docs/SEEK_LINKED.md carries (a test compares them). A change is `linked-v2`.
CUES_V1: dict[str, Any] = {
    "articles": ["the", "our", "its", "their", "this", "that", "these", "those", "such", "a", "an"],
    "connectors": [
        "of",
        "and",
        "for",
        "the",
        "in",
        "on",
        "to",
        "a",
        "an",
        "at",
        "by",
        "with",
        "or",
        "de",
        "la",
        "le",
        "du",
        "des",
        "von",
        "van",
        "der",
        "den",
        "di",
        "del",
        "et",
        "y",
        "und",
        "&",
    ],
    "families": [
        {
            "compose": {
                "after": "subject to the",
                "nouns": [
                    "conditions",
                    "terms",
                    "terms and conditions",
                    "provisions",
                    "requirements",
                    "limitations",
                    "restrictions",
                    "exceptions",
                    "rules",
                    "limits",
                ],
                "preps": [
                    "in",
                    "of",
                    "set out in",
                    "set forth in",
                    "specified in",
                    "stated in",
                    "contained in",
                    "under",
                ],
            },
            "id": "subject_to",
            "phrases": ["subject to"],
            "strength": 3,
        },
        {
            "id": "except_unless",
            "phrases": [
                "except as provided in",
                "except as otherwise provided in",
                "except as set out in",
                "except as set forth in",
                "except as specified in",
                "except as stated in",
                "except as described in",
                "except as permitted by",
                "except as permitted under",
                "except as allowed by",
                "except as required by",
                "unless otherwise provided in",
                "unless otherwise specified in",
                "unless otherwise stated in",
                "unless otherwise set out in",
                "unless otherwise permitted by",
                "unless provided in",
                "unless specified in",
                "unless stated in",
                "notwithstanding the provisions of",
                "notwithstanding the terms of",
                "notwithstanding the requirements of",
            ],
            "strength": 3,
        },
        {
            "id": "supersession",
            "phrases": ["superseded by", "replaced by", "as amended by", "as supplemented by"],
            "strength": 3,
        },
        {
            "id": "accordance",
            "phrases": [
                "in accordance with",
                "in compliance with",
                "in conformity with",
                "pursuant to",
                "under the terms of",
                "under the provisions of",
                "governed by",
                "as required by",
                "as required under",
                "as mandated by",
                "as prescribed by",
                "as prescribed in",
                "as per",
            ],
            "strength": 2,
        },
        {
            "id": "described",
            "phrases": [
                "as described in",
                "as defined in",
                "as set out in",
                "as set forth in",
                "as specified in",
                "as stated in",
                "as detailed in",
                "as outlined in",
                "as documented in",
                "as provided in",
                "as listed in",
                "described in",
                "defined in",
                "set out in",
                "set forth in",
                "specified in",
                "detailed in",
                "outlined in",
                "documented in",
                "read together with",
                "read in conjunction with",
                "in conjunction with",
            ],
            "strength": 1,
        },
        {
            "id": "pointer",
            "phrases": ["see also", "see", "refer to", "please refer to", "please see", "consult"],
            "strength": 1,
        },
    ],
    "limits": {
        "candidates_shown": 5,
        "caps_title_words": 4,
        "cue_chars": 200,
        "designator_chars": 120,
        "max_cues": 100,
        "min_quote_chars": 80,
        "min_title_words": 2,
        "scan_chars": 200000,
        "search_cap": 12,
        "title_chars": 200,
        "title_words": 8,
        "unit_scan_chars": 20000,
    },
    "locators": [
        "section",
        "sec",
        "clause",
        "article",
        "paragraph",
        "para",
        "appendix",
        "annex",
        "schedule",
        "part",
        "chapter",
        "table",
        "figure",
        "page",
        "exhibit",
        "attachment",
        "item",
        "rule",
        "note",
        "step",
    ],
    "quotes": [
        ['"', '"'],
        ["“", "”"],
        ["„", "“"],
        ["‘", "’"],
        ["'", "'"],
        ["«", "»"],
        ["‹", "›"],
        ["「", "」"],
        ["『", "』"],
        ["《", "》"],
        ["〈", "〉"],
        ["`", "`"],
        ["[[", "]]"],
        ["[", "]"],
        ["<", ">"],
    ],
    "titled": ["titled", "entitled", "called", "named"],
    "version": "linked-v1",
}


def canon(o: object) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def expanded_phrases() -> list[tuple[str, int, str]]:
    """(family, strength, phrase) of every cue phrase, `subject_to`'s composed ones included:
    148 of them."""
    out: list[tuple[str, int, str]] = []
    for fam in CUES_V1["families"]:
        for phrase in fam["phrases"]:
            out.append((fam["id"], fam["strength"], phrase))
        compose = fam.get("compose")
        if compose:
            for noun in compose["nouns"]:
                for prep in compose["preps"]:
                    out.append((fam["id"], fam["strength"], f"{compose['after']} {noun} {prep}"))
    return out


CUES_SHA = hashlib.sha256(canon(CUES_V1).encode()).hexdigest()
PHRASES_SHA = hashlib.sha256(
    canon(sorted(([f, s, p] for f, s, p in expanded_phrases()), key=lambda t: t[2])).encode()
).hexdigest()
_FROZEN = (
    "2e80d7a0a3ec7a9ff08820b337c656e1165c72f5fabc8646c7959e108524eaa7",  # pragma: allowlist secret
    "15fd104a94bccc5ae04312d1cb5ba91a07dcc86cde57ec2eb07f4238f71d1afe",  # pragma: allowlist secret
)
if (CUES_SHA, PHRASES_SHA) != _FROZEN:  # pragma: no cover - an edit of the frozen list
    raise RuntimeError("the linked-v1 cue list was edited: a change is linked-v2 (SEEK_LINKED.md)")

LIMITS: dict[str, int] = CUES_V1["limits"]
_ARTICLES = frozenset(CUES_V1["articles"])
_TITLED = tuple(CUES_V1["titled"])
_LOCATORS = frozenset(CUES_V1["locators"])
_CONNECTORS = frozenset(CUES_V1["connectors"])
# openers longest first, so "[[" is tried before "["
_QUOTES = tuple(sorted((tuple(q) for q in CUES_V1["quotes"]), key=lambda q: -len(q[0])))
_OPENERS = tuple(dict.fromkeys(q[0] for q in _QUOTES if q[0] != "'"))
_END_PUNCT = ",;:.!?)"
_WINDOW = 400  # the designator is looked for in this many characters after the cue
_PHRASE: dict[str, tuple[str, int]] = {
    " ".join(p.split()).lower(): (fam, strength) for fam, strength, p in expanded_phrases()
}


def _phrase_pattern(phrase: str) -> str:
    return r"\s+".join(re.escape(w) for w in phrase.split())


_CUE_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(_phrase_pattern(p) for p in sorted(_PHRASE, key=lambda p: (-len(p), p)))
    + r")(?!\w)",
    re.IGNORECASE,
)
_LOWER_WORD = re.compile(r"([a-z]+) +")
_TITLED_CLAUSE = re.compile(r"[a-z]+ +(?:" + "|".join(_TITLED) + r")(?![A-Za-z]) *[,:]? *")
_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9]{0,9}[-_.]\d[A-Za-z0-9._-]{0,24}")
_TOKEN = re.compile(r"\S+")
# what a locator word may be followed by ("Section 4.2", "Annex B", "Table 3", "Figure A1")
_LOCATOR_ARG = re.compile(r"\d[\d.\-]*|[A-Za-z]|[A-Za-z]-?\d{1,3}")


# ------------------------------------------------------------------------------- extraction


@dataclass(frozen=True)
class Cue:
    """One reference: the cue phrase and the designator it names, in one evidence unit.
    `text` is `unit.text[span[0]:span[1]]` (the phrase through the designator, verbatim);
    `target` is the designator as written; `forms` the strings to match (two when it begins
    with a capital "The"); `unit_index` the unit's place in the canonical order."""

    family: str
    strength: int
    text: str
    span: tuple[int, int]
    target: str
    forms: tuple[str, ...]
    unit_uid: str
    doc_id: str
    corpus_id: str
    unit_index: int


@dataclass(frozen=True)
class Extraction:
    """`cues` in the canonical order (unit, then offset); `ignored` the locator-only or
    over-long designators set aside; `scanned_chars` and `truncated` (a cap stopped the scan:
    `cues` is then a lower bound)."""

    cues: tuple[Cue, ...] = ()
    ignored: int = 0
    scanned_chars: int = 0
    truncated: bool = False


@dataclass(frozen=True)
class _Designator:
    kind: Literal["ref", "ignored"]
    end: int  # offset in the text, after the designator
    target: str = ""
    forms: tuple[str, ...] = ()


def _forms(words: Sequence[str]) -> tuple[str, ...]:
    full = " ".join(words)
    if len(words) > 1 and words[0].lower() == "the" and words[0][0].isupper():
        return (full, " ".join(words[1:]))
    return (full,)


def _quoted(win: str, k: int, base: int) -> _Designator | None:
    """A quoted span at `win[k:]`, or None (no designator: a quote that is not a title)."""
    for opener, closer in _QUOTES:
        if not win.startswith(opener, k):
            continue
        start = k + len(opener)
        limit = LIMITS["designator_chars"]
        c = start
        while True:
            c = win.find(closer, c)
            if c < 0 or c - start > limit:
                return None
            # a straight apostrophe closes only before a character that is not a letter/digit
            if closer == "'" and c + 1 < len(win) and win[c + 1].isalnum():
                c += 1
                continue
            break
        span = " ".join(win[start:c].split())
        if not span or not any(ch.isalpha() for ch in span) or span[0].islower():
            return None
        if opener == "<" and not span[0].isupper():
            return None
        if any(o in span for o in _OPENERS if o != closer):
            return None
        return _Designator("ref", base + c + len(closer), span, _forms(span.split(" ")))
    return None


def _prefix(win: str) -> int:
    """The offset where the designator begins: past spaces, an optional ':', any articles, and
    optionally one lowercase word and a `titled` word ("the policy entitled")."""
    k = 0
    while k < len(win) and win[k] == " ":
        k += 1
    if k < len(win) and win[k] == ":":
        k += 1
        while k < len(win) and win[k] == " ":
            k += 1
    while (m := _LOWER_WORD.match(win, k)) and m.group(1) in _ARTICLES:
        k = m.end()
    if m := _TITLED_CLAUSE.match(win, k):
        k = m.end()
    return k


def _is_title(w: str) -> bool:
    return w[0].isupper() or w[0].isdigit()


def _run(win: str, k: int) -> list[tuple[str, int, int, bool]]:
    """The Title Case run at `win[k:]`: (word, start, end, is_title) in order, connectors only
    between two title words, ended by the first lowercase word or a word ending in `, ; : . ! ?
    )` (the word is kept, less that punctuation)."""
    words: list[tuple[str, int, int, bool]] = []
    pending: list[tuple[str, int, int, bool]] = []
    p, n = k, len(win)
    while p < n and (m := _TOKEN.match(win, p)):
        w, (s, e) = m.group(), m.span()
        if _is_title(w):
            core = w.rstrip(_END_PUNCT)
            words += pending + [(core, s, s + len(core), True)]
            pending = []
            if core != w:
                break
        elif w in _CONNECTORS and words:
            pending.append((w, s, e, False))
        else:
            break
        if e + 1 < n and win[e] == " " and win[e + 1] != " ":
            p = e + 1
        else:
            break
    return words


def _run_designator(win: str, k: int, base: int) -> _Designator | None:
    words = _run(win, k)
    if not words:
        return None
    end = words[-1][2]
    texts = [w[0] for w in words]
    from_locator = False
    if texts[0].lower() in _LOCATORS and len(texts) >= 2 and _LOCATOR_ARG.fullmatch(texts[1]):
        rest = texts[2:]
        if not rest:
            return _Designator("ignored", base + end)
        if rest[0] == "of":
            rest = rest[1:]
            if rest[:1] == ["the"]:
                rest = rest[1:]
            texts, from_locator = rest, True
    titles = [t for t in texts if t not in _CONNECTORS or _is_title(t)]
    if len(titles) < 2:
        return _Designator("ignored", base + end) if from_locator else None
    every_caps = all(t.isupper() or not any(ch.isalpha() for ch in t) for t in texts)
    most = LIMITS["caps_title_words"] if every_caps else LIMITS["title_words"]
    if len(titles) > most or end - k > LIMITS["designator_chars"]:
        return _Designator("ignored", base + end)
    return _Designator("ref", base + end, " ".join(texts), _forms(texts))


def _designator(text: str, i: int) -> _Designator | None:
    """What the cue that ends at `text[i]` names (docs/SEEK_LINKED.md, "The designator
    grammar"), or None. Offsets in the result are in `text`."""
    win = text[i : i + _WINDOW]
    k = _prefix(win)
    if k >= len(win):
        return None
    if (d := _quoted(win, k, i)) is not None:
        return d
    if any(win.startswith(o, k) for o, _ in _QUOTES):
        return None  # a quote that is not a title names nothing
    if m := _IDENT.match(win, k):
        ident = m.group().rstrip(".-")
        return _Designator("ref", i + k + len(ident), ident, (ident,))
    return _run_designator(win, k, i)


def extract(units: Sequence[EvidenceUnit]) -> Extraction:
    """Every reference in the TEXT of `units` (a set: the canonical order, duplicates one),
    cue by cue; bounded by `unit_scan_chars` per unit, `scan_chars` in all and `max_cues`."""
    cues: list[Cue] = []
    ignored = scanned = 0
    truncated = False
    for index, unit in enumerate(Evidence.of(units).units):
        room = min(LIMITS["unit_scan_chars"], LIMITS["scan_chars"] - scanned)
        if room <= 0:
            truncated = True
            break
        text = unit.text[:room]
        truncated = truncated or len(unit.text) > room
        scanned += len(text)
        pos = 0
        while m := _CUE_RE.search(text, pos):
            family, strength = _PHRASE[" ".join(m.group().lower().split())]
            d = _designator(text, m.end())
            pos = m.end() if d is None else max(m.end(), d.end)
            if d is None:
                continue
            if d.kind == "ignored" or d.end - m.start() > LIMITS["cue_chars"]:
                ignored += 1
                continue
            if len(cues) >= LIMITS["max_cues"]:
                truncated = True
                break
            cues.append(
                Cue(
                    family=family,
                    strength=strength,
                    text=text[m.start() : d.end],
                    span=(m.start(), d.end),
                    target=d.target,
                    forms=d.forms,
                    unit_uid=unit.uid,
                    doc_id=unit.doc_id,
                    corpus_id=unit.corpus_id,
                    unit_index=index,
                )
            )
        if len(cues) >= LIMITS["max_cues"] and truncated:
            break
    return Extraction(tuple(cues), ignored, scanned, truncated)


# -------------------------------------------------------------------------- targets, matching


@lru_cache(maxsize=4096)
def normal_form(s: str) -> str:
    """NFKC, case-folded, whitespace runs as one space, leading and trailing quotes and
    punctuation stripped: nothing else (no stemming, no stop words, no containment)."""
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", s).casefold())
    flat = " ".join(folded.split())

    def edge(c: str) -> bool:
        return unicodedata.category(c).startswith("P") or c in "`<>"

    i, j = 0, len(flat)
    while i < j and edge(flat[i]):
        i += 1
    while j > i and edge(flat[j - 1]):
        j -= 1
    return flat[i:j].strip()


@dataclass(frozen=True)
class Target:
    """The references to one designator (equal normal form): `cues` strongest first (then by
    position), `text` the strongest cue's spelling, `forms` every form to try (the strongest
    cue's first)."""

    key: str
    text: str
    forms: tuple[str, ...]
    cues: tuple[Cue, ...]


def _rank(c: Cue) -> tuple[int, int, int]:
    return (-c.strength, c.unit_index, c.span[0])


def group_targets(cues: Sequence[Cue]) -> list[Target]:
    """The targets in rank order: strength of the strongest cue, then its unit's place in the
    canonical order, then its offset. Rank is fixed before any lookup: no source's answer can
    change it."""
    groups: dict[str, list[Cue]] = {}
    for cue in cues:
        groups.setdefault(normal_form(cue.forms[-1]), []).append(cue)
    targets = []
    for key, group in groups.items():
        ordered = tuple(sorted(group, key=_rank))
        forms: dict[str, str] = {}
        for cue in ordered:
            for form in cue.forms:
                forms.setdefault(normal_form(form), form)
        targets.append(Target(key, ordered[0].target, tuple(forms.values()), ordered))
    return sorted(targets, key=lambda t: _rank(t.cues[0]))


MatchStatus = Literal["found", "already_read", "not_found", "ambiguous"]


@dataclass(frozen=True)
class Match:
    """What a designator is, among `pool`: `found` (a document with a unit the run has not
    read; `unit` the first such), `already_read` (every unit of the document is in the
    evidence; `unit` the first), `not_found`, or `ambiguous` (`n_documents` match: none is
    chosen; `candidates` their ids, at most `candidates_shown`, sorted)."""

    status: MatchStatus
    unit: EvidenceUnit | None = None
    key: tuple[str, str] | None = None
    candidates: tuple[str, ...] = ()
    n_documents: int = 0


def match_target(target: Target, pool: Sequence[EvidenceUnit], read: frozenset[str]) -> Match:
    """Exact resolution (docs/SEEK_LINKED.md, "Resolution"): per form (the capital-The form
    first), the units whose doc id has the form's normal form, else those whose title has it;
    the first form that matches anything decides. Matches are grouped into documents by
    (corpus_id, doc_id): none, one, or several (ambiguous)."""
    for form in target.forms:
        nf = normal_form(form)
        hits = [u for u in pool if normal_form(u.doc_id) == nf]
        if not hits:
            hits = [u for u in pool if normal_form(u.title) == nf]
        if not hits:
            continue
        docs: dict[tuple[str, str], list[EvidenceUnit]] = {}
        for u in hits:
            docs.setdefault((u.corpus_id, u.doc_id), []).append(u)
        if len(docs) > 1:
            ids = [d for _, d in docs]
            names = sorted(ids if len(set(ids)) == len(ids) else [f"{c}/{d}" for c, d in docs])
            return Match(
                "ambiguous",
                candidates=tuple(names[: LIMITS["candidates_shown"]]),
                n_documents=len(docs),
            )
        ((key, units),) = docs.items()
        unread = [u for u in units if u.uid not in read]
        if unread:
            return Match("found", unread[0], key, n_documents=1)
        return Match("already_read", units[0], key, n_documents=1)
    return Match("not_found")


def quote_of(text: str, limit: int) -> tuple[str, bool]:
    """The beginning of `text`, at most `limit` characters, cut at a word boundary when it must
    be cut (a hard cut when the first word is longer): (quote, cut). A prefix, so verbatim."""
    if len(text) <= limit:
        return text, False
    head = text[:limit]
    if text[limit].isspace():
        return head.rstrip(), True
    i = head.rfind(" ")
    return (head[:i].rstrip() if i > 0 else head), True


# ----------------------------------------------------------------------------------- the phase

DEADLINE_CAME_FIRST = "the deadline came first"
NO_SOURCE_CALL = "no source call succeeded"
NO_SEARCH_TOOL = "no source offers a search tool"


@dataclass(frozen=True)
class LinkedResult:
    """What the phase produced: the response's block, its trail slice (`Resolver.trail[n0:]`,
    kept apart from the response's `trail`) and counts, for the run's record."""

    block: LinkedOut
    trail: tuple[TrailOut, ...] = ()
    tool_calls: int = 0  # source calls this phase made (not in `usage.tool_calls`)
    lookups: int = 0
    scanned_chars: int = 0

    def record(self) -> dict[str, Any]:
        """The run store's `seek_linked`: counts, ids, statuses and the trail; no quote text
        (that is in the stored response)."""
        b = self.block
        return {
            "version": b.version,
            "cues_sha": CUES_SHA,
            "phrases_sha": PHRASES_SHA,
            "status": b.status,
            "found": b.found,
            "shown": b.shown,
            "self_references": b.self_references,
            "cut": b.cut,
            "ignored": b.ignored,
            "scan_truncated": b.scan_truncated,
            "scanned_chars": self.scanned_chars,
            "max_links": b.max_links,
            "max_chars": b.max_chars,
            "chars": b.chars,
            "note": b.note,
            "tool_calls": self.tool_calls,
            "lookups": self.lookups,
            "links": [
                {
                    "kind": ln.kind,
                    "status": ln.status,
                    "source_doc_id": ln.source_doc_id,
                    "source_evidence_id": ln.source_evidence_id,
                    "target_doc_id": ln.target_doc_id,
                    "target_evidence_id": ln.target_evidence_id,
                    **({} if ln.source_shown is None else {"source_shown": ln.source_shown}),
                }
                for ln in b.links
            ],
            "trail": [t.model_dump(mode="json") for t in self.trail],
        }


def failed(settings: Settings, why: str) -> LinkedResult:
    """The block of a phase that hit a bug: the run is unaffected (the driver's containment)."""
    block = LinkedOut(
        status="failed",
        max_links=settings.linked_max_links,
        max_chars=settings.linked_max_chars,
        note=why,
    )
    return LinkedResult(block=block)


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def run_linked(
    *,
    evidence: Sequence[EvidenceUnit],
    resolver: Resolver,
    settings: Settings,
    clock: Callable[[], float],
    search_until: float,
    search: bool = True,
    why_not: str = "",
    seen: frozenset[str] | None = None,
) -> LinkedResult:
    """The phase, after the run's answer: scan `evidence`, rank the targets, look each up (at
    most `search_cap`, in rank order, with `Resolver.lookup`: no router, no model), resolve it
    exactly, and fill the block until a cap is reached. `search` False (the driver's gate: too
    little time) returns the references as `not_searched`, `why_not` in the note; `search_until`
    is the cutoff past which a lookup sends nothing.

    The scan reads all of `evidence`. `seen` is the uids of the passages the CALLER was shown,
    which decide what is already read: None (citing, brief: the whole pack is the caller's) means
    every unit of `evidence`; the evidence format passes its digest's, so a target the run read
    and the digest cut is quoted like any unread one, and each link says whether the passage
    holding its cue was shown (`source_shown`, set only then)."""
    max_links, max_chars = settings.linked_max_links, settings.linked_max_chars
    caps = {"max_links": max_links, "max_chars": max_chars}
    units = Evidence.of(evidence).units
    if not units:
        return LinkedResult(
            LinkedOut(status="skipped_no_evidence", note="the run read no evidence", **caps)
        )
    ex = extract(units)
    targets = group_targets(ex.cues)
    n0, tools0 = resolver.trail_len, resolver.tool_calls
    read = frozenset(u.uid for u in units) if seen is None else seen
    searchable = search and resolver.n_search_tools > 0
    why = "" if searchable else (NO_SEARCH_TOOL if search else DEADLINE_CAME_FIRST)
    search_cap = LIMITS["search_cap"]
    if searchable and targets:
        resolver.extend_budget(min(len(targets), search_cap), routed=False)

    links: list[LinkOut] = []
    chars = lookups = self_refs = shortened = cut = 0
    cut_why = ""
    for i, t in enumerate(targets):
        if len(links) >= max_links:
            cut, cut_why = len(targets) - i, f"link cap {max_links}"
            break
        if searchable and lookups >= search_cap:
            cut, cut_why = len(targets) - i, f"search cap {search_cap}"
            break
        if searchable and clock() >= search_until:
            searchable, why = False, DEADLINE_CAME_FIRST
        cue, match, reason = t.cues[0], None, why
        if searchable:
            found_units = resolver.lookup(t.text, settings.linked_k)
            lookups += 1
            if any(s == "ok" for _, s in resolver.trail[-1].calls):
                match = match_target(t, [*found_units, *units], read)
            else:
                reason = DEADLINE_CAME_FIRST if clock() >= search_until else NO_SOURCE_CALL
                searchable = reason != DEADLINE_CAME_FIRST
                why = "" if searchable else reason
        status: str = "not_searched"
        unit = match.unit if match is not None else None
        if match is not None:
            status, reason = match.status, ""
            if match.status in ("found", "already_read"):
                other = next((c for c in t.cues if (c.corpus_id, c.doc_id) != match.key), None)
                if other is None:
                    self_refs += 1
                    continue
                cue = other
            elif match.status == "not_found":
                reason = (
                    "no document with that exact title or id was among the top "
                    f"{settings.linked_k} results of the sources"
                )
            else:
                reason = (
                    f"{match.n_documents} documents have that exact title or id; none is chosen"
                )
        resolved = match is not None and match.status in ("found", "already_read")
        title = unit.title[: LIMITS["title_chars"]] if resolved and unit is not None else ""
        titles_cut = resolved and unit is not None and len(unit.title) > len(title)
        fixed = len(cue.text) + len(title)
        quote, quote_cut = "", False
        if match is not None and match.status == "found" and unit is not None:
            limit = min(settings.linked_quote_chars, max_chars - chars - fixed)
            if limit < min(LIMITS["min_quote_chars"], len(unit.text)):
                cut, cut_why = len(targets) - i, f"character cap {max_chars}"
                break
            quote, quote_cut = quote_of(unit.text, limit)
        elif fixed > max_chars - chars:
            cut, cut_why = len(targets) - i, f"character cap {max_chars}"
            break
        shortened += int(quote_cut) + int(titles_cut)
        chars += fixed + len(quote)
        links.append(
            LinkOut(
                cue=cue.text,
                kind=cue.family,  # type: ignore[arg-type]
                target=t.text,
                source_evidence_id=cue.unit_uid,
                source_doc_id=cue.doc_id,
                cue_span=f"{cue.span[0]}:{cue.span[1]}",
                resolved=resolved,
                status=status,  # type: ignore[arg-type]
                reason=reason,
                target_doc_id=unit.doc_id if resolved and unit is not None else None,
                target_title=title,
                target_evidence_id=unit.uid if resolved and unit is not None else None,
                target_uri=resolver.uri_of(unit) if resolved and unit is not None else None,
                quote=quote,
                quote_cut=quote_cut,
                candidates=match.candidates if match is not None else (),
                source_shown=None if seen is None else cue.unit_uid in seen,
            )
        )

    found, shown = len(targets), len(links)
    unsearched = [ln for ln in links if ln.status == "not_searched"]
    parts: list[str] = []
    if why_not:
        parts.append(f"references were not looked up: {why_not}")
    if ex.truncated:
        parts.append("the scan stopped at its limit: there may be more references than found")
    if cut:
        parts.append(f"showing {shown} of {found} references found; {cut} not shown ({cut_why})")
    if unsearched and not why_not:
        for reason in dict.fromkeys(ln.reason for ln in unsearched):
            n = sum(ln.reason == reason for ln in unsearched)
            parts.append(f"{n} not searched ({reason})")
    if shortened:
        parts.append(
            f"{_plural(shortened, 'text', 'texts')} shortened (quote cap "
            f"{settings.linked_quote_chars}, character cap {max_chars})"
        )
    if self_refs:
        parts.append(
            f"{_plural(self_refs, 'self-reference', 'self-references')} not shown "
            "(a document that names itself is not a link)"
        )
    if ex.ignored:
        parts.append(
            f"{_plural(ex.ignored, 'reference', 'references')} to a part of a document or too "
            "long to follow not followed"
        )
    block = LinkedOut(
        status="partial" if unsearched or cut_why.startswith("search cap") else "ok",
        found=found,
        shown=shown,
        self_references=self_refs,
        cut=cut,
        ignored=ex.ignored,
        scan_truncated=ex.truncated,
        chars=chars,
        note="; ".join(parts),
        tool_calls=resolver.tool_calls - tools0,
        links=tuple(links),
        **caps,
    )
    return LinkedResult(
        block=block,
        trail=trail_out(resolver.trail[n0:]),
        tool_calls=block.tool_calls,
        lookups=lookups,
        scanned_chars=ex.scanned_chars,
    )
