"""Citation validation, the answer's word cap, and hedge detection.

**Citations.** Every cited id in a response must be in its evidence list.
 `finalize` keeps the Answer's cited unit ids that are in the evidence, in
order and without duplicates, and returns a warning naming any it dropped. With the default
`answerer.CitingAnswerer` those ids come from the answer's per-claim `[E#]` markers. The
paper's frozen Answerer (`answerer_mode = "frozen"`) writes no markup and its
`cited_unit_ids` are every unit it was shown: there a citation means "this unit was in the
evidence the answer was written from", not "this sentence rests on this unit".

**Word cap.** The text is cut after `max_words` words, at a word boundary, with the layout
before the cut kept (a list stays a list). Words are whitespace tokens, as the frozen
Answerer counts them, except that a token made only of `[E#]` citation markers (and
punctuation) is not a word.

**Hedging.** `HEDGE_PATTERNS` is a copy of the phrase list behind
`pi_eval.metrics.quality.is_hedged`, the paper's hedge metric; `is_hedged` is that metric.
`is_hedged_service` adds `SERVICE_HEDGE_PATTERNS` (the citing answerer's "the evidence does
not settle it ... what is missing" wording and variants, each tied to the evidence or the
information) and is what a response's `hedged` reports. `pinq_service` may not import
`pi_eval` (import contract), so the list is copied, and `tests/seek/test_citations.py`
asserts the compiled pattern is identical to the paper's.

**Meta openings.** `opens_with_meta` says whether an answer OPENS with text about the
evidence instead of the answer ("The evidence ...", "Based on the evidence, ...",
"According to the sources, ..."). The citing answerer is told never to (measured:
204 of its 400 StrategyQA answers opened "The evidence ..." and hedged where the frozen
answerer said yes or no). The prompt allows one opening about the evidence: the hedge. So
the measure is `meta_opening_unhedged` (a meta opening that is not a hedge,
`seek_meta_opening_unhedged_total`); the raw count stays `seek_meta_opening_total`. Both are
read on the finalized answer text. A descriptive signal, not a quality score: it is never
used to rewrite an answer.
"""

from __future__ import annotations

import re
from collections.abc import Set

from pinq.types import Answer
from pinq_service.markers import MARKER, UNSUPPORTED  # [E#], and the attributed disclosure

HEDGE_PATTERNS: tuple[str, ...] = (
    r"does\s+not\s+(?:specify|state|say|indicate|mention|provide|confirm|support|name|give)",
    r"do\s+not\s+(?:specify|state|say|indicate|mention|provide|confirm|support|name|give)",
    r"no\s+(?:evidence|information|mention|indication|details?)\b",
    r"provides?\s+no\s+information",
    r"cannot\s+be\s+determined|cannot\s+determine|can\s*not\s+be\s+determined",
    r"cannot\s+(?:answer|conclude)",
    r"is\s+unclear|it\s+is\s+unclear|unclear\s+from",
    r"not\s+(?:specified|stated|given|available|mentioned|provided)",
    r"insufficient\s+(?:evidence|information)|is\s+insufficient",
    r"not\s+possible\s+to\s+(?:determine|answer)",
)
_HEDGE = re.compile(r"\b(?:" + "|".join(HEDGE_PATTERNS) + r")\b", re.IGNORECASE)
# The service's own additions, kept apart so HEDGE_PATTERNS stays the paper's list exactly.
# Every one names the evidence or the information, so a factual sentence that merely uses
# "lack", "missing" or "cannot tell" ("the tank is missing a cap") is not a hedge. They cover
# the wording the citing answerer is asked to use ("the evidence does not settle it", "what
# is missing") and its close variants.
SERVICE_HEDGE_PATTERNS: tuple[str, ...] = (
    r"evidence\s+(?:does|do)\s+not\s+settle",
    r"evidence\s+(?:lacks|does\s+not\s+(?:contain|include|state|say))",
    r"(?:what|which\s+information|the\s+information)\s+(?:is|are)\s+missing",
    r"not\s+enough\s+(?:evidence|information)",
    r"cannot\s+(?:be\s+)?determined?\s+from\s+the\s+(?:evidence|information)",
    r"not\s+stated\s+in\s+the\s+(?:evidence|information)",
)
_SERVICE_HEDGE = re.compile(r"\b(?:" + "|".join(SERVICE_HEDGE_PATTERNS) + r")\b", re.IGNORECASE)
# What an answer opens with when it talks about its material instead of answering.
_MATERIAL = r"(?:evidence|sources?|documents?|passages?|paragraphs?|items?|information|context)"
_QUALIFIER = r"(?:provided|available|retrieved|given|supplied|numbered|cited|listed|above)"
_POST_QUALIFIER = r"(?:provided|available|retrieved|supplied|above|listed|cited|shown)"
# "the evidence", "the provided evidence", "the retrieved documents", "the sources above":
# the evidence by name, or other material WITH a qualifier saying it is the material given.
# Bare "the documents" is content ("the documents of the council"), never meta here.
_META_NP = (
    rf"the\s+(?:{_QUALIFIER}\s+)?evidence\b"
    rf"|the\s+{_QUALIFIER}\s+{_MATERIAL}\b"
    rf"|the\s+{_MATERIAL}\s+{_POST_QUALIFIER}\b"
)
_META_OPENING = re.compile(
    rf"(?:{_META_NP}"
    # "According to the sources", "Based on the evidence": with the article, the material
    # needs no qualifier ("Based on documents from 1920" is content)
    rf"|(?:based\s+(?:on|upon)|according\s+to)\s+the\s+(?:{_QUALIFIER}\s+)?{_MATERIAL}\b"
    # "From the evidence", "Given the provided passages", "Per the sources above" (never
    # "From documents found in the tomb" or "From the documents found in the tomb")
    rf"|(?:from|given|per|judging\s+(?:by|from))\s+(?:{_META_NP})"
    r")",
    re.IGNORECASE,
)
_LEADING_MARKUP = re.compile(r"^[\s*_#>\-\"'`]+")
_WORD = re.compile(r"\S+")
_MAX_LISTED = 10


def is_hedged(text: str) -> bool:
    """Did the answer decline to commit? Empty text is not a hedge (as in the paper)."""
    if not text or not text.strip():
        return False
    return bool(_HEDGE.search(text))


def is_hedged_service(text: str) -> bool:
    """`is_hedged` (the paper's metric) OR the service's own hedge phrases. The response's
    `hedged` uses this; parity comparisons with the paper use `is_hedged`."""
    if not text or not text.strip():
        return False
    return is_hedged(text) or bool(_SERVICE_HEDGE.search(text))


def opens_with_meta(text: str) -> bool:
    """Does the answer open with text about the evidence or sources rather than the answer
    itself (module docstring)? Leading whitespace and markdown emphasis are skipped."""
    return bool(_META_OPENING.match(_LEADING_MARKUP.sub("", text or "")))


def meta_opening_unhedged(text: str) -> bool:
    """A meta opening that is NOT a hedge: the measure the citing prompt targets (its one
    allowed opening about the evidence is the hedge, "the evidence does not settle it ...").
    `opens_with_meta` alone is the raw count."""
    return opens_with_meta(text) and not is_hedged_service(text)


def _is_marker_token(token: str) -> bool:
    """A whitespace token made of [E#] markers (or the attributed answerer's [unsupported]
    mark) and punctuation only: not a word."""
    rest = MARKER.sub("", token).replace(UNSUPPORTED, "")
    return rest != token and not any(ch.isalnum() for ch in rest)


def count_words(text: str) -> int:
    """Whitespace tokens, as the frozen Answerer counts them, minus marker-only tokens."""
    return sum(not _is_marker_token(m.group()) for m in _WORD.finditer(text))


def cap_words(text: str, max_words: int) -> str:
    """`text` up to the end of its `max_words`-th word, layout kept, stripped. Citation
    markers do not count as words; markers right after the last kept word are kept."""
    end, n = None, 0
    for m in _WORD.finditer(text):
        if _is_marker_token(m.group()):
            if end is not None and n >= max_words:
                end = m.end()
            continue
        if n >= max_words:
            break
        n += 1
        end = m.end()
    else:
        return text.strip()
    return text[: end or 0].strip()


def finalize(
    answer: Answer, evidence_ids: Set[str], *, max_words: int
) -> tuple[str, list[str], list[str]]:
    """(capped text, valid citations in order, warnings naming dropped ids)."""
    cited = list(dict.fromkeys(answer.cited_unit_ids))
    valid = [u for u in cited if u in evidence_ids]
    dropped = [u for u in cited if u not in evidence_ids]
    warnings = []
    if dropped:
        listed = ", ".join(dropped[:_MAX_LISTED]) + (" ..." if len(dropped) > _MAX_LISTED else "")
        warnings.append(f"{len(dropped)} citation(s) not in the evidence were dropped: {listed}")
    return cap_words(answer.text, max_words), valid, warnings
