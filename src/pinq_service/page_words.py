"""A point of mode "ask" in the page's own words, and the words of the person that make it their case.

A sentence that a model writes about a page can lose a condition of it, or tell the rule of others as this person's. So
the models only choose the passage, and code copies: `shown` from the passage, `wrote` from the conversation. A passage is
shown whole, without the headings that it opens with, which its title has. Only one that is longer than `WHOLE` is cut, to
one stretch around the quote: no gap in it, and `GAP` at an end where something is missing. Both are flat, as the text of
an `EvidenceUnit` is; a caller that has the original can put its lines back (`pinq_seek_client.page_words`)."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from pinq_service.brief import sentence_spans

WHOLE = 1500  # characters
GAP = "[…]"
BELOW = 20  # characters: with fewer below a heading, the heading is a part of what the passage says
_FINER = (re.compile(r"\s+(?=- )"), re.compile(r"\s+"))  # inside an endless sentence: items, words
# what belongs to a word of the person, on its left and on its right: "£400", "20%", "(since May)!"
_LEFT = re.compile(r"[£$€#+(\"'“‘-]*$")
_RIGHT = re.compile(r"[%€£$°)\"'”’.?!]*")


def shown(title: str, text: str, quotes: Sequence[str]) -> str:
    """The words of the passage `text` for a person, around `quotes`, the most decisive first."""
    at = _below_headings(title, text)
    if len(text) - at <= WHOLE:
        return text[at:].strip()
    spans = [s for a, b in sentence_spans(text) if b > at for s in _parts(text, max(a, at), b)]
    said = [n for q in quotes for n in _places(q, text, spans)] or [0]
    first = last = said[0]
    for n in said[1:]:
        if spans[max(last, n)][1] - spans[min(first, n)][0] <= WHOLE:
            first, last = min(first, n), max(last, n)
    while True:
        a, b = spans[first][0], spans[last][1]
        before = first > 0 and b - spans[first - 1][0] <= WHOLE
        first -= before
        after = last + 1 < len(spans) and spans[last + 1][1] - spans[first][0] <= WHOLE
        last += after
        if not before and not after:
            break
    words = f"{f'{GAP} ' * (first > 0)}{text[a:b]}{f' {GAP}' * (last + 1 < len(spans))}"
    return words if copied(words, text) else ""


def copied(words: str, text: str) -> bool:
    """Whether `words` stand in `text`, apart from the marks of a cut."""
    return words.removeprefix(f"{GAP} ").removesuffix(f" {GAP}") in text


def _below_headings(title: str, text: str) -> int:
    """Where the passage begins below the headings of its title: "handbook.pdf, page 3: Travel › Fees"."""
    section = title.partition(": ")[2] or title
    for head in (section.replace(" › ", " "), section, title, section.rpartition(" › ")[2]):
        if head and text.startswith(f"{head} ") and len(text) - len(head) > BELOW:
            return len(head) + 1
    return 0


def _parts(text: str, a: int, b: int, finer: Sequence[re.Pattern[str]] = _FINER) -> Iterator[tuple[int, int]]:  # fmt: skip
    """The sentence from `a` to `b`; one that is too long in itself in its items or, at last, in its words."""
    if b - a <= WHOLE or not finer:
        yield a, b
        return
    for m in finer[0].finditer(text, a, b):
        yield from _parts(text, a, m.start(), finer[1:])
        a = m.end()
    yield from _parts(text, a, b, finer[1:])


def _places(quote: str, text: str, spans: Sequence[tuple[int, int]]) -> list[int]:
    """The numbers of the spans that `quote` stands in; it can have cuts itself (`dossier.quoted`)."""
    out: list[int] = []
    at = 0
    for part in filter(None, map(str.strip, quote.split("…"))):
        if (i := text.find(part, at)) >= 0:
            at = i + len(part)
            out += [n for n, (a, b) in enumerate(spans) if a < at and b > i]
    return out


def wrote(told_by: str, conversation: str) -> str:
    """The words `told_by` where they stand one after another in the conversation, as they are written there; "" when
    they do not: whatever stands between the words, and capitals, make no difference."""
    words = [w.casefold() for w in re.findall(r"\w+", told_by)]
    there = list(re.finditer(r"\w+", conversation))
    said = [m[0].casefold() for m in there]
    for i in range(len(said) - len(words) + 1) if words else ():
        if said[i : i + len(words)] == words:
            a, b = there[i].start(), there[i + len(words) - 1].end()
            a -= len(_LEFT.search(conversation[:a])[0])  # type: ignore[index]
            return " ".join((conversation[a:b] + _RIGHT.match(conversation, b)[0]).split())  # type: ignore[index]
    return ""
