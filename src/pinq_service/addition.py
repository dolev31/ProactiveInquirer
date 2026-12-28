"""What goes below a reply that the person has read already: the Drafter's step for a caller that adds and does not
write again (`DraftIn.mode` "addition"; docs/SEEK_DOSSIER.md "A draft reply").

The caller sends the points that it is going to tell, at most `MOST`, as a review gave them to it. Nothing is searched
and nothing is judged: one call of the drafter's model writes a sentence for each point in the person's language, and
copies the words of the page that it rests on. A sentence is kept when those words stand in what the point came with,
when each value in it stands there or in what the person wrote, and when no value of the point is lost
(`DossierRun.addition`). For a point without a sentence the caller shows the point itself: nothing is lost by the step.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pinq_service.answerer import unlabel
from pinq_service.brief import reply_objects
from pinq_service.prompt_safety import compat_map, fill

ROLE = "drafter"
PROMPT = "dossier_addition_v1.txt"
FIELDS = frozenset({"context", "draft", "points", "headings"})
MAX_TOKENS = 2000  # a reasoning model thinks within them
MOST = 3
MIN_S = 3.0  # it is not started with less time than this before the deadline
PASSAGE_CHARS = 2000  # of a point's page that the model reads
SENTENCE_CHARS = 500
HEADING_CHARS = 120
ENGLISH = ("", "english", "en")
_SMALL = re.compile(r"\b(?:the|you|your|must|and|with|before|if|is)\b")
_ASIDE = "\u0590-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"  # scripts that touch a number
_BESIDE = re.compile(rf"(?<=[{_ASIDE}])-?(?=[0-9A-Za-z£$€])|(?<=[0-9A-Za-z%])(?=[{_ASIDE}])")
_NUMBER = re.compile(r"(?<![\w.,/-])\d+(?:[.,]\d+)+(?![\w/-])")
_OTHER_WAY = str.maketrans(".,", ",.")
HYPHENS = {0x2010: "-", 0x2011: "-"}  # a code is copied from the sentence into a form

# what stands above the sentences; the client's own words for the same (pinq_seek_client.addition)
WRONG = "A correction to what I wrote:"
ALSO = "What the documents also say for your case:"
FROM_MEMORY = "I wrote that without the documents. They say:"


@dataclass(frozen=True, slots=True)
class Said:
    point: int  # from 1
    text: str
    quote: str


@dataclass(frozen=True, slots=True)
class Written:
    language: str
    headings: tuple[str, ...]
    sentences: tuple[Said, ...]


def heading_of(reason: str, *, searched: bool) -> str:
    if not searched:
        return FROM_MEMORY
    return WRONG if reason == "wrong" else ALSO


def _plain(text: str) -> str:
    return " ".join(unlabel(compat_map(text)).split())


def messages(
    template: str,
    context: str,
    draft: str,
    points: Sequence[Mapping[str, str]],
    headings: Sequence[str],
) -> list[dict[str, str]]:
    """`points`: text, title, quote, passage and reason, as in the request."""
    listed = []
    for n, p in enumerate(points, start=1):
        wrong = " (the reply says otherwise)" if p["reason"] == "wrong" else ""
        words = _plain(p["quote"] or p["passage"])[:PASSAGE_CHARS]
        listed.append(
            f"POINT {n}{wrong}: {_plain(p['text'])}\n"
            f'the page\'s own words, from "{_plain(p["title"])}": "{words}"'
        )
    values = {
        "context": unlabel(compat_map(context)),
        "draft": unlabel(compat_map(draft)),
        "points": "\n".join(listed),
        "headings": "\n".join(f"- {h}" for h in headings),
    }
    return [{"role": "user", "content": fill(template, values)}]


def in_english(text: str) -> bool:
    """By its small words: a page's name or a code in another language's sentence has none."""
    return len(_SMALL.findall(text.lower())) > 2


def readings(text: str) -> tuple[str, str]:
    """`text` for a search of its values: a number stands by itself where the writing has no spaces ("最長12か月"), and
    its points and commas are read in both ways ("5.865,62" is on a page that has 5,865.62)."""
    text = _BESIDE.sub(" ", text)
    return text, _NUMBER.sub(lambda m: m.group().translate(_OTHER_WAY), text)


def parse(reply: str, n: int, given: Sequence[str]) -> Written | None:
    """None when the reply is not in the form asked for: also when it says that the person writes another language, and
    has a sentence or a heading (`given`: those of the request) in English. A point without a sentence is no fault: the
    caller has it."""
    for o in reply_objects(reply):
        items, headings = o.get("sentences"), o.get("headings")
        if not isinstance(items, list) or not isinstance(headings, list):
            continue
        said: dict[int, Said] = {}
        for x in items:
            if not isinstance(x, Mapping) or not str(x.get("point", "")).strip().isdecimal():
                continue
            at, text, quote = int(str(x["point"])), x.get("sentence"), x.get("quote")
            if 1 <= at <= n and isinstance(text, str) and isinstance(quote, str) and text.strip():
                said.setdefault(at, Said(at, " ".join(text.translate(HYPHENS).split()), quote))
        lines = tuple(
            " ".join(h.split()).removeprefix("- ")
            for h in headings
            if isinstance(h, str) and h.strip()
        )
        language = str(o.get("language", "")).strip().lower()
        if len(lines) != len(given) or not said:
            continue
        if language not in ENGLISH and (
            set(lines) & set(given) or any(in_english(s.text) for s in said.values())
        ):
            continue
        return Written(language, lines, tuple(said[i] for i in sorted(said)))
    return None
