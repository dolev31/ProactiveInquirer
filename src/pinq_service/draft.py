"""What a caller's draft reply leaves out: an option of a request in the `dossier` format (`SeekRequest.draft`,
docs/SEEK_DOSSIER.md "A draft reply"). A request without a draft never comes here.

The dossier says what the documents have on a case; that is nearly always something, so it cannot say when a reply
is good enough as it is. One short call after the result, on the assessor's model, reads the person's words, the
draft and the points found, and gives every point one word (`WORDS`). A program returns the points whose word is in
`SENT`: they hold for this person, or under a condition that the person can check; the draft does not tell them, in
any words; and they could change what the person does. No point: the draft can go out as it is.

The points are the sentences of the dossier's answer that cite a passage, and its checks. The model chooses among
them and writes nothing: what is returned are the words that were checked against the passages before.

Mode "questions": one call before any search, on the planner's model, reads the person's words and the draft, and
asks at most `MOST` questions, or none. None: nothing is searched and nothing is judged. Any: the run is that of mode
"review", to the byte. The questions are told in the result and change nothing in it: a search for them alone
finds fewer of the rules that a draft lacks than the whole run does.

A reply that was written without any search (`DraftIn.searched` false) has another first question, in both modes: does
it say something that the documents should decide, or that nobody could say without them? And it is not judged against
the points: the whole result is what it should be written from. A judge would keep the deciding rule back, because
the reply names it, and applies it wrongly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pinq_service.answerer import unlabel
from pinq_service.brief import reply_objects
from pinq_service.guards import normalize_question
from pinq_service.prompt_safety import compat_map, fill
from pinq_service.questioner import CORRECTION

PROMPT = "dossier_draft_v3.txt"
FIELDS = frozenset({"need", "context", "draft", "points"})
WORDS = ("other", "told", "wrong", "minor", "holds", "if")
SENT = frozenset({"wrong", "holds", "if"})
MAX_TOKENS = 3000  # a reasoning model thinks within them
QUESTIONS_PROMPT = "dossier_draft_questions_v4.txt"
MEMORY_PROMPT = "dossier_draft_memory_v1.txt"  # in its place, for a reply written without a search
QUESTIONS_FIELDS = frozenset({"need", "context", "draft", "most"})
QUESTIONS_MAX_TOKENS = 1200
MOST = 3
MIN_S = 4.0  # it is not started with less time than this before the deadline
QUOTE_CHARS = 500  # of a page's words that the model reads

_CITED = re.compile(r"\s*\[(E\d{1,4})(?:\s*,\s*E\d{1,4})*\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'“(*-]?[A-Z0-9])|\n+")


@dataclass(frozen=True, slots=True)
class Point:
    text: str
    quote: str  # "" for a sentence of the answer
    label: str  # the [E#] of its passage


def sentences(answer: str, unverified: Sequence[str] = ()) -> list[Point]:
    """The answer's sentences that cite a passage, without one that has a value no passage has."""
    out = []
    for s in _SENTENCE_END.split(answer):
        cited = _CITED.search(s)
        if cited is not None and not any(v in s for v in unverified):
            out.append(Point(" ".join(_CITED.sub("", s).split()).lstrip("-* "), "", cited[1]))
    return out


def plain(text: str) -> str:
    return " ".join(unlabel(compat_map(text)).split())


def messages(
    template: str,
    need: str,
    context: str,
    draft: str,
    points: Sequence[Point],
    titles: Mapping[str, str],
) -> list[dict[str, str]]:
    listed = []
    for n, p in enumerate(points, start=1):
        quote = plain(p.quote)
        cut = f"{quote[:QUOTE_CHARS]}…" if len(quote) > QUOTE_CHARS else quote
        words = f': "{cut}"' if cut else ""
        listed.append(f'{n}. {plain(p.text)} (page "{plain(titles.get(p.label, ""))}"{words})')
    return filled(template, need, context, draft, points="\n".join(listed))


def question_messages(template: str, need: str, context: str, draft: str) -> list[dict[str, str]]:
    return filled(template, need, context, draft, most=str(MOST))


def filled(template: str, need: str, context: str, draft: str, **more: str) -> list[dict[str, str]]:
    values = {
        "need": unlabel(compat_map(need)),
        "context": unlabel(compat_map(context)) if context.strip() else "(nothing more)",
        "draft": unlabel(compat_map(draft)),
        **more,
    }
    return [{"role": "user", "content": fill(template, values)}]


def _words(reply: str, n: int) -> list[str] | None:
    """The word of each of the `n` points, "" for one that has none; None when the reply has no list."""
    for o in reply_objects(reply):
        items = o.get("points")
        if not isinstance(items, list):
            continue
        said: dict[int, str] = {}
        for x in items:
            if isinstance(x, Mapping) and str(x.get("point", "")).strip().isdecimal():
                word = str(x.get("word", "")).strip().lower()
                said.setdefault(int(str(x["point"])), word if word in WORDS else "")
        return [said.get(i, "") for i in range(1, n + 1)]
    return None


def parse(reply: str, n: int) -> list[str] | None:
    """The word of each of the `n` points; None when the reply is not in the form asked for, which
    includes a point without a word: a point that nobody judged is not said to be told."""
    words = _words(reply, n)
    return words if words is not None and all(words) else None


def correction(reply: str, n: int) -> str:
    """What is said to the model about a reply that `parse` refused. A model leaves out a point that says the same as
    another one, and does so again when it is not told which."""
    without = [str(i) for i, w in enumerate(_words(reply, n) or (), 1) if not w]
    if not without:
        return CORRECTION
    which = f"Point {without[0]} has" if len(without) == 1 else f"Points {_listed(without)} have"
    return f"{which} no word. Every point gets one, also when it says the same as another. {CORRECTION}"


def _listed(names: Sequence[str]) -> str:
    return " and ".join(x for x in (", ".join(names[:-1]), names[-1]) if x)


def parse_questions(reply: str) -> list[str] | None:
    """The first `MOST` questions, each once; None when the reply has no list."""
    items = next(
        (o["questions"] for o in reply_objects(reply) if isinstance(o.get("questions"), list)), None
    )
    if items is None:
        return None
    once: dict[str, str] = {}
    for q in items:
        if isinstance(q, str) and (key := normalize_question(q)):
            once.setdefault(key, q)
    return list(once.values())[:MOST]
