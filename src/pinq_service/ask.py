"""Ask, look, draft: the review of a reply in two model calls (`DraftIn.mode` "ask"; docs/SEEK_DOSSIER.md "A draft reply").

1. The person's own words are looked up, without a model, and the Questioner reads what they find with the reply. It
   is told to ask: what else could decide this case, in the words of a rulebook, because before a search nobody can know of
   a rule that no one has mentioned. When it leaves both lists of its reply empty all the same ("How many prime numbers are
   there from 1 to 50?"), there is nothing to ask, and nothing is searched (`asks_nothing`). A greeting ends before any call,
   and code decides that (`closes`).
2. The documents answer (`DossierRun`): every query, and by name the documents that the first pages refer to. No model.
3. The Drafter has the person's words, the reply and the best passages before it, and writes what is missing below the
   reply: at most `MOST` sentences in the person's language, each with the passage and the words that it rests on; or
   nothing. It sees the page while it writes.

Code then drops a sentence whose quote does not stand on the page, or that has a value which neither the page, the
person nor the reply has; one that made a duty of a "should", or lost the condition of its quote (`turned`); and one that
gives a reason ("Because you ...") for which the Drafter cannot copy words that the person wrote (`invents`).

On a long page the Drafter sometimes writes on and on, for 30 seconds and more. Its reply has a length after which it is
cut, and of a cut one the sentences that are whole are read (`parse`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pinq_adapters.llm.litellm_client import DEFAULT_REASONING_HEADROOM
from pinq_service.addition import ENGLISH, HEADING_CHARS, HYPHENS, in_english
from pinq_service.brief import reply_objects
from pinq_service.settings import Settings

QUESTIONS_PROMPT = "dossier_ask_questions_v2.txt"
QUESTIONS_FIELDS = frozenset({"need", "context", "draft", "passages", "nonce", "most"})
QUESTIONS_MAX_TOKENS = 1200
PROMPT = "dossier_ask_draft_v6.txt"
FIELDS = frozenset({"need", "context", "draft", "passages", "nonce", "most"})
MAX_TOKENS = 3000  # a reasoning model thinks within them
# A draft of a model that only writes is cut here: 19 s at 130 tokens a second, so within `DRAFT_S`. The points of its
# whole sentences are kept.
WRITTEN = 2400
NOTHING = "the questioner has nothing to ask"
MIN_S = 4.0  # the Drafter is not started with less time than this before the deadline
DRAFT_S = 25.0  # the most the Drafter may take with its backup
OTHER_ASKER_S = 12.0  # and a second asker, whose questions are not waited for longer
AFTER_S = 15.0  # kept after the searches for the Drafter and the check
MOST = 3  # sentences
OWN = 3  # passages of the person's own words that the Drafter reads first: what the reply was about
SEEN = 10  # of them that the Questioner reads
MISSING = 2  # queries for one look more
SENTENCE_CHARS = 650  # a list of alternatives is told with its items
KINDS = ("wrong", "holds", "if")


def role(settings: Settings) -> str:
    """Whose model drafts, and who is charged for it."""
    return settings.dossier_ask_drafter


def max_tokens(settings: Settings, model: str) -> int:
    """How long the reply of `model` may be. The client sends more than it is given, as room for thinking; a model that
    is told not to think would write in that room."""
    body = settings.model_extra_body.get(model, {})
    said = body.get("chat_template_kwargs")
    thinks = said.get("enable_thinking", True) if isinstance(said, Mapping) else True
    if thinks and body.get("reasoning_effort") != "none":
        return MAX_TOKENS
    return int(WRITTEN / DEFAULT_REASONING_HEADROOM)


# --------------------------------------------------------------------- a greeting

_ASKS = re.compile(r"[?？؟\d]")


def closes(message: str, reply: str, *, searched: bool) -> bool:
    """Whether a turn only ends a conversation ("Thanks!", "You are welcome."): the agent looked nothing up, the newest
    message is a few words without a question or a figure, and so is the reply. Never a longer message: "I take the
    old roof down myself on Sunday" asks nothing, and its rule is the one to be told."""
    short = len(message.split()) <= 6 and len(message) <= 60
    calm = not _ASKS.search(message) and not _ASKS.search(reply)
    return not searched and short and calm and len(reply.split()) <= 25 and len(reply) <= 200


def asks_nothing(reply: str) -> bool:
    """Whether the Questioner's reply is the form asked for, both its lists are there and both are empty."""
    said = reply_objects(reply)
    return len(said) == 1 and said[0].get("situation") == [] == said[0].get("searches")


# --------------------------------------------------------------------- what the Drafter reads


def merged(own: Sequence[str], found: Sequence[Sequence[str]], most: int) -> list[str]:
    """The first `OWN` that the person's own words found, then the first of every query, the second of every query, ..."""
    order = dict.fromkeys(own[:OWN])
    lists = [*found, own[OWN:]]
    for i in range(max(map(len, lists), default=0)):
        order |= dict.fromkeys(x[i] for x in lists if i < len(x))
    return list(order)[:most]


# --------------------------------------------------------------------- what the Drafter says


@dataclass(frozen=True, slots=True)
class Said:
    passage: int  # from 0
    kind: str
    text: str
    quote: str
    told_by: str = (
        ""  # the person's words that show it to be their case, as the Drafter copied them
    )


@dataclass(frozen=True, slots=True)
class Drafted:
    language: str
    sentences: tuple[Said, ...]
    words: Mapping[int, str] = field(default_factory=dict)  # its word for each passage
    headings: Mapping[str, str] = field(default_factory=dict)
    missing: tuple[str, ...] = ()
    cut: bool = False  # the reply ended before its last sentence did


_DECODER = json.JSONDecoder()
_LANGUAGE = re.compile(r'"language"\s*:\s*"([^"\\]*)"')


def _whole(reply: str, name: str) -> tuple[list[Any], str]:
    """The items of the list `name` that are whole, and what stands after them."""
    if (m := re.search(rf'"{name}"\s*:\s*\[', reply)) is None:
        return [], ""
    out, at = [], m.end()
    while True:
        at += len(reply[at:]) - len(reply[at:].lstrip(" \t\r\n,"))
        try:
            item, at = _DECODER.raw_decode(reply, at)
        except (ValueError, RecursionError):
            return out, reply[at:].rstrip()
        out.append(item)


def _of_a_cut(reply: str) -> list[dict[str, Any]]:
    """What a reply has that ended before it was complete: one object with its whole sentences; nothing when it has none,
    or when it did end and is wrong elsewhere."""
    sentences, rest = _whole(reply, "sentences")
    if not sentences or rest.endswith(("}", "]", "`")):
        return []
    language = _LANGUAGE.search(reply)
    words, _ = _whole(reply, "passages")
    return [
        {"language": language[1] if language else "", "sentences": sentences, "passages": words}
    ]


def _place(value: object) -> int | None:
    m = re.fullmatch(r"\s*\[?[Ee]?#?(\d{1,4})\]?\s*", str(value))
    return int(m[1]) - 1 if m else None


def parse(reply: str) -> Drafted | None:
    """None when the reply has no list of sentences. An empty one is a reply: nothing is missing. Of a reply that was cut
    the sentences before the cut are read."""
    whole = [o for o in reply_objects(reply) if isinstance(o.get("sentences"), list)]
    for o in whole or _of_a_cut(reply):
        items = o["sentences"]
        said = []
        for x in items:
            if not isinstance(x, Mapping) or (at := _place(x.get("passage"))) is None:
                continue
            text, quote = x.get("sentence"), x.get("quote")
            if isinstance(text, str) and isinstance(quote, str) and text.strip():
                kind = str(x.get("kind", "")).strip().lower()
                line, fact = " ".join(text.translate(HYPHENS).split()), x.get("told_by")
                said.append(Said(at, kind, line, quote, fact if isinstance(fact, str) else ""))
        words = {}
        for x in o.get("passages") or () if isinstance(o.get("passages"), list) else ():
            if isinstance(x, Mapping) and (at := _place(x.get("passage"))) is not None:
                words.setdefault(at, str(x.get("word", "")).strip().lower())
        headings = {
            k: " ".join(o[k].split())[:HEADING_CHARS]
            for k in ("correction", "also")
            if isinstance(o.get(k), str) and o[k].strip()
        }
        missing = o.get("missing") if isinstance(o.get("missing"), list) else []
        return Drafted(
            str(o.get("language", "")).strip().lower(),
            tuple(said),
            words,
            headings,
            tuple(q for q in missing if isinstance(q, str) and q.strip())[:MISSING],
            cut=not whole,
        )
    return None


def heading(drafted: Drafted, kind: str) -> str | None:
    """The line above the sentences of `kind` in the person's language; None: the caller has it in English."""
    if drafted.language in ENGLISH:
        return None
    line = drafted.headings.get("correction" if kind == "wrong" else "also")
    return None if line is None or in_english(line) else line


# --------------------------------------------------------------------- the words of a condition

# "Because your boat is hired, ...": what an English sentence says of the person as a fact
_REASON = re.compile(
    r"^(?:because (?!of)|given that |as an? )|^(?!if |when ).*\b(?:because|since) (?:you|your|this)\b",
    re.I,
)


def invents(said: Said, person: str) -> bool:
    """Whether an English sentence gives a reason, and the words that the Drafter names for it are not the person's."""
    if _REASON.search(said.text) is None:
        return False
    wrote = f" {_plain(person)} "
    parts = [p for x in re.split(r"\.\.+|…|[.!?;](?=\s)|\n", said.told_by) if (p := _plain(x))]
    return not parts or any(f" {p} " not in wrote for p in parts)


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


_ORDER = r"(?:must|shall|ha(?:ve|s) to|needs? to)"
_ADVICE = re.compile(r"\b(?:should|recommend\w*|advi[sc]e[ds]?|encouraged|ideally)\b", re.I)
_HARD = re.compile(
    rf"\b(?:{_ORDER}|required?|requires|mandatory|obliged|obligatory|cannot|may not|not allowed|only)\b", re.I
)  # fmt: skip
_DUTY = re.compile(rf"\b(?:{_ORDER}|required|mandatory|obliged|obligatory)\b", re.I)
_VERB = r" (?:(?:also|still|only|then) )?(be \w+|\w+)"
_MAY_DO = re.compile(rf"\b(?:may|might|can|could){_VERB}", re.I)
_MUST_DO = re.compile(rf"\b{_ORDER}{_VERB}", re.I)
_WHEN = r"if|unless|only|except|provided|as long as"
# a rule that opens with its condition: deeper in the quote it can belong to an item, or to a second rule, not told here
_CONDITION = re.compile(rf"\s*(?:-\s*)?(?:{_WHEN})\b", re.I)
_TOLD = re.compile(
    rf"^to\b|\b(?:{_WHEN}|when|where|whether|while|until|before|in case|should you|because|since|as|for|given|above|below|over|under|once|after|otherwise|without"
    r"|or (?:the|you|your|it|we|they))\b",
    re.I,
)


def turned(quote: str, sentence: str, kind: str) -> str:
    """What an English sentence made of an English quote: "strength" when it orders what the page advises, or the very
    thing that the page allows; "condition" when the page's rule opens with one and the sentence has none; else ""."""
    if _DUTY.search(sentence) and _ADVICE.search(quote) and not _HARD.search(quote):
        return "strength"
    allowed, told = ({v.lower() for v in x.findall(y)} for x, y in ((_MAY_DO, quote), (_MUST_DO, sentence)))  # fmt: skip
    # a duty on the page may be of what stands before it: "You can apply online. You must do this to travel."
    if allowed & told and not _DUTY.search(quote):
        return "strength"
    if (kind == "if" or _CONDITION.match(quote)) and not _TOLD.search(sentence):
        return "condition"
    return ""
