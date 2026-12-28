"""The last look at a drafted sentence before it goes out: is it worse than the page that it rests on?

One model call reads what a careful colleague would: the person's words, the reply, and every sentence with the whole
piece that it rests on and its title. For each it says "right", or writes the sentence that the page bears out, or drops
it (the rule is not this person's). It never adds a sentence. Code then checks the length and the values of a corrected
one like those of a drafted one, and drops a sentence that still tells what the check itself calls taken for granted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pinq_service.addition import HYPHENS
from pinq_service.brief import reply_objects
from pinq_service.draft import filled, plain

PROMPT = "dossier_check_v6.txt"
FIELDS = frozenset({"need", "context", "draft", "sentences"})
MAX_TOKENS = 3000  # a reasoning model thinks within them
MIN_S = 4.0  # not started with less time than this before the deadline
CHECK_S = 15.0  # the most it may take with its backup
MOST = 6  # sentences in one call, the most decisive first: a review can have more than a person is told
SENTENCE_CHARS = 1100  # of a corrected one: a list is told with its items
_RANK = {"wrong": 0, "holds": 1, "if": 2}
WORDS = ("right", "correct", "drop")


@dataclass(frozen=True, slots=True)
class Told:
    """A sentence as the person would read it, and the piece that it rests on."""

    text: str
    title: str
    piece: str
    corrects: bool = False  # it is told as a correction of the reply
    others: tuple[
        tuple[str, str], ...
    ] = ()  # (title, piece): where it has a value from that its own piece has not


@dataclass(frozen=True, slots=True)
class Checked:
    word: str
    text: str = ""  # of "correct": the sentence that should stand there
    why: str = ""
    taken: str = ""  # what it says of the person that they have not written


def in_order(reasons: Sequence[str]) -> list[int]:
    """The places of the points to be checked, a correction of the reply first."""
    order = sorted(range(len(reasons)), key=lambda i: _RANK.get(reasons[i], len(_RANK)))
    return order[:MOST]


_REASON = re.compile(r"\b(?:because|since|as|given that) [^,]+,", re.I)


def unmended(text: str, checked: Checked) -> bool:
    """The check says that the sentence takes something about the person for granted, and it still does."""
    if not checked.taken or checked.word == "drop":
        return False
    reason = _REASON.search(text)
    return checked.word == "right" or (
        reason is not None and reason[0].lower() in checked.text.lower()
    )


def messages(
    template: str, need: str, context: str, draft: str, told: Sequence[Told]
) -> list[dict[str, str]]:
    return filled(template, need, context, draft, sentences=_listed(told))


def _listed(told: Sequence[Told]) -> str:
    return "\n\n".join(
        f"<<<{n}\nTITLE OF THE PAGE: {plain(x.title)}\nTHE PAGE: {plain(x.piece)}\n"
        + "".join(
            f"ANOTHER PAGE THAT IT USES, {plain(title)}: {plain(piece)}\n"
            for title, piece in x.others
        )
        + f"SENTENCE {n}{' (told as a correction of the reply)' if x.corrects else ''}: {plain(x.text)}\n{n}>>>"
        for n, x in enumerate(told, 1)
    )


def _reads(x: Mapping[str, object]) -> tuple[str, str, bool]:
    """What the check found in one sentence, in a line; what it takes for granted; and whether anything of it bears on
    when, for whom or how far the rule holds. When nothing does, the sentence stays as it was drafted: a "correct" only
    adds what else the page says."""
    parts = x.get("parts") if isinstance(x.get("parts"), list) else []
    lost = [
        f"{p.get('told')}: {p.get('part')}"
        for p in parts
        if isinstance(p, Mapping) and p.get("told") != "yes" and p.get("kind") != "else"
    ]
    theirs, taken = str(x.get("theirs") or ""), str(x.get("taken") or "")
    why = "; ".join([theirs, *lost, *([f"taken: {taken}"] if taken else [])])
    return why, taken, bool(lost or taken) or not theirs.lower().startswith("yes")


def parse(reply: str, n: int) -> list[Checked] | None:
    """A verdict for each of the `n` sentences; None when one of them has none that can be read."""
    for o in reply_objects(reply):
        items = o.get("sentences")
        if not isinstance(items, list):
            continue
        out: dict[int, Checked] = {}
        for x in items:
            if not isinstance(x, Mapping) or not str(x.get("n", "")).strip().isdigit():
                continue
            word, text = str(x.get("word", "")).strip().lower(), x.get("sentence")
            line = " ".join(text.translate(HYPHENS).split()) if isinstance(text, str) else ""
            if word not in WORDS or (word == "correct" and not line):
                continue
            why, taken, bears = _reads(x)
            if word == "correct" and not bears:
                word = "right"
            line = line if word == "correct" else ""
            out.setdefault(int(x["n"]), Checked(word, line, why, taken))
        if all(i in out for i in range(1, n + 1)):
            return [out[i] for i in range(1, n + 1)]
    return None
