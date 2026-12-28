"""What goes below a reply in the page's own words (docs/SEEK_CUGA.md): the models choose the passage, and code copies it.

`page_text` puts the lines together: a fixed line of ours, the title of the passage, what the person wrote that makes it
their case, and the passage as a quotation. No sentence of a model is among them, with one exception: when the person
writes another language than the page, the sentence is told, and the page's words stand below it as the original.

The text goes into a reply that is read as Markdown. So a page cannot leave its quotation: every line of it has the mark,
and what would make a link, a definition, an image or HTML of its text is written as text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pinq_seek_client.review import Point

GAP = "[…]"  # the service's mark where a long passage is cut (pinq_service.page_words)
TITLE_CHARS = 300

# ----------------------------------------------------------------------------- the language of a text

_SMALL = {
    name: frozenset(words.split())
    for name, words in {
        "en": "the of and to in is are be you your for that it this on with as not or by if from at have do can my i",
        "de": "der die das und ist sie ich ein eine zu den dem des nicht mit für auf wenn wie was im es von oder kann",
        "fr": "le la les de des et est vous je un une du que ne pas pour dans en au si votre mon ce il qui ou sur",
        "es": "el la los las de y es que un una en no se su mi para por con del al lo si como qué cuánto",
        "it": "il lo la gli le di e è che un una in non si suo mio per con del della al se come da ho mi",
        "pt": "o a os as de e é que um uma em não se seu meu para por com do da ao no na como",
        "nl": "de het een en is van u ik in niet dat op te met voor als mijn uw bij aan of wat hoe zijn",
        "pl": "w z na i do to nie się jest że o jak co ile od po za czy lub ze tego być mam",
    }.items()
}
LETTERS = 60  # with fewer a text does not show its language
SHARE = 0.12  # of small words


def language(text: str) -> str:
    """The language of `text` by its small words; "?" for one that is not in the list; "" when it is too short to tell."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    if sum(map(len, words)) < LETTERS:
        return ""
    count = {name: sum(w in small for w in words) for name, small in _SMALL.items()}
    best = max(count, key=count.__getitem__)
    return best if count[best] >= SHARE * len(words) else "?"


def in_another_language(said: str, reply: str, page: str) -> bool:
    """Whether the page is in another language than the person, as far as `said`, or else the `reply` to it, can show."""
    mine, its = language(said) or language(reply), language(page)
    return bool(mine and its) and mine != its


# ----------------------------------------------------------------------------- the lines of the page


def laid_out(words: str, pieces: Iterable[str]) -> str:
    """`words`, which the service has in one line, with the lines of the one among `pieces` that they are a copy of: a list
    is a list again. Without it they stay as they are. Only the space between the words changes."""
    inside = words.removeprefix(f"{GAP} ").removesuffix(f" {GAP}")
    there = re.compile(r"\s+".join(map(re.escape, inside.split())))
    for piece in pieces if inside.strip() else ():
        if found := there.search(unicodedata.normalize("NFC", piece)):  # as the service has it
            lines = [
                line[: len(line) - len(line.lstrip(" "))] + " ".join(line.split())
                for line in found[0].splitlines()
            ]
            return words.replace(inside, re.sub(r"\n(?: *\n)+", "\n\n", "\n".join(lines)), 1)
    return words


# ----------------------------------------------------------------------------- the form

# The lines of our own. With English for every language that has none here.
_LINES = {
    "en": {
        "wrong": "The page says otherwise than the answer above:",
        "also": "Also in your documents, and not in the answer above:",
        "memory": "I wrote that without the documents. They say:",
        "you": "You wrote:",
        "if": "This depends on something you have not written:",
    },
    "de": {
        "wrong": "Die Seite sagt etwas anderes als die Antwort oben:",
        "also": "Außerdem in Ihren Unterlagen, aber nicht in der Antwort oben:",
        "memory": "Das habe ich ohne die Unterlagen geschrieben. Dort steht:",
        "you": "Sie haben geschrieben:",
        "if": "Das hängt von etwas ab, das Sie nicht geschrieben haben:",
    },
    "fr": {
        "wrong": "La page dit autre chose que la réponse ci-dessus :",
        "also": "Aussi dans vos documents, et absent de la réponse ci-dessus :",
        "memory": "J'ai écrit cela sans les documents. Ils disent :",
        "you": "Vous avez écrit :",
        "if": "Cela dépend d'une chose que vous n'avez pas écrite :",
    },
    "es": {
        "wrong": "La página dice algo distinto de la respuesta de arriba:",
        "also": "También en sus documentos, y no en la respuesta de arriba:",
        "memory": "Escribí eso sin los documentos. Dicen:",
        "you": "Usted escribió:",
        "if": "Esto depende de algo que usted no ha escrito:",
    },
}


def page_text(points: Sequence[Point], *, searched: bool = True) -> str:
    """`points` for the person who read the reply, each passage once. `searched=False`: the reply came from memory, and
    nobody has judged whether it is wrong. "" when no point has words of a page."""
    passages: dict[str, list[Point]] = {}
    for p in points:
        if "".join(words := _lines(p.page_words or p.quote)):
            passages.setdefault("\n".join(words), []).append(p)
    own = [words for words, told in passages.items() if not told[0].translated]
    lines = _LINES.get(language("\n".join(own)), _LINES["en"])
    parts: dict[str, list[str]] = {}
    openings = {}
    for words, told in passages.items():
        kinds = [p.verdict for p in told]
        kind = "memory" if not searched else "wrong" if "wrong" in kinds else "also"
        # a heading is the Drafter's: only above its sentences
        openings.setdefault(kind, _line("" if own else told[0].heading) or lines[kind])
        source = _line(told[0].source[:TITLE_CHARS]) or "?"
        if told[0].translated:
            above = [f"- {_line(p.text)} ({source})" for p in told]
        else:
            you = next(filter(None, (_line(p.told_by) for p in told)), "")
            depends = set(kinds) == {"if"}
            case = f"{lines['you']} “{you}”" if you else lines["if"] if depends else ""
            # a title begins no list and no heading
            head = re.sub(r"^(?=[#>`~=+*_|-])", r"\\", source)
            above = [f"- {head}  ", f"  {case}"] if case else [f"- {head}"]
        quoted = [f"  > {line}".rstrip() for line in words.split("\n")]
        parts.setdefault(kind, []).append("\n".join([*above, *quoted]))
    order = (k for k in ("wrong", "also", "memory") if k in parts)
    return "\n\n".join(f"{openings[k]}\n" + "\n\n".join(parts[k]) for k in order)


def _lines(text: str) -> list[str]:
    """The lines of a text, which Markdown shows as they are."""
    return [_plain(line) for line in text.strip().splitlines()]


def _line(text: str) -> str:
    return _plain(" ".join(text.split()))


_LINK = re.compile(r"(\\*)\](?=[(\[:])")  # "[x](", "[x][" and "[x]:"
_TAG = re.compile(r"<(?=[A-Za-z/!?])")


def _plain(text: str) -> str:
    """`text` without what cannot be seen, and with no link, image, definition or HTML in it."""
    seen = "".join(
        " " if c.isspace() else c
        for c in text
        if c.isspace() or c in "\u200c\u200d" or unicodedata.category(c) not in ("Cc", "Cf", "Cs")
    )
    return _TAG.sub("&lt;", _LINK.sub(r"\1\1\\]", seen)).rstrip()
