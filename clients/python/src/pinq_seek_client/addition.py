"""The addition: what goes below a reply that stays word for word, when nobody writes it again
(`proactive(deliver="add")`, docs/SEEK_CUGA.md).

At most `MOST` points of a review, a contradiction first, then what holds, then what holds under a
condition; each with its source's title. The source's words stay in `Addition.points`: in the text
they made it half as long again. The sentences are Seek's own, in English, or the Drafter's
(`SeekReviewer.write`), in the person's language."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from pinq_seek_client.models import Sentence
from pinq_seek_client.page_words import page_text
from pinq_seek_client.render import TITLE_CHARS, _flat
from pinq_seek_client.review import DEFAULT_MODE, Point, left_out

MOST = 3
SHOW = ("sentence", "page")
CORRECTION = "A correction to what I wrote:"
ALSO = "What the documents also say for your case:"
# not "a correction": nothing was judged against it
FROM_MEMORY = "I wrote that without the documents. They say:"
_RANK = {"wrong": 0, "holds": 1, "if": 2}


@dataclass(frozen=True)
class Addition:
    """`text`, and `str(addition)`: what the person reads. `message` and `reply`: what it belongs to, in the conversation
    `thread_id`. `points`: the same as `text`, in parts, each with its source's words (`quote`). `run_id`: Seek's stored run."""

    text: str
    points: tuple[Point, ...]
    thread_id: str | None
    message: str
    reply: str
    run_id: str = ""

    def __str__(self) -> str:
        return self.text


def settled(mode: str | None, show: str | None, *, copied: bool = True) -> tuple[str, str]:
    """The mode and the form of an addition, where None leaves one open: "ask" with "page", the pair of the last
    check. `copied=False`: an agent or the Drafter writes the points again, or the reply stays here; the page's words
    are not for that, and the whole review is."""
    mode = mode or ("ask" if copied else DEFAULT_MODE)
    return mode, show or ("page" if copied and mode == "ask" else "sentence")


def check_show(show: str, mode: str) -> None:
    """Raises ValueError when points of a review in `mode` cannot be shown so."""
    if show not in SHOW:
        raise ValueError(f"show must be one of {', '.join(SHOW)}")
    if show == "page" and mode != "ask":
        raise ValueError("show 'page' needs mode 'ask': only its points are chosen on a page")


def most_decisive(points: Sequence[Point]) -> tuple[Point, ...]:
    """The points to tell a person: each rule once, though Seek may say it as a sentence of its answer
    and as a check. The sentence is written for this person; the check has the quote."""
    chosen: list[Point] = []
    for p in sorted(points, key=lambda p: _RANK.get(p.verdict, len(_RANK))):
        same = next((n for n, c in enumerate(chosen) if not left_out(p.text, c.text)), None)
        if same is None:
            chosen.append(p)
        elif not chosen[same].quote and chosen[same].source == p.source:
            chosen[same] = replace(chosen[same], quote=p.quote)
    return tuple(chosen[:MOST])


def addition_text(
    points: Sequence[Point],
    *,
    searched: bool = True,
    sentences: Sequence[Sentence] = (),
    show: str = "sentence",
) -> str:
    """`points` for the person who read the reply. `searched=False`: the reply came from memory.
    `sentences`: what the Drafter wrote for some of them; the others stand as they are. A point of
    mode "ask" is the Drafter's own and brings its heading. `show`: "sentence", or "page" for the
    page's own words in its place (page_words.py)."""
    if show == "page":
        return page_text(points, searched=searched)
    written = {s.point: s for s in sentences}
    parts: dict[str, list[str]] = {}
    openings: dict[str, str] = {}
    for n, p in enumerate(points, start=1):
        opening = (CORRECTION if p.verdict == "wrong" else ALSO) if searched else FROM_MEMORY
        s = written.get(n)
        if own := (s or p).heading:
            openings[opening] = _flat(own)
        source = _flat(p.source)[:TITLE_CHARS] or "the documents"
        parts.setdefault(opening, []).append(f"- {_flat((s or p).text)} ({source})")
    order = (CORRECTION, ALSO, FROM_MEMORY)
    return "\n\n".join("\n".join([openings.get(o, o), *parts[o]]) for o in order if o in parts)
