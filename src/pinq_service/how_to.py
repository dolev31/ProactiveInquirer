"""The pages that tell HOW to do what a dossier says must be done: an option of the `dossier` format, off by
default (`Settings.dossier_how_to_pages`; docs/SEEK_DOSSIER.md "Pages that tell how").

The assessor asks of each passage whether it is a rule for this case, in calls of 40 passages that do not see
each other. A page on how to look something up is no rule, and the rule that needs it is often in another call, so
it is judged "no" and the caller reads what must be done and not with what. This step is one short call after the
result: it reads the passages of the result, and of every other page that was found the title and the first words,
and names the pages that tell how to do a step which the result requires. It sees no page that the run's own
searches did not find, and only such a page is returned: the source and access filters are those of every passage.

The pages stand in a part of their own (`DossierOut.how_to`), so no rule loses its place to one, and their
passages carry labels like any other. The other passages of a chosen page are looked up by its title, because a
search returns the passages that match and a page is only of use whole. That search gives the best `TITLE_K`
passages of any page: `HowToPageOut.cut` is false only when it shows that the page has no other passage, and what
it brings of other pages is neither returned nor counted as found, for nobody judged it. Whatever fails here
(`dossier.DossierRun.with_how_to`), the result stands without the pages and says so.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from pinq.types import EvidenceUnit
from pinq_service.answerer import unlabel
from pinq_service.brief import reply_objects
from pinq_service.models import HowToOut, HowToPageOut
from pinq_service.prompt_safety import compat_map, fill
from pinq_service.resolver import Lookup, Resolver

ROLE = "how_to"  # it runs on the planner's model, at the planner's URL and effort
PROMPT = "dossier_how_to_v1.txt"
FIELDS = frozenset({"need", "context", "pages", "titles", "most"})
MAX_TOKENS = 1000
TIMEOUT_S = 15.0  # one attempt; it took 3 s on average (207 requests, DeepSeek 4.1 Flash)
MIN_S = 4.0  # it is not started with less time than this before the deadline
FIRST_WORDS = 160  # characters of an other page that the model reads
TITLE_CHARS = 200
PAGE_CHARS = 3000  # of one page, returned
STEP_CHARS = 120
TITLE_K = 10  # passages asked for by a page's title
NOTE = "the rest of a page that tells how"

Key = tuple[str, str]  # (source, document)


@dataclass(frozen=True, slots=True)
class Page:
    key: Key
    title: str
    units: tuple[EvidenceUnit, ...]  # what was found of it, in the order it was found


def _key(u: EvidenceUnit) -> Key:
    return u.corpus_id.split("/", 1)[0], u.doc_id


def by_page(units: Iterable[EvidenceUnit]) -> dict[Key, Page]:
    of: dict[Key, list[EvidenceUnit]] = {}
    for u in units:
        of.setdefault(_key(u), []).append(u)
    return {k: Page(k, us[0].title, tuple(us)) for k, us in of.items()}


def others(found: Iterable[EvidenceUnit], shown: Collection[EvidenceUnit]) -> list[Page]:
    """The pages found of which the result shows nothing."""
    have = {_key(u) for u in shown}
    return [p for k, p in by_page(found).items() if k not in have]


def _plain(text: str) -> str:
    return unlabel(compat_map(text))


def messages(
    template: str,
    need: str,
    context: str,
    shown: Sequence[EvidenceUnit],
    pages: Sequence[Page],
    most: int,
) -> list[dict[str, str]]:
    have = [
        f'"{_plain(p.title)}"\n' + "\n".join(_plain(u.text) for u in p.units)
        for p in by_page(shown).values()
    ]
    titles = [
        f'T{i} "{_plain(p.title)[:TITLE_CHARS]}": '
        f"{' '.join(_plain(p.units[0].text).split())[:FIRST_WORDS]}"
        for i, p in enumerate(pages, start=1)
    ]
    values = {
        "need": _plain(need),
        "context": _plain(context) if context.strip() else "(none given)",
        "pages": "\n\n".join(have) or "(none)",
        "titles": "\n".join(titles),
        "most": str(most),
    }
    return [{"role": "user", "content": fill(template, values)}]


def _same(title: str) -> str:
    return " ".join(_plain(title).split()).casefold()


def parse(reply: str, pages: Sequence[Page], most: int) -> list[tuple[str, Page]] | None:
    """(step, page) of each listed page the reply names, once each; None when it has no list. The copied title
    decides: among 100 titles a label is easily off by a line. A label alone is taken only without a title."""
    items = next(
        (o["steps"] for o in reply_objects(reply) if isinstance(o.get("steps"), list)), None
    )
    if items is None:
        return None
    titled: dict[str, Page] = {}
    for p in pages:
        titled.setdefault(_same(p.title[:TITLE_CHARS]), p)
    out: dict[Key, tuple[str, Page]] = {}
    for x in items:
        if not isinstance(x, Mapping):
            continue
        label = re.fullmatch(r"T([0-9]{1,4})", str(x.get("page", "")))
        i = int(label[1]) - 1 if label else -1
        page = pages[i] if 0 <= i < len(pages) else None
        if title := _same(str(x.get("title") or "")):
            fits = page is not None and _same(page.title[:TITLE_CHARS]) == title
            page = page if fits else titled.get(title)
        if page:
            step = x.get("step")
            out.setdefault(page.key, (step if isinstance(step, str) else "", page))
    return list(out.values())[:most]


def within(units: Sequence[EvidenceUnit]) -> list[EvidenceUnit]:
    """The first passages of a page, as many as `PAGE_CHARS` holds and at least one."""
    out, used = list(units[:1]), len(units[0].text)
    for u in units[1:]:
        used += len(u.text)
        if used > PAGE_CHARS:
            break
        out.append(u)
    return out


# "T3" of the prompt's list, and the words that point at it
_LISTED = re.compile(r"(?:\b(?:see|on|in|from|page)\s+)*[\[(]?\bT(\d{1,4})\b[\])]?", re.I)


def unlisted(step: str, n: int, words: str) -> str:
    """`step` without the labels of the prompt's list of `n` titles, but for one that is a word of `words`."""

    def one(m: re.Match[str]) -> str:
        label = f"T{m[1]}"
        is_label = 1 <= int(m[1]) <= n and not re.search(rf"(?<!\w){label}(?!\w)", words, re.I)
        return "" if is_label else m.group()

    return " ".join(_LISTED.sub(one, step).split()).strip(" ,;:")


def gather(
    chosen: Sequence[tuple[str, Page]],
    resolver: Resolver,
    *,
    extend: bool,
    labels: Mapping[str, str],
    say: Callable[[str, Sequence[EvidenceUnit]], str],
) -> tuple[HowToOut, dict[str, str], int]:
    """The part of the result; the labels of its passages that have none in `labels` (uid -> label), which go on
    from there; and how many passages of these pages were found just now. The rest of each page is looked up by its
    title, all at once, within the run's own bounds. `extend`: the caller named no limit of tool calls, which would
    bound these too. `say`: a step as the result may say it, given the passages of its page."""
    titled = [(p.key, " ".join(p.title.split())[:TITLE_CHARS]) for _, p in chosen]
    items = [Lookup(t, (t,), k=TITLE_K, per_query=TITLE_K, note=NOTE) for _, t in titled if t]
    if extend:
        resolver.extend_calls(resolver.calls_of(items))
    before = len(resolver.trail)
    got = resolver.lookups(items)
    whole: set[Key] = set()  # the search for its title found it, and had no more to give
    asked = [k for k, t in titled if t]
    for key, entry, units in zip(asked, resolver.trail[before:], got, strict=False):
        ran = not entry.failed and all(status == "ok" for _, status in entry.calls)
        if ran and not entry.filled and any(_key(u) == key for u in units):
            whole.add(key)
    found, pages, new = by_page(resolver.units.values()), list[HowToPageOut](), dict[str, str]()
    n_new = 0
    for step, page in chosen:
        mine = found[page.key].units
        n_new += len(mine) - len(page.units)
        given = within(mine)
        for u in given:
            if u.uid not in labels:
                new.setdefault(u.uid, f"E{len(labels) + len(new) + 1}")
        pages.append(
            HowToPageOut(
                step=say(step, given),
                doc_id=page.key[1],
                title=page.title,
                labels=tuple(labels.get(u.uid) or new[u.uid] for u in given),
                evidence_ids=tuple(u.uid for u in given),
                cut=page.key not in whole or len(given) < len(mine),
            )
        )
    return HowToOut(pages=tuple(pages)), new, n_new
