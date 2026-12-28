"""The `dossier` result format: an answer, and what else the sources require in the caller's
situation although the need did not ask (docs/SEEK_DOSSIER.md).

Chosen per request (`want.format = "dossier"`) or per MCP connection (`/mcp?format=dossier`).
With any other format nothing here runs. `SeekDriver.execute` runs, in this order:

1. `opening`: before the first question, the need word for word (its first `k` passages are
   always read: the caller never works from less than its own first search) and, when a source
   has an applicability index (`ToolSpec.applies`), the need and each circumstance of the
   situation (a sentence, or a part of one that lists several) against it. No model call.
2. The Questioner's loop, unchanged. It is not told what step 1 found. With `dossier_questioner`
   "auto" it comes only after steps 3 to 5 ran over what step 1 found and the assessor said that
   this does not settle the request; steps 3 to 5 then run again over everything. Most requests
   take one step and are settled at once; one whose second question depends on the first answer is
   not, and the assessor sees that. With "directed", the default, what the assessor says is missing
   is searched for first, and one more call reads what that found with what may matter
   (`_directed`): the loop comes after that, only for what a document would state, and only when
   `dossier_max_questions` allows it questions.
3. `follow_up`: one planner call names the searches still missing (a document a passage names, a
   rule a detail of the situation could trigger); they are sent together. The documents that the
   need's own passages name are looked up whatever the planner says (`named_searches`: code).
   Lookups go deep (`DEEP_PER_QUERY`): a rule about the caller's case is often far down, because
   its words are not the caller's. With `dossier_screen_passages` a sort comes next: the
   `SCREEN_FIRST` passages the search ranked first are always read, with those that they name, and
   the screener, a short call per `SCREEN_PART` of the others, side by side, says which of those
   may matter. By default there is none: all that was found is judged.
4. `assess`: the assessor gives EVERY passage read a verdict (answers, applies, maybe, no), with an
   instruction, a quote, and whether it could change the outcome, for all but "no", and writes the
   answer: one call per `dossier_assess_part` passages, side by side. It is told which passages
   name which (`references`: code, by title, heading, file name or code; labels only).
   A later call or reading loses nothing: what applied stays (`_with_held`), and an answer with a
   source stands when a later reply has none, unless that reply calls a passage that it cites "no":
   then it is withdrawn (`_or_earlier`). Both are said. With "directed" an answer without a source
   is none (`_or_none`).
5. `check`: code, no model. A check is returned only with words that stand in its passage. An
   instruction that names a number or code its passage does not hold is not returned (the quote
   is, alone). A check that says nothing the answer does not say is dropped and counted.

**What is trusted.** The need, the situation and the passages are data in every prompt: fenced
(`answerer.render_items`: a nonce fence per passage), folded and with every label-shaped span
neutralised, as in the citing answerer's prompt. The assessor's reply is checked, not believed:
a quote is a slice of the unit's own text (`quote_in`), never the model's copy of it, widened to
whole sentences so that a "not" before it is not cut off.

**Failure.** A planner, a screener (each part of the sort) or an assessor that errors, is cut or sends
an empty reply is followed by the backup model (`dossier_backup_model`), once. A sort that still fails
costs passages of lower rank: what the search ranked first is read, as without it. A planner that still fails, is cut or has no time costs the follow-up only. An assessor
that does leaves the passages unjudged: the response is then the evidence format's digest, with
`dossier.status = "fallback"`. Nothing here raises for a model's or a source's failure, and
everything not done is named in `dossier.not_done`.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.resources import files
from itertools import chain, zip_longest
from typing import Any, Literal

from pinq.budget import BudgetExceeded
from pinq.types import Evidence, EvidenceUnit
from pinq_service import addition, ask, draft, how_to, markers
from pinq_service import check as checking
from pinq_service.answerer import cap_cited, render_items, unlabel
from pinq_service.brief import bfold, find_span, reply_objects, sentence_spans
from pinq_service.canon import scrub
from pinq_service.deadline import DeadlineExceeded, Stop, stopped_by
from pinq_service.guards import normalize_question
from pinq_service.linked import extract, group_targets, normal_form
from pinq_service.models import (
    AdditionOut,
    DossierCheckOut,
    DossierOut,
    DraftIn,
    HowToOut,
    LeftOutOut,
    LeftOutPointOut,
    ToldPointIn,
)
from pinq_service.page_words import shown, wrote
from pinq_service.prompt_safety import compat_map, fill, require_placeholders
from pinq_service.questioner import CORRECTION, JSON_OBJECT
from pinq_service.resolver import Lookup, Resolver, TrailEntry
from pinq_service.settings import BACKUP_OF, JSON_MODE_MODELS, Settings

DOSSIER_VERSION = "seek-dossier-v1"
PLANNER_ROLE = "planner"
ASSESSOR_ROLE = "assessor"
SCREENER_ROLE = "screener"
PLANNER_BACKUP_ROLE, ASSESSOR_BACKUP_ROLE = BACKUP_OF[PLANNER_ROLE], BACKUP_OF[ASSESSOR_ROLE]
SCREENER_BACKUP_ROLE = BACKUP_OF[SCREENER_ROLE]
PLAN_MAX_TOKENS = 1200
ASSESS_MAX_TOKENS = 6000  # a verdict for each of `dossier_max_passages`, and its checks
SCREEN_MAX_TOKENS = 3000
# A model call is started only with at least this much time before its limit.
MIN_S = {PLANNER_ROLE: 4.0, SCREENER_ROLE: 4.0, ASSESSOR_ROLE: 3.0}

# Of the time left for a role, what its own model may use while it has a backup model.
OWN_SHARE = 0.6
# The assessor's own model may use this much though its share is less: its backup is then asked at
# the end of the share, beside it, and its verdicts are used only when the own model's do not come.
# A call took 12 s at the median and 26 at most (1,382 calls), and over 4,000 written tokens 18.
ASSESS_OWN_S = 40.0
# A part of the sort, with its backup model's try: `OWN_SHARE` of it for the screener's own (which
# took 9 s at the 90th percentile on a free gateway and 17 s on a crowded one).
SCREEN_MAX_S = 25.0
# The plan: its backup is asked at `OWN_SHARE` of it, beside the planner, and the first to come is
# used. One after the other, both can be cut when the model provider is slow.
PLAN_MAX_S = 25.0

APPLIES_PER_QUERY = 3  # passages asked of the applicability index per sentence
SITUATION_K = 15  # passages the situation lookup may add
SITUATION_PER_QUERY = 30  # and when a sort follows: many rules share a person's subject
SITUATION_DEEP_K = 150
FOLLOW_UP_PER_QUERY = 2
FOLLOW_UP_K = 4  # the best of each form in each index
# With the sort (`Settings.dossier_screen_passages`) every search asks for this many instead, and
# all are kept.
DEEP_PER_QUERY = 10
REQUEST_SEARCHES = 3  # of the planner's, for the request itself; the situation has its own number
NAMED_SEARCHES = 4  # documents that the need's own passages name, looked up by name
MISSING_SEARCHES = 4  # directed: what the parts say is missing, each searched for as it is said
LAST_NEW = 20  # directed: new passages that the last call judges, beside what may matter
SCREEN_FIRST = 20  # passages read whatever the screener says: the search's first
SCREEN_PART = 30  # passages one screener call sorts; no more than this many found: none is sorted
PLANNER_PASSAGES = 30  # passages the planner reads when the lookups go deep
SENTENCE_MIN_CHARS = 8  # a shorter "sentence" of the situation is a fragment
QUERY_MAX_CHARS = 300
QUOTE_MIN_CHARS = 12
QUOTE_MAX_CHARS = 700
QUOTE_HEAD_CHARS = 200  # of a sentence longer than that, when the words quoted stand far into it
TEXT_MAX_CHARS = 400  # one sentence of an instruction, or an item of a list, as returned
INSTRUCTIONS_MAX = 4  # sentences of one check's instruction: the things its passage requires
MISSING_MAX = 4
ASK_USER_MAX = 2  # of several calls' questions to the person: each is asked for at most two
NAME_MIN_CHARS = 8  # a shorter title is a word other texts use, not a name
CODE_MIN_CHARS = 4
TITLE_MAX_CHARS = 300  # of a title, when looking for what other texts call its document

NOTE_FLOOR = "the need, word for word"
NOTE_SITUATION = "the situation, against what each passage applies to"
NOTE_FOLLOW_UP = "follow-up"
NOTE_MISSING = "what the first reading says is missing"
QUESTION = ""  # `TrailEntry.lookup` of the Questioner's questions
LOOKUPS = {
    NOTE_FLOOR: "the request itself",
    NOTE_SITUATION: "the situation",
    NOTE_FOLLOW_UP: "a follow-up",
    NOTE_MISSING: "what was missing",
    QUESTION: "a question",
}
NOT_SENT = "max_tool_calls was reached"
NO_TIME, NO_MONEY = "too little time was left", "the cost limit was reached"
STANDS = "an earlier answer is given: the last reading of the passages gave none"
# In the response's `warnings`: nothing is left undone, and the result has no answer.
WITHDRAWN = (
    "an earlier answer was withdrawn after more was read: a later reading judged that a passage it "
    "cites does not apply, and gave no answer"
)

Verdict = Literal["answers", "applies", "maybe", "no"]
VERDICTS: tuple[Verdict, ...] = ("answers", "applies", "maybe", "no")
_ORDER = {"applies": 0, "answers": 1, "maybe": 2}
DEEP_FROM = 100  # a service that may read more passages than this looks deep for them


def even_parts(n: int, size: int) -> list[range]:
    """`n` things in as few parts of at most `size` as it takes (0: in one), as even as can be: they
    are sent side by side, and the largest is the wait."""
    parts = max(-(-n // size), 1) if size else 1
    least, more = divmod(n, parts)
    cuts = [i * least + min(i, more) for i in range(parts + 1)]
    return [range(a, b) for a, b in zip(cuts, cuts[1:], strict=False)]


def looks_deep(settings: Settings) -> bool:
    """Whether every search asks for more than a model can read in one call: a sort, or several
    calls side by side, reads them."""
    return settings.dossier_screen_passages > 0 or settings.dossier_max_passages > DEEP_FROM


def sort_calls(settings: Settings) -> int:
    """The most model calls that one request has in flight at once: a sort's, or a reading's."""
    s = settings
    reach = max(s.dossier_screen_passages, s.dossier_max_passages)
    sort = len(even_parts(reach, SCREEN_PART)) if s.dossier_screen_passages else 0
    each = 2 if s.dossier_backup(ASSESSOR_ROLE) else 1  # the backup's beside the own (`_own_first`)
    return max(sort, each * len(even_parts(s.dossier_max_passages, s.dossier_assess_part)))


@dataclass(frozen=True, slots=True)
class Template:
    name: str
    text: str
    sha: str  # sha256 of the file's bytes: its prompt hash (run identity)


def _load(name: str, file: str, fields: frozenset[str]) -> Template:
    raw = (files("pinq_service") / "prompts" / file).read_bytes()
    text = raw.decode("utf-8")
    require_placeholders(text, fields, file)
    return Template(name, text, hashlib.sha256(raw).hexdigest())


_PROMPT_FIELDS = frozenset({"need", "context", "passages", "nonce"})
SCREEN_TEMPLATE = _load("seek_dossier_screen", "dossier_screen_v1.txt", _PROMPT_FIELDS)
FOLLOW_UP_TEMPLATE = _load(
    "seek_dossier_follow_up", "dossier_followup_v1.txt", _PROMPT_FIELDS | {"max_searches"}
)
VERDICTS_TEMPLATE = _load(
    "seek_dossier_verdicts", "dossier_verdicts_v2.txt", _PROMPT_FIELDS | {"references"}
)
LAST_TEMPLATE = _load(
    "seek_dossier_last",
    "dossier_last_v1.txt",
    _PROMPT_FIELDS | {"references", "judged", "unjudged"},
)
DOSSIER_TEMPLATES = (FOLLOW_UP_TEMPLATE, SCREEN_TEMPLATE, VERDICTS_TEMPLATE)
HOW_TO_TEMPLATE = _load("seek_dossier_how_to", how_to.PROMPT, how_to.FIELDS)
DRAFT_TEMPLATE = _load("seek_dossier_draft", draft.PROMPT, draft.FIELDS)
DRAFT_QUESTIONS_TEMPLATE = _load(
    "seek_dossier_draft_questions", draft.QUESTIONS_PROMPT, draft.QUESTIONS_FIELDS
)
DRAFT_MEMORY_TEMPLATE = _load(
    "seek_dossier_draft_memory", draft.MEMORY_PROMPT, draft.QUESTIONS_FIELDS
)


ADDITION_TEMPLATE = _load("seek_dossier_addition", addition.PROMPT, addition.FIELDS)
ASK_TEMPLATE = _load("seek_dossier_ask", ask.QUESTIONS_PROMPT, ask.QUESTIONS_FIELDS)
ASK_DRAFT_TEMPLATE = _load("seek_dossier_ask_draft", ask.PROMPT, ask.FIELDS)
CHECK_TEMPLATE = _load("seek_dossier_check", checking.PROMPT, checking.FIELDS)


def _first_step(reply: DraftIn) -> Template:
    """What decides whether to look, for a draft that `asks_first`."""
    return DRAFT_QUESTIONS_TEMPLATE if reply.searched else DRAFT_MEMORY_TEMPLATE


def templates_of(settings: Settings, reply: DraftIn | None = None) -> tuple[Template, ...]:
    """The prompts that a run with these settings can send."""
    checks = (CHECK_TEMPLATE,) if settings.dossier_check_points else ()
    if reply is not None and reply.mode == "addition":
        return (ADDITION_TEMPLATE,)
    if reply is not None and reply.mode == "ask":
        others = (FOLLOW_UP_TEMPLATE,) if settings.dossier_ask_askers > 1 else ()
        return (ASK_TEMPLATE, *others, ASK_DRAFT_TEMPLATE, *checks)
    out = DOSSIER_TEMPLATES
    if settings.dossier_questioner == "directed":
        out += (LAST_TEMPLATE,)
    if settings.dossier_how_to_pages:
        out += (HOW_TO_TEMPLATE,)
    if reply is None:
        return out
    asks = (_first_step(reply),) if reply.asks_first else ()
    return (*asks, *out, *((DRAFT_TEMPLATE, *checks) if reply.searched else ()))


# --------------------------------------------------------------------- 1. the opening lookups


_LISTED = re.compile(r"[,;:]\s+")
LISTED_MIN_WORDS = 2  # a shorter part of a list is no circumstance: "however", "Monday"


def _circumstances(sentence: str) -> list[str]:
    """The parts of a sentence that lists several ("small supplier, first contract, customer is a
    ministry"), else the sentence. Looked up as one, they are found by what they have in common."""
    parts = [p for p in _LISTED.split(sentence) if len(p.split()) >= LISTED_MIN_WORDS]
    return parts if len(parts) > 1 else [sentence]


def situation_queries(context: str, limit: int) -> tuple[str, ...]:
    """What is looked up of the situation, in order: its circumstances, each once (compared as
    questions are), without fragments. When those are more than `limit`, its sentences, at most
    `limit`."""
    return _situation(context, limit)[0]


def situation_left_out(context: str, limit: int) -> list[str]:
    """One sentence for each kind of thing the situation says that `situation_queries` leaves out."""
    queries, texts = _situation(context, limit)
    n = len(texts)
    out = []
    if n > len(queries):
        out.append(
            f"{n - len(queries)} of {n} sentences of the situation were not searched for "
            f"(this service searches for at most {limit})"
        )
    if cut := sum(len(t) > QUERY_MAX_CHARS for t in texts[: len(queries)]):
        out.append(
            f"{cut} of {n} sentences of the situation were searched for by the first "
            f"{QUERY_MAX_CHARS} characters only"
        )
    return out


def _situation(context: str, limit: int) -> tuple[tuple[str, ...], list[str]]:
    """The queries, and the whole texts of which they are the first ones."""
    lines = [
        " ".join(line.split())
        for a, b in sentence_spans(context)
        for line in context[a:b].splitlines()
    ]

    def once(texts: Iterable[str]) -> list[str]:
        out: dict[str, str] = {}
        for text in texts:
            key = normalize_question(text[:QUERY_MAX_CHARS])
            if len(text) >= SENTENCE_MIN_CHARS and key:
                out.setdefault(key, text)
        return list(out.values())

    parts = once(p for line in lines for p in _circumstances(line))
    if len(parts) > limit:
        parts = once(lines)
    return tuple(p[:QUERY_MAX_CHARS] for p in parts[:limit]), parts


def opening(need: str, context: str, settings: Settings, *, applies: bool) -> tuple[Lookup, ...]:
    """The lookups made before the first question. `applies`: some source has an applicability
    index."""
    deep = looks_deep(settings)
    k = max(settings.k, DEEP_PER_QUERY) if deep else settings.k
    floor = Lookup(need, (need,), k=k, per_query=k, note=NOTE_FLOOR)
    if not applies or settings.dossier_situation_queries == 0:
        return (floor,)
    situation = situation_queries(context, settings.dossier_situation_queries)
    queries = tuple(dict.fromkeys((need, *situation)))
    return (
        floor,
        Lookup(
            "What applies to this situation?",
            queries,
            k=min(SITUATION_PER_QUERY * len(queries), SITUATION_DEEP_K) if deep else SITUATION_K,
            per_query=SITUATION_PER_QUERY if deep else APPLIES_PER_QUERY,
            plain=False,
            applies=True,
            note=NOTE_SITUATION,
        ),
    )


# --------------------------------------------------------------------- 2. what the models read


def ranked(resolver: Resolver, first: int) -> list[str]:
    """Every passage found (uid), by search rank alone: the need's own first `first` (the first
    trail entry's), then what each search ranked first, then second, ... An entry holds its
    searches' passages merged by rank, so a round takes as many from it as it made searches."""
    if not resolver.trail:
        return []
    order = list(resolver.trail[0].new_uids[:first])
    left = [(e.new_uids, max(len(e.calls), 1)) for e in resolver.trail]
    left[0] = (left[0][0][first:], left[0][1])
    while left:
        order += [uid for uids, n in left for uid in uids[:n]]
        left = [(uids[n:], n) for uids, n in left if len(uids) > n]
    return order


def _in_order(resolver: Resolver, chosen: Collection[str]) -> list[EvidenceUnit]:
    """The units `chosen` names, in the order the run found them."""
    return [u for uid, u in resolver.units.items() if uid in chosen]


def passages_to_read(resolver: Resolver, limit: int, first: int) -> list[EvidenceUnit]:
    """The first `limit` of `ranked`, in the order the run found them: what is left out is
    decided by the search ranks only."""
    return _in_order(resolver, set(ranked(resolver, first)[:limit]))


def nonce_for(secret: str, need: str, units: Sequence[EvidenceUnit]) -> str:
    """`answerer.NONCE_SCHEME` over the need and the units a prompt shows."""
    if not secret:
        raise ValueError("nonce_secret must not be empty")
    msg = f"{need}\x00{Evidence.of(list(units)).subset_hash}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()[:16]


def _messages(
    template: Template,
    need: str,
    context: str,
    units: Sequence[EvidenceUnit],
    settings: Settings,
    **extra: str,
) -> list[dict[str, str]]:
    nonce = nonce_for(settings.answer_nonce_secret.get_secret_value(), need, units)
    labels = [f"E{i}" for i in range(1, len(units) + 1)]
    values = {
        "need": unlabel(compat_map(need)),
        "context": unlabel(compat_map(context)) if context.strip() else "(none given)",
        # compat: "10²" is shown as "10^2", the form quotes and values are compared in
        "passages": render_items(labels, units, nonce, settings.unit_chars, compat=True)
        or "(no passage was found)",
        "nonce": nonce,
        **extra,
    }
    return [{"role": "user", "content": fill(template.text, values)}]


# --------------------------------------------------------------------- 3. the follow-up


@dataclass(frozen=True, slots=True)
class Search:
    query: str
    forms: tuple[str, ...]  # what is sent: the query, or with and without the organisation


def _forms(query: str, organisation: str) -> tuple[str, ...]:
    """A search about the person's case is made twice. With the organisation's name a word search
    ranks that organisation's pages first, whatever they are about, so it misses the rule of a
    regulator or an insurer; without the name it misses the organisation's own."""
    name = rf"(?<![^\W_]){re.escape(organisation)}(?![^\W_])"  # "IT" is no part of "permit"
    alone = " ".join(re.sub(name, " ", query, flags=re.IGNORECASE).split())
    return (f"{organisation} {alone}", alone) if organisation and alone else (query,)


def parse_searches(text: str, *, limit: int, asked: Sequence[str]) -> list[Search] | None:
    """The planner's searches, or None when the reply is malformed: what the request itself still
    needs (`searches`, at most `REQUEST_SEARCHES`), then what the person's case could trigger
    (`situation`, at most `limit`). Two lists, because a model that writes one fills it with the
    request. One already asked in this run (compared as questions are) or repeated is dropped."""

    def listed(o: dict[str, Any]) -> bool:
        return isinstance(o.get("situation"), list) or isinstance(o.get("searches"), list)

    obj = next((o for o in reply_objects(text) if listed(o)), None)
    if obj is None:
        return None
    seen = {normalize_question(q) for q in asked}
    named = obj.get("organisation")
    named = _clean(named)[:QUERY_MAX_CHARS] if isinstance(named, str) else ""
    out: list[Search] = []
    for name, most in (("searches", min(limit, REQUEST_SEARCHES)), ("situation", limit)):
        items, taken = obj.get(name), 0
        for item in items if isinstance(items, list) else ():
            query = item.get("query") if isinstance(item, dict) else item
            if not isinstance(query, str) or taken >= most:
                continue
            query = _unhashed(_clean(query))[:QUERY_MAX_CHARS]
            key = normalize_question(query)
            if key and key not in seen:
                seen.add(key)
                taken += 1
                out.append(Search(query, _forms(query, named if name == "situation" else "")))
    return out


def follow_up_lookups(
    searches: Sequence[Search], *, applies: bool, deep: bool = False, note: str = NOTE_FOLLOW_UP
) -> tuple[Lookup, ...]:
    return tuple(
        Lookup(
            s.query,
            s.forms,
            # deep: all that its searches find (each form in the text and in the index)
            k=DEEP_PER_QUERY * len(s.forms) * (1 + applies) if deep else FOLLOW_UP_K,
            per_query=DEEP_PER_QUERY if deep else FOLLOW_UP_PER_QUERY,
            applies=applies,
            note=note,
        )
        for s in searches
    )


def _name_key(query: str) -> str:
    return normal_form(query).removeprefix("the ")


def named_searches(units: Sequence[EvidenceUnit], *, asked: Sequence[str]) -> list[str]:
    """The documents that the text of `units` refers to ("subject to the conditions in ...", "see ...":
    `linked.extract`, code), by name: what the text makes a condition before what it mentions, at most
    `NAMED_SEARCHES`, none that was `asked`. The planner is asked for them too, and can miss one."""
    seen = {_name_key(q) for q in asked}
    names = [t.text for t in group_targets(extract(units).cues) if _name_key(t.text) not in seen]
    return names[:NAMED_SEARCHES]


def named_lookups(names: Sequence[str]) -> tuple[Lookup, ...]:
    """By name, in the text alone: a name is no circumstance for the applicability index."""
    return tuple(
        Lookup(n, (n,), k=DEEP_PER_QUERY, per_query=DEEP_PER_QUERY, note=NOTE_FOLLOW_UP)
        for n in names
    )


def parse_kept(text: str, n: int) -> list[int] | None:
    """The passages a screener keeps of the `n` it was shown (from 0, each once, in its order),
    or None when the reply is malformed: also when an entry does not say which passage it keeps,
    since a rule dropped here is read by nobody."""
    obj = next((o for o in reply_objects(text) if isinstance(o.get("keep"), list)), None)
    if obj is None:
        return None
    kept = [_kept(entry, n) for entry in obj["keep"]]
    return list(dict.fromkeys(i for of in kept for i in of)) if all(kept) else None


_BETWEEN_LABELS = re.compile(
    r"\s*(?:[,;/&]|\band\b)\s*|(?<=\])\s*(?=\[)|\s+(?=\[?E)", re.IGNORECASE
)
_LABEL_RANGE = re.compile(
    r"\[?\s*E?\s*(\d{1,4})\s*\]?\s*(?:[-\u2013]|to)\s*\[?\s*E?\s*(\d{1,4})\s*\]?", re.IGNORECASE
)
# "E7: Fees", "[E7] Fees", "7. Fees": a label, then the passage's title, which holds no label
_LABEL_FIRST = re.compile(
    r"(\[?\s*E\s*\d{1,4}\s*\]?|\d{1,4}(?=\s*[:.)]\s))(?![\w])(?!.*\bE\s?\d)", re.IGNORECASE
)


def _kept(entry: object, n: int) -> list[int]:
    """The passages one entry of `keep` names, in any of the forms models write; [] when it does
    not say which."""
    if isinstance(entry, dict):
        entry = next(
            (entry[k] for k in ("passage", "label", "passages", "labels") if k in entry), None
        )
    if isinstance(entry, list):
        each = [_kept(e, n) for e in entry if not isinstance(e, (dict, list))]
        return [i for of in each for i in of] if len(each) == len(entry) and all(each) else []
    named: list[object] = [entry]
    if isinstance(entry, str) and not _LABEL.fullmatch(entry.strip()):
        text = entry.strip()
        if (m := _LABEL_RANGE.fullmatch(text)) and int(m.group(1)) < int(m.group(2)) <= n:
            named = list(range(int(m.group(1)), int(m.group(2)) + 1))
        elif m := _LABEL_FIRST.match(text):
            named = [m.group(1)]
        else:
            named = list(_BETWEEN_LABELS.split(text))
    found = [_index(value, n) for value in named]
    return [i for i in found if i is not None] if None not in found else []


# --------------------------------------------------------------------- 4. the verdicts


# Numbering in front of a title ("Section 8: ", "4.2 ", "Annex B - "): a text names the rest.
_NUMBERING = re.compile(
    r"(?:(?:section|part|chapter|annex|appendix|article|schedule|item)\s+)?"
    r"(?:\d[\d.]*|[ivxlc]{1,6}|[a-z])\s*[:.)\-]+\s+|\d[\d.]*\s+"
)
# An indexed file's title: its path, then ": " and the heading of the section (localdocs.py). A caller's
# source can put the page between them, and the headings above it (CUGA's: "fares.pdf, page 3: Travel › Fares").
_FILE = re.compile(
    r"(?:\S*/)?([^\s/:]+\.(?:md|markdown|html?|txt|pdf|docx?|rst))(?:, page \d+)?(?::\s+|$)"
)
_ABOVE = " › "
_CODE = re.compile(r"(?=[^\s]*\d)(?=[^\s]*[a-z])[a-z0-9]+(?:[-/._][a-z0-9]+)*")


def _names(title: str) -> tuple[str, ...]:
    """What another text would call the document with this title: its file's name, the title or
    the section's heading (two words or more) with and without its numbering, and each code in
    it ("Form HR-204: leave" -> "hr-204")."""
    folded = " ".join(_folded(title[:TITLE_MAX_CHARS]).split())
    file = _FILE.match(folded)
    head = folded[file.end() :].rsplit(_ABOVE, 1)[-1] if file else folded
    number = _NUMBERING.match(head)
    phrases = (head, head[number.end() :] if number else head)
    return tuple(
        dict.fromkeys(
            [
                *([file.group(1)] if file else []),
                *(p for p in phrases if " " in p and len(p) >= NAME_MIN_CHARS),
                *(c for c in _CODE.findall(head) if len(c) >= CODE_MIN_CHARS),
            ]
        )
    )


_WORD = re.compile(r"[^\W_]+")


def _stands_in(name: str, text: str) -> bool:
    """Whether `name` stands in `text` and is not a part of longer words."""
    at = text.find(name)
    while at >= 0:
        end = at + len(name)
        if not (text[at - 1 : at].isalnum() or text[end : end + 1].isalnum()):
            return True
        at = text.find(name, at + 1)
    return False


def named_in(
    units: Sequence[EvidenceUnit], by: Sequence[EvidenceUnit] | None = None
) -> dict[int, tuple[int, ...]]:
    """Which passages name which, by title or by a code in the title: {index named: the indexes
    of the passages (`by`: all of `units` unless given) whose text names it}. Code, not a model. A
    name that stands in most of the passages is their subject, not a reference, and is left out."""
    by = units if by is None else by
    texts = [" ".join(_folded(u.text).split()) for u in by]
    with_word: dict[str, set[int]] = {}
    for j, text in enumerate(texts):
        for word in _WORD.findall(text):
            with_word.setdefault(word, set()).add(j)
    everywhere, nowhere = set(range(len(by))), set[int]()
    most = max(3, len(by) // 4)
    out: dict[int, tuple[int, ...]] = {}
    for i, unit in enumerate(units):
        found: set[int] = set()
        for name in _names(unit.title):
            # only a text with every word of the name is looked at: a title can hold 60 codes
            holding = [with_word.get(word, nowhere) for word in _WORD.findall(name)]
            hits = {j for j in everywhere.intersection(*holding) if _stands_in(name, texts[j])}
            hits = {j for j in hits if by[j].title != unit.title}
            if len(hits) <= most:
                found |= hits
        if found:
            out[i] = tuple(sorted(found))
    return out


def references(units: Sequence[EvidenceUnit]) -> str:
    """`named_in` as the prompt shows it: labels only, so no text of a source is repeated."""
    lines = (
        f"E{i + 1} is named in {', '.join(f'E{j + 1}' for j in by)}."
        for i, by in named_in(units).items()
    )
    return "\n".join(lines) or "(none)"


@dataclass(frozen=True, slots=True)
class Judgement:
    index: int  # of the passage read, from 0
    verdict: Verdict
    instructions: tuple[str, ...]  # one per thing the passage requires, each checked by itself
    quote: str  # the model's copy: checked, never returned
    decides: bool = True  # it could change what the person gets or must do first; False: it only
    # tells how things go then. Not said: True, and the order is the verdicts'


@dataclass(frozen=True, slots=True)
class Assessment:
    answer: str
    settled: bool  # the reply's word for it; without one, an answer and nothing missing
    missing: tuple[str, ...]
    ask_user: tuple[str, ...]  # about the person: no document can say it
    judgements: tuple[Judgement, ...]  # at most one per passage, in passage order


_LABEL = re.compile(r"\[?\s*E?\s*0*(\d{1,4})\s*\]?", re.IGNORECASE)


def _index(value: object, n: int) -> int | None:
    m = _LABEL.fullmatch(str(value).strip()) if isinstance(value, (str, int)) else None
    i = int(m.group(1)) if m else 0
    return i - 1 if 1 <= i <= n else None


def _clean(text: str) -> str:
    """A model's string as one line that every protocol can carry: no lone surrogate, no control
    character."""
    kept = (c for c in scrub(text) if c.isspace() or unicodedata.category(c) != "Cc")
    return " ".join("".join(kept).split())


# "(E120)" reads "(E#120)" in a prompt, so that no text of a source looks like a label
# (`markers.neutralise`); a model copies it so. In square brackets it stays: a label looks so.
_HASHED = re.compile(r"(?<![\[【⟦⟨])(?<![\[【⟦⟨]\s)([Ee])#(?=\s*\d)")


# "(see [E1], [E2])": goes as a whole when the markers do; other brackets stay ("init()")
_SEE_LABELS = re.compile(
    r"\s*\((?:(?:see(?:\s+also)?|per|from|in|cf\.?)\s+)?(?:\[E\d+\](?:\s|,|;|&|and\b|or\b)*)+\)",
    re.I,
)


def _unhashed(text: str) -> str:
    return _HASHED.sub(r"\1", text)


def _text(value: object, limit: int = TEXT_MAX_CHARS) -> str:
    """A model's string as one line without citation markers (the service adds its own)."""
    said = _clean(value) if isinstance(value, str) else ""
    said = _SEE_LABELS.sub("", markers.normalize(said, set(markers.used(said))))
    flat = _unhashed(markers.strip(said))
    return flat if len(flat) <= limit else flat[:limit].rsplit(" ", 1)[0] + "…"


def _instructions(value: object) -> tuple[str, ...]:
    """An entry's `do`: a list of sentences, or one string."""
    items = [_text(v) for v in (value if isinstance(value, list) else [value])]
    return tuple(dict.fromkeys(v for v in items if v))[:INSTRUCTIONS_MAX]


def _items(value: object) -> tuple[str, ...]:
    """`missing` and `ask_user`: a list of short lines."""
    found = (_text(v) for v in (value if isinstance(value, list) else []))
    return tuple(dict.fromkeys(v for v in found if v))[:MISSING_MAX]


def own_labels(units: Sequence[EvidenceUnit], *said: str) -> frozenset[str]:
    """The labels of `units` in a prompt that are a word of none of them, nor of `said`, however it
    is written there ("E-10", "E 10"): a reply that has one without brackets where it names its
    source (`markers.bracket_bare`) means the passage. "Form E7" of a passage is a form."""
    words = compat_map("\n".join((*said, *(f"{u.title}\n{u.text}" for u in units))))
    taken = {f"E{int(m)}" for m in re.findall(r"(?<!\w)[Ee][\s\W]?(\d{1,6})(?!\w)", words)}
    return frozenset(f"E{i}" for i in range(1, len(units) + 1)) - taken


def parse_assessment(
    text: str, n: int, labels: Collection[str] = frozenset(), *, to_judge: bool = True
) -> Assessment | None:
    """The assessor's reply over `n` passages, or None when it is malformed: no object with a
    `passages` list and an `answer`, or no verdict for any passage (it was not read as asked, and
    its answer is no better). An entry that names no passage, repeats one or has an unknown
    verdict is ignored (the passage then counts as not judged). `labels` (`own_labels`) are
    citations without brackets too, of a passage that the reply does not call "no". `to_judge`:
    False when the prompt asked for no verdict, and a reply without one is as asked."""
    obj = next(
        (o for o in reply_objects(text) if isinstance(o.get("passages"), list) and "answer" in o),
        None,
    )
    if obj is None or not isinstance(obj["answer"], (str, type(None))):
        return None

    said: dict[int, tuple[Verdict, dict[str, Any]]] = {}
    for item in obj["passages"]:
        if not isinstance(item, dict):
            continue
        i = _index(item.get("passage"), n)
        verdict = str(item.get("verdict", "")).strip().lower()
        if i is not None and i not in said and verdict in VERDICTS:
            said[i] = verdict, item  # type: ignore[assignment]
    for label in obj["no"] if isinstance(obj.get("no"), list) else []:
        i = _index(label, n)
        if i is not None:
            said.setdefault(i, ("no", {}))
    own = set(labels)
    used = own - {f"E{i + 1}" for i, (verdict, _) in said.items() if verdict == "no"}

    def cited(value: Any, valid: set[str]) -> Any:
        """A string of the reply, or a list of them, with its bare labels in brackets."""
        if isinstance(value, list):
            return [cited(v, valid) for v in value]
        return markers.bracket_bare(value, valid) if isinstance(value, str) else value

    found = {
        i: Judgement(
            i,
            verdict,
            _instructions(cited(item.get("do"), used)),
            quote if isinstance(quote := item.get("quote"), str) else "",
            item.get("decides") is not False,
        )
        for i, (verdict, item) in said.items()
    }
    if n and to_judge and not found:
        return None
    missing = _items(cited(obj.get("missing"), own))
    answer = cited(_clean(obj["answer"] or ""), used)
    settled = obj.get("settled")
    return Assessment(
        answer=answer,
        settled=bool(answer) and (settled if isinstance(settled, bool) else not missing),
        missing=missing,
        ask_user=_items(cited(obj.get("ask_user"), own)),
        judgements=tuple(found[i] for i in sorted(found)),
    )


def _of_the_whole(a: Assessment, part: Sequence[int], n: int) -> Assessment:
    """The assessment of the passages `part` (indexes into a reading of `n`), whose prompt labelled
    them from E1, with the indexes and labels of the whole. A label the prompt did not show is made
    one that no passage has, and is then removed and counted like any other."""

    def label(m: re.Match[str]) -> str:
        i = int(m.group()[2:-1])
        return f"[E{part[i - 1] + 1 if 1 <= i <= len(part) else n + 1 + i}]"

    answer = markers.normalize(a.answer, set(markers.used(a.answer)))
    return replace(
        a,
        answer=markers.MARKER.sub(label, answer),
        judgements=tuple(replace(j, index=part[j.index]) for j in a.judgements),
    )


# --------------------------------------------------------------------- 5. the checks, in code

_VALUE = re.compile(r"[^\W_]+(?:[-/.,:_][^\W_]+)*")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# What a number is joined to and stays that number ("14-day", "14-year-old", "3-bedroom"). Any other
# word behind a dash makes it another code: "204-EXT" is not "204".
_UNIT_WORD = (
    r"(?:(?:day|night|week|month|year|yr|hour|hr|minute|min|second|sec|quarter|term|semester|decade"
    r"|euro|dollar|pound|cent|percent|degree|volt|amp|watt|kilowatt|megawatt|gram|kilogram|kilo|ton"
    r"|tonne|ounce|lb|inch|yard|mile|acre|hectare|gallon|pint"
    r"|(?:centi|milli|kilo)?(?:meter|metre)|(?:centi|milli)?(?:liter|litre)"
    r"|person|man|member|employee|worker|player|parent|bed|bedroom|room|seat|seater|car|door|wheel"
    r"|floor|storey|story|stage|step|phase|part|point|page|word|line|digit|character|star|tier|item"
    r"|unit|piece|pack|dose|session|lesson|course|credit|fold|way)s?"
    r"|foot|feet|people|children|odd|plus|strong|mm|cm|km|mg|kg|ml|cl|kw|kwh|kn|kpa|ft|oz|mb|gb"
    r"|eur|usd|gbp|chf)(?![^\W_])"
)
_JOINED_UNIT = re.compile(rf"(?<=\d)-{_UNIT_WORD}(?:-[^\W\d_]+)*$")
_DASHED_WORDS = re.compile(r"(?<=\d)[\u2014\u2015](?=[^\W\d_])")  # "costs 45—unless": no hyphen
_DIGIT = re.compile(r"\d")
_ORDINAL = re.compile(r"(?<=\d)(?:st|nd|rd|th)$")
_NUMBER_WORDS = {
    str(i): w
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}


def _folded(text: str) -> str:
    """`brief.bfold` (case, dashes, compatibility forms), dashes as "-", no thousands commas."""
    return _THOUSANDS.sub("", bfold(text).replace("\ue000", "-").replace("\ue001", "-"))


def _valued(text: str) -> str:
    """`_folded`, as values are looked for in it."""
    return _folded(_DASHED_WORDS.sub(" ", text))


def _token(found: str) -> str:
    """ "1st" -> "1", "14-day" -> "14", "10-20-day" -> "10-20"; a code stays whole."""
    if _DIGIT.search(found) is None:  # nearly every word: nothing to take off
        return found
    found = _ORDINAL.sub("", found)
    number = _JOINED_UNIT.sub("", found)
    return found if re.search(r"[^\W\d_]", number) else number


def _tokens(folded: str) -> set[str]:
    return {_token(t) for t in set(_VALUE.findall(folded))}


def values(text: str) -> list[str]:
    """The numbers and codes in `text` (tokens with a digit: "J-5900-41", "5129.30", "28"),
    folded, each once, in order."""
    return _values(_valued(text))


def _values(folded: str) -> list[str]:
    found = (_token(t) for t in _VALUE.findall(folded))
    return list(dict.fromkeys(t for t in found if any(c.isdigit() for c in t)))


# "1.3. " or "4) " before a sentence: the document's own numbering, not a value of the rule
_SECTION_NUMBER = re.compile(
    r"(?:^|\n|(?<=[.!?;:])\s)\s*\d{1,3}(?:\.\d{1,3})*[.)]\s+(?=[^\W\d_a-z])"
)


def _unnumbered(text: str) -> str:
    return _SECTION_NUMBER.sub(" ", text)


# A number may stand against its unit or its currency: "12kg" holds "12", "EUR85.20" holds "85.20".
_UNIT = (
    r"(?:mm|cm|m|km|mg|g|kg|t|ml|cl|l|kw|kwh|kn|pa|kpa|h|hrs?|min|s|am|pm|ft|in|lbs?|oz|mb|gb|k"
    r"|eur|usd|gbp|chf|st|nd|rd|th)"
)
_BEFORE = (
    r"(?:(?<![^\W_])(?<![^\W_][-/._:])|"
    + "|".join(rf"(?<=\b{c})" for c in ("eur", "usd", "gbp", "chf", "rs"))
    + ")"
)
_AFTER_LETTER = r"(?![^\W_])(?![-/_:.]\d)"
_AFTER_DIGIT = (
    rf"(?:(?![^\W_])|(?={_UNIT}(?![^\W_])))"
    # "14-day" holds "14"; "204-b" and "204-ext" are other codes
    rf"(?![-/._:]\d)(?![/_:][^\W\d_]{{1,2}}(?![^\W_]))(?!-(?!{_UNIT_WORD})[^\W\d_])"
)


def _written(value: str) -> re.Pattern[str]:
    """`value` as a text may write it: with a space at a dash, or between a number and its
    letters ("12m", "12 m"), and as a whole: "hr-204" does not hold "r-204"."""
    parts = re.findall(r"\d+|[^\W\d_]+|[\W_]", value)
    out = ""
    for before, part in zip(["", *parts], parts, strict=False):
        near = before.isdigit() and part.isalpha() or "-" in (before, part) and before
        out += (r"\s?" if near else "") + re.escape(part)
    return re.compile(_BEFORE + out + (_AFTER_DIGIT if value[-1:].isdigit() else _AFTER_LETTER))


# --- a value made of numbers, written another way

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?![^\W_])\.?"
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DAY = r"(?<![\d.,/:])\d{1,2}(?:st|nd|rd|th)?"
# "1 May 2024", "the 1st of May", "1 to 5 May", "May 1st, 2024", "May 1-5", "May 2024"
_DATE_IN_WORDS = re.compile(
    rf"(?:(?P<a>{_DAY})\s?(?:-|to|and|until)\s?)?(?P<b>{_DAY})(?:\s+of)?[\s-]*(?P<m>{_MONTH})"
    rf"(?:[\s,-]*(?P<y>\d{{4}})(?!\d))?"
    rf"|(?<![^\W_])(?P<m2>{_MONTH})[\s-]*(?P<c>\d{{1,2}}(?:st|nd|rd|th)?)(?![\d:]|[.,]\d)"
    rf"(?:\s?(?:-|to|and|until)\s?(?P<d>{_DAY})(?!\d))?(?:[\s,]+(?P<y2>\d{{4}})(?!\d))?"
    rf"|(?<![^\W_])(?P<m3>{_MONTH})[\s,-]*(?P<y3>\d{{4}})(?!\d)"
)
# "2024-05-01", "2024-05", "1/5/2024", "1.5.24", "5/2024", "1/5"
_DATE_IN_DIGITS = re.compile(
    r"(?<![\d.,/:-])(?:(\d{4})([-/.])(\d{1,2})\2(\d{1,2})|(\d{4})[-/](\d{1,2})"
    r"|(\d{1,2})([-/.])(\d{1,2})\8(\d{4}|\d{2})|(\d{1,2})/(\d{4})|(\d{1,2})/(\d{1,2}))"
    r"(?![-/.,:]?\d)"
)
Date = tuple[int | None, int, int | None]  # year, month, day


def _in_words(m: re.Match[str]) -> set[Date]:
    g = m.groupdict()
    month = _MONTHS.index((g["m"] or g["m2"] or g["m3"])[:3]) + 1
    year = g["y"] or g["y2"] or g["y3"]
    days = [int(re.sub(r"\D", "", v)) for v in (g["a"], g["b"], g["c"], g["d"]) if v]
    return {(int(year) if year else None, month, day) for day in days or [None]}


def _in_digits(m: re.Match[str]) -> set[Date]:
    """Every date the digits can mean: "1/5/2024" is in May or in January."""
    y, _, mo, d, y2, mo2, a, _, b, y3, mo4, y4, a5, b5 = (
        int(v) if v and v.isdigit() else None for v in m.groups()
    )
    if y3 is not None and y3 < 100:
        y3 += 2000
    read = [(y, mo, d), (y2, mo2, None), (y3, b, a), (y3, a, b), (y4, mo4, None)]
    read += [(None, a5, b5), (None, b5, a5)]
    return {
        (year, month, day)
        for year, month, day in read
        if month and 1 <= month <= 12 and (day is None or 1 <= day <= 31)
    }


# "from 10 to 20", "at least 10 and no more than 20", "one for every ten"
_CURRENCY = r"(?:(?:eur|usd|gbp|chf|rs)\s?)?[€$£]?"
_ON_DAY = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?(?:{_MONTH}\s+)?"  # "to 31 March 2025"
_LOW = (
    r"(?<![^\W_])(?:least|min(?:imum)?|(?<!no )(?<!not )more than|over|above|from)"
    rf"(?:\W{{1,3}}(?:of|is))?\W{{1,3}}{_CURRENCY}"
)
_HIGH = (
    r"(?<![^\W_])(?:most|max(?:imum)?|(?:no|not) more than|(?:less|fewer) than|up to|under|below"
    rf"|until|(?:no|not) exceed(?:ing)?)(?:\W{{1,3}}(?:of|is))?\W{{1,3}}{_CURRENCY}"
)
_NEXT = r"[^.!?;\d]{0,40}?"  # the same sentence, and no other number between
LIST_MAX = 12  # "12-14" for "12, 13 and 14": no longer list is looked for


def _mentions(folded: str, number: str) -> bool:
    return number in folded or _NUMBER_WORDS.get(number, number) in folded


def _number(digits: str) -> str:
    """A number of a compound as a running text writes it: "09" as "9", "2" as "two"."""
    plain = digits.lstrip("0") or "0"
    word = _NUMBER_WORDS.get(plain)
    alone = rf"{_BEFORE}0*{re.escape(plain)}{_AFTER_DIGIT}"
    return rf"(?:{alone}|(?<![^\W_]){word}(?![^\W_]))" if word else f"(?:{alone})"


def _other_ways(value: str) -> list[str]:
    """The patterns of what else `value` is written as, when it is numbers joined by a sign, or a
    number and a word. In each its parts stand together; numbers that only stand in the same text
    are not the value: "9 rooms" and "30 days" are not "9:30"."""
    if m := re.fullmatch(r"(\d[\d.]*)-([^\W\d_]{2,}(?:-[^\W\d_]+)*)", value):
        name = re.escape(m.group(2)).replace(r"\-", r"[\s-]")
        word = _NUMBER_WORDS.get(m.group(1))
        first = rf"{_BEFORE}{re.escape(m.group(1))}" + (rf"|(?<![^\W_]){word}" if word else "")
        return [rf"(?:{first})[\s-]{name}(?:e?s)?(?![^\W_])"]
    parts = re.split(r"[-/:]", value)
    if len(parts) < 2 or not all(re.fullmatch(r"\d+(?:\.\d+)?", p) for p in parts):
        return []
    sign = r"[.:h]" if ":" in value else r"[-/]" if len(parts) == 2 else r"[-/.: ]"
    spelled = [rf"0*{re.escape(p.lstrip('0') or '0')}" for p in parts]
    if ":" in value:  # minutes keep their zero
        spelled[1:] = [re.escape(p) for p in parts[1:]]
    same = rf"\s?{sign}\s?".join(spelled)
    ways = [rf"(?<![^\W_])(?<!\d[-/.,:]){same}(?!\d|[-/.,:]\d)"]
    if len(parts) != 2:
        return ways
    a, b = (_number(p) for p in parts)
    years = all(re.fullmatch(r"\d{4}", p) for p in parts)
    if "-" in value or years:
        on = _ON_DAY if years else ""
        most = r"(?:(?:about|at most|(?:a )?max(?:imum)?(?: of)?|(?:no|not) more than)\s)?"
        to = r"(?:(?<![^\W_])(?:up to|to|until|till|through)|\s-)"
        ways += [
            rf"{a}{_NEXT}{to}\s{most}{_CURRENCY}{on}{b}",
            rf"(?<![^\W_])between\s{_CURRENCY}{on}{a}{_NEXT}\sand\s{_CURRENCY}{on}{b}",
            rf"{_LOW}{a}[^\d]{{0,60}}?{_HIGH}{b}|{_HIGH}{b}[^\d]{{0,60}}?{_LOW}{a}",
            rf"{a}[\s|]{{1,5}}{b}",  # two cells of a table
        ]
        if parts[0].isdigit() and parts[1].isdigit():
            low, high = int(parts[0]), int(parts[1])
            if low < high <= low + LIST_MAX:
                listed = (_number(str(i)) for i in range(low, high + 1))
                ways.append(r"\W{1,3}(?:(?:and|or)\s)?".join(listed))
    elif "/" in value or parts[0] == "1":
        ways.append(rf"{a}(?:[^\w.!?;]+[^\W\d_]+){{0,3}}\s(?:to|in|of|per|every|each)\s{b}")
    if value == "24/7":
        ways.append(rf"{a}\W?hours?{_NEXT}{b}\W?days?")
    return ways


class _Text:
    """One passage, or the request, as values are looked for in it."""

    def __init__(self, folded: str) -> None:
        self.folded = folded
        self._dates: list[Date] | None = None

    def dated(self, readings: Collection[Date]) -> bool:
        """Whether one of `readings` stands here as a date, in digits or in words. A year may stand
        apart from its day ("The 2024 season: it opens on 1 May")."""
        if not readings:
            return False
        if self._dates is None:
            found = [_in_words(m) for m in _DATE_IN_WORDS.finditer(self.folded)]
            found += [_in_digits(m) for m in _DATE_IN_DIGITS.finditer(self.folded)]
            self._dates = [date for dates in found for date in dates]

        def same(want: Date, has: Date) -> bool:
            year = want[0] in (None, has[0]) or (
                has[0] is None and re.search(rf"(?<!\d){want[0]}(?!\d)", self.folded) is not None
            )
            return year and want[1] == has[1] and want[2] in (None, has[2])

        return any(same(want, has) for want in readings for has in self._dates)


class Holds:
    """Whether a value stands in one of `texts`: whole (`_written`), or as a number word up to
    twelve. A value made of numbers ("10-20", "9:30", "2024-05-01") also stands there when ONE of
    the texts has it written another way (`_other_ways`, and a date with its month in words). A
    number that only words name above twelve is not looked for."""

    def __init__(self, *texts: str) -> None:
        self._texts = [_Text(_valued(t)) for t in texts]
        self._all = "\n".join(t.folded for t in self._texts)
        self._tokens = _tokens(self._all)

    def __call__(self, value: str) -> bool:
        if value in self._tokens or _NUMBER_WORDS.get(value) in self._tokens:
            return True
        if _written(value).search(self._all):
            return True
        date = _DATE_IN_DIGITS.fullmatch(value)
        if date and self.dated(_in_digits(date)):
            return True
        if not (ways := [re.compile(way) for way in _other_ways(value)]):
            return False
        numbers = [n.lstrip("0") or "0" for n in re.findall(r"\d+", value)]
        near = [t.folded for t in self._texts if all(_mentions(t.folded, n) for n in numbers)]
        return any(way.search(text) for way in ways for text in near)

    def dated(self, readings: Collection[Date]) -> bool:
        return any(t.dated(readings) for t in self._texts)


def lacking(text: str, *where: Holds) -> list[str]:
    """The values of `text` that none of `where` holds. A date in words is looked for as a date
    first: "1 May 2024" stands where "2024-05-01" does."""

    def rest(m: re.Match[str]) -> str:
        days = _in_words(m)
        return " " if all(any(h.dated([day]) for h in where) for day in days) else m.group()

    found = _values(_DATE_IN_WORDS.sub(rest, _valued(text)))
    return [v for v in found if not any(h(v) for h in where)]


def quote_in(quote: str, raw: str) -> str | None:
    """`quoted`, the words alone."""
    found = quoted(quote, raw)
    return found[0] if found else None


def quoted(quote: str, raw: str) -> tuple[str, bool] | None:
    """The slice of `raw` that `quote` copies, widened to whole sentences, and whether every part
    of the quote stands there and in the slice; None when none does. A quote whose whole does not
    stand but some of whose sentences do (a model joins sentences that are apart, or adds one) is
    the slice from the first to the last that does. At most QUOTE_MAX_CHARS: whole sentences from
    the start of the slice, or one long sentence's beginning and the words quoted, with "…" at
    each cut (a "must not" stands at the beginning)."""
    quote = scrub(quote)
    whole = True
    span = _span(quote, raw)
    if span is None:
        parts = re.split(r"\n+|\.\.\.|…|(?<=[.!?;])\s+", quote)
        spans = [s for p in parts if (s := _span(p, raw))]
        if not spans:
            return None
        whole = all(_span(p, raw) or _is_short_part_of(p, raw) for p in parts)
        if max(b for _, b in spans) - min(a for a, _ in spans) > QUOTE_MAX_CHARS:
            whole = whole and len(spans) == 1
            spans = spans[:1]  # far apart: the first is a quote, the stretch between is not
        span = (min(a for a, _ in spans), max(b for _, b in spans))
    a, b = span
    sentences = [(s, e) for s, e in sentence_spans(raw) if s < b and e > a]
    if not sentences:
        return raw[a:b].strip(), whole
    start, end = sentences[0]
    for _, e in sentences[1:]:
        if e - start > QUOTE_MAX_CHARS:
            break
        end = e
    if end - start <= QUOTE_MAX_CHARS:
        return raw[start:end].strip(), whole
    head = raw[start : start + QUOTE_HEAD_CHARS].rsplit(" ", 1)[0].strip()
    if b - start < QUOTE_MAX_CHARS or a <= start + len(head) + 1:  # one stretch from the beginning
        return raw[start : start + QUOTE_MAX_CHARS - 1].strip() + "…", whole
    room = QUOTE_MAX_CHARS - len(head) - 4  # " … " and the last "…"
    tail = raw[a : min(b, a + room)].strip()
    return f"{head} … {tail}" + ("…" if b < end else ""), whole


def holding(
    written: addition.Written, points: Sequence[ToldPointIn], *, headings: Sequence[str], asked: str
) -> tuple[tuple[AdditionOut, ...], list[str]]:
    """The sentences that hold, and for each other point why it has none. `headings`: the line above each point, in
    English. A sentence rests on words that stand on the point's page; it has no value that is neither there nor in
    what the person wrote (`asked`), and it has every value of its point that the page has and the person did not write."""
    kinds = list(dict.fromkeys(headings))
    english = written.language in addition.ENGLISH
    lines = kinds if english else list(written.headings)
    said = (lambda text: (text,)) if english else addition.readings
    of, person = {s.point: s for s in written.sentences}, Holds(asked)
    out, why = [], []
    for n, p in enumerate(points, start=1):
        page = f"{p.quote}\n{p.passage}"
        on_page = Holds(f"{p.title}\n{page}")
        if (s := of.get(n)) is None:
            why.append(f"point {n}: no sentence")
        elif len(s.text) > addition.SENTENCE_CHARS:
            why.append(f"point {n}: too long")
        elif (found := quoted(s.quote, page)) is None:
            why.append(f"point {n}: its quote is not on the page")
        elif new := min((lacking(t, on_page, person) for t in said(s.text)), key=len):
            why.append(f"point {n}: not on the page: {', '.join(new)}")
        elif lost := [v for v in lacking(p.text, Holds(*said(s.text)), person) if on_page(v)]:
            why.append(f"point {n}: lost: {', '.join(lost)}")
        else:
            heading = lines[kinds.index(headings[n - 1])][: addition.HEADING_CHARS]
            out.append(AdditionOut(point=n, heading=heading, text=s.text, quote=found[0]))
    return tuple(out), why


def _is_short_part_of(part: str, raw: str) -> bool:
    """Whether a part too short to be a quote by itself stands in `raw`; also one without words."""
    if len(part.strip()) >= QUOTE_MIN_CHARS:
        return False
    words = re.sub(r"^[\W_]+|[\W_]+$", "", _folded(_unhashed(part)))
    word = rf"(?<![^\W_]){re.escape(words)}(?![^\W_])"
    return not words or re.search(word, _folded(raw)) is not None


def _span(quote: str, raw: str) -> tuple[int, int] | None:
    if len(quote.strip()) < QUOTE_MIN_CHARS:
        return None
    found = find_span(quote, raw)
    if found is None and "#" in quote:  # a label-shaped text of the source, as the prompt shows it
        found = find_span(re.sub(r"([Ee])#(?=\s*\d)", r"\1", quote), raw)
    return found


@dataclass(frozen=True, slots=True)
class Check:
    index: int
    verdict: Verdict
    instruction: str
    quote: str


@dataclass(frozen=True, slots=True)
class Checked:
    checks: tuple[Check, ...]
    unverified_values: tuple[str, ...]
    unquoted: int = 0
    repeated: int = 0
    over_limit: int = 0
    instructions_dropped: int = 0


def check(
    a: Assessment, units: Sequence[EvidenceUnit], *, need: str, context: str, max_checks: int
) -> Checked:
    """The assessment's checks that hold (module docstring, 5): first those that could change what
    the person gets or must do first, so that `max_checks` cuts what matters least. Among them, and
    then among the others: what applies, what belongs to the answer and is not in it, what may
    apply, each in passage order."""
    answer = markers.normalize(a.answer, {f"E{i}" for i in range(1, len(units) + 1)})
    cited = {int(m[1:]) - 1 for m in markers.used(answer)} if answer else set()
    said = Holds(_unhashed(answer))
    asked = Holds(f"{need}\n{context}")
    out: list[Check] = []
    unquoted = repeated = dropped = 0
    ranked = sorted(
        (j for j in a.judgements if j.verdict != "no"),
        key=lambda j: (not j.decides, _ORDER[j.verdict]),
    )
    for j in ranked:
        unit = units[j.index]
        found = quoted(j.quote, unit.text)
        if found is None:
            unquoted += 1
            continue
        quote, whole = found
        named = " ".join((*j.instructions, _unnumbered(quote)))
        # a repeat: the answer cites this passage and has every value of the check
        repeats = j.index in cited and (values(named) or j.verdict == "answers")
        if repeats and not lacking(named, said):
            repeated += 1
            continue
        holds = Holds(f"{unit.title}\n{unit.text}")
        # with a quote that is partly made up, what the passage requires is not known: the words
        # that do stand there are returned alone
        held = [s for s in j.instructions if whole and not lacking(s, holds, asked)]
        dropped += len(j.instructions) - len(held)
        out.append(Check(j.index, j.verdict, " ".join(held), quote))
    read = Holds(*(f"{u.title}\n{u.text}" for u in units))
    return Checked(
        checks=tuple(out[:max_checks]),
        unverified_values=tuple(lacking(_unhashed(markers.strip(a.answer)), read, asked)),
        unquoted=unquoted,
        repeated=repeated,
        over_limit=max(len(out) - max_checks, 0),
        instructions_dropped=dropped,
    )


# --------------------------------------------------------------------- the run


@dataclass(frozen=True)
class DossierResult:
    """What the format's own steps made. `answer` carries the [E#] of `citation_map`; `shown` are
    the passages returned (the cited ones in label order, within the operator's bound, then
    others when the operator allows them), or for a fallback the ones that would have been
    judged; `block` is the response's. `status` "fallback": no answer, no check, and the
    response is the digest."""

    block: DossierOut
    answer: str = ""
    citation_map: tuple[tuple[str, str], ...] = ()  # label -> uid, of every passage cited
    shown: tuple[EvidenceUnit, ...] = ()
    calls: Mapping[str, int] = field(default_factory=dict)
    searches: tuple[str, ...] = ()
    read: tuple[str, ...] = ()  # uids of the passages the assessor read, in its order
    verdicts: tuple[tuple[str, str], ...] = ()  # (uid, verdict)
    instructions_dropped: int = 0
    kept_from_first: int = 0  # verdicts of the first reading that the second would have lost
    stands: bool = False  # `answer` is an earlier call's: the last one had none
    warnings: tuple[str, ...] = ()  # the response's
    readings: tuple[Mapping[str, Any], ...] = ()  # one record per finished reading, in order
    # with a `draft`: every sentence that was drafted, and what became of it (`DossierRun._written`)
    drafted: tuple[Mapping[str, str], ...] = ()

    def but(self, *not_done: str, after: DossierResult | None = None) -> DossierResult:
        """This result, with what was not done after it (at least one thing). `after`: a later
        reading that failed, whose calls and searches were made all the same."""
        update: dict[str, Any] = {
            "complete": False,
            "not_done": (*self.block.not_done, *not_done),
        }
        if after is None:
            return replace(self, block=self.block.model_copy(update=update))
        update["passages_found"] = after.block.passages_found
        return replace(
            self,
            block=self.block.model_copy(update=update),
            calls=after.calls,
            searches=after.searches,
            readings=after.readings,
        )

    def record(self) -> dict[str, Any]:
        """The run store's `seek_dossier`: what the block says, and what only an audit needs."""
        return {
            **self.block.model_dump(mode="json", exclude={"checks"}),
            "checks_returned": dict(Counter(c.verdict for c in self.block.checks)),
            "calls": dict(self.calls),
            "searches": list(self.searches),
            "read": list(self.read),
            "verdict_of": [list(v) for v in self.verdicts],
            "instructions_dropped": self.instructions_dropped,
            "kept_from_first": self.kept_from_first,
            "readings": [dict(r) for r in self.readings],
            **({"drafted": [dict(x) for x in self.drafted]} if self.drafted else {}),
        }


def _json_kw(route: str) -> dict[str, Any]:
    return {"response_format": dict(JSON_OBJECT)} if route in JSON_MODE_MODELS else {}


class ReplyError(ValueError):
    """A reply that cannot be used; its text is this module's own."""


def _why(e: Exception) -> str:
    if isinstance(e, ReplyError):
        return str(e)
    # the exception CLASS only: upstream text can carry URLs and credentials
    if not isinstance(e, DeadlineExceeded):
        return type(e).__name__
    asked = _ASKED.get()
    return f"it was cut by {'its time limit' if asked and asked.within else 'the deadline'}"


@dataclass(frozen=True, slots=True)
class _Asked:
    """What every call made for one reply shares (`DossierRun._ask`): the model's, its second try
    and its backup's."""

    since: float
    alone: bool  # no backup model will be asked
    within: float | None = None  # seconds that all of them may take, whatever is left of the run


# of the call being made: parts are asked side by side, each on a thread with its own context
_ASKED: ContextVar[_Asked | None] = ContextVar("pinq_dossier_asked", default=None)


def leaving_time_for_the_backup(
    limit_for: Callable[[str], float], settings: Settings, clock: Callable[[], float]
) -> Callable[[str], float]:
    """`limit_for`, with a role's own calls cut early enough for a call of its backup model, and a
    part of the sort early enough to matter little: a model that hangs would use all the time
    there is. The assessor's own has `ASSESS_OWN_S` at least, and the planner's all the plan may
    take: their backups work beside them. Counted from when the reply was first asked for, so a
    second try has what is left of the first one's time."""

    def limit(role: str) -> float:
        at, asked = limit_for(role), _ASKED.get()
        start = asked.since if asked else clock()
        if asked and asked.within is not None:
            at = min(at, start + asked.within)
        if role == SCREENER_ROLE or (role == SCREENER_BACKUP_ROLE and asked):
            at = min(at, start + SCREEN_MAX_S)
        elif role == PLANNER_ROLE or (role == PLANNER_BACKUP_ROLE and asked):
            at = min(at, start + PLAN_MAX_S)
        elif role == SCREENER_BACKUP_ROLE:
            at = min(at, start + SCREEN_MAX_S * (1 - OWN_SHARE))
        if role not in BACKUP_OF or not settings.dossier_backup(role) or (asked and asked.alone):
            return at
        if role == PLANNER_ROLE:
            return at
        own = (at - start) * OWN_SHARE
        if role == ASSESSOR_ROLE:
            own = max(own, ASSESS_OWN_S)
        return min(at, start + own) if at > start else at

    return limit


def _side_by_side(ask: Callable[[Any], Any], parts: Sequence[Any]) -> list[Any]:
    """`ask` of every part at once, each on a thread with this one's context."""
    with ThreadPoolExecutor(len(parts), thread_name_prefix="seek-dossier") as pool:
        calls = [pool.submit(copy_context().run, ask, part) for part in parts]
        return [c.result() for c in calls]


def _statuses(e: TrailEntry) -> list[str]:
    """How each call of a search ended; "error" for one whose result was not kept."""
    got: list[str] = [st for _, st in e.calls]
    return (["error" if st == "ok" else st for st in got] or ["error"]) if e.failed else got


def _has_words(answer: str) -> bool:
    return bool(markers.strip(answer).strip())


def _cites(answer: str) -> set[int]:
    """The passages (indexes) that an answer's labels name."""
    return {int(m[1:]) - 1 for m in markers.used(answer)}


def _sourced(answer: str, n: int) -> bool:
    """Whether an answer names a passage that there is, of `n`, as its source."""
    return _has_words(answer) and any(i < n for i in _cites(answer))


def _or_none(a: Assessment, n: int) -> Assessment:
    """`directed`: an answer without a source is none ("The passages do not say."), and settles
    nothing. What the reply says of the passages and of what is missing is kept."""
    return a if _sourced(a.answer, n) else replace(a, answer="", settled=False)


def _were(n: int) -> str:
    return "1 passage was" if n == 1 else f"{n} passages were"


def _by_weight(
    matter: Sequence[int], cited: Collection[int], said: Mapping[int, Judgement], room: int
) -> list[int]:
    """At most `room` (0: all) of the passages that may matter, given by search rank: first those that an
    earlier answer cites, then those that answer, then the others. A call that does not see what the answer
    rests on can only take the answer back."""

    def weight(i: int) -> int:
        return 0 if i in cited else 1 if i in said and said[i].verdict == "answers" else 2

    return sorted(sorted(matter, key=weight)[: room or None])


@dataclass(frozen=True, slots=True)
class _Parts:
    """What the calls of one reading said, each of its own part of the passages."""

    best: Assessment  # whose answer it is: a settled one first, then by rank
    said: dict[int, Judgement]  # every part's verdicts, by the index in the reading
    lost: set[int]  # the passages of the parts that failed
    why: str  # the first failure
    rank: list[int]  # the reading's passages by search rank
    answers: tuple[str, ...]  # every part's, in the order of `best`
    missing: tuple[str, ...]  # likewise
    ask_user: tuple[str, ...]
    open: bool  # another part's word stands beside the first's: what matters is to be read together
    took: float

    def matter(self) -> list[int]:
        """What may matter, and what no call judged, by search rank."""
        said, lost = self.said, self.lost
        return [i for i in self.rank if i in lost or (i in said and said[i].verdict != "no")]

    def apart(self) -> Assessment:
        """The assessment when nobody reads them together: no part saw the others' passages, so
        nothing is settled, and nothing is known to miss."""
        return replace(self.best, answer=self.text(), settled=False, missing=())

    def text(self) -> str:
        """Every part's answer."""
        return " ".join(dict.fromkeys(self.answers))

    def with_last(self, last: Assessment) -> tuple[dict[int, Judgement], tuple[str, ...]]:
        """The verdicts and the questions to the person after `last` read what matters together."""
        return _with_last(self.said, last), last.ask_user or self.ask_user


def _with_last(said: Mapping[int, Judgement], last: Assessment) -> dict[int, Judgement]:
    """The verdicts `said` and those of `last`, which read what matters together: what applied beside
    other passages is not lost now (as in `DossierRun._with_held`)."""
    out = {**said, **{j.index: j for j in last.judgements if j.verdict != "no"}}
    for j in last.judgements:
        out.setdefault(j.index, j)
    return out


def _but_what_answered(said: Mapping[int, Judgement], no: Collection[int]) -> dict[int, Judgement]:
    """`said`, but a passage that answered and is called "no" now (`no`) is that: it had its verdict
    for an answer that is not told any more. A rule that applied is not lost by it."""
    gone = [i for i, j in said.items() if i in no and j.verdict == "answers"]
    return {**said, **{i: Judgement(i, "no", (), "", True) for i in gone}}


def _called_no(a: Assessment) -> set[int]:
    """What the reply itself calls "no", whatever an earlier one said of it."""
    return {j.index for j in a.judgements if j.verdict == "no"}


@dataclass(slots=True)
class _SoFar:
    """`directed`: what the calls of the reading have said up to now, by the index in `units`."""

    units: list[EvidenceUnit]  # with those that a last call judged for the first time
    a: Assessment  # the last call's, or the best part's
    text: str  # the answer that stands: every part's, until a last call has one
    told: tuple[str, ...]  # what is missing by the call that gave `text` and those after it
    missing: tuple[str, ...]  # what to search for next
    said: dict[int, Judgement]
    lost: set[int]  # nobody judged them: their part failed
    rank: list[int]
    ask_user: tuple[str, ...]
    took: float  # the longest call of the step before
    open: bool  # the parts' words are to be read together
    read: set[int] = field(default_factory=set)  # what a last call was shown and judged, or knew
    found: set[str] = field(
        default_factory=set
    )  # uids: new to the run in a search for what is missing
    left: set[str] = field(default_factory=set)  # those of `found` that no call was shown


class DossierRun:
    """The steps after the Questioner's loop, for one request. `time_left(role)`: seconds until
    that role's calls are cut. `spent()`: the request's cost limit is reached; then no follow-up
    is planned and no reply is asked for a second time: the verdicts are the one call left."""

    def __init__(
        self,
        *,
        need: str,
        context: str,
        resolver: Resolver,
        llm: Any,
        settings: Settings,
        time_left: Callable[[str], float | None],
        clock: Callable[[], float],
        seed: int,
        extend: bool,
        spent: Callable[[], bool] = lambda: False,
        max_words: int | None = None,
    ) -> None:
        self._spent = spent
        self._max_words = max_words  # of the answer, when the caller named a limit
        self._need, self._context = need, context
        self._resolver, self._llm, self._settings = resolver, llm, settings
        self._time_left, self._clock, self._seed = time_left, clock, seed
        self._extend = extend  # False: the caller's max_tool_calls bounds these searches too
        self._calls: Counter[str] = Counter()
        self._not_done: list[str] = []  # of the present reading
        self._no_plan = ""  # why the planner gave no searches, when it did not say so itself
        self._searches: tuple[str, ...] = ()
        self._lock = threading.Lock()  # the screener's calls run side by side
        self._chosen: list[str] = []  # uids: what is judged, by search rank
        self._matters: dict[str, bool] = {}  # uid -> what the sort said, or an earlier reading
        self._n_sorted = 0
        self._held: dict[str, Judgement] = {}  # uid -> a finished reading's, applies or maybe
        self._mattered: frozenset[str] = frozenset()  # uids: `_held`, and what answered
        self._earlier: dict[str, Judgement] = {}  # uid -> a finished reading's, every verdict
        self._answered: tuple[str, tuple[str, ...]] = ("", ())  # its answer; the uids of its labels
        self._open: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())  # its missing and ask_user
        self._lost: tuple[frozenset[str], str] = (frozenset(), "")  # what its failed parts had; why
        self._unsearched: list[str] = []  # directed: why what is missing was not searched for
        self._read = 0  # of the trail: the entries that a finished reading had before it
        self._t0 = clock()
        self._readings: list[dict[str, Any]] = []  # for the run store
        self._steps: dict[str, Any] = {}  # of the present reading
        self._failed = False  # the last call of the last reading failed: no model is asked again
        self._no: set[str] = set()  # uids: what the present reading's replies call "no"
        self._stands = False  # the present reading's answer is an earlier call's
        self._took_back = False  # the present reading withdrew an answer
        self._withdrawn = False  # an answer was withdrawn, and none was given since
        self._questions: tuple[str, ...] = ()  # about a draft (mode "questions")
        self._written: list[dict[str, str]] = []  # drafted sentences, for the run store

    @property
    def failed(self) -> bool:
        """The last call of the last reading failed."""
        return self._failed

    def _asked(self, role: str, within: float | None = None) -> _Asked:
        """A reply of `role` asked for now. Its backup is not asked when the money is spent, nor for
        a second reading (`_ask`)."""
        again = self._read > 0 and role == ASSESSOR_ROLE and within is None
        return _Asked(self._clock(), again or self._spent(), within)

    def _left(self, role: str) -> float:
        token = _ASKED.set(_ASKED.get() or self._asked(role))
        try:
            left = self._time_left(role)
        finally:
            _ASKED.reset(token)
        return float("inf") if left is None else left

    def _complete(
        self, role: str, messages: list[dict[str, str]], max_tokens: int | Callable[[str], int]
    ) -> str:
        s = self._settings
        route = {
            PLANNER_ROLE: s.planner_route,
            ASSESSOR_ROLE: s.assessor_route,
            SCREENER_ROLE: s.screener_route,
            how_to.ROLE: s.how_to_route,
            addition.ROLE: s.drafter_model,
        }.get(role) or s.dossier_backup(role.removesuffix("_backup"))
        text, _ = self._llm.complete(
            role=role,
            messages=messages,
            seed=self._seed,
            max_tokens=max_tokens(route) if callable(max_tokens) else max_tokens,
            actor=role,
            **_json_kw(route),
        )
        with self._lock:
            self._calls[role] += 1
        return str(text)

    def _try(
        self,
        role: str,
        messages: list[dict[str, str]],
        max_tokens: int | Callable[[str], int],
        parse: Callable[[str], Any],
        correction: Callable[[str], str] = lambda _: CORRECTION,
    ) -> Any:
        """One model's parsed reply, or the failure (returned, not raised). A malformed reply is
        asked for once more, with what was wrong, when there is time for a second call as long as
        the first. An empty one is not: it is what a provider's content filter sends, every time.
        """
        asks = messages
        while True:
            t0 = self._clock()
            try:
                text = self._complete(role, asks, max_tokens)
            except BudgetExceeded:
                raise
            except Exception as e:
                return e
            if (parsed := parse(text)) is not None:
                return parsed
            if not text.strip():
                return ReplyError("its reply was empty")
            if asks is not messages or self._spent() or self._left(role) <= self._clock() - t0:
                return ReplyError("its reply was not in the form asked for")
            asks = [
                *messages,
                {"role": "assistant", "content": text},
                {"role": "user", "content": correction(text)},
            ]

    def _ask(
        self,
        role: str,
        messages: list[dict[str, str]],
        max_tokens: int | Callable[[str], int],
        parse: Callable[[str], Any],
        within: float | None = None,
    ) -> Any:
        """The parsed reply of the role's model, else of its backup, asked afresh when there is
        time and money for it. Raises when neither has one. After a finished reading the
        assessor's backup is not asked: that reading stands (`SeekDriver._read_again`), and another
        model's in the seconds left is no better. `within`: for a short call that a person waits
        for, the most seconds that both may take together; it always has its backup."""
        token = _ASKED.set(self._asked(role, within))
        try:
            return self._ask_or_backup(role, messages, max_tokens, parse)
        except DeadlineExceeded as e:
            if within is None:
                raise
            raise ReplyError(_why(e)) from e
        finally:
            _ASKED.reset(token)

    def _ask_or_backup(
        self,
        role: str,
        messages: list[dict[str, str]],
        max_tokens: int | Callable[[str], int],
        parse: Callable[[str], Any],
    ) -> Any:
        asks = (messages, max_tokens, parse)
        asked = _ASKED.get()
        again = self._read > 0 and not (asked and asked.within)
        if role == PLANNER_ROLE or (role == ASSESSOR_ROLE and not again):
            own, second = self._own_first(role, *asks)
        else:
            own, second = self._try(role, *asks), None
        if not isinstance(own, Exception):
            return own
        if again and role == ASSESSOR_ROLE:
            raise own
        if second is None:
            if not self._may_ask_backup(role):
                raise own
            second = self._try(BACKUP_OF[role], *asks)
        if isinstance(second, Exception):
            raise ReplyError(f"{_why(own)}; its backup: {_why(second)}") from own
        return second

    def _may_ask_backup(self, role: str) -> bool:
        late = self._left(BACKUP_OF[role]) < MIN_S[role]
        return bool(self._settings.dossier_backup(role)) and not late and not self._spent()

    def _own_first(self, role: str, *asks: Any) -> tuple[Any, Any]:
        """The reply of the role's own model, or its failure; and that of its backup, or its
        failure, when it was needed. The backup is asked when the own model's share of the time is
        over, and the own model is still waited for, up to its limit: verdicts that come late are
        worth more than another model's. A plan is not: the first to come is used, whose it is.
        The one still at work then is not waited for."""
        share = self._left(BACKUP_OF[role]) * OWN_SHARE
        if not self._may_ask_backup(role) or share == float("inf"):
            return self._try(role, *asks), None
        stop, stop_own = Stop(), Stop()
        with ThreadPoolExecutor(2, thread_name_prefix="seek-dossier-own") as pool:
            with stopped_by(stop_own):
                own = pool.submit(copy_context().run, self._try, role, *asks)
            wait([own], timeout=max(share, 0.0))
            second = None
            if not own.done() and self._may_ask_backup(role):
                with stopped_by(stop):
                    second = pool.submit(copy_context().run, self._try, BACKUP_OF[role], *asks)
            if second is not None and role == PLANNER_ROLE:
                wait([own, second], return_when=FIRST_COMPLETED)
                if not own.done() and not isinstance(plan := second.result(), Exception):
                    stop_own.stop()
                    return plan, None
            try:
                got = own.result()
            except BaseException:
                stop.stop()
                raise
            if second is None:
                return got, None
            if not isinstance(got, Exception):
                stop.stop()
                return got, None
            return got, second.result()

    def judge(self, *, search_cause: str | None = None) -> DossierResult:
        """Steps 3 to 5 over everything the run has gathered: once, or, when the Questioner asked
        after a first reading that did not settle the request, a second time. The second adds to
        the first: what applied then is not lost now (`_with_held`)."""
        self.follow_up()
        self._not_done = []
        if self._no_plan:  # also after a second reading, which makes no plan of its own
            only = "only the documents that the passages name were searched for"
            made = only if self._searches else "no follow-up search was made"
            self._not_done.append(f"{made}: {self._no_plan}")
        return self.finish(search_cause=search_cause)

    def follow_up(self) -> None:
        """Step 3. Never raises for a model's failure: `_no_plan` says why. Before a second
        reading only the names are followed, those in what the questions found: the questions were
        the search, and a second plan takes the time that the reading needs."""
        s = self._settings
        trail, again = self._resolver.trail, self._read > 0
        entries = trail[self._read :] if again else trail[:1]
        own = [self._resolver.units[uid] for e in entries for uid in e.new_uids[: s.k]]
        names = named_searches(own, asked=[t.question for t in trail])
        searches: list[Search] = []
        if not again and s.dossier_follow_ups:
            searches, self._no_plan = self._planned()
        taken = {_name_key(n) for n in names}
        searches = [q for q in searches if _name_key(q.query) not in taken]
        self._searches += (*names, *(q.query for q in searches))
        if names or searches:
            applies, deep = self._resolver.n_applies_tools > 0, looks_deep(s)
            items = named_lookups(names) + follow_up_lookups(searches, applies=applies, deep=deep)
            if self._extend:
                self._resolver.extend_calls(self._resolver.calls_of(items))
            self._resolver.lookups(items)

    def _planned(self) -> tuple[list[Search], str]:
        """The planner's searches, and why there are none when it did not say so itself."""
        s = self._settings
        if self._spent():
            return [], "max_cost_usd was reached"
        if self._left(PLANNER_ROLE) < MIN_S[PLANNER_ROLE]:
            return [], "too little time was left"
        most = s.dossier_max_passages
        if looks_deep(s):
            most = min(PLANNER_PASSAGES, most)
        messages = _messages(
            FOLLOW_UP_TEMPLATE,
            self._need,
            self._context,
            passages_to_read(self._resolver, most, s.k),
            s,
            max_searches=str(s.dossier_follow_ups),
        )
        asked = [t.question for t in self._resolver.trail]
        try:
            return self._ask(
                PLANNER_ROLE,
                messages,
                PLAN_MAX_TOKENS,
                lambda text: parse_searches(text, limit=s.dossier_follow_ups, asked=asked),
            ), ""
        except Exception as e:
            return [], f"the planner failed ({_why(e)})"

    def _to_judge(self) -> tuple[list[EvidenceUnit], list[str]]:
        """The passages the assessor reads: what mattered in an earlier reading, wherever it ranks
        now, the first the search ranked, what the sort kept of the others, and, when it failed,
        as many of those as there is room for. Also, for `not_done`: every passage that nobody
        read, or that may matter and is not judged."""
        left: list[str] = []
        s = self._settings
        order = ranked(self._resolver, s.k)
        room = s.dossier_max_passages
        reach = max(s.dossier_screen_passages, room)
        again = [uid for uid in order if uid in self._mattered]
        if not s.dossier_screen_passages or len(order) <= SCREEN_PART:
            first, others = list(dict.fromkeys([*again, *order]))[:room], []
        else:
            n = min(SCREEN_FIRST, room // 2)
            top, others = order[:n], order[n:reach]
            # what those refer to is a part of what they say: read too, and not left to the sort
            units = self._resolver.units
            named = named_in([units[u] for u in others], [units[u] for u in top])
            first = list(dict.fromkeys([*again, *top, *(others[i] for i in named)]))[:room]
            others = [uid for uid in others if uid not in first]
        if len(order) > len(first) + len(others):
            left.append(
                f"{len(order) - len(first) - len(others)} of {len(order)} passages were not read "
                f"(this service reads at most {len(first) + len(others)})"
            )
        why = self._sort([uid for uid in others if uid not in self._matters])
        kept = [uid for uid in others if self._matters.get(uid)]
        unsorted = [uid for uid in others if uid not in self._matters]
        matter = [*first, *kept]
        if len(matter) > room:
            left.append(
                f"{len(matter) - room} of {len(matter)} passages that may matter were not judged "
                f"(this service judges at most {room})"
            )
        chosen = [*matter, *unsorted][:room]
        # an answer may cite a passage without a verdict: it is read again too, and tells its source
        answer, uids = self._answered
        cited = {uids[i] for i in _cites(answer)}
        if gone := [uid for uid in order if uid in cited and uid not in chosen]:
            free = [uid for uid in chosen if uid not in self._mattered and uid not in cited]
            free.sort(key=lambda uid: uid in self._earlier)  # what is new keeps its place
            over = len(chosen) + len(gone) - room
            give = free[-over:] if over > 0 else []
            chosen = [*(uid for uid in chosen if uid not in give), *gone]
        self._chosen = chosen
        if missed := len([uid for uid in unsorted if uid not in chosen]):
            left.append(
                f"{missed} of {len(order)} passages were not read: they were not sorted ({why})"
            )
        self._matters |= dict.fromkeys(chosen, True)  # a later reading keeps what this one read
        return _in_order(self._resolver, set(chosen)), left

    def _sort(self, uids: Sequence[str]) -> str:
        """Ask the screener which of `uids` may matter: `_matters` gets its word for each, in as
        many calls as `SCREEN_PART` makes, side by side. What went wrong, or "". Never raises
        for a model's failure: that part stays unsorted."""
        if not uids:
            return ""
        if self._spent():
            return "max_cost_usd was reached"
        if self._left(SCREENER_ROLE) < MIN_S[SCREENER_ROLE]:
            return "too little time was left"
        parts = [
            [self._resolver.units[uids[i]] for i in part]
            for part in even_parts(len(uids), SCREEN_PART)
        ]

        def ask(part: Sequence[EvidenceUnit]) -> Any:
            messages = _messages(SCREEN_TEMPLATE, self._need, self._context, part, self._settings)
            try:
                return self._ask(
                    SCREENER_ROLE,
                    messages,
                    SCREEN_MAX_TOKENS,
                    lambda text: parse_kept(text, len(part)),
                )
            except BudgetExceeded:
                raise
            except Exception as e:
                return e

        replies = _side_by_side(ask, parts)
        why = ""
        for part, kept in zip(parts, replies, strict=True):
            if isinstance(kept, Exception):
                why = why or f"the screener failed: {_why(kept)}"
                continue
            self._n_sorted += len(part)
            self._matters |= {u.uid: i in kept for i, u in enumerate(part)}
        return why

    def finish(self, *, search_cause: str | None) -> DossierResult:
        """Steps 4 and 5 over everything the run gathered. `search_cause`: why the questions
        ended early, None when they did not."""
        if search_cause is not None:
            self._not_done.insert(0, f"the search did not finish ({search_cause})")
        self._not_done += self._unfinished_lookups()
        found = len(self._resolver.units)
        units, left = self._to_judge()
        directed = self._settings.dossier_questioner == "directed"
        if not (directed and self._earlier):  # else `_after_questions` chooses, and names the rest
            self._not_done += left
        if not units:
            return self._result("no_evidence", found)
        if self._left(ASSESSOR_ROLE) < MIN_S[ASSESSOR_ROLE]:
            self._not_done.append("the passages were not judged: too little time was left")
            return self._result("fallback", found, units)
        self._steps, self._failed = {}, False
        self._stands, self._took_back, self._no = False, False, set()
        try:
            if directed:
                units, a, lost, why = self._directed(units)
                found = len(self._resolver.units)
            else:
                a, lost, why = self._judged(units)
        except Exception as e:
            self._failed = True
            self._not_done.append(f"the passages were not judged: the assessor failed ({_why(e)})")
            return self._result("fallback", found, units)
        a, lost, n_kept = self._with_lost(a, units, lost)
        if lost:
            self._not_done.append(
                f"{len(lost)} of {len(units)} passages were not judged: the assessor failed ({why})"
            )
        self._lost = frozenset(units[i].uid for i in lost), why
        no = {i for i, u in enumerate(units) if u.uid in self._no}
        a = self._or_earlier(a, self._first_answer(units), self._open[0], no)
        if self._took_back:
            said = _but_what_answered({j.index: j for j in a.judgements}, no)
            a = replace(a, judgements=_sorted(said))
        if self._stands:
            self._not_done.append(STANDS)
        return self._assessed(a, units, found, len(lost), n_kept)

    def _verdicts(self, units: Sequence[EvidenceUnit]) -> Assessment:
        """One call's verdicts on `units`, and its answer from them."""
        s, named = self._settings, references(units)
        own = own_labels(units, self._need, self._context)
        messages = _messages(
            VERDICTS_TEMPLATE, self._need, self._context, units, s, references=named
        )
        a: Assessment = self._ask(
            ASSESSOR_ROLE,
            messages,
            ASSESS_MAX_TOKENS,
            lambda text: parse_assessment(text, len(units), own),
        )
        return a

    def _read_parts(self, units: Sequence[EvidenceUnit], sourced: bool = False) -> _Parts:
        """Every passage's verdict by one call, or by several side by side when there are more than
        `dossier_assess_part`: a call writes an entry for each passage, so its time grows with what
        it reads. The first part is what the searches ranked first, where the answer is most often.
        `sourced`: an answer without a source is none (`_or_none`). Raises when no call gave a
        verdict."""
        s, n = self._settings, len(units)
        at = {u.uid: i for i, u in enumerate(units)}
        rank = [at[uid] for uid in self._chosen]
        parts = [sorted(rank[i] for i in p) for p in even_parts(n, s.dossier_assess_part)]
        self._steps = {"parts": len(parts)}
        t0 = self._clock()
        if len(parts) == 1:
            replies: list[Any] = [self._verdicts(units)]
        else:
            replies = _side_by_side(lambda part: self._part(units, part), parts)
        took = self._clock() - t0
        if sourced:
            replies = [_or_none(a, n) if isinstance(a, Assessment) else a for a in replies]
        read: list[Assessment] = [a for a in replies if not isinstance(a, Exception)]
        if not read:
            raise replies[0]
        # a settled answer first, then by rank
        for a in read:
            self._hear(a, units)
        answered = sorted((a for a in read if a.answer), key=lambda a: not a.settled)
        best = answered[0] if answered else read[0]
        ordered = [*answered, *(a for a in read if not a.answer)]
        return _Parts(
            best=best,
            said={j.index: j for a in read for j in a.judgements},
            lost={i for p, a in zip(parts, replies, strict=True) if a not in read for i in p},
            why=next((_why(e) for e in replies if isinstance(e, Exception)), ""),
            rank=rank,
            answers=tuple(a.answer for a in answered),
            missing=tuple(dict.fromkeys(m for a in ordered for m in a.missing)),
            ask_user=tuple(dict.fromkeys(q for a in (best, *read) for q in a.ask_user)),
            open=best is not replies[0] or (len(answered) > 1 and not best.settled),
            took=took,
        )

    def _part(self, units: Sequence[EvidenceUnit], part: Sequence[int]) -> Any:
        """One call's assessment of the passages `part` names, with the indexes and labels of the
        whole; or its failure, returned."""
        try:
            return _of_the_whole(self._verdicts([units[i] for i in part]), part, len(units))
        except BudgetExceeded:
            raise
        except Exception as e:
            return e

    def _why_not_one_more(self, took: float) -> str:
        """Why there is no other call of `took` seconds, as the longest before it, or ""."""
        if self._spent():
            return NO_MONEY
        return "" if self._left(ASSESSOR_ROLE) > max(took, 1.0) else NO_TIME

    def _or_earlier(
        self, a: Assessment, text: str, missing: tuple[str, ...], no: Collection[int]
    ) -> Assessment:
        """`a`, with the earlier answer `text` ("" or one with a source) when it has none and nothing
        speaks against that one: a call that finds no answer only finds none. It is never settled
        then, it is told as an earlier one (`_stands`), and what is missing is what the reading that
        gave it says, and then what `a` says. But when `a`'s own reply calls a passage that `text`
        cites "no" (`no`), the answer is withdrawn: a form that another passage does away with is
        not told as the way to do it."""
        if _has_words(a.answer) or not text:
            return a
        if not _cites(text).isdisjoint(no):
            self._withdrawn = self._took_back = True
            return a
        self._stands = True
        every = dict[str, str]()
        for m in (*missing, *a.missing):
            every.setdefault(normalize_question(m), m)
        return replace(a, answer=text, settled=False, missing=tuple(every.values()))

    def _hear(self, a: Assessment, units: Sequence[EvidenceUnit]) -> None:
        """The last word on each passage in this reading, as the model gave it."""
        said = {units[j.index].uid: j.verdict for j in a.judgements}
        self._no = {*self._no, *said} - {uid for uid, verdict in said.items() if verdict != "no"}

    def _first_answer(self, units: Sequence[EvidenceUnit]) -> str:
        """The answer of the reading before, with the labels of `units`, which have each passage that
        it cites (`_to_judge`, `_after_questions`): a sentence is not told without its source. ""
        when it has none."""
        text, uids = self._answered
        if not _sourced(text, len(uids)):
            return ""
        at = {u.uid: f"[E{i}]" for i, u in enumerate(units, start=1)}
        if not all(uids[i] in at for i in _cites(text)):
            return ""
        return markers.MARKER.sub(lambda m: at[uids[int(m.group()[2:-1]) - 1]], text)

    def _judged(self, units: Sequence[EvidenceUnit]) -> tuple[Assessment, set[int], str]:
        """Every passage's verdict and the answer. When the first part does not settle the request
        and another has an answer too, or when that part fails, what may matter is read once more
        in one call. Also: the passages that no call judged, and why. Raises when no call gave a
        verdict."""
        p = self._read_parts(units)
        if self._steps["parts"] == 1:
            return p.best, set(), ""
        a, said, lost, ask_user = p.best, p.said, p.lost, p.ask_user[:ASK_USER_MAX]
        if p.open:
            again = sorted(p.matter()[: self._settings.dossier_assess_part])
            last = (
                self._part(units, again) if again and not self._why_not_one_more(p.took) else None
            )
            self._failed = isinstance(last, Exception)
            if isinstance(last, Assessment):
                self._read_last(units, again, (), len(p.matter()))
                self._hear(last, units)
                lost, (said, ask_user) = lost - set(again), p.with_last(last)
                answers = [t for t in p.answers if _sourced(t, len(units))]
                text = " ".join(dict.fromkeys(answers))
                a = self._or_earlier(last, text, p.missing[:MISSING_MAX], _called_no(last))
            else:
                a = p.apart()
            if isinstance(last, Exception):
                self._not_done.append(_not_together(f"the assessor failed ({_why(last)})"))
        return replace(a, judgements=_sorted(said), ask_user=ask_user), lost, p.why

    # ------------------------------------------------------------- `dossier_questioner` "directed"

    def _directed(
        self, units: list[EvidenceUnit]
    ) -> tuple[list[EvidenceUnit], Assessment, set[int], str]:
        """`_judged`, with one difference. When the parts do not settle the request, what they
        say is missing is searched for at once, without a model. When that found something, or
        when the parts are to be read together anyway, one last call reads what may matter and
        what was found, judges only the latter, and answers. So before any question a request takes
        at most three steps of model calls in a row (the plan, the verdicts, the last), or four with
        a sort. With `dossier_missing_rounds` over 1, what that call still misses is searched for
        again, and read by one more such call, until nothing is missing that was not searched for,
        nothing new is found, or a limit is reached: one step more for each round. Also returned:
        the passages, with those that the last call judged for the first time."""
        if self._earlier:
            return self._after_questions()
        p, most = self._read_parts(units, sourced=True), self._settings.dossier_missing_rounds
        x = _SoFar(
            units=units,
            a=p.best,
            text=p.text(),
            told=p.missing[:MISSING_MAX],
            missing=p.missing,
            said=p.said,
            lost=p.lost,
            rank=[*p.rank],
            ask_user=p.ask_user[:ASK_USER_MAX],
            took=p.took,
            open=p.open,
        )
        before = frozenset(self._resolver.units)
        if most > 1:
            self._steps["round"] = 1
        if self._round(x, before, p):
            for n in range(2, most + 1):
                if not self._another_round(x, before, n):
                    break
        a = replace(x.a, judgements=_sorted(x.said), ask_user=x.ask_user)
        return x.units, a, x.lost, p.why

    def _another_round(self, x: _SoFar, before: Collection[str], n: int) -> bool:
        """`_round` for what the last call still misses, when that is something new to search for and
        a call as long as the last one fits: another call that only reads the same passages again
        would say the same."""
        if x.a.settled or not self._not_yet_asked(x.missing):
            return False
        if no_call := self._why_not_one_more(x.took):
            self._unsearched = [f"what was still missing was not searched for: {no_call}"]
            self._not_done += self._unsearched
            return False
        self._record(
            settled=x.a.settled,
            answer=x.text,
            missing=len(x.a.missing),
            ask_user=len(x.ask_user),
            verdicts=[[x.units[i].uid, x.said[i].verdict] for i in sorted(x.said)],
            cited=[x.units[i].uid for i in sorted(_cites(x.text)) if i < len(x.units)],
        )
        self._steps = {"round": n}
        return self._round(x, before)

    def _round(self, x: _SoFar, before: Collection[str], p: _Parts | None = None) -> bool:
        """What is missing is searched for, and one last call reads what may matter and what was
        found: it adds to `x`. False when there was no such call, or it failed: there is no other
        round then. `p`: the parts, in the first round, which are read together also when nothing
        was found. `before`: what was found before any of these searches."""
        no_call = self._why_not_one_more(x.took)
        queries = [] if x.a.settled else self._not_yet_asked(x.missing)
        if queries and no_call:
            self._unsearched = [f"what was missing was not searched for: {no_call}"]
            self._not_done += self._unsearched
        found = self._look_for(queries) if queries and not no_call else []
        cited = _cites(x.text)
        matter = [
            i
            for i in x.rank
            if i in x.lost or i in cited or (i in x.said and x.said[i].verdict != "no")
        ]
        new = self._new_ones(x, found, {*matter, *x.read}, before)
        if not (new or (p and p.open)):
            return False
        at = {u.uid: i for i, u in enumerate(x.units)}
        every = [*x.units, *(u for u in new if u.uid not in at)]
        at = {u.uid: i for i, u in enumerate(every)}
        to_judge = [at[u.uid] for u in new]
        known = _by_weight(matter, cited, x.said, self._settings.dossier_assess_part)
        if not no_call and self._left(ASSESSOR_ROLE) < MIN_S[ASSESSOR_ROLE]:
            no_call = NO_TIME  # the searches took it
        t0 = self._clock()
        last = None if no_call else self._last(every, known, to_judge, x.said)
        self._failed = isinstance(last, Exception)
        if isinstance(last, Assessment):
            self._read_last(every, known, to_judge, len(matter))
            x.took, x.open = self._clock() - t0, False
            x.rank += [i for i in to_judge if i >= len(x.units)]
            self._hear(last, every)
            no = _called_no(last)
            x.units, x.said = every, _but_what_answered(_with_last(x.said, last), no)
            x.lost = x.lost - {j.index for j in last.judgements}
            x.read |= {i for i in (*known, *to_judge) if i in x.said}
            x.ask_user = last.ask_user or x.ask_user
            self._stands = False
            x.a = self._or_earlier(last, x.text, x.told, no)
            x.text, x.told = x.a.answer, x.a.missing
            x.missing = last.missing or (x.missing if self._stands else ())
            return True
        why = no_call or f"the assessor failed ({_why(last)})"  # type: ignore[arg-type]
        if p and p.open:
            x.a = p.apart()
            self._not_done.append(_not_together(why))
        if fresh := len(every) - len(x.units):
            self._not_done.append(
                f"{fresh} passage{'s' * (fresh > 1)} found for what was missing "
                f"{'were' if fresh > 1 else 'was'} not judged: {why}"
            )
        elif new:
            self._not_done.append(
                f"what was found for what was missing was not read with the rest: {why}"
            )
        x.a = replace(x.a, missing=x.told)
        return False

    def _new_ones(
        self,
        x: _SoFar,
        found: Sequence[EvidenceUnit],
        shown: Collection[int],
        before: Collection[str],
    ) -> list[EvidenceUnit]:
        """Of `found` (by search rank), what the last call reads and judges beside what may matter: at
        most `LAST_NEW`, and of those that this reading did not have as many as the service's limit
        leaves room for. None of `shown`. One that a part judged "no" is judged again: a part that
        did not know the first fact had no use for the passage with the second one. The others that
        nobody judged are named, over all rounds in one sentence; `_to_judge` has named those found
        `before` that it left out, and the sort put some aside."""
        at = {u.uid: i for i, u in enumerate(x.units)}
        room = self._settings.dossier_max_passages - len(x.units)
        new: list[EvidenceUnit] = []
        was = self._left_unread(x)
        for u in found:
            i = at.get(u.uid)
            unread = i is None and self._matters.get(u.uid) is not False
            if i in shown or (unread and u.uid in before):
                continue
            if unread:
                x.found.add(u.uid)
            if len(new) < LAST_NEW and (i is not None or room > 0):
                new.append(u)
                room -= i is None
                x.left.discard(u.uid)
            elif unread:
                x.left.add(u.uid)
        self._say_instead(was, self._left_unread(x))
        return new

    def _left_unread(self, x: _SoFar) -> list[str]:
        if not x.left:
            return []
        return [
            f"{len(x.left)} of the {len(x.found)} passages found for what was missing were not read "
            f"(one call reads at most {LAST_NEW} new ones, and this service judges at most "
            f"{self._settings.dossier_max_passages})"
        ]

    def _say_instead(self, was: Sequence[str], now: Sequence[str]) -> None:
        """In `not_done`, the sentence `now` in the place of `was`, which said it of fewer rounds."""
        at = self._not_done.index(was[0]) if was else len(self._not_done)
        self._not_done[at : at + len(was)] = now

    def _after_questions(self) -> tuple[list[EvidenceUnit], Assessment, set[int], str]:
        """The reading after the Questioner's questions: the same last call, over what may matter
        and at most `LAST_NEW` others: what the questions found, then what the first reading has no
        verdict on. The verdicts of the first reading stand. Of those only a "no" gives its room to
        a new passage: a rule that applied may not vanish. Each passage without a verdict is named
        as what it is. Raises when the call fails: the caller then keeps the first reading."""
        s, earlier = self._settings, self._earlier
        rank = [  # but for what the sort has put aside
            uid
            for uid in ranked(self._resolver, s.k)
            if uid in earlier or self._matters.get(uid) is not False
        ]
        asked = {uid for e in self._resolver.trail[self._read :] for uid in e.new_uids}
        answer, uids = self._answered
        cited = {uids[i] for i in _cites(answer)}
        matter = [uid for uid in rank if uid in self._mattered or uid in cited]
        room = max(s.dossier_max_passages - len(matter), 0)
        mine = {*matter}  # one of them has no verdict when the answer cites it and no call gave one
        new = [uid for uid in rank if uid not in earlier and uid not in mine]
        new.sort(key=lambda uid: uid not in asked)
        new, left = new[: min(LAST_NEW, room)], new[min(LAST_NEW, room) :]
        others = [uid for uid in rank if uid in earlier and uid not in mine]
        kept = others[: room - len(new)]
        self._not_done += self._unsearched
        self._name_left(left, asked & set(rank), len(others) - len(kept))
        units = _in_order(self._resolver, {*matter, *new, *kept})
        at = {u.uid: i for i, u in enumerate(units)}
        said = {i: replace(earlier[uid], index=i) for uid, i in at.items() if uid in earlier}
        known = _by_weight(
            [at[uid] for uid in matter], {at[uid] for uid in cited}, said, s.dossier_assess_part
        )
        last = self._last(units, known, [at[uid] for uid in new], said)
        if not isinstance(last, Assessment):
            raise last
        self._read_last(units, known, [at[uid] for uid in new], len(matter))
        self._hear(last, units)
        said |= {j.index: j for j in last.judgements}
        ask_user = last.ask_user or self._open[1]
        return units, replace(last, judgements=_sorted(said), ask_user=ask_user), set(), ""

    def _name_left(self, left: Sequence[str], asked: Collection[str], out: int) -> None:
        """What a reading after the questions has no verdict on, each as what it is; and how many
        verdicts of the first reading it leaves `out`."""
        gone, why = self._lost
        of_asked, lost = sum(uid in asked for uid in left), sum(uid in gone for uid in left)
        if of_asked:
            self._not_done.append(
                f"{of_asked} of the {len(asked)} passages that the questions found were not read"
            )
        if lost:
            self._not_done.append(
                f"{_were(lost)} not judged in the first reading: the assessor failed ({why})"
            )
        if rest := len(left) - of_asked - lost:
            self._not_done.append(f"{_were(rest)} found before the questions and not judged")
        if out:
            self._not_done.append(
                f"{_were(out)} judged by the first reading and left out of the later one (this "
                f"service judges at most {self._settings.dossier_max_passages})"
            )

    def _not_yet_asked(self, missing: Sequence[str]) -> list[str]:
        """The searches for `missing`, but for what the run has already searched for."""
        asked = {normalize_question(t.question) for t in self._resolver.trail}
        queries = [q for m in missing if normalize_question(q := m[:QUERY_MAX_CHARS]) not in asked]
        return queries[:MISSING_SEARCHES]

    def _look_for(self, queries: Sequence[str]) -> list[EvidenceUnit]:
        """What `queries` find, known before or not, by rank across the searches."""
        items = follow_up_lookups(
            [Search(q, (q,)) for q in queries],
            applies=self._resolver.n_applies_tools > 0,
            deep=looks_deep(self._settings),
            note=NOTE_MISSING,
        )
        self._searches += tuple(queries)
        self._steps["searches"] = len(queries)
        if self._extend:
            self._resolver.extend_calls(self._resolver.calls_of(items))
        was = self._unfinished(NOTE_MISSING)
        hits = self._resolver.lookups(items)
        self._say_instead(was, self._unfinished(NOTE_MISSING))
        by_rank: dict[str, EvidenceUnit] = {}
        for rank in range(max(map(len, hits), default=0)):
            for units in hits:
                if rank < len(units):
                    by_rank.setdefault(units[rank].uid, units[rank])
        return list(by_rank.values())

    def _read_last(
        self, units: Sequence[EvidenceUnit], known: Sequence[int], new: Sequence[int], matter: int
    ) -> None:
        """For the run store: what the last call read, and how many of the passages that may matter it
        had no room for (each keeps its verdict)."""
        self._steps |= {
            "last": 1,
            "last_read": [units[i].uid for i in (*known, *new)],
            "new": len(new),
            "no_room": matter - len(known),
        }

    def _last(
        self,
        units: Sequence[EvidenceUnit],
        known: Sequence[int],
        new: Sequence[int],
        said: Mapping[int, Judgement],
    ) -> Any:
        """The last call's assessment of `units`, or its failure, returned: an answer from the
        passages `known` (which `said` has verdicts of, or whose part failed) and `new` together,
        and verdicts on those that have none and on `new`."""
        s = self._settings
        shown = [*known, *new]
        label = {i: f"E{n}" for n, i in enumerate(shown, start=1)}
        judged = [i for i in known if i in said]
        rest = [label[i] for i in shown if i not in judged]
        seen = [units[i] for i in shown]
        own = own_labels(seen, self._need, self._context)
        messages = _messages(
            LAST_TEMPLATE,
            self._need,
            self._context,
            seen,
            s,
            references=references(seen),
            judged="\n".join(f"{label[i]}: {said[i].verdict}" for i in judged) or "(none)",
            unjudged=", ".join(rest) or "(none)",
        )
        try:
            a = self._ask(
                ASSESSOR_ROLE,
                messages,
                ASSESS_MAX_TOKENS,
                lambda text: parse_assessment(text, len(seen), own, to_judge=bool(rest)),
            )
            return _or_none(_of_the_whole(a, shown, len(units)), len(units))
        except BudgetExceeded:
            raise
        except Exception as e:
            return e

    def _unfinished_lookups(self) -> list[str]:
        """One sentence for each kind of search with a call that failed or was never sent, and for
        what of the situation no search was planned."""
        s = self._settings
        out = []
        if s.dossier_situation_queries and self._resolver.n_applies_tools:
            out += situation_left_out(self._context, s.dossier_situation_queries)
        return out + [line for note in LOOKUPS for line in self._unfinished(note)]

    def _unfinished(self, note: str) -> list[str]:
        calls: list[str] = []
        for e in self._resolver.trail:
            if e.lookup == note:
                calls += _statuses(e)
        bad = Counter(st for st in calls if st != "ok")
        if not bad:
            return []
        why = ", ".join(NOT_SENT if st == "skipped_budget" else st for st in sorted(bad))
        return [
            f"{LOOKUPS[note]} was not searched for in full: {sum(bad.values())} of {len(calls)} "
            f"searches did not finish ({why})"
        ]

    def not_read_again(self, first: DossierResult, again: DossierResult) -> str:
        """For `not_done`, when the reading `again` after the questions failed and `first` stands."""
        why = again.block.not_done[-1]
        if self._settings.dossier_questioner != "directed":
            return f"what the questions found since was not judged: {why}"
        n = again.block.passages_found - first.block.passages_found
        return (
            f"{n} passage{'s' * (n > 1)} found since the first reading "
            f"{'were' if n > 1 else 'was'} not judged: {why}"
        )

    def unfinished_questions(self) -> list[str]:
        """The sentence of `not_done` for the Questioner's questions, for a request whose passages
        are not read again after them."""
        return self._unfinished(QUESTION)

    def _with_lost(
        self, a: Assessment, units: Sequence[EvidenceUnit], lost: set[int]
    ) -> tuple[Assessment, set[int], int]:
        """`a`, with the earlier reading's verdict for each passage of a part that failed now:
        nobody read that part again, so nothing speaks against it. Also: the passages that no
        reading judged, and how many of the kept may matter."""
        kept = {i: self._earlier[units[i].uid] for i in lost if units[i].uid in self._earlier}
        if not kept:
            return a, lost, 0
        both = [*a.judgements, *(replace(j, index=i) for i, j in kept.items())]
        a = replace(a, judgements=tuple(sorted(both, key=lambda j: j.index)))
        return a, lost - set(kept), sum(j.verdict in ("applies", "maybe") for j in kept.values())

    def _record(
        self, *, settled: bool, answer: str, verdicts: list[list[str]], **counts: Any
    ) -> None:
        """For the run store: a finished reading; or a round of one, where `settled` is the assessor's
        word and `cited` is the answer's alone."""
        calls = sum(n for role, n in self._calls.items() if role.startswith(ASSESSOR_ROLE))
        answered = "earlier" if self._stands else "yes"
        if not _has_words(answer):
            answered = "withdrawn" if self._withdrawn else "no"
        self._readings.append(
            self._steps
            | {
                "at_s": round(self._clock() - self._t0, 3),
                "calls": calls - sum(r["calls"] for r in self._readings),
                "settled": settled,
                "answered": answered,
                "verdicts": [v for v in verdicts if v[1] != "no"],
            }
            | counts
        )

    def _with_held(self, a: Assessment, units: Sequence[EvidenceUnit]) -> tuple[Assessment, int]:
        """`a`, with the earlier reading's verdict for each passage that applied or might and that
        `a` calls "no" or leaves out; and how many those are. More passages beside a rule do not
        make it apply less, and a caller who is not told of it cannot know. What answered then and
        does not now is not held: the answer is the later reading's."""
        said = {units[j.index].uid: j for j in a.judgements}
        held = {
            uid: replace(self._held[uid], index=i)
            for i, uid in enumerate(u.uid for u in units)
            if uid in self._held and (uid not in said or said[uid].verdict == "no")
        }
        both = sorted((said | held).values(), key=lambda j: j.index)
        return replace(a, judgements=tuple(both)), len(held)

    def _assessed(
        self, a: Assessment, units: Sequence[EvidenceUnit], found: int, lost: int, n_kept: int
    ) -> DossierResult:
        s = self._settings
        a, n_held = self._with_held(a, units)
        n_held += n_kept
        read = [f"E{i}" for i in range(1, len(units) + 1)]
        unknown = [m for m in dict.fromkeys(markers.used(a.answer)) if m not in read]
        answer, cut = markers.normalize(a.answer, set(read)), list[str]()
        cites = bool(markers.used(answer))
        if self._max_words is not None:  # before the checks: one is no repeat of words cut here
            answer = cap_cited(answer, self._max_words, cut)
            a = replace(a, answer=answer)
        self._held = {
            units[j.index].uid: j for j in a.judgements if j.verdict in ("applies", "maybe")
        }
        self._mattered = frozenset(units[j.index].uid for j in a.judgements if j.verdict != "no")
        self._earlier = {units[j.index].uid: j for j in a.judgements}
        self._answered = (answer, tuple(u.uid for u in units))
        self._open = (a.missing, a.ask_user)
        self._withdrawn = self._withdrawn and not _has_words(answer)
        self._read = len(self._resolver.trail)
        c = check(a, units, need=self._need, context=self._context, max_checks=s.dossier_max_checks)
        if n := len(units) - len(a.judgements) - lost:
            self._not_done.append(f"{_were(n)} read and got no verdict")
        cited = [read.index(m) for m in dict.fromkeys(markers.used(answer))]
        order = list(dict.fromkeys([*cited, *(k.index for k in c.checks)]))
        label = {i: f"E{n}" for n, i in enumerate(order, start=1)}
        answer = markers.MARKER.sub(lambda m: f"[{label[read.index(m.group()[1:-1])]}]", answer)
        answer = _unhashed(answer)
        shown = _within([units[i] for i in order], s.dossier_passage_chars)
        shown += _within([u for i, u in enumerate(units) if i not in label], s.dossier_other_chars)
        verdicts = Counter(j.verdict for j in a.judgements)
        block = self._block(
            "ok",
            found,
            checks=tuple(
                DossierCheckOut(
                    verdict=k.verdict,  # type: ignore[arg-type]
                    instruction=k.instruction,
                    quote=k.quote,
                    evidence_id=units[k.index].uid,
                    label=label[k.index],
                    doc_id=units[k.index].doc_id,
                    title=units[k.index].title,
                )
                for k in c.checks
            ),
            settled=a.settled and cites and not unknown and not c.unverified_values,
            missing=a.missing,
            ask_user=a.ask_user,
            unverified_values=c.unverified_values,
            passages_judged=len(a.judgements),
            passages_cited=len(order),
            passages_shown=len(shown),
            verdicts={v: verdicts[v] for v in VERDICTS if verdicts[v]},
            dropped_unquoted=c.unquoted,
            dropped_repeated=c.repeated,
            dropped_over_limit=c.over_limit,
        )
        self._record(
            settled=block.settled,
            answer=answer,
            missing=len(a.missing),
            ask_user=len(a.ask_user),
            verdicts=[[units[j.index].uid, j.verdict] for j in a.judgements],
            cited=[units[i].uid for i in order],
        )
        return DossierResult(
            block=block,
            answer=answer,
            citation_map=tuple((label[i], units[i].uid) for i in order),
            shown=tuple(shown),
            calls=dict(self._calls),
            searches=self._searches,
            read=tuple(u.uid for u in units),
            verdicts=tuple((units[j.index].uid, j.verdict) for j in a.judgements),
            instructions_dropped=c.instructions_dropped,
            kept_from_first=n_held,
            stands=self._stands,
            warnings=(
                *(
                    [f"the answer cited {len(unknown)} passage(s) that do not exist: removed"]
                    if unknown
                    else []
                ),
                *cut,
                *([WITHDRAWN] if self._withdrawn else []),
            ),
            readings=tuple(self._readings),
        )

    def with_how_to(self, r: DossierResult) -> DossierResult:
        """The last step, an option (`how_to`): `r` with the pages that tell how to do a step it requires, in
        a part of their own. What fails, a bug too, costs these pages only, and is named."""
        if not self._settings.dossier_how_to_pages or r.block.status != "ok":
            return r
        try:
            out, why = self._with_pages(r)
        except Exception as e:  # the result is there, and paid for
            none = r.block.model_copy(update={"how_to": HowToOut()})
            out, why = replace(r, block=none), _why(e)
        out = replace(out, calls=dict(self._calls))
        said = f"the pages that tell how to do a step were not looked for: {why}"
        return out.but(said) if why else out

    def _with_pages(self, r: DossierResult) -> tuple[DossierResult, str]:
        """`r` with the part; and why it has no pages, when the model was not asked or failed."""
        most, units = self._settings.dossier_how_to_pages, self._resolver.units
        others = how_to.others(units.values(), r.shown)
        chosen, why = self._how_to(r, others, most) if others else ([], "")

        def say(step: str, page: Sequence[EvidenceUnit]) -> str:
            """`step` as `_text` has it, without labels; "" when it has a value that neither the passages
            that the caller gets nor the request have."""
            read = [*r.shown, *page]
            texts = f"{self._need}\n{self._context}", *(f"{u.title}\n{u.text}" for u in read)
            bare = markers.bracket_bare(step, own_labels(read, self._need, self._context))
            bare = how_to.unlisted(bare, len(others), "\n".join(texts))
            said = _text(bare, how_to.STEP_CHARS)
            return "" if lacking(said, Holds(*texts)) else said

        have = {uid: label for label, uid in r.citation_map}
        part, new, n_new = how_to.gather(
            chosen, self._resolver, extend=self._extend, labels=have, say=say
        )
        shown = {u.uid for u in r.shown}
        added = [units[uid] for p in part.pages for uid in p.evidence_ids if uid not in shown]
        update = {
            "how_to": part,
            "passages_shown": r.block.passages_shown + len(added),
            "passages_found": r.block.passages_found + n_new,
        }
        out = replace(
            r,
            block=r.block.model_copy(update=update),
            citation_map=(*r.citation_map, *((label, uid) for uid, label in new.items())),
            shown=(*r.shown, *added),
        )
        return out, why

    def _how_to(
        self, r: DossierResult, others: Sequence[how_to.Page], most: int
    ) -> tuple[list[tuple[str, how_to.Page]], str]:
        """The steps and their pages that the model names; or none, and why."""
        if self._failed:
            return [], "the last reading failed"
        if self._spent():
            return [], NO_MONEY
        if self._left(how_to.ROLE) < how_to.MIN_S:
            return [], NO_TIME
        text = HOW_TO_TEMPLATE.text
        try:
            got = self._try(
                how_to.ROLE,
                how_to.messages(text, self._need, self._context, r.shown, others, most),
                how_to.MAX_TOKENS,
                lambda reply: how_to.parse(reply, others, most),
            )
        except BudgetExceeded as e:
            got = e
        return ([], _why(got)) if isinstance(got, Exception) else (got, "")

    def nothing_to_ask(self, reply: DraftIn) -> DossierResult | None:
        """The first step of a request whose draft decides whether to look (`DraftIn.asks_first`): the whole
        result when the model has no question about `reply`, or gave no reply that can be read. None when it asks:
        then the run is that of mode "review", and its questions are only told (`left_out.questions`). In mode
        "addition" and in mode "ask" it is all there is."""
        if reply.mode == "ask":
            return self._ask_look_draft(reply)
        if reply.mode == "addition":
            try:
                part = self._addition(reply)
            except Exception as e:  # the caller has the points
                part = LeftOutOut(status="failed", why=_why(e))
            return self._with(self._result("no_evidence", 0), part)
        messages = draft.question_messages(
            _first_step(reply).text, self._need, self._context, reply.text
        )
        try:
            asked = self._ask(
                PLANNER_ROLE, messages, draft.QUESTIONS_MAX_TOKENS, draft.parse_questions
            )
        except Exception as e:  # whether anything is worth looking up is not known
            why = f"the questioner failed ({_why(e)})"
            part = LeftOutOut(status="failed", why=why)
            return self._with(self._result("no_evidence", 0), part).but(why)
        self._questions = tuple(q for x in asked if (q := _clean(x)[:QUERY_MAX_CHARS]))
        if self._questions:
            return None
        return self._with(self._result("no_evidence", 0), LeftOutOut(status="ok"))

    def _ask_look_draft(self, reply: DraftIn) -> DossierResult:
        """Mode "ask" (ask.py): what `reply` leaves out, in two model calls. Never raises for a model's failure."""
        if ask.closes(self._need, reply.text, searched=reply.searched):
            return self._with(self._result("no_evidence", 0), LeftOutOut(status="ok"))
        s = self._settings
        own = Lookup(
            self._need, (self._need,), k=DEEP_PER_QUERY, per_query=DEEP_PER_QUERY, note=NOTE_FLOOR
        )
        (mine,) = self._looked_up((own,))
        seen = [self._resolver.units[uid] for uid in mine[: ask.SEEN]]
        try:
            searches = self._asked_by(seen, reply)
        except Exception as e:
            why = f"the questioner failed ({_why(e)})"
            part = LeftOutOut(status="failed", why=why)
            return self._with(self._result("no_evidence", 0), part).but(why)
        if not searches:
            part = LeftOutOut(status="ok", why=ask.NOTHING)
            return self._naming_lost_searches(self._with(self._result("no_evidence", 0), part))
        self._questions = tuple(q.query for q in searches)
        names = named_searches(seen[: s.k], asked=[self._need, *self._questions])
        found = self._looked_up((*named_lookups(names), *self._lookups_for(searches)))
        read = ask.merged(mine, found, s.dossier_ask_passages)
        if not read:
            part = LeftOutOut(status="ok", questions=self._questions)
            return self._naming_lost_searches(self._with(self._result("no_evidence", 0), part))
        try:
            drafted = self._draft_from(read, reply)
        except Exception as e:
            why = f"the drafter failed ({_why(e)})"
            part = LeftOutOut(status="failed", why=why, questions=self._questions)
            return self._with(self._result("ok", len(self._resolver.units)), part).but(why)
        told = self._drafted(drafted, read, reply)
        if drafted.missing and s.dossier_ask_looks > 1:
            told = self._second_look(drafted, read, reply) or told
        return self._naming_lost_searches(told)

    def _naming_lost_searches(self, r: DossierResult) -> DossierResult:
        """`r`, with the searches that had no reply. When that is most of them and nothing is told, the silence says
        nothing about the documents: the review has failed."""
        lost = [line for note in LOOKUPS for line in self._unfinished(note)]
        part = r.block.left_out
        if not lost or part is None:
            return r
        ends = [st for e in self._resolver.trail for st in _statuses(e)]
        failed = not part.points and 2 * sum(st != "ok" for st in ends) > len(ends)
        why = "; ".join(x for x in (*lost, part.why) if x)
        part = part.model_copy(update={"status": "failed" if failed else part.status, "why": why})
        r = r.but(*lost)
        return replace(r, block=r.block.model_copy(update={"left_out": part}))

    def _asked_by(self, seen: Sequence[EvidenceUnit], reply: DraftIn) -> list[Search]:
        """What the Questioner asks; with a second asker both lists by turns, each search once. None when it says that
        there is nothing to ask, and the second has nothing either. Raises when no search came of another reply. The second
        reads what the first does except the reply, with the prompt of the other modes."""
        s = self._settings
        most = s.dossier_ask_questions
        case = (self._need, self._context, seen, s)
        asks = [
            (
                _messages(
                    ASK_TEMPLATE, *case, draft=unlabel(compat_map(reply.text)), most=str(most)
                ),
                ask.QUESTIONS_MAX_TOKENS,
                lambda text: (
                    parse_searches(text, limit=most, asked=())
                    or ([] if ask.asks_nothing(text) else None)
                ),
            )
        ]
        if s.dossier_ask_askers > 1:
            others = s.dossier_follow_ups or most
            asks.append(
                (
                    _messages(FOLLOW_UP_TEMPLATE, *case, max_searches=str(others)),
                    PLAN_MAX_TOKENS,
                    lambda text: parse_searches(text, limit=others, asked=()),
                    ask.OTHER_ASKER_S,
                )
            )
        got = _side_by_side(lambda call: self._ask_or_why(PLANNER_ROLE, *call), asks)
        lists = [x for x in got if not isinstance(x, Exception)]
        once: dict[str, Search] = {}
        for x in chain.from_iterable(zip_longest(*lists)):
            if x is not None:
                once.setdefault(normalize_question(x.query), x)
        if not once and isinstance(got[0], Exception):
            raise got[0]
        return list(once.values())

    def _ask_or_why(self, role: str, *asks: Any) -> Any:
        """`_ask`, its failure returned and not raised: a call beside another one."""
        try:
            return self._ask(role, *asks)
        except Exception as e:
            return e

    def _lookups_for(self, searches: Sequence[Search]) -> tuple[Lookup, ...]:
        applies = self._resolver.n_applies_tools > 0
        return follow_up_lookups(searches, applies=applies, deep=True)

    def _looked_up(self, items: Sequence[Lookup]) -> list[list[str]]:
        """The passages (uid) that each lookup found, by rank."""
        if self._extend:
            self._resolver.extend_calls(self._resolver.calls_of(items))
        return [[u.uid for u in found] for found in self._resolver.lookups(items)]

    def _draft_from(self, read: Sequence[str], reply: DraftIn) -> ask.Drafted:
        role = ask.role(self._settings)
        if self._spent():
            raise ReplyError(NO_MONEY)
        if self._left(role) < ask.MIN_S:
            raise ReplyError(NO_TIME)
        messages = _messages(
            ASK_DRAFT_TEMPLATE,
            self._need,
            self._context,
            [self._resolver.units[uid] for uid in read],
            self._settings,
            draft=unlabel(compat_map(reply.text)),
            most=str(ask.MOST),
        )
        longest = partial(ask.max_tokens, self._settings)
        asks = (role, messages, longest, ask.parse)
        if role == ASSESSOR_ROLE:
            return self._ask(*asks, ask.DRAFT_S)
        token = _ASKED.set(_Asked(self._clock(), alone=True, within=ask.DRAFT_S))
        try:
            if isinstance(got := self._try(*asks), Exception):
                raise ReplyError(_why(got)) from got
        finally:
            _ASKED.reset(token)
        return got

    def _second_look(
        self, drafted: ask.Drafted, read: Sequence[str], reply: DraftIn
    ) -> DossierResult | None:
        """The Drafter once more, with what a search for what it missed has found; None when that brings nothing."""
        searches = [Search(q, (q,)) for x in drafted.missing if (q := _clean(x)[:QUERY_MAX_CHARS])]
        found = self._looked_up(self._lookups_for(searches))
        self._questions += tuple(q.query for q in searches)
        new = [uid for uid in ask.merged((), found, DEEP_PER_QUERY) if uid not in read]
        try:
            again = self._draft_from([*read, *new], reply) if new else None
        except Exception:  # the first draft stands
            return None
        return again and self._drafted(again, [*read, *new], reply)

    def _drafted(self, drafted: ask.Drafted, read: Sequence[str], reply: DraftIn) -> DossierResult:
        """The Drafter's sentences that hold, as points; and why the others do not."""
        units = [self._resolver.units[uid] for uid in read]
        english = drafted.language in addition.ENGLISH
        said = (lambda text: (text,)) if english else addition.readings
        words = f"{self._context}\n{self._need}"
        person = Holds(f"{words}\n{reply.text}")
        out: list[LeftOutPointOut] = []
        why: list[str] = []
        if drafted.cut:
            why.append(f"the draft was cut after {len(drafted.sentences)} sentences: too long")
        labels: dict[str, str] = {}
        for x in sorted(drafted.sentences, key=lambda x: x.kind != "wrong"):
            name, n_out, n_why = f"E{x.passage + 1}", len(out), len(why)
            if not 0 <= x.passage < len(units):
                why.append(f"{name}: no such passage")
                self._write(x.text, "", x.kind, why[-1], quote=x.quote, told_by=x.told_by)
                continue
            u = units[x.passage]
            found = quoted(x.quote, u.text)
            on_page = Holds(f"{u.title}\n{u.text}")
            if x.kind not in ask.KINDS:
                why.append(f"{name}: no such kind")
            elif len(x.text) > ask.SENTENCE_CHARS:
                why.append(f"{name}: too long")
            elif found is None:
                why.append(f"{name}: its quote is not on the page")
            elif new := min((lacking(t, on_page, person) for t in said(x.text)), key=len):
                why.append(f"{name}: not on the page: {', '.join(new)}")
            elif english and (lost := ask.turned(found[0], x.text, x.kind)):
                why.append(f"{name}: its {lost} is not the page's")
            elif english and ask.invents(x, words):
                why.append(f"{name}: the person has not written its reason")
            elif len(out) < ask.MOST and not any(p.quote == found[0] for p in out):
                out.append(
                    LeftOutPointOut(
                        reason=x.kind,
                        text=x.text,
                        quote=found[0],
                        evidence_id=u.uid,
                        label=labels.setdefault(u.uid, f"E{len(labels) + 1}"),
                        doc_id=u.doc_id,
                        title=u.title,
                        heading=ask.heading(drafted, x.kind),
                        told_by=wrote(x.told_by, words),
                    )
                )
            fate = "" if len(out) > n_out else why[-1] if len(why) > n_why else "one too many"
            self._write(x.text, u.uid, x.kind, fate, quote=x.quote, told_by=x.told_by)
        out, failed = self._checked(out, reply, why, readings=said)
        cited = dict.fromkeys(p.evidence_id for p in out)
        if len(cited) < len(labels):  # numbered without a gap
            labels = {uid: f"E{n}" for n, uid in enumerate(cited, 1)}
            out = [p.model_copy(update={"label": labels[p.evidence_id]}) for p in out]
        pages = {}
        for uid in cited:
            u = self._resolver.units[uid]
            pages[uid] = shown(u.title, u.text, [p.quote for p in out if p.evidence_id == uid])
        out = [p.model_copy(update={"page_words": pages[p.evidence_id]}) for p in out]
        part = LeftOutOut(
            status="failed" if failed else "ok",
            points=tuple(out),
            judged=len(read),
            why="; ".join(why),
            questions=self._questions,
        )
        told = [self._resolver.units[uid] for uid in labels]
        r = self._result("ok", len(self._resolver.units), told)
        n = {"passages_cited": len(told), "passages_shown": len(told)}
        r = replace(
            r,
            block=r.block.model_copy(update=n),
            citation_map=tuple((label, uid) for uid, label in labels.items()),
            read=tuple(read),
            verdicts=tuple((read[i], w) for i, w in drafted.words.items() if 0 <= i < len(read)),
        )
        return self._with(r, part)

    def _write(self, text: str, uid: str, kind: str, dropped: str, **more: str) -> None:
        """A drafted sentence for the stored run, whatever becomes of it: `dropped` says why it is not told."""
        self._written.append(
            {"text": text, "evidence_id": uid, "kind": kind, "dropped": dropped} | more
        )

    def _checked(
        self,
        points: Sequence[LeftOutPointOut],
        reply: DraftIn,
        why: list[str],
        *,
        readings: Callable[[str], Sequence[str]] = lambda text: (text,),
        among: Sequence[str] = (),
    ) -> tuple[list[LeftOutPointOut], bool]:
        """`points` as they may go out (check.py), and whether the check failed: then none of them does. Why one is
        dropped is added to `why`. `among`: the passages (uid) in which a value is looked for that a point's own has not."""
        if not self._settings.dossier_check_points or not points:
            return list(points), False
        points = [points[i] for i in checking.in_order([p.reason for p in points])]
        person = Holds(f"{self._context}\n{self._need}\n{reply.text}")
        told, pages = [], []
        for p in points:
            u = self._resolver.units[p.evidence_id]
            on_page = [Holds(f"{u.title}\n{u.text}")]
            others = []
            for uid in among:
                new = lacking(p.text, *on_page, person)
                if new and any(Holds(self._resolver.units[uid].text)(v) for v in new):
                    other = self._resolver.units[uid]
                    others.append((other.title, other.text))
                    on_page.append(Holds(f"{other.title}\n{other.text}"))
            told.append(checking.Told(p.text, u.title, u.text, p.reason == "wrong", tuple(others)))
            pages.append(on_page)
        try:
            if self._spent():
                raise ReplyError(NO_MONEY)
            if self._left(ASSESSOR_ROLE) < checking.MIN_S:
                raise ReplyError(NO_TIME)
            looked = self._ask(
                ASSESSOR_ROLE,
                checking.messages(CHECK_TEMPLATE.text, self._need, self._context, reply.text, told),
                checking.MAX_TOKENS,
                lambda text: checking.parse(text, len(told)),
                checking.CHECK_S,
            )
        except Exception as e:
            why.append(f"the check failed ({_why(e)})")
            for p in points:
                self._write(p.text, p.evidence_id, p.reason, why[-1], step="check")
            return [], True
        out = []
        for p, on_page, c in zip(points, pages, looked, strict=True):
            lost = ""
            if c.word == "drop":
                lost = f"the check: {c.why}"
            elif checking.unmended(p.text, c):
                lost = f"the check: it takes for granted: {c.taken}"
            elif len(c.text) > checking.SENTENCE_CHARS:
                lost = "its correction is too long"
            elif c.text and (new := min((lacking(t, *on_page, person) for t in readings(c.text)), key=len)):  # fmt: skip
                lost = f"its correction is not on the page: {', '.join(new)}"
            if lost:
                why.append(f"{p.label}: {lost}")
            else:
                out.append(p.model_copy(update={"text": c.text}) if c.text else p)
            self._write(
                p.text, p.evidence_id, p.reason, lost, step="check", now=c.text, found=c.why
            )
        return out, False

    def _addition(self, reply: DraftIn) -> LeftOutOut:
        """A sentence for each point that the caller tells, in the person's language (addition.py)."""
        points = reply.points or ()
        if self._left(addition.ROLE) < addition.MIN_S:
            return LeftOutOut(status="failed", why=NO_TIME)
        asked = f"{self._context}\n{self._need}"
        headings = [addition.heading_of(p.reason, searched=reply.searched) for p in points]
        kinds = list(dict.fromkeys(headings))
        written = self._try(
            addition.ROLE,
            addition.messages(
                ADDITION_TEMPLATE.text, asked, reply.text, [p.model_dump() for p in points], kinds
            ),
            addition.MAX_TOKENS,
            lambda text: addition.parse(text, len(points), kinds),
        )
        if isinstance(written, Exception):
            raise written
        out, why = holding(written, points, headings=headings, asked=asked)
        return LeftOutOut(status="ok", addition=out, why="; ".join(why))

    def with_left_out(self, r: DossierResult, reply: DraftIn) -> DossierResult:
        """The last step of a request with a draft (`draft`): `r`, and which of its points `reply` leaves out. When
        it fails, for whatever reason, no point is given, and the block says why. A reply that was written without
        a search is not judged: all of `r` is news to it."""
        try:
            part = self._left_out(r, reply)
        except Exception as e:  # the result is there, and paid for
            part = LeftOutOut(status="failed", why=_why(e))
        return self._with(r, part.model_copy(update={"questions": self._questions}))

    def _with(self, r: DossierResult, part: LeftOutOut) -> DossierResult:
        block = r.block.model_copy(update={"left_out": part})
        return replace(r, block=block, calls=dict(self._calls), drafted=tuple(self._written))

    def _left_out(self, r: DossierResult, reply: DraftIn) -> LeftOutOut:
        if r.block.status == "fallback" or (r.block.status == "no_evidence" and r.block.not_done):
            return LeftOutOut(status="failed", why="; ".join(r.block.not_done))
        if not reply.searched:
            return LeftOutOut(status="ok")
        points = draft.sentences(r.answer, r.block.unverified_values)
        points += [draft.Point(c.instruction or c.quote, c.quote, c.label) for c in r.block.checks]
        if not points:
            return LeftOutOut(status="ok")
        if self._spent() or self._left(ASSESSOR_ROLE) < draft.MIN_S:
            return LeftOutOut(status="failed", why=NO_MONEY if self._spent() else NO_TIME)
        of = {label: self._resolver.units[uid] for label, uid in r.citation_map}
        titles = {label: u.title for label, u in of.items()}
        words = self._try(
            ASSESSOR_ROLE,
            draft.messages(
                DRAFT_TEMPLATE.text, self._need, self._context, reply.text, points, titles
            ),
            draft.MAX_TOKENS,
            lambda text: draft.parse(text, len(points)),
            lambda text: draft.correction(text, len(points)),
        )
        if isinstance(words, Exception):
            raise words
        sent = tuple(
            LeftOutPointOut(
                reason=word,
                text=p.text,
                quote=p.quote,
                evidence_id=of[p.label].uid,
                label=p.label,
                doc_id=of[p.label].doc_id,
                title=of[p.label].title,
            )
            for p, word in zip(points, words, strict=True)
            if word in draft.SENT
        )
        why: list[str] = []
        held, failed = self._checked(
            sent, reply, why, among=tuple(of_uid for _, of_uid in r.citation_map)
        )
        return LeftOutOut(
            status="failed" if failed else "ok",
            points=tuple(held),
            judged=len(points),
            why="; ".join(why),
        )

    def _block(self, status: Any, found: int, **kw: Any) -> DossierOut:
        return DossierOut(
            version=DOSSIER_VERSION,
            status=status,
            complete=not self._not_done,
            not_done=tuple(self._not_done),
            passages_found=found,
            passages_screened=self._n_sorted,
            **kw,
        )

    def _result(self, status: Any, found: int, shown: Sequence[EvidenceUnit] = ()) -> DossierResult:
        return DossierResult(
            block=self._block(status, found),
            shown=tuple(shown),
            calls=dict(self._calls),
            searches=self._searches,
            readings=tuple(self._readings),
        )


def _not_together(why: str) -> str:
    return f"what may matter was not read together: {why}"


def _sorted(said: Mapping[int, Judgement]) -> tuple[Judgement, ...]:
    return tuple(said[i] for i in sorted(said))


def _within(units: Sequence[EvidenceUnit], budget: int) -> list[EvidenceUnit]:
    """The longest prefix of `units` whose text fits `budget` characters."""
    out, used = [], 0
    for u in units:
        used += len(u.text)
        if used > budget:
            break
        out.append(u)
    return out
