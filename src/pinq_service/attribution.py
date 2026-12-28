"""AttributingAnswerer (`answerer_mode = "attributed"`): attribute AFTER answering, with
VERIFIED citations (`ATTRIBUTION_VERSION` seek-attribution-v5; docs/SEEK.md, "Verified
attribution").

The answer is the paper's: `FrozenLLMAnswerer` writes it exactly as in research (its prompt,
its request bytes, its word cap). Its text is never rewritten: markers are inserted, and
`unmark(text)` gives the frozen text back (checked; `last.frozen_text` is that text).

**Claims.** The answer is split into sentences (`split_sentences`: after terminal punctuation,
also when a closing quote or bracket follows it ('."', '.”', '.)'), and after an ellipsis
before a capital, but not after a single capital initial or a listed honorific, so "James B.
Smith" and "The U.S. Army" stay whole). Only the attributed answerer uses this split; the
citing answerer has its own. A sentence is a bare VERDICT only when every word of it ([E#] and
[unsupported] markers and punctuation removed; words are runs of letters and digits, an
inner apostrophe kept) is in the closed set `VERDICT_WORDS`, or it has no word; every other
sentence is a CLAIM (`is_claim_sentence`), whatever its case or length: "No.", "It is not.",
"Both are." are verdicts; "The piano.", "He won.", "None.", "It is three." are claims.
A claim sentence that only says the evidence is silent ("Cannot be determined from the
provided evidence.", "The evidence does not state where he died.") is an ABSTENTION
(`abstention.is_abstention`, decided by the service, never by the attributor: the rule
prefers a false claim to a false abstention). The others are WORLD claims. Abstentions are
never sent to the attributor, never marked and never cited; they are listed with status
`abstention` and counted (`n_abstentions`).

**The request** (role "attributor"; `prompts/attribute_verified.txt`, hash `seek_attribute`)
gives the task, the evidence numbered E1..En and fenced as the citing answerer fences it
(per-item HMAC nonce labels; label-shaped text neutralised: `answerer._unlabel`), the whole
answer for context, and the WORLD claim sentences only, numbered C1..Ck. The reply is JSON: per
claim, `support` (each a `label` and a verbatim `quote` from that item) and `unsupported`
(true when no item supports it). JSON mode (`response_format` json_object) when `json_mode`.
An answer with no world claim makes no call.

**The quote check** (`verify_quote`), deterministic: the quote, folded (`fold_quote`: NFKC,
format characters dropped, casefolded, curly quotes and dashes made ASCII, whitespace runs
collapsed, surrounding quote marks, ellipses and end punctuation stripped), must be at least
`QUOTE_MIN_CHARS` characters, occur in the named item's TEXT as the prompt showed it (or its
raw text, both folded the same way; a match only in the item's title does not count), and
share at least one content token with the claim sentence (`content_tokens`: a number, or a
word of 4+ characters not in `QUOTE_STOPWORDS`, a final plural "s" dropped). A support whose
quote passes is VERIFIED: the item's text contains those words and they touch the claim. It
is NOT entailment: a quote can share "Yeltsin" with "Yeltsin died in Paris" and say nothing
of Paris. Per claim `quote_shares_claim_token` records whether an offered quote found in an
item's text shared a token (None when none was found there); `quote_overlap_rate` is the
share over world claims with such a quote.

**Comparisons** (`comparison_kind`, `plan_comparison`, `typed_facts`). A temporal
comparison ("X was born later", "X died first", "X came out first", "X was established
first", "X is older", "A lived longer than B") or a same-country one is checked on TYPED facts
when its two compared entities resolve: the entities the claim names (an item's title, a
parenthesised qualifier dropped, all of whose content tokens are in the text, and that no
longer listed title the text also names contains; "A ... than B": A the subject), plus, when
the claim names one, the one other entity the request's question names. The typed facts are
read from each entity's quote (in that item's text): a lifespan "(... YYYY - ... YYYY)" (the
item's parenthesised group the quote overlaps, both years in the quote: birth, death), "born
... YYYY", "died ... YYYY"; "is a YYYY ... film / album / novel / ..." or "released in YYYY";
"founded / established / formed / incorporated in YYYY"; a word of the closed
`NATIONALITY_WORDS`. A year in any other context ("before 2010", tour dates) is not a fact.
A temporal comparison is verified ONLY when both entities' typed facts are found and agree
with the stated direction (first / earlier / older = the smaller year; later / more recently
/ younger = the larger; "lived longer" = the longer lifespan; a tie contradicts): otherwise
nothing is verified for it (no fallback), and the re-ask names the typed fact needed. A
same-country claim is verified when both words are found and are identical for "same",
different for "not ... the same"; a contradiction verifies nothing; a side without its word
leaves it to the normal check. A comparison whose entities do not resolve, and a possessive
or multi-hop one ("X's director", "its director", "the director of X", any role noun), keep
the normal check. There is no answer-only title rule.

**Every check is recorded**: `checks`, one record per offered support (`call` first or
reask, `claim` number, `sentence` index, `label`, `quote`, `matched_in` body / title / none,
`shared_tokens`, `verdict` verified / rejected / dropped, `reason`), and `replies`, every
attributor reply as received ({`call`, `text`}); both in `record()` (the stored run, the
gate's and the replay's seek.json).
Only verified supports are rendered (`[E1][E3]` before the sentence's terminal punctuation)
and cited: the answer never shows a citation the service could not verify. A label naming no
listed item, or a claim number outside 1..k, is dropped and counted (`dropped`, a warning).

**Claim states** (`ClaimAttribution.status`), every claim sentence exactly one: `abstention`
(above), or for a world claim one of:
- `cited`: at least one verified support (rendered, in `evidence_ids`, first verified quote
  in `quote`);
- `unsupported`: the attributor declared it (`"unsupported": true`) and gave no verified
  support. Marked in the text by `UNSUPPORTED_MARK` ("[unsupported]") where markers go;
- `unresolved`: neither (no entry, an empty entry not declared, or only unverified quotes).
  No marker.
Without evidence no call is made and every world claim is `unsupported` (nothing can
support it).

**One re-ask** (`reask`, `Settings.attribution_reask`): when claims are unresolved after the
first reply, ONE follow-up (`prompts/attribute_reask.txt`, hash `seek_attribute_reask`; the
first request, the reply as the assistant's turn, then the re-ask) lists ONLY those claims,
each with why (no entry; the quote for E2 does not occur in E2; too short; no quote; a label
naming no item). Its entries replace the state of the claims it asked about (an entry for
another claim is dropped and counted; a claim it does not answer keeps the first state).
Bounded as the Questioner's re-ask is: sent only when the time left before the attributor's
limit (`time_left`) exceeds max(this run's first attribution call, `estimate()`, the turn
estimate); otherwise skipped (`reask_skipped`). A failed or unparseable re-ask keeps the
first reply (`reask_failed`, a warning). At most two attribution calls; both are metered
calls of the run (charged).

**Coverages** (all None when the attribution failed; world-claim ones None without a world
claim, all-sentence ones None without a claim sentence):
- `claim_coverage_verified` = cited / world claims (the honest one);
- `claim_supported_or_disclosed` = (cited + unsupported) / world claims;
- `claim_coverage_verified_all_sentences` = cited / claim sentences (world + abstentions),
  and `claim_supported_or_disclosed_all_sentences` = (cited + unsupported + abstentions) /
  claim sentences (an abstention discloses itself): continuity with seek-attribution-v2;
- `abstention_share` = abstentions / claim sentences;
- `citation_precision_proxy` = verified supports / labelled supports (labels naming a listed
  item), from each claim's deciding entry; None when nothing was labelled;
- `claim_coverage` (as in earlier measurements) = claim sentences given at
  least one label naming a listed item, verified or not / claim sentences (abstentions
  included, never labelled); 0 when there are claims and none is;
- `coverage` (continuity) = sentences given a label / sentences (verdicts are not asked);
- `verified_before_reask` = cited after the first reply / world claims.
All are counted before the verdict inheritance below, so none is raised by it.

**Verdict inheritance.** A verdict sentence takes the verified labels of the FIRST WORLD
claim after it, when that claim is cited ("No. Kunturwasa is in Peru [E1]." becomes "No
[E1]. Kunturwasa is in Peru [E1]."); `inherited` counts them; the cited ids are the claim's.

Never degraded: when the first call fails or is cut, or its reply has no `claims` list, the
frozen answer is returned unchanged and uncited, with a warning, every world claim unresolved
(abstentions stay abstentions), and
the coverages are None (`failed`). An answer that already holds marker-shaped text (`[E2]`,
`[unsupported]`) is not attributed (its own text would read as markers): uncited, failed.
Hedge detection and the word cap are the frozen answer's (markers are not words).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, ClassVar, NamedTuple

from pinq.budget import BudgetLedger
from pinq.protocols import LLM
from pinq.types import Answer, Draft, Evidence, TaskView
from pinq_service import markers
from pinq_service.abstention import is_abstention
from pinq_service.answerer import _unlabel
from pinq_service.markers import used
from pinq_service.prompt_safety import fill, fold, require_placeholders

ATTRIBUTION_VERSION = "seek-attribution-v5"


def _template(name: str, fields: frozenset[str]) -> tuple[str, str]:
    raw = (files("pinq_service") / "prompts" / name).read_bytes()
    text = raw.decode("utf-8")
    require_placeholders(text, fields, name)
    return text, hashlib.sha256(raw).hexdigest()


TEMPLATE, TEMPLATE_SHA = _template(
    "attribute_verified.txt",
    frozenset({"question", "evidence", "answer", "claims", "n", "nonce", "min_chars"}),
)
REASK_TEMPLATE, REASK_SHA = _template("attribute_reask.txt", frozenset({"problems", "min_chars"}))

ROLE = "attributor"
# content tokens; the client adds the reasoning headroom. Measured replies (no quotes) were p95
# 225 (gpt-oss) / 550 (Haiku, reasoning included) completion tokens; a quote adds ~10-30.
ATTRIBUTION_MAX_TOKENS = 600
QUOTE_MIN_CHARS = 12  # folded characters: "born in 1932" is the shortest useful kind
UNSUPPORTED_MARK = markers.UNSUPPORTED  # "[unsupported]": not a word (citations.count_words)
JSON_OBJECT: Mapping[str, str] = {"type": "json_object"}
CITED, UNSUPPORTED, UNRESOLVED = "cited", "unsupported", "unresolved"
ABSTENTION = "abstention"  # a statement that the evidence is silent (abstention.py)
UNCITED = "the answer is returned uncited"
_MAX_REPLY_CHARS = 20000
_DECODER = json.JSONDecoder()
# After terminal punctuation, also when a closing quote or bracket follows it ('."', '.”',
# '.)'); after an ellipsis only before a capital or an opening quote or bracket.
_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)\]]))\s+|(?<=…)\s+(?=[A-Z\"“‘(\[])")
# A sentence does not end after a single capital initial ("James B.", "U.S.") or a listed
# honorific: the splitter once split "James B." and "Mr." off as claims no evidence supports.
_NO_END = re.compile(r"(?:^|[\s(.])(?:[A-Z]|Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|Mt|Ft|vs)\.$")
_LABEL = re.compile(r"^\[?\s*[Ee]\s*(\d{1,4})\s*\]?$")
# "2", "C2", and "C2: <the claim's text>" (gpt-oss writes the claim back after its number)
_CLAIM_NO = re.compile(r"^\s*[Cc]?\s*(\d{1,4})\s*(?::.*)?$", re.DOTALL)
_TERMINAL = re.compile(r"(?:[.!?]+|…)[\"'”’)\]]*$")
_INSERTED = re.compile(r" (?:\[E\d+\])+| \[unsupported\]")
_ASCII = str.maketrans(
    {
        "‘": "'", "’": "'", "‛": "'", "′": "'", "`": "'",
        "“": '"', "”": '"', "„": '"', "″": '"',
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    }
)  # fmt: skip
_QUOTE_ENDS = " \"'.,;:"
_TOKEN = re.compile(r"[^\W_]+")
# Words of 4+ characters that carry no content for the quote/claim overlap check.
QUOTE_STOPWORDS = frozenset(
    {
        "about", "above", "after", "again", "also", "among", "been", "before", "being",
        "below", "between", "both", "but", "came", "come", "could", "does", "doing", "done",
        "down", "during", "each", "even", "ever", "every", "from", "further", "have",
        "having", "here", "into", "itself", "just", "like", "made", "make", "many", "more",
        "most", "much", "must", "neither", "never", "none", "only", "other", "over", "same",
        "should", "since", "some", "such", "than", "that", "their", "them", "then", "there",
        "these", "they", "this", "those", "through", "thus", "under", "until", "upon",
        "very", "were", "what", "when", "where", "which", "while", "whom", "whose", "will",
        "with", "within", "without", "would", "your", "evidence", "source", "sources",
        "item", "items", "passage", "passages", "document", "documents", "information",
        "provided", "stated", "states", "state", "according", "answer", "question",
    }
)  # fmt: skip
# The CLOSED set of words a bare verdict is made of (casefolded, ’ read as '): verdicts,
# negators, auxiliaries, pronouns, quantifiers. ANY other word makes a sentence a claim.
VERDICT_WORDS = frozenset(
    {
        "yes", "no", "true", "false", "unknown", "correct", "incorrect",
        "not", "neither", "nor", "both", "either", "so", "and",
        "it", "they", "he", "she", "that", "this",
        "is", "are", "was", "were", "be", "do", "does", "did", "has", "have", "had", "can",
        "cannot", "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
        "hasn't", "haven't", "hadn't", "can't",
    }
)  # fmt: skip
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


@dataclass(frozen=True, slots=True)
class ClaimAttribution:
    index: int  # the sentence's 1-based position in the answer
    text: str  # the sentence as the frozen answerer wrote it
    status: str  # CITED, UNSUPPORTED, UNRESOLVED or ABSTENTION
    evidence_ids: tuple[str, ...] = ()  # verified supports only, in the attributor's order
    quote: str = ""  # the first verified quote, as the attributor wrote it
    labels: tuple[str, ...] = ()  # the verified labels (E#), as rendered
    # of the quotes offered for it that occur in an item's text: did one share a content
    # token with the claim? None when no offered quote occurred in an item's text
    quote_shares_claim_token: bool | None = None

    def record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "status": self.status,
            "evidence_ids": list(self.evidence_ids),
            "quote": self.quote,
            "quote_shares_claim_token": self.quote_shares_claim_token,
        }


@dataclass(frozen=True, slots=True)
class AttributionResult:
    frozen_text: str  # the frozen answerer's text: the answer, unmarked
    citation_map: tuple[tuple[str, str], ...]  # (marker, uid), first-appearance order
    warnings: tuple[str, ...]
    coverage: float | None  # sentences labelled / sentences; None when it failed
    failed: bool = False
    dropped: int = 0  # labels naming no item + claim numbers out of range / not asked
    claim_coverage: float | None = None  # claims labelled (verified or not) / claims
    inherited: int = 0  # verdict sentences given the next cited claim's labels
    claim_coverage_verified: float | None = None  # over world claims
    claim_supported_or_disclosed: float | None = None  # over world claims
    claim_coverage_verified_all_sentences: float | None = None  # over claim sentences
    claim_supported_or_disclosed_all_sentences: float | None = None
    abstention_share: float | None = None  # abstentions / claim sentences
    n_abstentions: int = 0
    verified_before_reask: float | None = None
    labelled: int = 0  # supports naming a listed item (each claim's deciding entry)
    quotes_in_body: int = 0  # world claims with an offered quote found in an item's text
    quotes_sharing_claim_token: int = 0  # ... of those, one sharing a content token
    verified: int = 0  # ... of those, with a verified quote
    claims: tuple[ClaimAttribution, ...] = ()
    reask_sent: int = 0
    reask_skipped: int = 0
    reask_failed: int = 0
    json_mode: bool = False
    settings: Mapping[str, Any] = field(default_factory=dict)  # reask, json_mode, ...
    # every offered support and its check (the call, claim, label, quote, matched_in,
    # shared_tokens, verdict, reason), and every attributor reply ({call, text})
    checks: tuple[dict[str, Any], ...] = ()
    replies: tuple[dict[str, str], ...] = ()

    @property
    def citation_precision_proxy(self) -> float | None:
        return _share(self.verified, self.labelled)

    @property
    def quote_overlap_rate(self) -> float | None:
        """Of the world claims given a quote found in an item's text, the share where one
        such quote shares a content token with the claim."""
        return _share(self.quotes_sharing_claim_token, self.quotes_in_body)

    def record(self) -> dict[str, Any]:
        """The flat record the driver stores (`seek_attribution`), the gate and the replay
        write (`attribution_<field>` in seek.json, `seek_attribution_<field>` in status.json)
        and the summaries read. `RECORD_FIELDS` are its scalar fields."""
        n = len(self.claims)
        count = {
            st: sum(1 for c in self.claims if c.status == st)
            for st in (CITED, UNSUPPORTED, UNRESOLVED)
        }
        return {
            "version": ATTRIBUTION_VERSION,
            "coverage": self.coverage,
            "claim_coverage": self.claim_coverage,
            "claim_coverage_verified": self.claim_coverage_verified,
            "claim_supported_or_disclosed": self.claim_supported_or_disclosed,
            "claim_coverage_verified_all_sentences": self.claim_coverage_verified_all_sentences,
            "claim_supported_or_disclosed_all_sentences": (
                self.claim_supported_or_disclosed_all_sentences
            ),
            "abstention_share": self.abstention_share,
            "n_abstentions": self.n_abstentions,
            "citation_precision_proxy": self.citation_precision_proxy,
            "quote_overlap_rate": self.quote_overlap_rate,
            "quotes_in_body": self.quotes_in_body,
            "quotes_sharing_claim_token": self.quotes_sharing_claim_token,
            "verified_before_reask": self.verified_before_reask,
            "labelled": self.labelled,
            "verified": self.verified,
            "claims_total": n,
            "claims_world": n - self.n_abstentions,
            "claims_cited": count[CITED],
            "claims_unsupported": count[UNSUPPORTED],
            "claims_unresolved": count[UNRESOLVED],
            "reask_sent": self.reask_sent,
            "reask_skipped": self.reask_skipped,
            "reask_failed": self.reask_failed,
            "json_mode": self.json_mode,
            "inherited": self.inherited,
            "failed": self.failed,
            "dropped": self.dropped,
            "frozen_text": self.frozen_text,
            "claims": [c.record() for c in self.claims],
            "checks": list(self.checks),
            "replies": list(self.replies),
        }


RECORD_FIELDS = (
    "version",
    "coverage",
    "claim_coverage",
    "claim_coverage_verified",
    "claim_supported_or_disclosed",
    "claim_coverage_verified_all_sentences",
    "claim_supported_or_disclosed_all_sentences",
    "abstention_share",
    "n_abstentions",
    "citation_precision_proxy",
    "quote_overlap_rate",
    "quotes_in_body",
    "quotes_sharing_claim_token",
    "verified_before_reask",
    "labelled",
    "verified",
    "claims_total",
    "claims_world",
    "claims_cited",
    "claims_unsupported",
    "claims_unresolved",
    "reask_sent",
    "reask_skipped",
    "reask_failed",
    "json_mode",
    "inherited",
    "failed",
    "dropped",
)


def is_claim_sentence(sentence: str) -> bool:
    """False only for a bare verdict: every word ([E#] and [unsupported] markers and
    punctuation removed) is in the closed `VERDICT_WORDS` set (or there is no word). Any
    other word, whatever its case or the sentence's length, makes it a claim."""
    words = _WORD.findall(markers.strip(sentence).replace(UNSUPPORTED_MARK, " "))
    return not all(w.casefold().replace("’", "'") in VERDICT_WORDS for w in words)


def _share(hit: int, of: int) -> float | None:
    return round(hit / of, 6) if of else None


def split_sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence, split after terminal punctuation, but not after a
    single capital initial or a listed honorific (`_NO_END`); whitespace between sentences
    belongs to none."""
    spans, start = [], 0
    for m in _SPLIT.finditer(text):
        if _NO_END.search(text[start : m.start()]):
            continue
        spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text.rstrip())))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def fold_quote(text: str) -> str:
    """The form quotes and items are compared in: NFKC with format characters dropped,
    casefolded, curly quotes and dashes as ASCII, whitespace runs as one space."""
    return " ".join(fold(text).casefold().translate(_ASCII).split())


def _quote_core(quote: str) -> str:
    """The folded quote without surrounding quote marks, ellipses and end punctuation."""
    q = fold_quote(quote)
    while True:
        stripped = q.strip(_QUOTE_ENDS).removeprefix("...").removesuffix("...")
        if stripped == q:
            return q
        q = stripped


def content_tokens(text: str) -> set[str]:
    """The folded tokens that carry content: any token with a digit, or a word of at least 4
    characters not in `QUOTE_STOPWORDS`; a final plural "s" is dropped ("values" and
    "value" are one token), not a final "ss"."""
    toks = _TOKEN.findall(fold_quote(text))
    return {
        t[:-1] if len(t) >= 5 and t.endswith("s") and not t.endswith("ss") else t
        for t in toks
        if any(c.isdigit() for c in t) or (len(t) >= 4 and t not in QUOTE_STOPWORDS)
    }


class QuoteCheck(NamedTuple):
    why: str  # "" when verified; else why not, for the re-ask ({label} filled in later)
    in_body: bool  # the quote occurs in the item's text (not only its title)
    shares: bool  # ... and shares a content token with the claim sentence
    matched_in: str = "none"  # "body", "title" (only there) or "none"
    shared: tuple[str, ...] = ()  # the content tokens it shares with the claim


def verify_quote(quote: str, body: tuple[str, ...], title: str, claim: str) -> QuoteCheck:
    """Is `quote` VERIFIED for the claim sentence `claim`: at least `QUOTE_MIN_CHARS`
    characters (folded), found in the item's TEXT (`body`: its folded text as shown and raw;
    a match only in its `title` does not count), and sharing at least one content token
    (`content_tokens`: a number, or a non-stopword of 4+ characters) with the claim. That is
    an overlap check, not entailment."""
    q, located = _locate(quote, body, title)
    if located is not None:
        return located
    shared = tuple(sorted(content_tokens(q) & content_tokens(claim)))
    if not shared:
        return QuoteCheck(
            "has a quote that shares no word or number with the claim (quote the words that "
            "support it)",
            True,
            False,
            "body",
        )
    return QuoteCheck("", True, True, "body", shared)


def _locate(quote: str, body: tuple[str, ...], title: str) -> tuple[str, QuoteCheck | None]:
    """The folded quote, and a failed check when it is empty, too short or not in the
    item's text (None when it is found there)."""
    q = _quote_core(quote)
    if not q:
        return q, QuoteCheck("was given without a quote", False, False)
    if len(q) < QUOTE_MIN_CHARS:
        return q, QuoteCheck(f"has a quote shorter than {QUOTE_MIN_CHARS} characters", False, False)
    if not any(q in s for s in body):
        if q in title:
            return q, QuoteCheck(
                "has a quote that occurs only in the title of {label} (quote the item's text)",
                False,
                False,
                "title",
            )
        return q, QuoteCheck(
            "has a quote that occurs nowhere in {label} (quote the item's text)", False, False
        )
    return q, None


# ----------------------------------------------------------------- comparisons

# A claim about a RELATED entity ("X's director", "its director", "the director of X", "X
# director died later") needs the hop, which no single quote checks: never a per-entity
# comparison; the normal check decides.
_ROLE = (
    r"(?:director|father|mother|son|daughter|wife|husband|spouse|composer|author|writer"
    r"|producer|creator|founder|singer|actor|actress|child|children|parent|sibling|brother"
    r"|sister|grandfather|grandmother|grandson|granddaughter|uncle|aunt|nephew|niece"
    r"|predecessor|successor|owner|leader|coach|captain|star|performer|publisher|studio)s?"
)
_MULTIHOP = re.compile(rf"\b{_ROLE}\b|[^\W_]['’]s\b|\b(?:its|their|his|her)\s", re.IGNORECASE)
_TEMPORAL = re.compile(
    r"\b(?:is|was|are|were)\s+(?:the\s+)?(?:older|younger)\b|\b(?:older|younger)\s+than\b"
    r"|\blived longer\b|\b(?:earlier|later|sooner) than\b"
    r"|\b(?:born|died|came out|released|founded|established|formed|premiered|published"
    r"|opened)\b(?:\s+\S+){0,3}?\s+(?:first|earlier|later|sooner|last|more recently)\b",
    re.IGNORECASE,
)
_SAME_COUNTRY = re.compile(r"\bsame (?:country|nationality)\b|\bfrom the same\b", re.IGNORECASE)
# A CLOSED list: the quote must carry one of these to support a same-country comparison. It
# only says the attribute is present; it never maps a word onto the claim.
NATIONALITY_WORDS = frozenset(
    {
        "american", "british", "english", "scottish", "welsh", "irish", "french", "german",
        "italian", "spanish", "portuguese", "dutch", "belgian", "swiss", "austrian", "swedish",
        "norwegian", "danish", "finnish", "icelandic", "polish", "czech", "czechoslovak",
        "slovak", "hungarian", "romanian", "bulgarian", "greek", "turkish", "russian", "soviet",
        "ukrainian", "serbian", "croatian", "yugoslav", "canadian", "mexican", "brazilian",
        "argentine", "argentinian", "chilean", "peruvian", "colombian", "venezuelan", "cuban",
        "chinese", "japanese", "korean", "indian", "pakistani", "bangladeshi", "iranian",
        "persian", "iraqi", "israeli", "egyptian", "nigerian", "ghanaian", "kenyan",
        "south african", "australian", "filipino", "indonesian", "thai", "vietnamese",
        "united states", "united kingdom", "england", "scotland", "wales", "ireland", "france",
        "germany", "italy", "spain", "portugal", "netherlands", "belgium", "switzerland",
        "austria", "sweden", "norway", "denmark", "finland", "iceland", "poland", "hungary",
        "romania", "bulgaria", "greece", "turkey", "russia", "soviet union", "ukraine",
        "serbia", "croatia", "yugoslavia", "canada", "mexico", "brazil", "argentina", "chile",
        "peru", "colombia", "venezuela", "cuba", "china", "japan", "korea", "india",
        "pakistan", "bangladesh", "iran", "iraq", "israel", "egypt", "nigeria", "ghana",
        "kenya", "australia", "philippines", "indonesia", "thailand", "vietnam",
    }
)  # fmt: skip
# Each word of the closed list as its country, so "Peruvian" and "Peru" are one country
# (comparison only between two quotes; nothing is mapped onto the claim).
_COUNTRY_OF = {
    "american": "united states", "british": "united kingdom", "english": "england",
    "scottish": "scotland", "welsh": "wales", "irish": "ireland", "french": "france",
    "german": "germany", "italian": "italy", "spanish": "spain", "portuguese": "portugal",
    "dutch": "netherlands", "belgian": "belgium", "swiss": "switzerland",
    "austrian": "austria", "swedish": "sweden", "norwegian": "norway", "danish": "denmark",
    "finnish": "finland", "icelandic": "iceland", "polish": "poland", "czech": "czech",
    "hungarian": "hungary", "romanian": "romania", "bulgarian": "bulgaria", "greek": "greece",
    "turkish": "turkey", "russian": "russia", "soviet": "soviet union",
    "ukrainian": "ukraine", "serbian": "serbia", "croatian": "croatia",
    "yugoslav": "yugoslavia", "canadian": "canada", "mexican": "mexico",
    "brazilian": "brazil", "argentine": "argentina", "argentinian": "argentina",
    "chilean": "chile", "peruvian": "peru", "colombian": "colombia",
    "venezuelan": "venezuela", "cuban": "cuba", "chinese": "china", "japanese": "japan",
    "korean": "korea", "indian": "india", "pakistani": "pakistan",
    "bangladeshi": "bangladesh", "iranian": "iran", "persian": "iran", "iraqi": "iraq",
    "israeli": "israel", "egyptian": "egypt", "nigerian": "nigeria", "ghanaian": "ghana",
    "kenyan": "kenya", "south african": "south africa", "australian": "australia",
    "filipino": "philippines", "indonesian": "indonesia", "thai": "thailand",
    "vietnamese": "vietnam",
}  # fmt: skip
_NATIONALITY = re.compile(
    r"\b(?:"
    + "|".join(
        # "New South Wales" names no country
        r"(?<!new south )wales" if w == "wales" else re.escape(w)
        for w in sorted(NATIONALITY_WORDS, key=len, reverse=True)
    )
    + r")\b"
)
_PAREN = re.compile(r"\([^)]*\)")
_GROUP = re.compile(r"\(([^()]*)\)")
_NEGATED = re.compile(r"\bnot\b|n't\b|\bdifferent\b", re.IGNORECASE)
_Y = r"(1[0-9]{3}|20[0-9]{2})"
# (attribute, sign): sign +1 when the claim says the SUBJECT's value is the larger one (later,
# more recently, younger, longer), -1 when the smaller (first, earlier, older, shorter).
_DIRECTIONS: tuple[tuple[re.Pattern[str], str, int], ...] = tuple(
    (re.compile(p, re.IGNORECASE), attribute, sign)
    for p, attribute, sign in (
        (r"\blived (?:\w+ )?longer\b", "lifespan", 1),
        (r"\blived (?:\w+ )?shorter\b", "lifespan", -1),
        (r"\b(?:is|was|are|were)\s+(?:the\s+)?older\b|\bolder\s+than\b", "age", -1),
        (r"\b(?:is|was|are|were)\s+(?:the\s+)?younger\b|\byounger\s+than\b", "age", 1),
        (r"\bborn\b(?:\s+\S+){0,3}?\s+(?:first|earlier|sooner)\b", "birth", -1),
        (r"\bborn\b(?:\s+\S+){0,3}?\s+(?:later|last|more recently)\b", "birth", 1),
        (r"\bdied\b(?:\s+\S+){0,3}?\s+(?:first|earlier|sooner)\b", "death", -1),
        (r"\bdied\b(?:\s+\S+){0,3}?\s+(?:later|last|more recently)\b", "death", 1),
        (
            r"\b(?:came out|released|premiered|published)\b(?:\s+\S+){0,3}?\s+"
            r"(?:first|earlier|sooner)\b",
            "release",
            -1,
        ),
        (
            r"\b(?:came out|released|premiered|published)\b(?:\s+\S+){0,3}?\s+"
            r"(?:later|last|more recently)\b",
            "release",
            1,
        ),
        (
            r"\b(?:founded|established|formed|opened)\b(?:\s+\S+){0,3}?\s+"
            r"(?:first|earlier|sooner)\b",
            "founding",
            -1,
        ),
        (
            r"\b(?:founded|established|formed|opened)\b(?:\s+\S+){0,3}?\s+"
            r"(?:later|last|more recently)\b",
            "founding",
            1,
        ),
    )
)
# TYPED facts, read from a quote (folded). A bare year in any other context never counts.
_LIFESPAN = re.compile(rf"\b{_Y}\b[^()]*?\s*-\s*[^()]*?\b{_Y}\b")
_BORN = re.compile(rf"\bborn\b[^.;()]{{0,40}}?\b{_Y}\b")
_DIED = re.compile(rf"\bdied\b[^.;()]{{0,40}}?\b{_Y}\b")
_WORK = (
    r"(?:film|movie|album|novel|book|song|single|documentary|series|play|opera|musical"
    r"|video game|game|ep|comedy|drama|thriller|western|cartoon|anime|sitcom)"
)
_RELEASE = (
    re.compile(
        rf"\b(?:is|was) an? (?:[^.;()]{{0,60}}?\s)?{_Y}\s(?:[^.;()]{{0,60}}?\s)?{_WORK}s?\b"
    ),
    re.compile(rf"\breleased\b(?:\s+(?:on|in))?[^.;()]{{0,30}}?\b{_Y}\b"),
)
_FOUNDING = re.compile(
    rf"\b(?:founded|established|formed|incorporated)\b(?:\s+(?:in|on))?[^.;()]{{0,25}}?\b{_Y}\b"
)


def comparison_kind(claim: str) -> str | None:
    """ "temporal" (born / died / came out / founded first, earlier, later; older, younger;
    lived longer), "nationality" (the same country) or None: not a comparison, or a
    possessive / multi-hop one, which keeps the normal check."""
    if _MULTIHOP.search(claim):
        return None
    if _SAME_COUNTRY.search(claim):
        return "nationality"
    if _TEMPORAL.search(claim) and any(p.search(claim) for p, _, _ in _DIRECTIONS):
        return "temporal"
    return None


def _title_tokens(title: str) -> set[str]:
    return content_tokens(_PAREN.sub(" ", title))


def named_entities(text: str, titles: Mapping[str, str]) -> list[frozenset[str]]:
    """The entities `text` names, each the set of labels whose items share that title:
    an item's title (a parenthesised qualifier dropped) names one when every content token
    of it is in the text and no longer title the text also names contains it ("The Sea Wolf"
    is not named by "Legend of the Sea Wolf came out first" when "Legend of the Sea Wolf" is
    listed)."""
    toks = content_tokens(text)
    named = {lab: frozenset(_title_tokens(t)) for lab, t in titles.items()}
    named = {lab: t for lab, t in named.items() if t and t <= toks}
    maximal = {lab: t for lab, t in named.items() if not any(t < o for o in named.values())}
    by_title: dict[frozenset[str], set[str]] = defaultdict(set)
    for lab, t in maximal.items():
        by_title[t].add(lab)
    return [frozenset(v) for _, v in sorted(by_title.items(), key=lambda kv: sorted(kv[1]))]


@dataclass(frozen=True)
class ComparisonPlan:
    """How a comparison claim is checked: the compared attribute, the stated direction
    (`sign`: +1 the subject's value is larger, -1 smaller; for "nationality" +1 same, -1
    different) and the two compared entities (label sets)."""

    attribute: str  # lifespan, age, birth, death, release, founding, nationality
    sign: int
    subject: frozenset[str]
    other: frozenset[str]


def plan_comparison(claim: str, question: str, titles: Mapping[str, str]) -> ComparisonPlan | None:
    """The plan for a comparison claim, or None (the normal check decides): the compared
    entities are those the claim names ("A ... than B": A the subject), plus, when the claim
    names only one, the one other entity the question names ("X died first." for "Who died
    first, X or Y?"); a same-country claim compares the two entities the claim names, else
    the two the question names. Anything not resolved to exactly two entities, and a
    question about related entities ("the director of film X"), give None."""
    kind = comparison_kind(claim)
    if kind is None or _MULTIHOP.search(question):  # a question about related entities
        return None
    if kind == "nationality":
        ents = named_entities(claim, titles)
        if len(ents) != 2:
            ents = named_entities(question, titles) if question else []
        if len(ents) != 2:
            return None
        return ComparisonPlan("nationality", -1 if _NEGATED.search(claim) else 1, ents[0], ents[1])
    attribute, sign = next((a, sg) for p, a, sg in _DIRECTIONS if p.search(claim))
    parts = re.split(r"\bthan\b", claim, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        left, right = named_entities(parts[0], titles), named_entities(parts[1], titles)
        if len(left) != 1 or len(right) != 1 or left[0] == right[0]:
            return None
        return ComparisonPlan(attribute, sign, left[0], right[0])
    subject = named_entities(claim, titles)
    if len(subject) != 1 or not question:
        return None
    others = [e for e in named_entities(question, titles) if e != subject[0]]
    if len(others) != 1:
        return None
    return ComparisonPlan(attribute, sign, subject[0], others[0])


def typed_facts(quote: str, body: tuple[str, ...]) -> dict[str, Any]:
    """The TYPED facts a quote carries (folded quote, folded item texts): "birth" and
    "death" from a lifespan "(... YYYY - ... YYYY)" (the quote inside the item's
    parentheses, both years in the quote), or "born ... YYYY" / "died ... YYYY"; "release"
    from "is a YYYY ... film / album / novel / ..." or "released in YYYY"; "founding" from
    "founded / established / formed / incorporated in YYYY"; "nationality" from the closed
    `NATIONALITY_WORDS`. A year in any other context is not a fact here."""
    q = _quote_core(quote)
    facts: dict[str, Any] = {}
    for s in body:
        at = s.find(q) if q else -1
        if at < 0:
            continue
        # the item's parenthesised groups that the quote overlaps (it may sit inside one,
        # or contain one: "Winberg( 23 September 1925 - 31 May 1989)")
        for g in _GROUP.finditer(s):
            if g.end() <= at or g.start() >= at + len(q):
                continue
            m = _LIFESPAN.search(g.group(1))
            if m and m.group(1) in q and m.group(2) in q:
                facts["birth"], facts["death"] = int(m.group(1)), int(m.group(2))
                break
        break
    if "birth" not in facts and (m := _BORN.search(q)):
        facts["birth"] = int(m.group(1))
    if "death" not in facts and (m := _DIED.search(q)):
        facts["death"] = int(m.group(1))
    if m := next((x for x in (p.search(q) for p in _RELEASE) if x), None):
        facts["release"] = int(m.group(1))
    if m := _FOUNDING.search(q):
        facts["founding"] = int(m.group(1))
    if found := {_COUNTRY_OF.get(m.group(0), m.group(0)) for m in _NATIONALITY.finditer(q)}:
        facts["nationality"] = frozenset(found)  # the quote's countries
    return facts


def _value(attribute: str, facts: Mapping[str, Any]) -> Any:
    if attribute == "lifespan":
        both = "birth" in facts and "death" in facts
        return facts["death"] - facts["birth"] if both else None
    return facts.get(attribute)


_TYPED_HINT = {
    "lifespan": 'a lifespan "(... YYYY - ... YYYY)"',
    "age": 'a lifespan, "born ... YYYY", "is a YYYY ... film" or "founded in YYYY"',
    "birth": 'a lifespan "(... YYYY - ... YYYY)" or "born ... YYYY"',
    "death": 'a lifespan "(... YYYY - ... YYYY)" or "died ... YYYY"',
    "release": '"is a YYYY ... film / album / novel" or "released in YYYY"',
    "founding": '"founded / established / formed / incorporated in YYYY"',
    "nationality": "a nationality or country word",
}


def _relevant(attribute: str, facts: Mapping[str, Any]) -> bool:
    """Does a support's typed facts carry what the comparison compares?"""
    if attribute == "age":
        return any(k in facts for k in ("birth", "release", "founding"))
    return _value(attribute, facts) is not None


def decide_comparison(
    plan: ComparisonPlan, subject: Mapping[str, Any], other: Mapping[str, Any]
) -> bool | None:
    """True when the typed facts agree with the stated direction, False when they contradict
    it (a tie is a contradiction: the claim states an order), None when a side lacks the
    typed fact (the normal check decides)."""
    attribute = plan.attribute
    if attribute == "age":  # older / younger: a birth year, else a release, else a founding
        attribute = next(
            (a for a in ("birth", "release", "founding") if a in subject and a in other), "birth"
        )
    a, b = _value(attribute, subject), _value(attribute, other)
    if a is None or b is None:
        return None
    if attribute == "nationality":  # same: a country in common; not the same: none
        return bool(a & b) == (plan.sign > 0)
    return (a - b) * plan.sign > 0


def _claims_list(reply: str) -> list[Any] | None:
    """The first JSON object in the reply that has a `claims` list."""
    text = reply[:_MAX_REPLY_CHARS]
    i = 0
    while (j := text.find("{", i)) >= 0:
        try:
            obj, end = _DECODER.raw_decode(text, j)
        except (ValueError, RecursionError):
            i = j + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
            return obj["claims"]
        i = end
    return None


def parse_label(value: object) -> int | None:
    """The item number of a label as a model writes it (`E3`, `[E3]`, `e 3`, ` E3 `), or None
    for anything else (`3`, `X3`, `E`, `E0`, non-strings). The one reader of `_LABEL`."""
    if not isinstance(value, str):
        return None
    m = _LABEL.match(value.strip())
    n = int(m.group(1)) if m else 0
    return n if n >= 1 else None


def _claim_no(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    m = _CLAIM_NO.match(str(value)) if isinstance(value, str) else None
    return int(m.group(1)) if m else None


@dataclass
class _Entry:
    """One claim's entry in one reply, checked."""

    present: bool = False
    unsupported: bool = False
    labelled: list[str] = field(default_factory=list)  # labels naming a listed item
    verified: list[tuple[str, str]] = field(default_factory=list)  # (label, quote)
    problems: list[str] = field(default_factory=list)
    in_body: bool = False  # an offered quote occurs in an item's text
    shares: bool = False  # ... and shares a content token with the claim

    @property
    def status(self) -> str:
        if self.verified:
            return CITED
        return UNSUPPORTED if self.present and self.unsupported else UNRESOLVED


class AttributingAnswerer:
    """Satisfies `pinq.protocols.Answerer`; see the module docstring."""

    llm_role: ClassVar[str] = "answerer"  # the frozen part's route (pins)
    prompt_name = "answerer_frozen"  # prompt_hashes_of records the frozen template too

    def __init__(
        self,
        frozen: Any,
        llm: LLM,
        *,
        nonce_secret: str | bytes,
        unit_chars: int = 1200,
        reask: bool = True,
        json_mode: bool = False,
        time_left: Callable[[], float | None] | None = None,
        estimate: Callable[[], float] = lambda: 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.frozen = frozen
        self._unit_chars = unit_chars
        self._llm = llm
        key = nonce_secret.encode() if isinstance(nonce_secret, str) else nonce_secret
        if not key:
            raise ValueError("nonce_secret must not be empty")
        self._key = key
        self.reask = reask
        self.json_mode = json_mode
        self._time_left = time_left
        self._estimate = estimate
        self._clock = clock
        self.nonce = ""
        self.last: AttributionResult | None = None

    @property
    def prompt_hash(self) -> str:
        """The prompt that WRITES the answer: the frozen answerer's."""
        return str(self.frozen.prompt_hash)

    @property
    def prompt_hashes(self) -> dict[str, str]:
        hashes = {"seek_attribute": TEMPLATE_SHA}
        if self.reask:
            hashes["seek_attribute_reask"] = REASK_SHA
        return hashes

    @property
    def settings(self) -> dict[str, Any]:
        """What shapes the attribution beyond its prompts (run identity)."""
        return {
            "version": ATTRIBUTION_VERSION,
            "reask": self.reask,
            "json_mode": self.json_mode,
            "quote_min_chars": QUOTE_MIN_CHARS,
            "max_tokens": ATTRIBUTION_MAX_TOKENS,
        }

    def nonce_for(self, view: TaskView, ev: Evidence) -> str:
        """As the citing answerer's (`NONCE_SCHEME` hmac-v1)."""
        msg = f"{view.question}\x00{ev.subset_hash}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()[:16]

    # ----------------------------------------------------------------- the calls

    def _render(self, view: TaskView, ev: Evidence, text: str, claims: list[str]) -> str:
        n = self.nonce
        items = "\n\n".join(
            f"<<<E{i} n={n}\n{_unlabel(u.title)}\n{_unlabel(u.text[: self._unit_chars])}\nE{i} n={n}>>>"
            for i, u in enumerate(ev.units, start=1)
        )
        lines = "\n".join(
            f"C{j}: {' '.join(_unlabel(c).split())}" for j, c in enumerate(claims, start=1)
        )
        values = {
            "question": _unlabel(view.question),
            "evidence": items,
            "answer": _unlabel(text),
            "claims": lines,
            "n": str(len(claims)),
            "nonce": n,
            "min_chars": str(QUOTE_MIN_CHARS),
        }
        return fill(TEMPLATE, values)

    def _call(self, messages: list[dict[str, str]], seed: int) -> str:
        kw: dict[str, Any] = {"response_format": dict(JSON_OBJECT)} if self.json_mode else {}
        reply, _ = self._llm.complete(
            role=ROLE,
            messages=messages,
            seed=seed,
            max_tokens=ATTRIBUTION_MAX_TOKENS,
            actor=ROLE,
            **kw,
        )
        return reply

    def _no_time_for_reask(self, first_call_s: float) -> bool:
        left = self._time_left() if self._time_left is not None else None
        return left is not None and left <= max(first_call_s, self._estimate(), 0.0)

    # ----------------------------------------------------------------- reading a reply

    @staticmethod
    def _read(
        rows: list[Any],
        asked: set[int],
        labels: Mapping[str, str],
        shown: Mapping[str, tuple[str, tuple[str, ...]]],
        claims: Mapping[int, str],
        bad: list[str],
        *,
        call: str,
        sentence_of: Mapping[int, int],
        checks: list[dict[str, Any]],
        plans: Mapping[int, ComparisonPlan | None] | None = None,
    ) -> dict[int, _Entry]:
        """Entries per claim number (only those in `asked`; others dropped into `bad`). Every
        offered support is checked and RECORDED in `checks`: the call, the claim (its
        number and sentence index), the label, the quote, where it matched (body / title /
        none), the content tokens it shares with the claim, the verdict and the reason."""
        plans = plans or {}
        out: dict[int, _Entry] = {}
        for raw in rows:
            row = raw if isinstance(raw, dict) else {}
            n = _claim_no(row.get("claim"))
            if n is None or n not in asked:
                bad.append(f"claim {row.get('claim')!r}"[:30])
                checks.append(
                    {
                        "call": call, "claim": str(row.get("claim"))[:80], "sentence": None,
                        "label": "", "quote": "", "matched_in": "none", "shared_tokens": [],
                        "verdict": "dropped", "reason": "names no claim that was asked",
                    }
                )  # fmt: skip
                continue
            plan = plans.get(n)
            entry = out.setdefault(n, _Entry())
            entry.present = True
            entry.unsupported = entry.unsupported or row.get("unsupported") is True
            support = row.get("support")
            pending: list[tuple[str, str, dict[str, Any], QuoteCheck]] = []
            order: list[dict[str, Any] | int] = []  # check records in the offered order
            for item in support if isinstance(support, list) else []:
                label_raw, quote = (
                    (item.get("label"), item.get("quote")) if isinstance(item, dict) else (item, "")
                )
                m = _LABEL.match(str(label_raw).strip())
                label = f"E{int(m.group(1))}" if m else None
                record = {
                    "call": call, "claim": n, "sentence": sentence_of[n],
                    "label": label or str(label_raw)[:20], "quote": str(quote or "")[:600],
                }  # fmt: skip
                if label is None or label not in labels:
                    bad.append(str(label_raw)[:20])
                    entry.problems.append(f"label {str(label_raw)[:20]} names no evidence item")
                    order.append(
                        record
                        | {
                            "matched_in": "none",
                            "shared_tokens": [],
                            "verdict": "dropped",
                            "reason": "names no evidence item",
                        }  # fmt: skip
                    )
                    continue
                entry.labelled.append(label)
                title, body = shown[label]
                check = verify_quote(str(quote or ""), body, title, claims[n])
                entry.in_body = entry.in_body or check.in_body
                entry.shares = entry.shares or check.shares
                order.append(len(pending))
                pending.append((label, str(quote or ""), record, check))
            # A comparison with a plan: the typed facts of both compared entities decide;
            # when they contradict the stated direction nothing is verified (no fallback);
            # when a side lacks its typed fact, the normal check decides.
            decided: dict[int, tuple[bool, str]] = {}  # pending index -> (verified, reason)
            if plan is not None:
                sides: dict[str, tuple[int, dict[str, Any]]] = {}
                facts_of: dict[int, dict[str, Any]] = {}
                for i, (label, quote, _, check) in enumerate(pending):
                    if not check.in_body:
                        continue
                    facts_of[i] = typed_facts(quote, shown[label][1])
                    if not _relevant(plan.attribute, facts_of[i]):
                        continue
                    for side, labs in (("subject", plan.subject), ("other", plan.other)):
                        if label in labs and side not in sides:
                            sides[side] = (i, facts_of[i])
                verdict = (
                    decide_comparison(plan, sides["subject"][1], sides["other"][1])
                    if len(sides) == 2
                    else None
                )
                if verdict is True:
                    for i, _ in sides.values():
                        decided[i] = (True, "")
                elif verdict is None and plan.attribute == "nationality":
                    pass  # same-country, a side without its word: the normal check decides
                else:
                    why = (
                        "the typed facts of the compared entities contradict the claim's "
                        "direction (or tie)"
                        if verdict is False
                        else "a comparison needs the typed fact of each compared entity, "
                        f"from the item about it ({_TYPED_HINT[plan.attribute]})"
                    )
                    entry.problems.append(why)
                    for i in range(len(pending)):  # never the normal check: no fallback
                        decided[i] = (False, why)
                for i, f in facts_of.items():  # JSON-safe in the record
                    pending[i][2]["typed"] = {
                        k: sorted(v) if isinstance(v, frozenset) else v for k, v in f.items()
                    }
            for slot in order:
                if not isinstance(slot, int):
                    checks.append(slot)
                    continue
                label, quote, record, check = pending[slot]
                ok, why = decided.get(slot, (not check.why, check.why.format(label=label)))
                checks.append(
                    record
                    | {
                        "matched_in": check.matched_in,
                        "shared_tokens": list(check.shared),
                        "verdict": "verified" if ok else "rejected",
                        "reason": why,
                    }
                )
                if not ok and slot not in decided:
                    entry.problems.append(f"{label} {why}")
                elif ok and label not in (x for x, _ in entry.verified):
                    entry.verified.append((label, quote.strip()))
        return out

    # ----------------------------------------------------------------- results

    def _plain(
        self,
        frozen: Answer,
        claims: list[ClaimAttribution],
        warnings: tuple[str, ...],
        *,
        failed: bool,
        replies: tuple[dict[str, str], ...] = (),
    ) -> Answer:
        """No attribution applied: the frozen answer unchanged and uncited."""
        n_abs = sum(1 for c in claims if c.status == ABSTENTION)
        self.last = AttributionResult(
            frozen_text=frozen.text,
            citation_map=(),
            warnings=warnings,
            coverage=None,
            failed=failed,
            claims=tuple(claims),
            n_abstentions=n_abs,
            abstention_share=_share(n_abs, len(claims)),
            json_mode=self.json_mode,
            settings=self.settings,
            replies=replies,
        )
        return Answer(
            text=frozen.text,
            evidence_hash=frozen.evidence_hash,
            cited_unit_ids=(),
            n_words=frozen.n_words,
            stop_reason=frozen.stop_reason,
        )

    def answer(
        self,
        view: TaskView,
        ev: Evidence,
        draft: Draft | None,
        *,
        seed: int,
        ledger: BudgetLedger,
    ) -> Answer:
        frozen = self.frozen.answer(view, ev, draft, seed=seed, ledger=ledger)  # failures: caller's
        text = frozen.text
        spans = split_sentences(text)
        sentences = [text[s:e] for s, e in spans]
        claim_ix = [i for i, s in enumerate(sentences, start=1) if is_claim_sentence(s)]
        # the service decides which claim sentences only say the evidence is silent
        abstain = {i for i in claim_ix if is_abstention(sentences[i - 1])}
        world_ix = [i for i in claim_ix if i not in abstain]

        def claim(i: int, status: str = UNRESOLVED, **kw: Any) -> ClaimAttribution:
            return ClaimAttribution(i, sentences[i - 1], status, **kw)

        def unattributed() -> list[ClaimAttribution]:
            return [claim(i, ABSTENTION if i in abstain else UNRESOLVED) for i in claim_ix]

        if used(text) or UNSUPPORTED_MARK in text.casefold():
            return self._plain(
                frozen,
                unattributed(),
                (f"attribution skipped (the answer holds marker-shaped text): {UNCITED}",),
                failed=True,
            )
        entries: dict[int, _Entry] = {}
        checks: list[dict[str, Any]] = []  # every offered support, checked
        replies: list[dict[str, str]] = []  # every attributor reply
        bad: list[str] = []
        warnings: list[str] = []
        sent = skipped = reask_failed = 0
        before: float | None = None
        labels = {f"E{i}": u.uid for i, u in enumerate(ev.units, start=1)}
        if not ev.units:
            # nothing can support a claim: each is declared unsupported, no call is made
            entries = {
                j: _Entry(present=True, unsupported=True) for j in range(1, len(world_ix) + 1)
            }
        elif world_ix:
            self.nonce = self.nonce_for(view, ev)
            shown = {
                f"E{i}": (
                    fold_quote(_unlabel(u.title)),
                    (
                        fold_quote(_unlabel(u.text[: self._unit_chars])),
                        fold_quote(u.text[: self._unit_chars]),
                    ),
                )
                for i, u in enumerate(ev.units, start=1)
            }
            claim_text = [sentences[i - 1] for i in world_ix]
            by_number = dict(enumerate(claim_text, start=1))
            messages = [{"role": "user", "content": self._render(view, ev, text, claim_text)}]
            everyone = set(range(1, len(world_ix) + 1))
            t0 = self._clock()
            try:
                first = self._call(messages, seed)
            except Exception as e:  # failed or cut by the deadline: never degrade the answer
                return self._plain(
                    frozen,
                    unattributed(),
                    (f"attribution call failed ({type(e).__name__}): {UNCITED}",),
                    failed=True,
                )
            first_s = self._clock() - t0
            replies.append({"call": "first", "text": first[:_MAX_REPLY_CHARS]})
            rows = _claims_list(first)
            if rows is None:
                return self._plain(
                    frozen,
                    unattributed(),
                    (f"attribution reply had no claims list: {UNCITED}",),
                    failed=True,
                    replies=tuple(replies),
                )
            sentence_of = dict(enumerate(world_ix, start=1))
            # each comparison claim's plan (typed facts of both entities, the direction)
            titles = {lab: t for lab, (t, _) in shown.items()}
            plans = {
                j: plan_comparison(by_number[j], fold_quote(_unlabel(view.question)), titles)
                for j in everyone
            }
            entries = self._read(
                rows, everyone, labels, shown, by_number, bad,
                call="first", sentence_of=sentence_of, checks=checks, plans=plans,
            )  # fmt: skip
            for j in everyone:
                entries.setdefault(j, _Entry())
            before = _share(sum(1 for e in entries.values() if e.status == CITED), len(world_ix))
            open_ = sorted(j for j, e in entries.items() if e.status == UNRESOLVED)
            if open_ and self.reask and self._no_time_for_reask(first_s):
                skipped = 1
            elif open_ and self.reask:
                sent = 1
                problems = "\n".join(
                    f"- C{j}: "
                    + (
                        "; ".join(dict.fromkeys(entries[j].problems))
                        if entries[j].problems
                        else (
                            "your entry gave no support and did not say unsupported"
                            if entries[j].present
                            else "your reply had no entry for it"
                        )
                    )
                    for j in open_
                )
                follow = fill(
                    REASK_TEMPLATE, {"problems": problems, "min_chars": str(QUOTE_MIN_CHARS)}
                )
                again = [
                    *messages,
                    {"role": "assistant", "content": first},
                    {"role": "user", "content": follow},
                ]
                try:
                    second = self._call(again, seed)
                    replies.append({"call": "reask", "text": second[:_MAX_REPLY_CHARS]})
                    second_rows = _claims_list(second)
                except Exception as e:  # keep the first reply
                    second_rows = None
                    warnings.append(
                        f"attribution re-ask failed ({type(e).__name__}): the first reply is kept"
                    )
                else:
                    if second_rows is None:
                        warnings.append(
                            "attribution re-ask had no claims list: the first reply is kept"
                        )
                if second_rows is None:
                    reask_failed = 1
                else:
                    reread = self._read(
                        second_rows, set(open_), labels, shown, by_number, bad,
                        call="reask", sentence_of=sentence_of, checks=checks, plans=plans,
                    )  # fmt: skip
                    for j, e in reread.items():
                        entries[j] = e

        # The claims' states, then placement (verified labels and the disclosure marker)
        world = [
            claim(
                i,
                entries[j].status,
                evidence_ids=(
                    tuple(labels[x] for x, _ in entries[j].verified)
                    if entries[j].status == CITED
                    else ()
                ),
                quote=(
                    entries[j].verified[0][1]
                    if entries[j].verified and entries[j].status == CITED
                    else ""
                ),
                labels=(
                    tuple(x for x, _ in entries[j].verified) if entries[j].status == CITED else ()
                ),
                quote_shares_claim_token=entries[j].shares if entries[j].in_body else None,
            )
            for j, i in enumerate(world_ix, start=1)
        ]
        states = sorted(world + [claim(i, ABSTENTION) for i in abstain], key=lambda c: c.index)
        by_sentence = {c.index: c for c in states}
        marks: dict[int, str] = {}
        inherited = 0
        for i in range(1, len(spans) + 1):
            c = by_sentence.get(i)
            if c is not None:
                if c.status == CITED:
                    marks[i] = "".join(f"[{x}]" for x in c.labels)
                elif c.status == UNSUPPORTED:
                    marks[i] = UNSUPPORTED_MARK
                continue
            nxt = next((by_sentence[j] for j in world_ix if j > i), None)
            if nxt is not None and nxt.status == CITED:
                marks[i] = "".join(f"[{x}]" for x in nxt.labels)
                inherited += 1
        pieces, pos, order = [], 0, []
        for i, (s, e) in enumerate(spans, start=1):
            if i not in marks:
                continue
            term = _TERMINAL.search(text[s:e])
            at = s + (term.start() if term else e - s)
            pieces += [text[pos:at], " " + marks[i]]
            pos = at
            order += re.findall(r"E\d+", marks[i]) if marks[i] != UNSUPPORTED_MARK else []
        marked = "".join(pieces) + text[pos:]
        if unmark(marked) != text:  # pragma: no cover - insertion keeps every character
            return self._plain(
                frozen,
                unattributed(),
                (f"attribution could not place its markers: {UNCITED}",),
                failed=True,
            )
        cited = list(dict.fromkeys(order))
        if bad:
            listed = ", ".join(bad[:10]) + (" ..." if len(bad) > 10 else "")
            warnings.insert(0, f"attribution: entries naming no claim or item dropped: {listed}")
        k, k_all, n_abs = len(world_ix), len(claim_ix), len(abstain)
        decided = [entries[j] for j in range(1, k + 1)]
        labelled_claims = sum(1 for e in decided if e.labelled)
        n_cited = sum(1 for c in world if c.status == CITED)
        n_disclosed = sum(1 for c in world if c.status != UNRESOLVED)
        self.last = AttributionResult(
            frozen_text=text,
            citation_map=tuple((x, labels[x]) for x in cited),
            warnings=tuple(warnings),
            coverage=_share(labelled_claims, len(spans)) if spans else 0.0,
            dropped=len(bad),
            claim_coverage=_share(labelled_claims, k_all),
            inherited=inherited,
            claim_coverage_verified=_share(n_cited, k),
            claim_supported_or_disclosed=_share(n_disclosed, k),
            claim_coverage_verified_all_sentences=_share(n_cited, k_all),
            claim_supported_or_disclosed_all_sentences=_share(n_disclosed + n_abs, k_all),
            abstention_share=_share(n_abs, k_all),
            n_abstentions=n_abs,
            verified_before_reask=before if ev.units else _share(0, k),
            checks=tuple(checks),
            replies=tuple(replies),
            labelled=sum(len(e.labelled) for e in decided),
            quotes_in_body=sum(1 for e in decided if e.in_body),
            quotes_sharing_claim_token=sum(1 for e in decided if e.in_body and e.shares),
            verified=sum(len(e.verified) for e in decided),
            claims=tuple(states),
            reask_sent=sent,
            reask_skipped=skipped,
            reask_failed=reask_failed,
            json_mode=self.json_mode,
            settings=self.settings,
        )
        return Answer(
            text=marked,
            evidence_hash=frozen.evidence_hash,
            cited_unit_ids=tuple(labels[x] for x in cited),
            n_words=frozen.n_words,
            stop_reason=frozen.stop_reason,
        )


def unmark(text: str) -> str:
    """`text` without the marker groups this module inserts (one space, then [E#] markers
    or the [unsupported] mark): the frozen answer's text."""
    return _INSERTED.sub("", text)
