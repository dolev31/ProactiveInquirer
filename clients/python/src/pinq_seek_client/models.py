"""Typed results: frozen dataclasses that mirror the service's SeekResponse and its parts.

Each class has exactly the fields the service's model has, with the service's defaults for
the optional ones (a body from an older server parses the same way the service would read
it). A field the client does not know is ignored and kept: every object carries the JSON it
was read from on `.raw` (a newer server's fields are there). A required field that is absent,
or a part that is not a JSON object, is an `InvalidResponse`.

`also_needed` and `usage.anticipate_tool_calls` are None when the body does not carry them
(the service leaves them out unless the request asked for `want.anticipate`); so is
`linked` (`want.linked`), and `retrieval`, which only the `evidence` format carries (a response
with no answer: its `answer` is empty and not produced, by design). With
`want.include_evidence = false`, `evidence` is empty and `evidence_omitted` true; the
citations still name evidence ids, which `get_run` resolves.

Frozen means a field cannot be reassigned; mapping fields are plain dicts, and `raw` is the
parsed JSON itself: treat both as read-only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pinq_seek_client.errors import INVALID_RESPONSE, InvalidResponse

_MISSING = object()


class _Reader:
    """Reads one JSON object, naming the path of anything missing or of the wrong kind."""

    def __init__(self, data: Any, path: str) -> None:
        if not isinstance(data, Mapping):
            raise InvalidResponse(
                f"the response's {path or 'body'} is not a JSON object", code=INVALID_RESPONSE
            )
        self.data = data
        self.path = path

    def _at(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def req(self, key: str) -> Any:
        value = self.data.get(key, _MISSING)
        if value is _MISSING:
            raise InvalidResponse(f"the response has no {self._at(key)}", code=INVALID_RESPONSE)
        return value

    def opt(self, key: str, default: Any) -> Any:
        value = self.data.get(key, _MISSING)
        return default if value is _MISSING else value

    def obj(self, key: str, *, required: bool = True) -> _Reader | None:
        value = self.req(key) if required else self.opt(key, None)
        return None if value is None else _Reader(value, self._at(key))

    def objs(self, key: str, *, required: bool = True) -> list[_Reader]:
        value = self.req(key) if required else self.opt(key, [])
        if not isinstance(value, list):
            raise InvalidResponse(
                f"the response's {self._at(key)} is not a list", code=INVALID_RESPONSE
            )
        return [_Reader(v, f"{self._at(key)}[{i}]") for i, v in enumerate(value)]

    def strs(self, key: str, *, required: bool = True) -> tuple[str, ...]:
        value = self.req(key) if required else self.opt(key, [])
        if not isinstance(value, list):
            raise InvalidResponse(
                f"the response's {self._at(key)} is not a list", code=INVALID_RESPONSE
            )
        return tuple(value)

    def mapping(self, key: str, *, required: bool = True) -> dict[str, Any]:
        value = self.req(key) if required else self.opt(key, {})
        if not isinstance(value, Mapping):
            raise InvalidResponse(
                f"the response's {self._at(key)} is not a JSON object", code=INVALID_RESPONSE
            )
        return dict(value)


@dataclass(frozen=True)
class Claim:
    """answerer_mode "attributed": one claim sentence of the answer and its state."""

    index: int
    text: str
    status: str
    evidence_ids: tuple[str, ...] = ()
    quote: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Claim:
        return cls(
            index=r.req("index"),
            text=r.req("text"),
            status=r.req("status"),
            evidence_ids=r.strs("evidence_ids", required=False),
            quote=r.opt("quote", ""),
            raw=r.data,
        )


@dataclass(frozen=True)
class Answer:
    """The answer. `citations`: evidence ids in first-citation order; `citation_map`: each
    `[E#]` marker in `text` -> the evidence id it cites; `produced`: an answer was written
    (False: `text` is "" and `hedged` is true)."""

    text: str
    citations: tuple[str, ...]
    hedged: bool
    citation_map: dict[str, str] = field(default_factory=dict)
    produced: bool = False
    attribution_coverage: float | None = None
    attribution_claim_coverage: float | None = None
    attribution_claim_coverage_verified: float | None = None
    attribution_claim_supported_or_disclosed: float | None = None
    claims: tuple[Claim, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Answer:
        return cls(
            text=r.req("text"),
            citations=r.strs("citations"),
            hedged=r.req("hedged"),
            citation_map=r.mapping("citation_map", required=False),
            produced=r.opt("produced", False),
            attribution_coverage=r.opt("attribution_coverage", None),
            attribution_claim_coverage=r.opt("attribution_claim_coverage", None),
            attribution_claim_coverage_verified=r.opt("attribution_claim_coverage_verified", None),
            attribution_claim_supported_or_disclosed=r.opt(
                "attribution_claim_supported_or_disclosed", None
            ),
            claims=tuple(Claim._read(c) for c in r.objs("claims", required=False)),
            raw=r.data,
        )


@dataclass(frozen=True)
class Evidence:
    """One evidence item. In the response's `evidence`, item k (1-based) is the answer's
    `[E<k>]`."""

    id: str
    source: str
    doc_id: str
    text: str
    found_by_question: int
    title: str = ""
    uri: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Evidence:
        return cls(
            id=r.req("id"),
            source=r.req("source"),
            doc_id=r.req("doc_id"),
            text=r.req("text"),
            found_by_question=r.req("found_by_question"),
            title=r.opt("title", ""),
            uri=r.opt("uri", None),
            raw=r.data,
        )


@dataclass(frozen=True)
class ToolCall:
    """One source call of a question: `status` is ok, error, timeout, skipped_budget or
    invalid_args."""

    source: str
    tool: str
    status: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> ToolCall:
        return cls(source=r.req("source"), tool=r.req("tool"), status=r.req("status"), raw=r.data)


@dataclass(frozen=True)
class TrailStep:
    """One internal question, its source calls and the evidence it added. `grounding`: the
    service's own ask from the caller context."""

    index: int
    question: str
    tool_calls: tuple[ToolCall, ...]
    new_evidence_ids: tuple[str, ...]
    note: str = ""
    grounding: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> TrailStep:
        return cls(
            index=r.req("index"),
            question=r.req("question"),
            tool_calls=tuple(ToolCall._read(c) for c in r.objs("tool_calls")),
            new_evidence_ids=r.strs("new_evidence_ids"),
            note=r.opt("note", ""),
            grounding=r.opt("grounding", False),
            raw=r.data,
        )


@dataclass(frozen=True)
class Usage:
    """What the run used. `cost_usd` covers the calls whose usage the provider reported;
    `cost_unknown_calls` counts those it did not. `anticipate_tool_calls` is None unless the
    request asked for also_needed."""

    questions: int
    tool_calls: int
    tokens_by_role: dict[str, int]
    cost_usd: float
    latency_ms_by_stage: dict[str, int]
    models: dict[str, str]
    cut_calls_by_role: dict[str, int] = field(default_factory=dict)
    cost_unknown_calls: int = 0
    late_telemetry_dropped: int = 0
    grounding_asks: int = 0
    anticipate_tool_calls: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Usage:
        return cls(
            questions=r.req("questions"),
            tool_calls=r.req("tool_calls"),
            tokens_by_role=r.mapping("tokens_by_role"),
            cost_usd=r.req("cost_usd"),
            latency_ms_by_stage=r.mapping("latency_ms_by_stage"),
            models=r.mapping("models"),
            cut_calls_by_role=r.mapping("cut_calls_by_role", required=False),
            cost_unknown_calls=r.opt("cost_unknown_calls", 0),
            late_telemetry_dropped=r.opt("late_telemetry_dropped", 0),
            grounding_asks=r.opt("grounding_asks", 0),
            anticipate_tool_calls=r.opt("anticipate_tool_calls", None),
            raw=r.data,
        )


@dataclass(frozen=True)
class BriefFinding:
    """A verified finding of the brief: `text` is the source's own sentence(s); `label` E<k>
    is `evidence[k-1]` when the evidence is included."""

    label: str
    evidence_id: str
    doc_id: str
    text: str
    title: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> BriefFinding:
        return cls(
            label=r.req("label"),
            evidence_id=r.req("evidence_id"),
            doc_id=r.req("doc_id"),
            text=r.req("text"),
            title=r.opt("title", ""),
            raw=r.data,
        )


@dataclass(frozen=True)
class BriefSource:
    """A gathered source of the brief."""

    label: str
    evidence_id: str
    title: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> BriefSource:
        return cls(
            label=r.req("label"),
            evidence_id=r.req("evidence_id"),
            title=r.opt("title", ""),
            raw=r.data,
        )


@dataclass(frozen=True)
class Brief:
    """The brief format's result: a computed `status` (answered, partial, evidence_only,
    not_found), whether the search finished (`complete`), the answer (None unless a verified
    finding supports it) and its basis, the findings, what is still unknown, the sources."""

    status: str
    complete: bool
    incomplete_cause: str | None = None
    answer: str | None = None
    answer_basis: str | None = None
    answer_cut: bool = False
    findings: tuple[BriefFinding, ...] = ()
    unknown: tuple[str, ...] = ()
    n_gathered: int = 0
    sources: tuple[BriefSource, ...] = ()
    source_chars: int = 240
    sources_budget_chars: int = 6000
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Brief:
        return cls(
            status=r.req("status"),
            complete=r.req("complete"),
            incomplete_cause=r.opt("incomplete_cause", None),
            answer=r.opt("answer", None),
            answer_basis=r.opt("answer_basis", None),
            answer_cut=r.opt("answer_cut", False),
            findings=tuple(BriefFinding._read(f) for f in r.objs("findings", required=False)),
            unknown=r.strs("unknown", required=False),
            n_gathered=r.opt("n_gathered", 0),
            sources=tuple(BriefSource._read(s) for s in r.objs("sources", required=False)),
            source_chars=r.opt("source_chars", 240),
            sources_budget_chars=r.opt("sources_budget_chars", 6000),
            raw=r.data,
        )


@dataclass(frozen=True)
class Retrieval:
    """The `evidence` format's block (`want.format = "evidence"`): the run's answer step was
    not requested (`answer` is "not_requested"; the response's `answer` is empty and not
    produced by design). `evidence` of the result is the digest: `items_returned` of
    `items_available` passages, `chars_returned` of `chars_available` characters of passage
    text, at most `budget_chars` (the operator's bound). `complete` is false when the search
    did not finish (`incomplete_cause`)."""

    complete: bool
    items_available: int
    items_returned: int
    chars_available: int
    chars_returned: int
    budget_chars: int
    answer: str = "not_requested"
    incomplete_cause: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Retrieval:
        return cls(
            complete=r.req("complete"),
            items_available=r.req("items_available"),
            items_returned=r.req("items_returned"),
            chars_available=r.req("chars_available"),
            chars_returned=r.req("chars_returned"),
            budget_chars=r.req("budget_chars"),
            answer=r.opt("answer", "not_requested"),
            incomplete_cause=r.opt("incomplete_cause", None),
            raw=r.data,
        )


@dataclass(frozen=True)
class AlsoNeededFinding:
    """A verbatim quote from the evidence item `evidence_id` names."""

    quote: str
    evidence_id: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> AlsoNeededFinding:
        return cls(quote=r.req("quote"), evidence_id=r.req("evidence_id"), raw=r.data)


@dataclass(frozen=True)
class AlsoNeededItem:
    """A question the need implies and the run did not ask: `found` with findings, or
    `not_found`."""

    question: str
    why: str
    status: str
    findings: tuple[AlsoNeededFinding, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> AlsoNeededItem:
        return cls(
            question=r.req("question"),
            why=r.req("why"),
            status=r.req("status"),
            findings=tuple(AlsoNeededFinding._read(f) for f in r.objs("findings", required=False)),
            raw=r.data,
        )


@dataclass(frozen=True)
class AlsoNeeded:
    """The opt-in `also_needed` block (`want.anticipate`). `evidence` holds only the items
    its findings cite, apart from the response's `evidence`."""

    status: str
    mode: str
    items: tuple[AlsoNeededItem, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    quotes_dropped: int = 0
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> AlsoNeeded:
        return cls(
            status=r.req("status"),
            mode=r.req("mode"),
            items=tuple(AlsoNeededItem._read(i) for i in r.objs("items", required=False)),
            evidence=tuple(Evidence._read(e) for e in r.objs("evidence", required=False)),
            quotes_dropped=r.opt("quotes_dropped", 0),
            raw=r.data,
        )


@dataclass(frozen=True)
class Link:
    """One reference in the evidence and what it names. `cue`: its text, verbatim from the
    evidence item `source_evidence_id`; `target`: the name as written. `status`: `found`
    (`quote` is the beginning of a document the run had not read, word for word),
    `already_read` (`target_evidence_id` names it in the evidence), `not_found`, `ambiguous`
    (`candidates`; none is chosen) or `not_searched`; `reason` says why. `source_shown`: the
    `evidence` format only (None otherwise): whether the passage with the cue is returned."""

    cue: str
    kind: str
    target: str
    source_evidence_id: str
    source_doc_id: str
    cue_span: str
    resolved: bool
    status: str
    reason: str = ""
    target_doc_id: str | None = None
    target_title: str = ""
    target_evidence_id: str | None = None
    target_uri: str | None = None
    quote: str = ""
    quote_cut: bool = False
    candidates: tuple[str, ...] = ()
    source_shown: bool | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Link:
        return cls(
            cue=r.req("cue"),
            kind=r.req("kind"),
            target=r.req("target"),
            source_evidence_id=r.req("source_evidence_id"),
            source_doc_id=r.req("source_doc_id"),
            cue_span=r.req("cue_span"),
            resolved=r.req("resolved"),
            status=r.req("status"),
            reason=r.opt("reason", ""),
            target_doc_id=r.opt("target_doc_id", None),
            target_title=r.opt("target_title", ""),
            target_evidence_id=r.opt("target_evidence_id", None),
            target_uri=r.opt("target_uri", None),
            quote=r.opt("quote", ""),
            quote_cut=r.opt("quote_cut", False),
            candidates=r.strs("candidates", required=False),
            source_shown=r.opt("source_shown", None),
            raw=r.data,
        )


@dataclass(frozen=True)
class Linked:
    """The opt-in `linked` block (`want.linked`): the documents the evidence names. `found`
    counts the distinct documents named (`shown` + `self_references` + `cut`), `tool_calls` the
    lookups made (not in `usage.tool_calls`), and `note` says what was cut, shortened or not
    done. `status`: ok, partial (a reference was not looked up), skipped_no_evidence, failed."""

    status: str
    version: str = "linked-v1"
    found: int = 0
    shown: int = 0
    self_references: int = 0
    cut: int = 0
    ignored: int = 0
    scan_truncated: bool = False
    max_links: int = 0
    max_chars: int = 0
    chars: int = 0
    note: str = ""
    tool_calls: int = 0
    links: tuple[Link, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Linked:
        return cls(
            status=r.req("status"),
            version=r.opt("version", "linked-v1"),
            found=r.opt("found", 0),
            shown=r.opt("shown", 0),
            self_references=r.opt("self_references", 0),
            cut=r.opt("cut", 0),
            ignored=r.opt("ignored", 0),
            scan_truncated=r.opt("scan_truncated", False),
            max_links=r.opt("max_links", 0),
            max_chars=r.opt("max_chars", 0),
            chars=r.opt("chars", 0),
            note=r.opt("note", ""),
            tool_calls=r.opt("tool_calls", 0),
            links=tuple(Link._read(x) for x in r.objs("links", required=False)),
            raw=r.data,
        )


@dataclass(frozen=True)
class DossierCheck:
    """One thing the sources require in this case that the need did not ask. `verdict`: applies,
    maybe (its condition could be met, but the request does not say) or answers (it belongs to
    what was asked and the answer leaves it out). `quote` is the passage's own words;
    `instruction` is the service's one-sentence reading ("" when only the quote is given);
    `label` is the passage's [E#] in the text."""

    verdict: str
    instruction: str
    quote: str
    evidence_id: str
    label: str
    doc_id: str = ""
    title: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> DossierCheck:
        return cls(
            verdict=r.req("verdict"),
            instruction=r.req("instruction"),
            quote=r.req("quote"),
            evidence_id=r.req("evidence_id"),
            label=r.req("label"),
            doc_id=r.opt("doc_id", ""),
            title=r.opt("title", ""),
            raw=r.data,
        )


@dataclass(frozen=True)
class HowToPage:
    """A page that tells how to do `step`, which the result requires ("": not known). `labels` are
    its passages' [E#], in `evidence` by `evidence_ids`. `cut`: the page may have more than is
    given."""

    step: str
    doc_id: str
    title: str
    labels: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    cut: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> HowToPage:
        return cls(
            step=r.req("step"),
            doc_id=r.req("doc_id"),
            title=r.req("title"),
            labels=r.strs("labels"),
            evidence_ids=r.strs("evidence_ids"),
            cut=r.opt("cut", False),
            raw=r.data,
        )


@dataclass(frozen=True)
class HowTo:
    """The pages that tell how to do steps of the result (the operator's option
    `dossier_how_to_pages`). No page: no step lacked one, or `Dossier.not_done` says why none was
    looked for."""

    pages: tuple[HowToPage, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> HowTo:
        return cls(
            pages=tuple(HowToPage._read(x) for x in r.objs("pages", required=False)), raw=r.data
        )


@dataclass(frozen=True)
class LeftOutPoint:
    """A point of the dossier that the draft does not tell. `reason`: holds, if (under a condition
    that the person can check) or wrong (the draft says otherwise). `quote`: the passage's own
    words, "" for a sentence of the answer. `heading` (mode "ask"): the line above it, in the
    person's language; "" for English. `page_words` and `told_by` (mode "ask"): the passage, and what the
    person wrote that makes it their case, copied by code; "" when they have not told it."""

    reason: str
    text: str
    quote: str
    evidence_id: str
    label: str
    doc_id: str = ""
    title: str = ""
    heading: str = ""
    page_words: str = ""
    told_by: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> LeftOutPoint:
        return cls(
            reason=r.req("reason"),
            text=r.req("text"),
            quote=r.req("quote"),
            evidence_id=r.req("evidence_id"),
            label=r.req("label"),
            doc_id=r.opt("doc_id", ""),
            title=r.opt("title", ""),
            heading=r.opt("heading", ""),
            page_words=r.opt("page_words", ""),
            told_by=r.opt("told_by", ""),
            raw=r.data,
        )


@dataclass(frozen=True, slots=True)
class Sentence:
    """What the Drafter wrote for one of the points that were sent (`draft` mode "addition"), in the person's
    language. `point`: which, from 1; `heading`: the line that goes above it; `quote`: the page's words."""

    point: int
    heading: str
    text: str
    quote: str = ""

    @classmethod
    def _read(cls, r: _Reader) -> Sentence:
        return cls(r.req("point"), r.req("heading"), r.req("text"), r.opt("quote", ""))


@dataclass(frozen=True, slots=True)
class LeftOut:
    """What the `draft` of a request leaves out, as a model judged it. `status` "failed": it was
    not judged, `why` says why. `judged`: the points read against the draft. `questions` (mode
    "questions"): why the draft was looked into, none when nothing in it was worth it. `addition` (mode
    "addition"): the Drafter's sentences; `why` then names the points that have none."""

    status: str
    points: tuple[LeftOutPoint, ...] = ()
    judged: int = 0
    why: str = ""
    questions: tuple[str, ...] = ()
    addition: tuple[Sentence, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> LeftOut:
        return cls(
            status=r.req("status"),
            points=tuple(LeftOutPoint._read(x) for x in r.objs("points", required=False)),
            judged=r.opt("judged", 0),
            why=r.opt("why", ""),
            questions=r.strs("questions", required=False),
            addition=tuple(Sentence._read(x) for x in r.objs("addition", required=False)),
            raw=r.data,
        )


@dataclass(frozen=True)
class Dossier:
    """The `dossier` format's block (`want.format = "dossier"`): what else the sources require in
    the case `context` describes (`checks`), what they do not say (`missing`), and what was not
    done (`not_done`, one sentence each; `complete` is then false). `status`: ok; fallback (the
    passages could not be judged: `evidence` holds them as the evidence format gives them, and
    `retrieval` their sizes); no_evidence (nothing was found). `settled`: the passages state
    everything the need asks for (a model's judgement). `ask_user`: what only the user can say and
    what decides which rule applies. `unverified_values`: numbers and
    codes in the answer that stand in no passage and not in the request. `how_to`: None unless
    the operator turned the option on. `left_out`: None unless the request had a `draft`."""

    status: str
    complete: bool
    version: str = "seek-dossier-v1"
    not_done: tuple[str, ...] = ()
    checks: tuple[DossierCheck, ...] = ()
    settled: bool = False
    missing: tuple[str, ...] = ()
    ask_user: tuple[str, ...] = ()
    unverified_values: tuple[str, ...] = ()
    passages_found: int = 0
    passages_screened: int = 0
    passages_judged: int = 0
    passages_cited: int = 0
    passages_shown: int = 0
    verdicts: Mapping[str, int] = field(default_factory=dict)
    dropped_unquoted: int = 0
    dropped_repeated: int = 0
    dropped_over_limit: int = 0
    how_to: HowTo | None = None
    left_out: LeftOut | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def _read(cls, r: _Reader) -> Dossier:
        how_to, left_out = (r.obj(k, required=False) for k in ("how_to", "left_out"))
        return cls(
            status=r.req("status"),
            complete=r.req("complete"),
            version=r.opt("version", "seek-dossier-v1"),
            not_done=r.strs("not_done", required=False),
            checks=tuple(DossierCheck._read(x) for x in r.objs("checks", required=False)),
            settled=r.opt("settled", False),
            missing=r.strs("missing", required=False),
            ask_user=r.strs("ask_user", required=False),
            unverified_values=r.strs("unverified_values", required=False),
            passages_found=r.opt("passages_found", 0),
            passages_screened=r.opt("passages_screened", 0),
            passages_judged=r.opt("passages_judged", 0),
            passages_cited=r.opt("passages_cited", 0),
            passages_shown=r.opt("passages_shown", 0),
            verdicts=r.opt("verdicts", {}),
            dropped_unquoted=r.opt("dropped_unquoted", 0),
            dropped_repeated=r.opt("dropped_repeated", 0),
            dropped_over_limit=r.opt("dropped_over_limit", 0),
            how_to=None if how_to is None else HowTo._read(how_to),
            left_out=None if left_out is None else LeftOut._read(left_out),
            raw=r.data,
        )


@dataclass(frozen=True)
class SeekResult:
    """A SeekResponse (`POST /v1/seek`, the stream's `answer`, `GET /v1/runs/{run_id}`)."""

    run_id: str
    answer: Answer
    evidence: tuple[Evidence, ...]
    trail: tuple[TrailStep, ...]
    open_questions: tuple[str, ...]
    stop_reason: str
    usage: Usage
    warnings: tuple[str, ...]
    evidence_omitted: bool = False
    brief: Brief | None = None
    also_needed: AlsoNeeded | None = None
    linked: Linked | None = None
    retrieval: Retrieval | None = None
    dossier: Dossier | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeekResult:
        """A result from the parsed JSON of a SeekResponse (InvalidResponse otherwise)."""
        r = _Reader(data, "")
        brief = r.obj("brief", required=False)
        also = r.obj("also_needed", required=False)
        linked = r.obj("linked", required=False)
        retrieval = r.obj("retrieval", required=False)
        dossier = r.obj("dossier", required=False)
        return cls(
            run_id=r.req("run_id"),
            answer=Answer._read(r.obj("answer")),  # type: ignore[arg-type]
            evidence=tuple(Evidence._read(e) for e in r.objs("evidence")),
            trail=tuple(TrailStep._read(t) for t in r.objs("trail")),
            open_questions=r.strs("open_questions"),
            stop_reason=r.req("stop_reason"),
            usage=Usage._read(r.obj("usage")),  # type: ignore[arg-type]
            warnings=r.strs("warnings"),
            evidence_omitted=r.opt("evidence_omitted", False),
            brief=None if brief is None else Brief._read(brief),
            also_needed=None if also is None else AlsoNeeded._read(also),
            linked=None if linked is None else Linked._read(linked),
            retrieval=None if retrieval is None else Retrieval._read(retrieval),
            dossier=None if dossier is None else Dossier._read(dossier),
            raw=r.data,
        )


@dataclass(frozen=True)
class RunInProgress:
    """`GET /v1/runs/{run_id}` answered 202: the run is still running."""

    run_id: str
    status: str = "running"
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class Readiness:
    """`GET /readyz`: `ready`, and the service's `detail` (ready) or `reason` (not ready),
    and its `profile`."""

    ready: bool
    detail: str = ""
    profile: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
