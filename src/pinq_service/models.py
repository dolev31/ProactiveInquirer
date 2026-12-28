"""The v1 API contract: SeekRequest in, SeekResponse out.

Every model forbids unknown fields, is frozen, stores collections as tuples (so frozen means
immutable, and models without dict fields are hashable), rejects NaN/Infinity, and never
echoes its input in `str(ValidationError)`. Request scalars are strict: `true` is not 1 and
`"3"` is not 3.

**Credentials.** Per-source `headers` are the only place a caller credential may travel:
- values are `SecretStr`, serialized as "***" in every dump mode and hidden from repr;
- the literal "***" is rejected on input, so a redacted dump can never validate as a real
  credential;
- names must be RFC 7230 tokens, hop-by-hop and framing headers (Host, Content-Length,
  Transfer-Encoding, Connection, ...) are refused, at most 32 headers, values at most 4096
  characters of visible ASCII, space or tab;
- credentials embedded in a source URL (userinfo before the host) are rejected. Keys in the query
  string (`?api_key=...`) are NOT supported for authentication: the URL is logged and stored
  in the clear, so a key there would leak. Use a header.
The service reads header values with `.get_secret_value()`.

`ValidationError.errors()` still carries the raw input unless called with
`include_input=False`; any code that renders errors (the API's 400 handler) must pass it.

`StopCause` and `ToolCallStatus` are defined here, the lowest layer that needs them; the guards
and the resolver import them rather than restating the sets.

**Absent, not null.** Three fields of `also_needed` are left OUT of a dump when unset
(`Want.anticipate`, `UsageOut.anticipate_tool_calls`, `SeekResponse.also_needed`), so a request
or a response without the feature serialises to exactly the bytes it did before the feature
existed (tests/seek/test_anticipate_models.py pins them). The two response
fields are also left out of the models' JSON schemas (`SkipJsonSchema`), so SeekResponse's
schema, which every MCP connection without `anticipate=` lists as its output schema, is the
base commit's; a connection with `anticipate=` lists them (`mcp_server.mcp_output_schema`).
The serializers carry no return annotation, so they change no schema.

`linked` adds two more in the same way (`Want.linked`, `SeekResponse.linked`): absent, not
null, left out of the models' schemas, and listed only by a connection with `linked=on`. It adds
no usage field. tests/seek/test_linked_models.py and test_linked_off.py pin those bytes.

`SeekResponse.retrieval` (result format `evidence`) is absent in the same way:
no dump and no JSON schema of a response of any other format carries it, and only a connection
that names the format lists an output schema with it (`mcp_server.mcp_output_schema`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SecretStr,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

if TYPE_CHECKING:
    from pinq_service.settings import Settings

StopCause = Literal[
    "done", "max_questions", "max_tool_calls", "deadline", "cost", "repeat_guard", "degraded"
]
ToolCallStatus = Literal["ok", "error", "timeout", "skipped_budget", "invalid_args"]

# Same rule the hosted collection registry applies on disk: no path separators, no traversal.
COLLECTION_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
# Source names become the first half of corpus_id = f"{source}/{tool}", so no "/".
SOURCE_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9:_.-]{0,63}$"
IDEMPOTENCY_KEY_PATTERN = r"^[A-Za-z0-9._:-]{1,128}$"

# Protocol maxima. A server may allow less (Settings); `Limits.clamp` applies that.
MAX_QUESTIONS = 16
MAX_TOOL_CALLS = 64

MAX_HEADERS = 32
MAX_HEADER_VALUE = 4096
REDACTED = "***"
_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_FIELD_VALUE = re.compile(r"^[\t\x20-\x7e]*$")  # visible ASCII, SP and HTAB
FORBIDDEN_HEADERS = frozenset(
    {
        "host",
        "accept-encoding",  # sources need identity bodies: a byte cap means nothing gzipped
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
        "proxy-authenticate",
        "proxy-authorization",
    }
)


def _check_headers(headers: Mapping[str, SecretStr]) -> Mapping[str, SecretStr]:
    """Validate names and values. Messages name the header, never its value."""
    seen: set[str] = set()
    for name, value in headers.items():
        if not _TOKEN.fullmatch(name):
            raise ValueError("header names must be RFC 7230 tokens")
        low = name.lower()
        if low in FORBIDDEN_HEADERS:
            raise ValueError(f"header {name!r} is controlled by the service and may not be set")
        if low in seen:
            raise ValueError(f"header {name!r} is given twice (names are case-insensitive)")
        seen.add(low)
        v = value.get_secret_value()
        if len(v) > MAX_HEADER_VALUE:
            raise ValueError(f"header {name!r}: value longer than {MAX_HEADER_VALUE} characters")
        if not _FIELD_VALUE.fullmatch(v):
            raise ValueError(
                f"header {name!r}: value must be visible ASCII, space or tab "
                "(no control characters, no non-ASCII)"
            )
        if v == REDACTED:
            raise ValueError(f"header {name!r}: {REDACTED!r} is a redacted placeholder")
    return headers


RedactedSecret = Annotated[SecretStr, PlainSerializer(lambda _: REDACTED, return_type=str)]
Headers = Annotated[
    dict[str, RedactedSecret], Field(max_length=MAX_HEADERS), AfterValidator(_check_headers)
]


class LimitsError(ValueError):
    """Valid limits that this server cannot honour (the API maps it to 422)."""


# The production answerer modes: what a server's `answerer_mode` may be besides the research
# modes (frozen, attributed). A research-mode check reads this, so `evidence` is not in it.
ANSWER_FORMATS: tuple[str, ...] = ("citing", "brief")
# The result format that runs no answerer (docs/SEEK_EVIDENCE_FORMAT.md): a
# request or an MCP connection may name it; a server cannot be configured to it.
EVIDENCE_FORMAT = "evidence"
# The result format that also looks for what the request did not ask (dossier.py,
# docs/SEEK_DOSSIER.md): named per request or connection, like `evidence`.
DOSSIER_FORMAT = "dossier"
# The formats a request (`Want.format`) or an MCP connection (`/mcp?format=`) may name.
REQUEST_FORMATS: tuple[str, ...] = (*ANSWER_FORMATS, EVIDENCE_FORMAT, DOSSIER_FORMAT)
# The brief's answer rules a request may name (`Want.brief_rule`): `brief.ANSWER_RULES`' keys
# (a test pins that), without importing the answerer into the request models.
BRIEF_RULES: tuple[str, ...] = ("strict", "best")


# `also_needed` (anticipate.py): off (the default: no block), on (questions the
# need implies that it did not ask, each answered from the sources or `not_found`), control (a
# measurement instrument: more passages for the need itself, in the same block; never
# recommended to deployers).
AnticipateMode = Literal["off", "on", "control"]
ANTICIPATE_MODES: tuple[str, ...] = ("off", "on", "control")

# `linked` (linked.py): off (the default: no block), on (the documents the evidence
# names, quoted word for word, or that the sources do not hold them). It follows named
# references only; it is not anticipation.
LinkedMode = Literal["off", "on"]
LINKED_MODES: tuple[str, ...] = ("off", "on")


class FormatError(ValueError):
    """An answer format (or brief answer rule) this server will not serve: one named on a
    research-mode server (frozen, attributed), a rule named for a format other than brief, or
    either named over MCP anywhere but the connection (the API maps it to 422). Also an
    `anticipate` or `linked` mode named on a research-mode server, or over MCP anywhere but
    the connection. Also what the evidence format cannot have: a brief rule, an `anticipate`
    mode other than off, `include_evidence = false` (a `linked` mode is allowed with it). Also
    an `anticipate` or `linked` mode with the dossier format, which already does both."""


def _omit_when_none(out: object, model: BaseModel, *names: str) -> object:
    """A model's dump without the named fields whose value is None (module docstring)."""
    if isinstance(out, dict):
        for name in names:
            if getattr(model, name) is None:
                out.pop(name, None)
    return out


class _Model(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        # Without this, str(ValidationError) prints the offending input dict, headers included.
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )


def _no_url_credentials(url: AnyHttpUrl) -> AnyHttpUrl:
    if url.username is not None or url.password is not None:
        raise ValueError("credentials in the source URL are not allowed; send them as headers")
    return url


SourceUrl = Annotated[AnyHttpUrl, AfterValidator(_no_url_credentials)]


# --------------------------------------------------------------------------- request


class Want(_Model):
    answer_style: Literal["short", "paragraph", "list"] = "short"
    max_words: int = Field(60, ge=1, le=400, strict=True)
    include_evidence: bool = Field(True, strict=True)
    # The developer's choice of result format; over MCP the connection sets it
    # (`/mcp?format=...`), never the tool arguments the agent model writes.
    format: Literal["citing", "brief", "evidence", "dossier"] | None = Field(
        None,
        description=(
            "The result's format. citing: an answer with [E#] markers that map to the "
            "returned evidence. brief: a computed status, the sources' own sentences quoted "
            "as findings, and a labelled answer. evidence: passages quoted from the sources, "
            "grouped by the question that found them, and no answer (the caller answers; the "
            "operator bounds the passage text). dossier: an answer, then what else the sources "
            "require in the situation `context` describes although the need did not ask, each "
            "with an instruction and the source's own words, then what the sources do not say. "
            "Unset: this server's configured format."
        ),
    )
    # The developer's choice of the brief's answer rule, as `format` is; over MCP the
    # connection sets it (`/mcp?format=brief&rule=...`), never the tool arguments.
    brief_rule: Literal["strict", "best"] | None = Field(
        None,
        description=(
            "The brief format's answer rule; naming it for any other format is refused. "
            "strict: the answer is null unless the sources support an answer. best: the best "
            "answer whenever any finding bears on the need, null only when none does. Unset: "
            "this server's configured rule."
        ),
    )
    # The developer's opt-in to `also_needed`, as `format` is; over MCP the
    # connection sets it (`/mcp?anticipate=on|control`), never the tool arguments. Unset: off,
    # and absent from a dump (module docstring).
    anticipate: Literal["off", "on", "control"] | None = Field(
        None,
        description=(
            "Opt-in. on: the result also carries also_needed, questions the need implies "
            "that it did not ask, each with what the sources say (quoted word for word) or "
            "that they say nothing. control: a measurement instrument (more passages for the "
            "need itself, in the same block), not for production. off or unset: no "
            "also_needed."
        ),
    )

    # The developer's opt-in to `linked`, as `anticipate` is: over MCP the
    # connection sets it (`/mcp?linked=on`), never the tool arguments. Unset: off, and absent
    # from a dump (module docstring).
    linked: Literal["off", "on"] | None = Field(
        None,
        description=(
            "Opt-in. on: the result also carries linked, the documents the evidence names "
            "(for example 'subject to the conditions in <Title>'), quoted word for word, or "
            "that the sources do not hold them; it follows named references only. off or "
            "unset: no linked."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "anticipate", "linked")

    def linked_mode(self, settings: Settings) -> LinkedMode:
        """The `linked` mode this request runs: `linked` when named, else off. A research-mode
        server (frozen, attributed) refuses a named one (FormatError, 422), as it refuses a
        named format and a named `anticipate`."""
        if self.linked is None:
            return "off"
        if settings.answerer_mode not in ANSWER_FORMATS:
            raise FormatError(
                f"this server runs answerer_mode {settings.answerer_mode!r}, a research mode: "
                "it serves no linked, so want.linked is refused"
            )
        if self.format == DOSSIER_FORMAT and self.linked != "off":
            raise FormatError(
                "the dossier format already follows the documents its passages name: "
                "want.linked is refused with it"
            )
        return self.linked

    def anticipate_mode(self, settings: Settings) -> AnticipateMode:
        """The `also_needed` mode this request runs: `anticipate` when named, else off. A
        research-mode server (frozen, attributed) refuses a named one (FormatError, 422), as it
        refuses a named format: the phase reads the production answer."""
        if self.anticipate is None:
            return "off"
        if settings.answerer_mode not in ANSWER_FORMATS:
            raise FormatError(
                f"this server runs answerer_mode {settings.answerer_mode!r}, a research mode: "
                "it serves no also_needed, so want.anticipate is refused"
            )
        if self.format == EVIDENCE_FORMAT and self.anticipate != "off":
            raise FormatError(
                "the evidence format returns no answer and also_needed is built from one: "
                "want.anticipate is refused with it"
            )
        if self.format == DOSSIER_FORMAT and self.anticipate != "off":
            raise FormatError(
                "the dossier format already returns what the need did not ask: "
                "want.anticipate is refused with it"
            )
        return self.anticipate

    def answer_format(self, settings: Settings) -> str:
        """The answerer mode this request runs: `format` when named, else the server's
        `answerer_mode`. A research-mode server (frozen, attributed) serves its own mode only:
        a named format there raises FormatError (422), never silently runs production. So does
        a named `brief_rule` when the mode this returns is not brief: a rule is the brief's."""
        mode = settings.answerer_mode if self.format is None else self.format
        if settings.answerer_mode not in ANSWER_FORMATS and (
            self.format is not None or self.brief_rule is not None
        ):
            named = "want.format" if self.format is not None else "want.brief_rule"
            raise FormatError(
                f"this server runs answerer_mode {settings.answerer_mode!r}, a research mode: "
                f"it serves no other format, so {named} is refused"
            )
        if self.brief_rule is not None and mode != "brief":
            raise FormatError(
                f"want.brief_rule is the brief format's answer rule: this request runs the "
                f"{mode!r} format, so it is refused"
            )
        if mode == EVIDENCE_FORMAT and not self.include_evidence:
            raise FormatError(
                "the evidence format's result is the evidence: want.include_evidence = false "
                "is refused with it"
            )
        return mode

    def answer_rule(self, settings: Settings) -> str:
        """The brief answer rule this request runs: `brief_rule` when named, else the server's
        `brief_answer_rule`. Only a brief run reads it (`answer_format` refuses a named rule
        for any other format)."""
        return settings.brief_answer_rule if self.brief_rule is None else self.brief_rule


class Limits(_Model):
    """Per-request ceilings. None means the server default.

    The bounds here are PROTOCOL maxima, the same for every deployment. A server may allow less
    (`Settings.max_questions_limit`); the driver applies that with `limits.clamp(settings)`,
    which fills defaults and caps at the server's limit. Never read a raw request Limits as the
    effective ceiling.
    """

    max_questions: int | None = Field(None, ge=1, le=MAX_QUESTIONS, strict=True)
    max_tool_calls: int | None = Field(None, ge=1, le=MAX_TOOL_CALLS, strict=True)
    deadline_ms: int | None = Field(
        None,
        ge=2000,
        le=300000,
        strict=True,
        description=(
            "Wall clock for the whole call. The server also enforces its own floor, "
            "answer_reserve_s + turn_estimate_s (12 s by default); a shorter deadline is "
            "refused (422)."
        ),
    )
    max_cost_usd: float | None = Field(None, gt=0, strict=True)

    def clamp(self, settings: Settings) -> Limits:
        """The effective limits on this server (every field but max_cost_usd filled).

        max_questions = min(requested or default, server limit); max_tool_calls = requested or
        2 * max_questions; deadline_ms = requested or default. max_cost_usd stays None when
        unset: the tenant default is applied by the driver, which knows the tenant.
        Raises LimitsError when the deadline does not exceed the answer reserve plus one
        estimated turn (`settings.deadline_floor_ms()`).
        """
        mq = min(self.max_questions or settings.default_max_questions, settings.max_questions_limit)
        deadline_ms = self.deadline_ms or settings.default_deadline_ms
        floor_ms = settings.deadline_floor_ms()
        if deadline_ms <= floor_ms:
            raise LimitsError(
                f"deadline_ms {deadline_ms} leaves no time to ask: this server reserves "
                f"{settings.answer_reserve_s:g} s for the answer and needs "
                f"{settings.turn_estimate_s:g} s for a turn, so deadline_ms must exceed "
                f"{floor_ms:.0f}"
            )
        return Limits(
            max_questions=mq,
            max_tool_calls=self.max_tool_calls or min(2 * mq, MAX_TOOL_CALLS),
            deadline_ms=deadline_ms,
            max_cost_usd=self.max_cost_usd,
        )


class McpToolPolicy(_Model):
    """Caller policy for one MCP tool. Listing tools turns the list into an allowlist."""

    name: str = Field(min_length=1)
    trust_read_only: bool = Field(False, strict=True)
    query_arg: str | None = None


class HostedSourceSpec(_Model):
    type: Literal["hosted"]
    collection: str = Field(pattern=COLLECTION_PATTERN)
    retrieval: Literal["bm25"] = "bm25"
    name: str | None = Field(None, pattern=SOURCE_NAME_PATTERN)


class HttpSourceSpec(_Model):
    type: Literal["http"]
    url: SourceUrl
    headers: Headers = Field(default_factory=dict)
    name: str | None = Field(None, pattern=SOURCE_NAME_PATTERN)


class McpSourceSpec(_Model):
    type: Literal["mcp"]
    url: SourceUrl
    headers: Headers = Field(default_factory=dict)
    tools: tuple[McpToolPolicy, ...] | None = None
    name: str | None = Field(None, pattern=SOURCE_NAME_PATTERN)

    @field_validator("tools")
    @classmethod
    def _unique_tool_names(
        cls, tools: tuple[McpToolPolicy, ...] | None
    ) -> tuple[McpToolPolicy, ...] | None:
        names = [t.name for t in tools or ()]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate tool policy name(s): {', '.join(dupes)}")
        return tools


SourceSpec = Annotated[
    HostedSourceSpec | HttpSourceSpec | McpSourceSpec, Field(discriminator="type")
]


class ToldPointIn(_Model):
    """A point that the caller is about to tell a person (`DraftIn.mode` "addition"), as a review gave it: `reason`
    and `title` as in `LeftOutPointOut`; `quote`, or for a sentence of the answer the `passage` that it cites."""

    text: str = Field(min_length=1, max_length=2000)
    title: str = Field("", max_length=1000)
    quote: str = Field("", max_length=4000)
    passage: str = Field("", max_length=16000)
    reason: Literal["holds", "if", "wrong"] = "holds"

    @model_validator(mode="after")
    def _rests_on_words(self) -> ToldPointIn:
        if not (self.quote.strip() or self.passage.strip()):
            raise ValueError("a point needs the quote or the passage that it rests on")
        return self


class DraftIn(_Model):
    """`dossier` format only (draft.py, docs/SEEK_DOSSIER.md "A draft reply"): a reply that the caller is about to
    send. `mode` "review": the run is that of the request without it, and one more call at the end says which points of
    the result the reply leaves out (`dossier.left_out`). "questions": one call first decides whether anything in the
    reply is worth looking up. When it is not, nothing else is done; when it is, all is done as in "review".

    "ask" (ask.py): two calls. One asks what else could decide the case, whatever the reply says; the sources answer; the
    other reads the first passages with the reply and writes the points itself, in the person's language, or none.

    `searched` false: the caller's agent looked nothing up before it wrote the reply. Then in both of the first modes one call first
    decides whether the reply says something that the documents should decide. When so, the run is that of the request
    without a draft, and nothing is judged: the reply should be written again from the whole result.

    `mode` "addition" (addition.py): the person has read the reply, and the caller puts `points` below it. Nothing is
    searched and nothing is judged: one call writes a sentence for each in the person's language (`left_out.addition`)."""

    text: str = Field(min_length=1, max_length=16000)
    mode: Literal["review", "questions", "ask", "addition"] = "review"
    searched: bool = True
    points: tuple[ToldPointIn, ...] | None = Field(None, min_length=1, max_length=3)

    @model_validator(mode="after")
    def _points_of_an_addition(self) -> DraftIn:
        if (self.mode == "addition") != (self.points is not None):
            raise ValueError("points: with mode 'addition', and with no other")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "points")

    @property
    def asks_first(self) -> bool:
        """Whether one call comes before any search, and may be all there is."""
        return self.mode != "review" or not self.searched


class SeekRequest(_Model):
    need: str = Field(min_length=1, max_length=4000)
    context: str = Field("", max_length=16000)
    want: Want = Want()
    sources: tuple[SourceSpec, ...] | None = Field(None, min_length=1, max_length=8)
    limits: Limits = Limits()
    idempotency_key: str | None = Field(None, pattern=IDEMPOTENCY_KEY_PATTERN)
    # absent (not null) from a dump when unset, and from the JSON schema: no tool listing has it
    draft: SkipJsonSchema[DraftIn | None] = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "draft")

    def draft_of(self, settings: Settings) -> DraftIn | None:
        """The draft to judge; FormatError when this request runs another format than `dossier`."""
        mode = self.want.answer_format(settings)
        if self.draft is not None and mode != DOSSIER_FORMAT:
            raise FormatError(
                f"draft is judged in the dossier format only: this request runs the {mode!r} format"
            )
        return self.draft

    @field_validator("need")
    @classmethod
    def _need_has_text(cls, need: str) -> str:
        if not need.strip():
            raise ValueError("need must contain non-whitespace text")
        return need

    @model_validator(mode="after")
    def _explicit_source_names_are_unique(self) -> SeekRequest:
        names = [s.name for s in self.sources or () if s.name is not None]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate source name(s): {', '.join(dupes)}")
        return self


# --------------------------------------------------------------------------- response


def _pairs(value: object) -> object:
    """A {marker: evidence_id} mapping as ordered (marker, evidence_id) pairs."""
    return tuple(value.items()) if isinstance(value, Mapping) else value


# Ordered (marker, evidence id) pairs in Python (so AnswerOut stays hashable), an object in
# JSON: {"E3": "<evidence id>", ...}. Accepts either form on input.
CitationMap = Annotated[
    tuple[tuple[str, str], ...],
    BeforeValidator(_pairs),
    PlainSerializer(lambda pairs: dict(pairs), return_type=dict[str, str]),
]


class ClaimOut(_Model):
    """answerer_mode "attributed": one claim sentence of the answer and its state
    (attribution.py, seek-attribution-v5). `status`: "cited" (at least one evidence item
    named with a quote the service found in that item's TEXT and that shares a number or a
    content word with the sentence: `evidence_ids`, the first such `quote`; an overlap
    check, not entailment),
    "unsupported" (the attributor declared that no item supports it; marked "[unsupported]"
    in `text`), "unresolved" (neither), or "abstention" (the sentence only says the evidence
    is silent, as the service decides: never sent to the attributor, never marked)."""

    index: int  # the sentence's 1-based position in the answer
    text: str  # the sentence as written (without markers)
    status: Literal["cited", "unsupported", "unresolved", "abstention"]
    evidence_ids: tuple[str, ...] = ()
    quote: str = ""


class AnswerOut(_Model):
    """`citations`: evidence ids, in first-citation order. `citation_map`: each `[E#]` marker
    in `text` -> the evidence id it cites (empty when the answer has no markers: the frozen
    answerer, or an answer that cites nothing)."""

    text: str
    citations: tuple[str, ...]
    hedged: bool
    citation_map: CitationMap = ()
    # An answer was written. False when none could be (a cut or failed answer call, or a run
    # that never got to ask): `text` is then "" and `hedged` true.
    produced: bool = False
    # answerer_mode "attributed" only: the share of the answer's sentences the attribution
    # call supported with at least one evidence item; None when it failed (the answer is
    # then uncited) and in the other modes.
    attribution_coverage: float | None = None
    # The same over CLAIM sentences only (attribution.is_claim_sentence: a bare verdict such
    # as "No." is not a claim); None also when the answer has no claim sentence.
    attribution_claim_coverage: float | None = None
    # Verified attribution, over WORLD claims (abstentions excluded): claims cited with a
    # verified quote (from the item's text, overlapping the claim) / world claims, and cited or declared unsupported / world claims; None
    # when it failed or the answer has no world claim.
    attribution_claim_coverage_verified: float | None = None
    attribution_claim_supported_or_disclosed: float | None = None
    # Every claim sentence and its state (ClaimOut); () in the other modes
    claims: tuple[ClaimOut, ...] = ()

    @model_validator(mode="after")
    def _map_names_cited_ids(self) -> AnswerOut:
        named = {uid for _, uid in self.citation_map}
        named |= {uid for c in self.claims for uid in c.evidence_ids}
        stray = sorted(named - set(self.citations))
        if stray:
            raise ValueError(
                f"citation_map or claims name id(s) not in citations: {', '.join(stray)}"
            )
        return self


class EvidenceOut(_Model):
    id: str
    source: str
    doc_id: str
    title: str = ""
    uri: str | None = None
    text: str
    found_by_question: int


class ToolCallOut(_Model):
    source: str
    tool: str
    status: ToolCallStatus


class TrailOut(_Model):
    index: int
    question: str
    tool_calls: tuple[ToolCallOut, ...]
    new_evidence_ids: tuple[str, ...]
    note: str = ""  # e.g. "every tool call was refused: the service is busy"
    # The service's own grounding ask (from the caller context, before the Questioner's
    # first act; grounding.py), not a Questioner question.
    grounding: bool = False


class UsageOut(_Model):
    # Every question resolved against the sources, the grounding asks included (they are
    # charged like any question); `grounding_asks` counts those separately, so the
    # Questioner's own questions are `questions - grounding_asks`.
    questions: int
    tool_calls: int
    tokens_by_role: dict[str, int]
    cost_usd: float  # of the calls whose usage the provider reported (see cost_unknown_calls)
    latency_ms_by_stage: dict[str, int]
    models: dict[str, str]
    # Model calls sent and then cut by the deadline, per role (deadline.CutCall).
    cut_calls_by_role: dict[str, int] = Field(default_factory=dict)
    # Of those, the calls whose tokens and cost are UNKNOWN (abandoned, or failed past their
    # limit, before the provider reported usage): NOT in cost_usd or tokens_by_role, though
    # the provider may bill them. Their wall time is in latency_ms_by_stage.
    cost_unknown_calls: int = 0
    # Replies of this run's abandoned calls that arrived before the response was built and
    # were dropped (not in the ledger; usually 0: a late reply comes after the run).
    late_telemetry_dropped: int = 0
    grounding_asks: int = 0
    # want.anticipate on/control only: the tool calls the also_needed phase made (NOT in
    # `tool_calls`, which counts the main run); absent when the feature is off
    anticipate_tool_calls: SkipJsonSchema[int | None] = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "anticipate_tool_calls")


class BriefFindingOut(_Model):
    """One verified finding: `text` is the SOURCE's own sentence(s) (brief.py), not
    the model's quote. `label` "E<k>" is the item's position: `evidence[k-1]` when the
    evidence is included; `evidence_id` is its uid (`EvidenceOut.id`)."""

    label: str
    evidence_id: str
    doc_id: str
    title: str = ""
    text: str


class BriefSourceOut(_Model):
    label: str
    evidence_id: str
    title: str = ""


class BriefOut(_Model):
    """answerer_mode "brief" only: the computed status, the answer (null unless
    supported by a verified finding) with its basis, the verified findings, what is still
    unknown, and every gathered source. `complete` is separate from `status`: False when the
    search or the answer call was cut or failed (`incomplete_cause`). `source_chars` and
    `sources_budget_chars` are the rendering settings, so the MCP text is a pure function of
    the response."""

    status: Literal["answered", "partial", "evidence_only", "not_found"]
    complete: bool
    incomplete_cause: str | None = None
    answer: str | None = None
    answer_basis: Literal["stated", "inferred"] | None = None
    answer_cut: bool = False  # the word cap shortened the answer: the rendering marks it "…"
    findings: tuple[BriefFindingOut, ...] = ()
    unknown: tuple[str, ...] = ()
    n_gathered: int = 0
    sources: tuple[BriefSourceOut, ...] = ()
    source_chars: int = 240
    sources_budget_chars: int = 6000


class FindingOut(_Model):
    """One verified finding of an `also_needed` item: `quote` is a verbatim substring of the
    unit `evidence_id` names (whitespace runs as one space, `canon.canonical`), never text the
    service or a model wrote."""

    quote: str
    evidence_id: str


class AlsoNeededItemOut(_Model):
    """A question the need implies that the run did not ask (mode on), or the need itself
    (mode control), with what the sources say: `found` (at least one verified finding) or
    `not_found` (no finding: the service writes no text of its own for it)."""

    question: str
    why: str
    status: Literal["found", "not_found"]
    findings: tuple[FindingOut, ...] = ()


class AlsoNeededOut(_Model):
    """want.anticipate on/control only (anticipate.py). `evidence` holds only
    the units a finding cites (ids = unit uids), apart from the response's `evidence`, so the
    main answer's E-numbering is unchanged. `quotes_dropped`: quotes the reader proposed that
    were not verbatim in the unit they named (or named a unit not found for their item).
    `status`: ok (items listed), empty (no question left to ask), skipped_deadline,
    skipped_no_evidence, failed (a call failed or was cut: the main answer is unaffected)."""

    status: Literal["ok", "empty", "skipped_deadline", "skipped_no_evidence", "failed"]
    mode: Literal["on", "control"]
    items: tuple[AlsoNeededItemOut, ...] = ()
    evidence: tuple[EvidenceOut, ...] = ()
    quotes_dropped: int = 0


class LinkOut(_Model):
    """One reference in the evidence and what it names (linked.py). `cue` is the
    text of the reference, verbatim from the evidence unit `source_evidence_id` (`cue_span`
    `a:b`: `unit.text[a:b] == cue`); `target` the designator as written. `status`: `found`
    (`quote` is the verbatim beginning of a document the run had not read), `already_read`
    (the document is in the evidence: `target_evidence_id` names it, nothing is repeated),
    `not_found` (no document with that exact title or id among the lookup's results; see
    `reason`), `ambiguous` (several documents match: `candidates`, none is chosen or quoted),
    `not_searched` (the lookup was not made: `reason`).

    `source_shown` is set only by a format whose caller is not shown the whole pack (the
    `evidence` format shows a bounded digest): true when the passage holding the cue
    (`source_evidence_id`) is among the passages returned, false when the digest cut it. It is
    absent (not null) from a dump otherwise, so every other format's block is as it was. What the
    caller was shown also decides `already_read` (docs/SEEK_LINKED.md, "With the evidence
    format")."""

    cue: str
    kind: Literal[
        "subject_to", "except_unless", "supersession", "accordance", "described", "pointer"
    ]
    target: str
    source_evidence_id: str
    source_doc_id: str
    cue_span: str
    resolved: bool
    status: Literal["found", "already_read", "not_found", "ambiguous", "not_searched"]
    reason: str = ""
    target_doc_id: str | None = None
    target_title: str = ""
    target_evidence_id: str | None = None
    target_uri: str | None = None
    quote: str = ""
    quote_cut: bool = False
    candidates: tuple[str, ...] = ()
    source_shown: bool | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "source_shown")


class LinkedOut(_Model):
    """want.linked on only (linked.py, docs/SEEK_LINKED.md). `found` is the number
    of distinct documents named in the evidence (`ignored` ones set aside), `shown` the links
    returned, `self_references` those that name the document they are in (not links) and `cut`
    those not shown because of a cap: `found = shown + self_references + cut`. `max_links` and
    `max_chars` are the operator's caps, `chars` the characters used (cue, title and quote of
    every link). `note` says in one sentence everything that was cut, shortened or not done
    (`""` only when nothing was). `status`: ok, partial (some reference was not looked up: the
    deadline, the search cap, a failing source or no search tool), skipped_no_evidence, failed
    (a bug in the phase: the rest of the response is unaffected). `tool_calls` are the source
    calls the phase made (not in `usage.tool_calls`)."""

    version: str = "linked-v1"
    status: Literal["ok", "partial", "skipped_no_evidence", "failed"]
    found: int = Field(0, ge=0)
    shown: int = Field(0, ge=0)
    self_references: int = Field(0, ge=0)
    cut: int = Field(0, ge=0)
    ignored: int = Field(0, ge=0)
    scan_truncated: bool = False
    max_links: int = 0
    max_chars: int = 0
    chars: int = 0
    note: str = ""
    tool_calls: int = 0
    links: tuple[LinkOut, ...] = ()


class RetrievalOut(_Model):
    """Result format `evidence` only (docs/SEEK_EVIDENCE_FORMAT.md): the run's
    answer step was not requested, and what the result's `evidence` is of the pack the run
    gathered. `answer` is "not_requested": the empty, unproduced `answer` of such a response
    is by design, not a cut or failed answer call. `items_returned` of `items_available`
    passages and `chars_returned` of `chars_available` characters of passage text are in
    `evidence` (the digest, in trail order); `budget_chars` is the operator's bound
    (`evidence_digest_chars`) on `chars_returned`. `complete` is false when the search did not
    finish (`incomplete_cause`: deadline, or why the run degraded)."""

    answer: Literal["not_requested"] = "not_requested"
    complete: bool
    incomplete_cause: str | None = None
    items_available: int
    items_returned: int
    chars_available: int
    chars_returned: int
    budget_chars: int


class DossierCheckOut(_Model):
    """One thing the sources require in this case that the need did not ask (or that its answer
    left out). `verdict`: applies (this case falls under it), maybe (its condition could be met,
    but the request does not say), answers (it belongs to what was asked, and the answer does not
    say it). `quote` is a slice of the passage `evidence_id`, character for character.
    `instruction` is the service's one-sentence reading of it; it is "" when it named a number or
    code the passage does not hold (then only the quote is given). `label` is the passage's [E#]
    in the text."""

    verdict: Literal["applies", "maybe", "answers"]
    instruction: str
    quote: str
    evidence_id: str
    label: str
    doc_id: str
    title: str


class HowToPageOut(_Model):
    """A page that tells how to do `step`, which the result requires ("" when the model's words had a value that no
    passage has). `labels` are its passages' [E#], in `evidence` by `evidence_ids`. `cut`: the page may have more than
    is given (over the size limit; its other passages could not be looked up; or the search for them returned as many
    as it was asked for)."""

    step: str
    doc_id: str
    title: str
    labels: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    cut: bool = False


class HowToOut(_Model):
    """The operator's option `dossier_how_to_pages` only (how_to.py): pages found and not used in the result,
    in a part of their own. No page: no step lacked one, or `not_done` says why none was looked for."""

    pages: tuple[HowToPageOut, ...] = ()


class LeftOutPointOut(_Model):
    """A point of the result that the draft does not tell. `reason`: holds (for this person), if (under a condition
    that the person can check), wrong (the draft says otherwise). `text` and `quote` are those of the check, or `text`
    is a sentence of the answer and `quote` is "". In mode "ask" `text` is written for the person in their language, and
    `heading` is the line above it, when that is not English. There a point also has what code copied, for a caller that
    shows no sentence of a model (page_words.py): `page_words` from the passage, the same for two points on one passage,
    and `told_by` from the person's own words, those that make it their case; "" when they have not told it."""

    reason: Literal["holds", "if", "wrong"]
    text: str
    quote: str
    evidence_id: str
    label: str
    doc_id: str
    title: str
    heading: SkipJsonSchema[str | None] = None
    page_words: SkipJsonSchema[str | None] = None
    told_by: SkipJsonSchema[str | None] = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "heading", "page_words", "told_by")


class AdditionOut(_Model):
    """One sentence for the person (`DraftIn.mode` "addition"): which of the request's points it tells, counted from 1,
    the line that goes above it, and the words of the page that it rests on. Both in the person's language."""

    point: int = Field(ge=1)
    heading: str
    text: str
    quote: str


class LeftOutOut(_Model):
    """A request with a `draft` only (draft.py). `status` "ok" and no point: the reply leaves out nothing that was
    found. "failed": the points were not judged, `why` says why, and no point is given. `judged`: how many points
    were read against the draft; none of a reply with `searched` false. `questions` (mode "questions", or `searched`
    false): why the reply was looked into; none: the model saw nothing in it worth looking up, and nothing was searched.
    `addition` (mode "addition" only): the sentences that hold; `why` names the points without one."""

    status: Literal["ok", "failed"]
    points: tuple[LeftOutPointOut, ...] = ()
    judged: int = Field(0, ge=0)
    why: str = ""
    questions: tuple[str, ...] = ()
    addition: tuple[AdditionOut, ...] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "addition")


class DossierOut(_Model):
    """Result format `dossier` only (dossier.py, docs/SEEK_DOSSIER.md). `status`: ok;
    fallback (the passages were not judged: `evidence` is the evidence format's digest and
    `retrieval` its sizes); no_evidence (nothing was found). `complete` is false when a step was
    cut, skipped or failed, or passages were left unjudged; `not_done` says which, one sentence
    each. `settled`: the passages state everything the need asks for, in the assessor's judgement,
    and every number and code in the answer stands in one. `missing`: what the need asks that no
    passage says. `ask_user`: what only the user can say and what decides which rule applies.
    `unverified_values`: numbers and codes in the answer that stand in no passage and not in the
    request. `passages_found` were gathered, `passages_screened` of them sorted by the screener
    (which passes on what may matter), `passages_judged` given a verdict (`verdicts` counts them), `passages_cited` carry a
    label (in the answer or a check) and `passages_shown` are in `evidence`. The `dropped_*` counts are checks not returned: no quote that stands in the
    passage, nothing the answer does not already say, or over the operator's limit."""

    version: str
    status: Literal["ok", "fallback", "no_evidence"]
    complete: bool
    not_done: tuple[str, ...] = ()
    checks: tuple[DossierCheckOut, ...] = ()
    settled: bool = False
    missing: tuple[str, ...] = ()
    ask_user: tuple[str, ...] = ()
    unverified_values: tuple[str, ...] = ()
    passages_found: int = Field(0, ge=0)
    passages_screened: int = Field(0, ge=0)
    passages_judged: int = Field(0, ge=0)
    passages_cited: int = Field(0, ge=0)
    passages_shown: int = Field(0, ge=0)
    verdicts: dict[str, int] = Field(default_factory=dict)
    dropped_unquoted: int = Field(0, ge=0)
    dropped_repeated: int = Field(0, ge=0)
    dropped_over_limit: int = Field(0, ge=0)
    # the option `dossier_how_to_pages` only; absent (not null) from a dump and from the JSON
    # schema otherwise
    how_to: SkipJsonSchema[HowToOut | None] = None
    left_out: SkipJsonSchema[LeftOutOut | None] = None  # a request with a `draft` only; likewise

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "how_to", "left_out")


class SeekResponse(_Model):
    run_id: str
    answer: AnswerOut
    evidence: tuple[EvidenceOut, ...]
    trail: tuple[TrailOut, ...]
    open_questions: tuple[str, ...]
    stop_reason: StopCause
    usage: UsageOut
    warnings: tuple[str, ...]
    # True when the caller asked for no evidence (want.include_evidence = false): `evidence`
    # is then empty though citations name ids; the stored run keeps the full evidence.
    evidence_omitted: bool = False
    # answerer_mode "brief" only; None in every other mode
    brief: BriefOut | None = None
    # want.anticipate on/control only; absent (not null) from a dump otherwise
    also_needed: SkipJsonSchema[AlsoNeededOut | None] = None
    # want.linked on only; absent (not null) from a dump otherwise
    linked: SkipJsonSchema[LinkedOut | None] = None
    # result format `evidence` only; absent (not null) from a dump and from the JSON schema
    # otherwise
    retrieval: SkipJsonSchema[RetrievalOut | None] = None
    # result format `dossier` only; absent (not null) from a dump and from the JSON schema
    # otherwise
    dossier: SkipJsonSchema[DossierOut | None] = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):  # no return annotation: the JSON schema is the fields'
        return _omit_when_none(handler(self), self, "also_needed", "linked", "retrieval", "dossier")
