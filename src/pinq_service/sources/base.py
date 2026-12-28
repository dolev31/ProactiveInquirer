"""What every information source looks like to the service.

A Source is discovered once per request (`open`), called once per routed question (`call`) and
closed at the end. A tool's failure is DATA: `call` returns `ToolResult(is_error=True)` rather
than raising, so one bad source degrades a run instead of aborting it. `SourceError` is
reserved for a source that cannot be used at all (unreachable, misconfigured, not allowed).

`ToolSpec.input_schema` and `ToolCall.arguments` are stored deep-frozen (see `canon.freeze`):
nested mappings are read-only `MappingProxyType`s and lists become tuples, so code that later
mutates the dict it passed in cannot change a spec or a call after the fact. Thaw with
`json.loads(render_structured(x))` where a plain dict is required.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pinq_service.canon import freeze, render_structured

ToolKind = Literal["search", "generic"]
# The boolean argument of a search tool whose `ToolSpec.applies` is True: when it is true, the
# query is looked up in what each passage was found to apply to (docs/SEEK_APPLIES.md), and
# the passages themselves come back, exactly as a search without it returns them.
APPLIES_ARG = "applies_to"


class SourceError(RuntimeError):
    """The source as a whole is unusable (as opposed to one failed tool call)."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    source: str  # source name, unique within a request ("hosted:wiki", "mcp:docs")
    name: str  # tool name as the source knows it
    description: str
    input_schema: Mapping[str, Any]
    kind: ToolKind
    query_arg: str | None  # set iff kind == "search"
    read_only: bool  # verdict of classify.read_only_verdict
    refused_reason: str = ""  # non-empty => never called
    applies: bool = False  # this search tool also searches by whom a passage applies to

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_schema", freeze(self.input_schema))
        if self.applies and self.kind != "search":
            raise ValueError(f"{self.source}/{self.name}: applies is for a search tool only")
        if (self.kind == "search") != (self.query_arg is not None):
            raise ValueError(
                f"{self.source}/{self.name}: query_arg must be set iff kind == 'search' "
                f"(kind={self.kind!r}, query_arg={self.query_arg!r})"
            )
        if not self.read_only and not self.refused_reason:
            raise ValueError(
                f"{self.source}/{self.name}: a tool that is not read-only needs a refused_reason"
            )

    def __hash__(self) -> int:
        # The schema is a MappingProxyType, which is unhashable. (source, name) identifies a
        # tool within a request, and equal specs always share it, so this agrees with __eq__.
        return hash((self.source, self.name))

    @property
    def usable(self) -> bool:
        return not self.refused_reason


@dataclass(frozen=True, slots=True, eq=False)
class ToolCall:
    """One call of one tool. Identity is `key`: equal keys are the same call."""

    source: str
    tool: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "arguments", freeze(self.arguments))
            render_structured(self.arguments)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{self.source}/{self.tool}: arguments must be JSON: {e}") from None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.tool, render_structured(self.arguments))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolCall):
            return NotImplemented
        return self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)


@dataclass(frozen=True, slots=True)
class ResultItem:
    text: str
    doc_id: str | None = None  # the source's own stable id, if any
    title: str = ""
    uri: str | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    call: ToolCall
    items: tuple[ResultItem, ...]
    is_error: bool = False
    error: str = ""
    elapsed_ms: int = 0
    # Result parts the service cannot use as text evidence (images, audio, binary resources).
    # Not an error; the resolver reports the count as a warning.
    dropped: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))


# The one tool a hosted collection or a caller's HTTP search endpoint exposes.
SEARCH_TOOL = "search"
DEFAULT_K = 5
MAX_K = 50
SEARCH_SCHEMA: Mapping[str, Any] = freeze(
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1},
            "k": {"type": "integer", "minimum": 1, "maximum": MAX_K},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
)

# The same tool over a collection with an applicability index.
APPLIES_SCHEMA: Mapping[str, Any] = freeze(
    {
        **SEARCH_SCHEMA,
        "properties": {
            **SEARCH_SCHEMA["properties"],
            APPLIES_ARG: {
                "type": "boolean",
                "description": "true: the query describes a person's situation; find the "
                "passages that apply to it",
            },
        },
    }
)


def search_arguments(call: ToolCall, source: str) -> tuple[str, int]:
    """(query, k) of a call to `source`'s search tool; ValueError (a safe message) otherwise."""
    if call.source != source or call.tool != SEARCH_TOOL:
        raise ValueError(f"unknown tool {call.source}/{call.tool}")
    args = call.arguments
    extra = set(args) - {"query", "k"}
    if extra:
        raise ValueError(f"unexpected argument(s): {', '.join(sorted(extra))}")
    query, k = args.get("query"), args.get("k", DEFAULT_K)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("'query' must be a non-empty string")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
        raise ValueError(f"'k' must be an integer in 1..{MAX_K}")
    return query, k


def search_spec(source: str, description: str, *, applies: bool = False) -> ToolSpec:
    """A source's search tool; `applies`: it also takes `APPLIES_ARG`."""
    return ToolSpec(
        source=source,
        name=SEARCH_TOOL,
        description=description,
        input_schema=APPLIES_SCHEMA if applies else SEARCH_SCHEMA,
        kind="search",
        query_arg="query",
        read_only=True,
        applies=applies,
    )


def error_result(call: ToolCall, error: str, elapsed_ms: int = 0) -> ToolResult:
    return ToolResult(call=call, items=(), is_error=True, error=error, elapsed_ms=elapsed_ms)


class Source(Protocol):
    """An information source.

    `max_concurrency` is how many `call`s the source serves at once without queueing inside
    (for HTTP-backed sources: its connection pool, less any connection the protocol holds
    open). The resolver bounds in-flight calls per source by it, so excess calls wait BEFORE
    their timeout starts instead of timing out while queued for a connection.
    """

    name: str
    max_concurrency: int

    def open(self) -> list[ToolSpec]:
        """Discover and classify tools; may raise SourceError."""
        ...

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        """Run one tool call; never raises for tool errors."""
        ...

    def close(self) -> None: ...
