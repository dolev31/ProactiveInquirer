"""Tool classification: which tools are searches, which are generic, which are refused.

Schemas and annotations come from third-party servers, so every function here must survive
garbage: a malformed schema yields a refused spec, never an exception.
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import pytest

from pinq_service.models import McpToolPolicy
from pinq_service.sources.base import ResultItem, ToolCall, ToolResult, ToolSpec
from pinq_service.sources.classify import query_arg_of, read_only_verdict, spec_for


def _schema(props: dict[str, str], required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {k: {"type": v} for k, v in props.items()},
        "required": required,
    }


# --------------------------------------------------------------------------- query_arg_of


@pytest.mark.parametrize("name", ["query", "q", "question", "search", "search_query"])
def test_a_single_required_string_with_a_query_name_is_the_query_arg(name: str) -> None:
    assert query_arg_of(_schema({name: "string"}, [name]), None) == name


def test_text_is_not_a_query_name() -> None:
    # translate(text), summarize(text) echo their input: calling them with the question as a
    # "search" would turn the question itself into evidence.
    assert query_arg_of(_schema({"text": "string"}, ["text"]), None) is None


def test_optional_properties_do_not_prevent_search() -> None:
    schema = _schema({"query": "string", "limit": "integer"}, ["query"])
    assert query_arg_of(schema, None) == "query"


def test_nullable_string_counts_as_string() -> None:
    schema = {
        "type": "object",
        "properties": {"q": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["q"],
    }
    assert query_arg_of(schema, None) == "q"


@pytest.mark.parametrize(
    "schema",
    [
        _schema({"city": "string"}, ["city"]),  # not a query name
        _schema({"query": "integer"}, ["query"]),  # not a string
        _schema({"query": "string"}, []),  # not required
        _schema({"query": "string", "q": "string"}, ["query", "q"]),  # ambiguous
        # A second required argument the resolver cannot fill from a question alone.
        _schema({"query": "string", "site": "string"}, ["query", "site"]),
        _schema({"query": "string", "limit": "integer"}, ["query", "limit"]),
        {"type": "object"},
        {},
    ],
)
def test_otherwise_no_query_arg(schema: dict) -> None:
    assert query_arg_of(schema, None) is None


def test_override_names_the_query_arg() -> None:
    schema = _schema({"term": "string", "site": "string"}, ["term"])
    assert query_arg_of(schema, "term") == "term"


def test_override_is_refused_when_another_argument_is_required() -> None:
    schema = _schema({"term": "string", "site": "string"}, ["term", "site"])
    assert query_arg_of(schema, "term") is None


@pytest.mark.parametrize("override", ["missing", "limit"])
def test_override_that_is_not_a_string_property_falls_back(override: str) -> None:
    schema = _schema({"query": "string", "limit": "integer"}, ["query"])
    assert query_arg_of(schema, override) == "query"
    assert query_arg_of(_schema({"limit": "integer"}, ["limit"]), override) is None


MALFORMED = [
    pytest.param(
        {"type": "object", "properties": {"q": {"type": "string"}}, "required": "q"},
        id="required-a-string",
    ),
    pytest.param(
        {"type": "object", "properties": {"q": {"type": "string"}}, "required": [1]},
        id="required-not-str",
    ),
    pytest.param(
        {"type": "object", "properties": {"q": {"type": "string"}}, "required": {"q": True}},
        id="required-a-mapping",
    ),
    pytest.param(
        {"type": "object", "properties": ["q"], "required": ["q"]}, id="properties-a-list"
    ),
    pytest.param(
        {"type": "object", "properties": "q", "required": ["q"]}, id="properties-a-string"
    ),
    pytest.param(
        {"type": "object", "properties": {"q": {"anyOf": 7}}, "required": ["q"]}, id="anyOf-an-int"
    ),
    pytest.param(
        {"type": "object", "properties": {"q": {"oneOf": {"type": "string"}}}, "required": ["q"]},
        id="oneOf-a-mapping",
    ),
    pytest.param(
        {"type": "object", "properties": {"q": "string"}, "required": ["q"]},
        id="property-not-a-schema",
    ),
    pytest.param({"type": "array", "items": {"type": "string"}}, id="not-an-object-schema"),
    pytest.param(["not", "a", "schema"], id="a-list"),
    pytest.param("schema", id="a-string"),
    pytest.param(None, id="none"),
    pytest.param({"type": "object", "$schema": 5}, id="schema-uri-not-a-string"),
    # Tuple-form items is invalid in 2020-12, the default when $schema is absent.
    pytest.param(
        {"type": "object", "properties": {"p": {"type": "array", "items": [{"type": "string"}]}}},
        id="tuple-items-without-draft-07",
    ),
]


@pytest.mark.parametrize("schema", MALFORMED)
def test_query_arg_of_never_raises_on_a_malformed_schema(schema) -> None:
    assert query_arg_of(schema, None) is None
    assert query_arg_of(schema, "q") is None


def test_deeply_nested_anyof_does_not_raise() -> None:
    prop: dict = {"type": "string"}
    for _ in range(5000):
        prop = {"anyOf": [prop]}
    schema = {"type": "object", "properties": {"q": prop}, "required": ["q"]}
    assert query_arg_of(schema, None) is None


# --------------------------------------------------------------------------- read_only_verdict


@pytest.mark.parametrize(
    "annotations,trusted,expected",
    [
        ({"readOnlyHint": True}, False, (True, "")),
        ({"readOnlyHint": True}, True, (True, "")),
        (None, True, (True, "")),
        ({}, True, (True, "")),
        ({"readOnlyHint": None}, True, (True, "")),  # how a dumped ToolAnnotations says "absent"
        (None, False, (False, "not marked read-only")),
        ({}, False, (False, "not marked read-only")),
        ({"readOnlyHint": False}, False, (False, "declared not read-only")),
        # The caller may vouch for an UNANNOTATED tool, never overrule a server that says no.
        ({"readOnlyHint": False}, True, (False, "declared not read-only")),
        ({"openWorldHint": True}, False, (False, "not marked read-only")),
        # A truthy non-True value is not a declaration, and trust does not paper over it.
        ({"readOnlyHint": "yes"}, False, (False, "not marked read-only")),
        ({"readOnlyHint": "yes"}, True, (False, "not marked read-only")),
        ({"destructiveHint": True}, False, (False, "destructive")),
        # Destructive is refused even when the caller vouches for it, and even when the
        # server contradicts itself by also claiming read-only.
        ({"destructiveHint": True}, True, (False, "destructive")),
        ({"destructiveHint": True, "readOnlyHint": True}, True, (False, "destructive")),
        ({"destructiveHint": False}, False, (False, "not marked read-only")),
    ],
)
def test_read_only_verdict(annotations: dict | None, trusted: bool, expected: tuple) -> None:
    assert read_only_verdict(annotations, trusted=trusted) == expected


# --------------------------------------------------------------------------- spec_for

SEARCH = _schema({"query": "string"}, ["query"])
WEATHER = _schema({"city": "string"}, ["city"])


def test_spec_for_read_only_search_tool() -> None:
    spec = spec_for("mcp:docs", "search", "Find docs", SEARCH, {"readOnlyHint": True}, None)
    assert spec == ToolSpec(
        source="mcp:docs",
        name="search",
        description="Find docs",
        input_schema=SEARCH,
        kind="search",
        query_arg="query",
        read_only=True,
        refused_reason="",
    )
    assert spec.usable


def test_spec_for_generic_tool() -> None:
    spec = spec_for("mcp:w", "get_weather", "Weather", WEATHER, {"readOnlyHint": True}, None)
    assert (spec.kind, spec.query_arg, spec.read_only, spec.refused_reason) == (
        "generic",
        None,
        True,
        "",
    )


def test_spec_for_unmarked_tool_is_refused_unless_trusted() -> None:
    refused = spec_for("mcp:w", "unmarked", "", WEATHER, None, None)
    assert (refused.read_only, refused.refused_reason) == (False, "not marked read-only")
    trusted = spec_for(
        "mcp:w", "unmarked", "", WEATHER, None, McpToolPolicy(name="unmarked", trust_read_only=True)
    )
    assert (trusted.read_only, trusted.refused_reason) == (True, "")


def test_spec_for_trusted_destructive_tool_is_refused() -> None:
    policy = McpToolPolicy(name="delete_doc", trust_read_only=True)
    spec = spec_for("mcp:w", "delete_doc", "", WEATHER, {"destructiveHint": True}, policy)
    assert (spec.read_only, spec.refused_reason) == (False, "destructive")


def test_spec_for_policy_query_arg_makes_a_search_tool() -> None:
    policy = McpToolPolicy(name="get_weather", query_arg="city")
    spec = spec_for("mcp:w", "get_weather", "", WEATHER, {"readOnlyHint": True}, policy)
    assert (spec.kind, spec.query_arg) == ("search", "city")


@pytest.mark.parametrize("schema", MALFORMED)
def test_spec_for_refuses_a_malformed_schema(schema) -> None:
    spec = spec_for("mcp:w", "odd", None, schema, {"readOnlyHint": True}, None)
    assert spec.refused_reason == "malformed input_schema"
    assert not spec.usable
    assert (spec.kind, spec.query_arg) == ("generic", None)


def test_spec_for_keeps_the_stronger_refusal_on_a_malformed_destructive_tool() -> None:
    spec = spec_for("mcp:w", "odd", "", {"required": "q"}, {"destructiveHint": True}, None)
    assert spec.refused_reason == "destructive"


def test_spec_for_tolerates_non_mapping_annotations() -> None:
    spec = spec_for("mcp:w", "t", "", WEATHER, ["readOnlyHint"], None)  # type: ignore[arg-type]
    assert spec.refused_reason == "not marked read-only"


def test_spec_for_does_not_alias_the_callers_schema() -> None:
    schema = _schema({"query": "string"}, ["query"])
    spec = spec_for("s", "t", "", schema, {"readOnlyHint": True}, None)
    schema["required"].append("extra")
    schema["properties"]["query"]["type"] = "integer"
    assert spec.input_schema["required"] == ("query",)
    assert spec.input_schema["properties"]["query"]["type"] == "string"


# --------------------------------------------------------------------------- base types


def test_tool_spec_query_arg_iff_search() -> None:
    with pytest.raises(ValueError, match="query_arg"):
        ToolSpec("s", "t", "", {}, kind="search", query_arg=None, read_only=True)
    with pytest.raises(ValueError, match="query_arg"):
        ToolSpec("s", "t", "", {}, kind="generic", query_arg="q", read_only=True)


def test_a_tool_that_is_not_read_only_must_be_refused() -> None:
    # Otherwise a write-capable tool would be indistinguishable from a usable one.
    with pytest.raises(ValueError, match="refused_reason"):
        ToolSpec("s", "t", "", {}, kind="generic", query_arg=None, read_only=False)


def test_usable_means_not_refused() -> None:
    ok = ToolSpec("s", "t", "", {}, kind="generic", query_arg=None, read_only=True)
    bad = ToolSpec("s", "t", "", {}, "generic", None, read_only=True, refused_reason="bad schema")
    assert ok.usable and not bad.usable


def test_tool_spec_schema_is_deep_frozen() -> None:
    schema = {"type": "object", "properties": {"q": {"enum": ["a", "b"]}}, "required": ["q"]}
    spec = ToolSpec("s", "t", "", schema, kind="generic", query_arg=None, read_only=True)
    schema["properties"]["q"]["enum"].append("c")
    assert spec.input_schema["properties"]["q"]["enum"] == ("a", "b")
    assert isinstance(spec.input_schema, MappingProxyType)
    assert isinstance(spec.input_schema["properties"]["q"], MappingProxyType)
    with pytest.raises(TypeError):
        spec.input_schema["type"] = "array"  # type: ignore[index]
    hash(spec)  # usable as a dict key


def test_tool_call_arguments_are_deep_frozen() -> None:
    args = {"filters": {"tags": ["x"]}, "k": 3}
    call = ToolCall(source="s", tool="t", arguments=args)
    args["filters"]["tags"].append("y")
    args["k"] = 4
    assert call.arguments["filters"]["tags"] == ("x",)
    assert call.arguments["k"] == 3
    with pytest.raises(TypeError):
        call.arguments["k"] = 5  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        call.tool = "other"  # type: ignore[misc]


def test_tool_call_identity_is_its_canonical_key() -> None:
    a = ToolCall(source="s", tool="t", arguments={"q": "x", "k": 3})
    b = ToolCall(source="s", tool="t", arguments=MappingProxyType({"k": 3, "q": "x"}))
    assert a.key == ("s", "t", '{"k":3,"q":"x"}')
    assert a == b and hash(a) == hash(b)
    assert len({a, b}) == 1
    assert a != ToolCall(source="s", tool="t", arguments={"q": "x", "k": 4})
    assert a != ToolCall(source="s2", tool="t", arguments={"q": "x", "k": 3})


@pytest.mark.parametrize("bad", [{"x": float("nan")}, {"x": object()}, {"x": {1, 2}}])
def test_tool_call_arguments_must_be_json(bad: dict) -> None:
    with pytest.raises(ValueError, match="JSON"):
        ToolCall(source="s", tool="t", arguments=bad)


def test_base_types_are_frozen() -> None:
    call = ToolCall(source="s", tool="t", arguments={"q": "x"})
    result = ToolResult(call=call, items=[ResultItem(text="hello")])  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.is_error = True  # type: ignore[misc]
    assert result.items == (ResultItem(text="hello", doc_id=None, title="", uri=None),)
    assert (result.is_error, result.error, result.elapsed_ms) == (False, "", 0)
    hash(result)


def test_spec_for_survives_a_pathologically_deep_schema() -> None:
    prop: dict = {"type": "string"}
    for _ in range(5000):
        prop = {"anyOf": [prop]}
    schema = {"type": "object", "properties": {"q": prop}, "required": ["q"]}
    spec = spec_for("mcp:w", "deep", "", schema, {"readOnlyHint": True}, None)
    assert spec.refused_reason == "malformed input_schema"


def test_a_valid_draft_07_schema_is_usable() -> None:
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "pair": {"type": "array", "items": [{"type": "string"}, {"type": "integer"}]},
        },
        "required": ["query"],
    }
    spec = spec_for("mcp:w", "s", "", schema, {"readOnlyHint": True}, None)
    assert spec.usable and (spec.kind, spec.query_arg) == ("search", "query")


def test_a_valid_2020_12_schema_is_usable() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {"pair": {"type": "array", "prefixItems": [{"type": "string"}]}},
    }
    assert spec_for("mcp:w", "g", "", schema, {"readOnlyHint": True}, None).usable


def _schema_with_levels(levels: int) -> dict:
    """A valid schema whose deepest container ({}) sits at container level `levels`."""
    chain: dict = {}  # levels 1 and 2 are the schema and "properties"; chain starts at 3
    for _ in range(levels - 3):
        chain = {"not": chain}
    return {"type": "object", "properties": {"p": chain}}


def _levels(obj, d: int = 1) -> int:
    kids = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, list) else ()
    return max([d] + [_levels(k, d + 1) for k in kids if isinstance(k, (dict, list))])


@pytest.mark.parametrize("levels", [63, 64, 65, 66])
def test_schema_depth_boundary_matches_freeze(levels: int) -> None:
    from pinq_service.canon import MAX_DEPTH

    schema = _schema_with_levels(levels)
    assert _levels(schema) == levels
    spec = spec_for("mcp:w", "deep", "", schema, {"readOnlyHint": True}, None)  # never raises
    if levels <= MAX_DEPTH:
        assert spec.usable, spec.refused_reason
    else:
        assert spec.refused_reason == "malformed input_schema"


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": "object", "properties": {1: {"type": "string"}}}, id="int-key"),
        pytest.param({"type": "object", "enum": [{1, 2}]}, id="set-leaf"),
        pytest.param({"type": "object", "properties": {"p": {"maximum": float("nan")}}}, id="nan"),
        pytest.param({"type": "object", "default": object()}, id="object-leaf"),
    ],
)
def test_schemas_without_a_json_spelling_are_refused_not_raised(schema: dict) -> None:
    spec = spec_for("mcp:w", "odd", "", schema, {"readOnlyHint": True}, None)
    assert spec.refused_reason == "malformed input_schema"


# --------------------------------------------------------------------------- unsafe schemas


@pytest.mark.parametrize(
    ("schema", "reason"),
    [
        (
            {"type": "object", "properties": {"q": {"type": "string", "pattern": r"(a)\1"}}},
            "schema pattern unsupported",
        ),
        (
            {"type": "object", "properties": {"q": {"$ref": "https://remote.test/x"}}},
            "schema $ref not local",
        ),
        (
            {
                "type": "object",
                "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},
                "properties": {"q": {"$ref": "#/$defs/a"}},
            },
            "schema $ref cycle",
        ),
    ],
)
def test_unsafe_schemas_are_refused_with_their_reason(schema: dict, reason: str) -> None:
    spec = spec_for("mcp:x", "t", "", schema, {"readOnlyHint": True}, None)
    assert spec.refused_reason == reason and not spec.usable
    assert dict(spec.input_schema) == {}


def test_a_redos_pattern_is_usable_because_it_runs_on_re2() -> None:
    schema = {"type": "object", "properties": {"q": {"type": "string", "pattern": "^(a|aa)+$"}}}
    assert spec_for("mcp:x", "t", "", schema, {"readOnlyHint": True}, None).usable
