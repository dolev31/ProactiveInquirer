"""Tool classification: search vs generic, and the read-only filter.

A **search** tool can be called with the Questioner's question alone, so the resolver calls it
directly; a **generic** tool needs arguments, which the ToolRouter proposes. Only read-only
tools are ever called: the service gathers information and must not change anything.

Schemas and annotations come from third-party servers. Nothing here may raise on them: a
schema that is not a valid JSON Schema object, or that `canon.freeze`/`render_structured`
refuse (non-string keys, sets, NaN, nesting past `canon.MAX_DEPTH`), yields a spec refused as
"malformed input_schema" (the router could not validate arguments against it anyway).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.validators import validator_for

from pinq_service.canon import freeze, render_structured
from pinq_service.models import McpToolPolicy
from pinq_service.schemas import schema_refusal
from pinq_service.sources.base import ToolSpec

# "text" is deliberately absent: translate(text) and summarize(text) echo their input, and
# calling them with the question would file the question itself as evidence.
QUERY_ARG_NAMES = frozenset({"query", "q", "question", "search", "search_query"})
MALFORMED_SCHEMA = "malformed input_schema"
_MAX_ALT_DEPTH = 8  # anyOf/oneOf nesting followed when deciding "is a string"


def _is_string(prop: Any, depth: int = 0) -> bool:
    """True for `{"type": "string"}`, `{"type": ["string", "null"]}` and an Optional[str]
    rendered as `anyOf`/`oneOf` (how pydantic, and so FastMCP, emits it)."""
    if depth > _MAX_ALT_DEPTH or not isinstance(prop, Mapping):
        return False
    t = prop.get("type")
    if t == "string" or (isinstance(t, (list, tuple)) and "string" in t):
        return True
    for key in ("anyOf", "oneOf"):
        alts = prop.get(key)
        if isinstance(alts, (list, tuple)) and any(_is_string(a, depth + 1) for a in alts):
            return True
    return False


def _required(schema: Mapping[str, Any]) -> list[str] | None:
    """The `required` list, or None when it is not a list of strings."""
    req = schema.get("required")
    if req is None:
        return []
    if not isinstance(req, (list, tuple)) or not all(isinstance(r, str) for r in req):
        return None
    return list(req)


def query_arg_of(schema: Any, override: str | None) -> str | None:
    """The argument that receives the question, or None if the tool is not a search tool.

    1. The caller's override, if it names a string property and no OTHER argument is required.
    2. Else the tool's ONLY required argument, if it is a string named like a query. A second
       required argument (`site`, `limit`) cannot be filled from a question alone, so such a
       tool is generic and goes through the router, which can fill both.
    3. Else None, including for any schema whose shape is not understood.
    """
    if not isinstance(schema, Mapping):
        return None
    props = schema.get("properties")
    if props is None:
        props = {}
    if not isinstance(props, Mapping):
        return None
    required = _required(schema)
    if required is None:
        return None
    if override is not None and _is_string(props.get(override)) and set(required) <= {override}:
        return override
    if len(required) == 1:
        (name,) = required
        if name in QUERY_ARG_NAMES and _is_string(props.get(name)):
            return name
    return None


def schema_problem(schema: Any) -> str:
    """ "" for a usable tool input schema, else why it is not.

    MALFORMED_SCHEMA for a schema that is not a valid JSON Schema object; else one of the
    `schemas` refusals ("schema pattern unsupported", "schema $ref not local", ...) for a
    schema that could not be evaluated within bounds."""
    if not isinstance(schema, Mapping) or schema.get("type", "object") != "object":
        return MALFORMED_SCHEMA
    try:
        # Exactly what ToolSpec (freeze) and the router (render_structured) will do with it:
        # string keys, no sets, finite numbers, JSON leaves, at most canon.MAX_DEPTH levels.
        # Run first, so the metaschema check below never walks an unbounded structure.
        freeze(schema)
        render_structured(schema)
    except (TypeError, ValueError):
        return MALFORMED_SCHEMA
    try:
        # The draft the schema declares ($schema), 2020-12 when it declares none or one
        # jsonschema does not know. Anything raised here means "unusable", whatever its type.
        validator_for(schema, default=Draft202012Validator).check_schema(schema)
    except Exception:
        return MALFORMED_SCHEMA
    # Linear-time regexes, local acyclic refs only (see pinq_service.schemas).
    return schema_refusal(schema)


def read_only_verdict(annotations: Mapping[str, Any] | None, *, trusted: bool) -> tuple[bool, str]:
    """(usable, refusal reason). Hints count only when they are literally True.

    - `destructiveHint is True`: refused, whatever else is said, trust included.
    - `readOnlyHint is True`: usable.
    - `readOnlyHint` absent (or None, how a dumped `ToolAnnotations` says absent): usable only if
      the caller trusts the tool. A caller may vouch for an unannotated tool; it may not overrule
      a server that declares `readOnlyHint: false`, nor one that sends a non-boolean.
    MCP SDK `ToolAnnotations` objects must be passed as a mapping (`model_dump()`).
    """
    ann = annotations if isinstance(annotations, Mapping) else {}
    if ann.get("destructiveHint") is True:
        return False, "destructive"
    hint = ann.get("readOnlyHint")
    if hint is True:
        return True, ""
    if hint is False:
        return False, "declared not read-only"
    if hint is None and trusted:
        return True, ""
    return False, "not marked read-only"


def spec_for(
    source: str,
    name: str,
    description: str | None,
    schema: Any,
    annotations: Mapping[str, Any] | None,
    policy: McpToolPolicy | None,
) -> ToolSpec:
    read_only, reason = read_only_verdict(
        annotations, trusted=policy.trust_read_only if policy else False
    )
    problem = schema_problem(schema)
    query_arg = None if problem else query_arg_of(schema, policy.query_arg if policy else None)
    return ToolSpec(
        source=source,
        name=name,
        description=description or "",
        # ToolSpec deep-freezes the schema; a malformed one is not kept (it may be too deep
        # to copy, and nothing may validate against it).
        input_schema={} if problem else schema,
        kind="search" if query_arg else "generic",
        query_arg=query_arg,
        read_only=read_only,
        # A refusal about what the tool DOES outranks one about how it is described.
        refused_reason=reason or problem,
    )
