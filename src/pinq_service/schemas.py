"""Bounded evaluation of third-party JSON Schemas (tool input schemas).

A tool's input schema is written by a server the caller named, and the router validates
model-written arguments against it on a worker thread. Plain jsonschema cannot be trusted with
that: a `pattern` such as `^(a|aa)+$` backtracks exponentially in Python `re`, a DAG of
`allOf`/`$ref` doubles the work at every level, and the default registry fetches remote `$ref`
URIs. Everything here is deterministic (no wall clock):

- **Linear regexes, and no Python `re` at all.** `pattern`, `patternProperties` and the
  pattern matching inside `additionalProperties` and `unevaluatedProperties` (2020-12 and the
  2019-09 variant, whose evaluated-keys search is reimplemented here) run on re2 (linear time).
  No keyword implementation of the hardened validator reaches Python `re`, whatever the
  classify-time scan misses (a test forbids `re` during validation). A schema whose patterns
  re2 cannot compile (backreferences, lookaround) is refused: "schema pattern unsupported".
  `unevaluatedProperties` next to `patternProperties` is still refused at classify time, as a
  first line.
- **An evaluation budget.** Every keyword evaluation, and every step of the evaluated-keys
  search behind `unevaluatedProperties`, is counted; past `MAX_EVALUATIONS` in one validation,
  `SchemaBudgetExceeded` is raised (the router treats the call as invalid).
- **Bounded regex memory.** Each pattern is compiled with re2 `max_mem` = 1 MiB (re2's own
  default is 8 MiB); a pattern needing more is refused like an uncompilable one. Compiled
  patterns are cached, at most 512 of them: at most about 512 MiB of compiled programs in the
  worst case, typically a few KiB each.
- **Local, acyclic references only.** A `$ref` must be `#` or a JSON pointer `#/...` that
  resolves inside the schema; the graph of references (an edge from each referenced subschema
  to every target referenced inside it) must be acyclic. That refuses recursive schemas
  (trees) as well as reference loops: strict, and a recursive tool input is rare.
  `$dynamicRef`/`$recursiveRef` and a nested `$id` (which re-bases relative references) are
  refused, and so is a `$ref` whose target lies inside `enum`/`const`/`default`/`examples` in
  keyword position: the scan skipped it as data, so it must never be evaluated as a schema.
  Validation uses a registry holding only the metaschemas, so nothing is ever fetched.

The jsonschema internals the hardened validator uses (`validator._resolver`,
`evolve(_resolver=...)`, `cls.VALIDATORS`, the 2019-09 `unevaluatedProperties` in
`jsonschema._legacy_keywords`) are checked at import (`check_jsonschema_internals`), and the
service extra pins jsonschema to `<4.27`.

`schema_refusal` is the classify-time check (`classify.schema_problem` calls it);
`validation_errors` re-checks it, so a spec built without classify is still safe.
Values under the data keywords `enum`, `const`, `default` and `examples` (in keyword
position) are data, not schema, and are not inspected; under a name -> schema map such as
`properties` the same words are property names and their schemas are inspected.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from itertools import islice
from typing import Any
from urllib.parse import unquote

import jsonschema_specifications
import re2
from jsonschema import Draft202012Validator, ValidationError, validators
from jsonschema.validators import validator_for

MAX_EVALUATIONS = 10_000
MAX_REFS = 1_000
MAX_PATTERN_MEMORY = 1 << 20  # re2 max_mem per compiled pattern
MAX_CACHED_PATTERNS = 512

PATTERN_UNSUPPORTED = "schema pattern unsupported"
REF_NOT_LOCAL = "schema $ref not local"
REF_UNRESOLVABLE = "schema $ref unresolvable"
REF_CYCLE = "schema $ref cycle"
REF_INTO_DATA = "schema $ref into data"
REF_TOO_MANY = "schema has too many $refs"
DYNAMIC_REF = "schema $dynamicRef unsupported"
NESTED_ID = "schema $id not supported"
UNEVALUATED_WITH_PATTERNS = "schema unevaluatedProperties with patternProperties"

_DATA_KEYWORDS = frozenset({"enum", "const", "default", "examples"})
# Keywords whose value maps NAMES to schemas (or, for `dependencies`, to name lists).
_NAME_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
)
_RE2_OPTIONS = re2.Options()
_RE2_OPTIONS.log_errors = False  # a refused pattern is an expected outcome, not a log line
_RE2_OPTIONS.max_mem = MAX_PATTERN_MEMORY


class SchemaUnsafe(ValueError):
    """The schema may not be evaluated (see module docstring); the message is the reason."""


class SchemaBudgetExceeded(RuntimeError):
    """One validation used more than its keyword-evaluation budget."""


@functools.lru_cache(maxsize=MAX_CACHED_PATTERNS)
def compile_pattern(pattern: str) -> Any:
    """A compiled re2 regex; raises `re2.error` for what re2 cannot compile within
    `MAX_PATTERN_MEMORY`."""
    return re2.compile(pattern, options=_RE2_OPTIONS)


# --------------------------------------------------------------------------- static checks


Path = tuple[str | int, ...]


def _scan(schema: Any) -> tuple[list[str], list[tuple[Path, str]], str]:
    """(patterns, (location, $ref) pairs, first structural refusal or "").

    Walks the schema by POSITION. At a keyword position (a schema object) keys are keywords:
    the data keywords are skipped, everything else is inspected. Directly under a name ->
    schema map (`properties`, `$defs`, ...) keys are NAMES, so a property called "default"
    is a schema like any other, never skipped.
    """
    patterns: list[str] = []
    refs: list[tuple[Path, str]] = []
    refusal = ""
    has_unevaluated = has_pattern_props = False
    stack: list[tuple[Any, Path, bool]] = [(schema, (), False)]  # (node, path, is_name_map)
    while stack:
        node, path, is_name_map = stack.pop()
        if isinstance(node, Mapping) and is_name_map:
            stack.extend((v, (*path, k), False) for k, v in node.items())
        elif isinstance(node, Mapping):
            for key, value in node.items():
                if key in _DATA_KEYWORDS:
                    continue
                if key == "pattern" and isinstance(value, str):
                    patterns.append(value)
                elif key == "patternProperties" and isinstance(value, Mapping):
                    has_pattern_props = True
                    patterns.extend(k for k in value if isinstance(k, str))
                elif key == "$ref" and isinstance(value, str):
                    refs.append((path, value))
                elif key in ("$dynamicRef", "$recursiveRef"):
                    refusal = refusal or DYNAMIC_REF
                elif key in ("$id", "id") and isinstance(value, str) and path:
                    refusal = refusal or NESTED_ID
                elif key == "unevaluatedProperties":
                    has_unevaluated = True
                stack.append((value, (*path, key), key in _NAME_MAPS))
        elif isinstance(node, (list, tuple)):
            stack.extend((v, (*path, i), False) for i, v in enumerate(node))
    if has_unevaluated and has_pattern_props:
        refusal = refusal or UNEVALUATED_WITH_PATTERNS
    return patterns, refs, refusal


def _pointer(schema: Any, ref: str) -> Path | None:
    """The location `ref` (`#` or `#/...`) names inside `schema`, or None if it names none."""
    path: list[str | int] = []
    node = schema
    fragment = unquote(ref[1:])
    tokens = fragment.split("/")[1:] if fragment else []
    for raw in tokens:
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping) and token in node:
            node = node[token]
            path.append(token)
        elif isinstance(node, (list, tuple)) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
            path.append(int(token))
        else:
            return None
    return tuple(path)


def _into_data(path: Path) -> bool:
    """Does `path` pass through a data keyword at a keyword position?"""
    name_position = False
    for component in path:
        if isinstance(component, int):  # an element of a list of schemas (allOf, items, ...)
            name_position = False
        elif name_position:  # a property / definition NAME
            name_position = False
        elif component in _DATA_KEYWORDS:
            return True
        else:
            name_position = component in _NAME_MAPS
    return False


def _has_cycle(targets: set[Path], edges: Callable[[Path], set[Path]]) -> bool:
    WHITE, GREY, BLACK = 0, 1, 2
    color = dict.fromkeys(targets, WHITE)
    for start in targets:
        if color[start] != WHITE:
            continue
        color[start] = GREY
        stack: list[tuple[Path, Iterator[Path]]] = [(start, iter(edges(start)))]
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                color[node] = BLACK
                stack.pop()
            elif color[nxt] == GREY:
                return True
            elif color[nxt] == WHITE:
                color[nxt] = GREY
                stack.append((nxt, iter(edges(nxt))))
    return False


def schema_refusal(schema: Any) -> str:
    """ "" if the schema may be evaluated, else the reason it may not (see module docstring).

    Assumes a JSON-shaped schema (`classify.schema_problem` checks that first)."""
    patterns, refs, refusal = _scan(schema)
    if refusal:
        return refusal
    for pattern in patterns:
        try:
            compile_pattern(pattern)
        except re2.error:
            return PATTERN_UNSUPPORTED
    if len(refs) > MAX_REFS:
        return REF_TOO_MANY
    located: list[tuple[Path, Path]] = []
    for where, ref in refs:
        if not (ref == "#" or ref.startswith("#/")):
            return REF_NOT_LOCAL
        target = _pointer(schema, ref)
        if target is None:
            return REF_UNRESOLVABLE
        if _into_data(target):
            return REF_INTO_DATA
        located.append((where, target))
    targets = {t for _, t in located}

    @functools.cache
    def edges(target: Path) -> set[Path]:
        n = len(target)
        return {t for where, t in located if where[:n] == target}

    return REF_CYCLE if _has_cycle(targets, edges) else ""


# --------------------------------------------------------------------------- validation

_BUDGET: ContextVar[list[int] | None] = ContextVar("schema_evaluations", default=None)


def _tick() -> None:
    budget = _BUDGET.get()
    if budget is not None:
        budget[0] += 1
        if budget[0] > budget[1]:
            raise SchemaBudgetExceeded(f"more than {budget[1]} schema evaluations")


def _counted(fn: Callable[..., Any]) -> Callable[..., Any]:
    def inner(validator: Any, value: Any, instance: Any, schema: Any) -> Any:
        _tick()
        return fn(validator, value, instance, schema)

    return inner


def _pattern(validator: Any, patrn: str, instance: Any, schema: Any) -> Iterator[ValidationError]:
    if validator.is_type(instance, "string") and not compile_pattern(patrn).search(instance):
        yield ValidationError(f"{instance!r} does not match {patrn!r}")


def _pattern_properties(
    validator: Any, pattern_properties: Mapping[str, Any], instance: Any, schema: Any
) -> Iterator[ValidationError]:
    if not validator.is_type(instance, "object"):
        return
    for pattern, subschema in pattern_properties.items():
        regex = compile_pattern(pattern)
        for key, value in instance.items():
            if regex.search(key):
                yield from validator.descend(value, subschema, path=key, schema_path=pattern)


def _additional(instance: Mapping[str, Any], schema: Mapping[str, Any]) -> Iterator[str]:
    """jsonschema's `find_additional_properties`, matching patterns with re2."""
    properties = schema.get("properties", {})
    regexes = [compile_pattern(p) for p in schema.get("patternProperties", {})]
    for key in instance:
        if key not in properties and not any(r.search(key) for r in regexes):
            yield key


def _additional_properties(
    validator: Any, ap: Any, instance: Any, schema: Any
) -> Iterator[ValidationError]:
    """jsonschema's `additionalProperties` (same messages), with re2 pattern matching."""
    if not validator.is_type(instance, "object"):
        return
    extras = set(_additional(instance, schema))
    if validator.is_type(ap, "object"):
        for extra in extras:
            yield from validator.descend(instance[extra], ap, path=extra)
    elif not ap and extras:
        if "patternProperties" in schema:
            verb = "does" if len(extras) == 1 else "do"
            joined = ", ".join(repr(each) for each in sorted(extras))
            patterns = ", ".join(repr(each) for each in sorted(schema["patternProperties"]))
            yield ValidationError(f"{joined} {verb} not match any of the regexes: {patterns}")
        else:
            ordered = sorted(extras, key=str)
            verb = "was" if len(ordered) == 1 else "were"
            listed = ", ".join(repr(extra) for extra in ordered)
            yield ValidationError(
                f"Additional properties are not allowed ({listed} {verb} unexpected)"
            )


def _is_valid(errors: Iterator[ValidationError]) -> bool:
    return next(errors, None) is None


def _evaluated_keys(
    validator: Any, instance: Mapping[str, Any], schema: Any, legacy: bool
) -> set[str]:
    """jsonschema's `find_evaluated_property_keys_by_schema` (2020-12, or the 2019-09 variant
    when `legacy`), with re2 for patternProperties and every step on the budget."""
    _tick()
    if validator.is_type(schema, "boolean"):
        return set()
    if "$dynamicRef" in schema or "$recursiveRef" in schema:
        raise SchemaUnsafe(DYNAMIC_REF)
    keys: set[str] = set()
    ref = schema.get("$ref")
    if ref is not None:
        resolved = validator._resolver.lookup(ref)
        keys |= _evaluated_keys(
            validator.evolve(schema=resolved.contents, _resolver=resolved.resolver),
            instance,
            resolved.contents,
            legacy,
        )
    if legacy:
        for keyword in ("properties", "additionalProperties", "unevaluatedProperties"):
            value = schema.get(keyword)
            if value is True:
                keys |= set(instance)
            elif validator.is_type(value, "object"):
                keys |= {p for p in value if p in instance}
    else:
        properties = schema.get("properties")
        if validator.is_type(properties, "object"):
            keys |= properties.keys() & instance.keys()
        for keyword in ("additionalProperties", "unevaluatedProperties"):
            sub = schema.get(keyword)
            if sub is not None:
                keys |= {k for k, v in instance.items() if _is_valid(validator.descend(v, sub))}
    if "patternProperties" in schema:
        regexes = [compile_pattern(p) for p in schema["patternProperties"]]
        keys |= {p for p in instance if any(r.search(p) for r in regexes)}
    for prop, sub in schema.get("dependentSchemas", {}).items():
        if prop in instance:
            keys |= _evaluated_keys(validator, instance, sub, legacy)
    for keyword in ("allOf", "oneOf", "anyOf"):
        for sub in schema.get(keyword, []):
            if _is_valid(validator.descend(instance, sub)):
                keys |= _evaluated_keys(validator, instance, sub, legacy)
    if "if" in schema:
        if validator.evolve(schema=schema["if"]).is_valid(instance):
            keys |= _evaluated_keys(validator, instance, schema["if"], legacy)
            if "then" in schema:
                keys |= _evaluated_keys(validator, instance, schema["then"], legacy)
        elif "else" in schema:
            keys |= _evaluated_keys(validator, instance, schema["else"], legacy)
    return keys


def _unevaluated_properties(legacy: bool) -> Callable[..., Iterator[ValidationError]]:
    """jsonschema's `unevaluatedProperties` (same messages) over `_evaluated_keys`."""

    def keyword(validator: Any, up: Any, instance: Any, schema: Any) -> Iterator[ValidationError]:
        if not validator.is_type(instance, "object"):
            return
        evaluated = _evaluated_keys(validator, instance, schema, legacy)
        bad = [
            p
            for p in instance
            if p not in evaluated
            and not _is_valid(validator.descend(instance[p], up, path=p, schema_path=p))
        ]
        if not bad:
            return
        if up is False:
            extras = sorted(bad, key=str)
            verb = "was" if len(extras) == 1 else "were"
            listed = ", ".join(repr(e) for e in extras)
            yield ValidationError(
                f"Unevaluated properties are not allowed ({listed} {verb} unexpected)"
            )
        else:
            verb = "was" if len(bad) == 1 else "were"
            listed = ", ".join(repr(e) for e in bad)
            yield ValidationError(
                "Unevaluated properties are not valid under the given schema "
                f"({listed} {verb} unevaluated and invalid)"
            )

    return keyword


_REPLACED = {
    "pattern": _pattern,
    "patternProperties": _pattern_properties,
    "additionalProperties": _additional_properties,
}


@functools.cache
def _hardened(cls: type) -> type:
    keywords = {k: _REPLACED.get(k, fn) for k, fn in cls.VALIDATORS.items()}
    if "unevaluatedProperties" in keywords:
        legacy = cls.VALIDATORS["unevaluatedProperties"].__module__.endswith("_legacy_keywords")
        keywords["unevaluatedProperties"] = _unevaluated_properties(legacy)
    return validators.extend(cls, {k: _counted(fn) for k, fn in keywords.items()})


def validation_errors(
    schema: Mapping[str, Any],
    instance: Any,
    *,
    limit: int = 3,
    max_evaluations: int = MAX_EVALUATIONS,
) -> list[ValidationError]:
    """At most `limit` errors of `instance` against `schema`, ordered by instance path.

    Raises `SchemaUnsafe` for a schema `schema_refusal` refuses and `SchemaBudgetExceeded`
    past the budget. The draft is the one the schema declares (2020-12 by default).
    """
    reason = schema_refusal(schema)
    if reason:
        raise SchemaUnsafe(reason)
    cls = _hardened(validator_for(schema, default=Draft202012Validator))
    validator = cls(schema, registry=jsonschema_specifications.REGISTRY)
    token = _BUDGET.set([0, max_evaluations])
    try:
        errors = list(islice(validator.iter_errors(instance), limit))
    finally:
        _BUDGET.reset(token)
    return sorted(errors, key=lambda e: [str(p) for p in e.absolute_path])


def check_jsonschema_internals() -> None:
    """Raise RuntimeError unless the jsonschema internals used above still exist."""
    from jsonschema import Draft201909Validator

    problems: list[str] = []
    try:
        validator = Draft202012Validator({}, registry=jsonschema_specifications.REGISTRY)
        resolver = validator._resolver
        evolved = validator.evolve(schema={}, _resolver=resolver)
        if getattr(evolved, "_resolver", None) is not resolver or not callable(resolver.lookup):
            problems.append("validator.evolve(_resolver=...) / _resolver.lookup")
    except Exception as e:
        problems.append(f"validator._resolver / evolve ({type(e).__name__})")
    for cls in (Draft202012Validator, Draft201909Validator):
        if not isinstance(getattr(cls, "VALIDATORS", None), Mapping):
            problems.append(f"{cls.__name__}.VALIDATORS")
    legacy = Draft201909Validator.VALIDATORS.get("unevaluatedProperties")
    if legacy is None or not getattr(legacy, "__module__", "").endswith("_legacy_keywords"):
        problems.append("the 2019-09 unevaluatedProperties in jsonschema._legacy_keywords")
    if problems:
        raise RuntimeError(
            "jsonschema internals that pinq_service.schemas relies on changed: "
            + "; ".join(problems)
            + ". Refusing to evaluate third-party schemas with an unchecked validator."
        )


check_jsonschema_internals()
