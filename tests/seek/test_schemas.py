"""Hardened evaluation of third-party JSON Schemas.

A tool's input schema comes from a server the caller named. Evaluating it must be bounded:
regexes run in linear time (re2), every validation has a deterministic keyword-evaluation
budget, and only local, acyclic `$ref`s are accepted.
"""

from __future__ import annotations

import re
import time
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from tests.seek._cpu import cpu_time

from pinq_service import schemas
from pinq_service.schemas import SchemaBudgetExceeded, SchemaUnsafe, schema_refusal

REDOS = "^(a|aa)+$"
EVIL = "a" * 40 + "b"


def _obj(props: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"type": "object", "properties": props, **extra}


# --------------------------------------------------------------------------- linear regexes


def test_a_redos_pattern_validates_in_linear_time() -> None:
    schema = _obj({"q": {"type": "string", "pattern": REDOS}})
    assert schema_refusal(schema) == ""
    schemas.validation_errors(schema, {"q": "aa"})  # warm-up: one-time compile, not matching
    with cpu_time() as cpu:
        errors = schemas.validation_errors(schema, {"q": EVIL})
    assert cpu.seconds < 0.05
    assert len(errors) == 1 and "does not match" in errors[0].message


def test_pattern_properties_use_re2() -> None:
    schema = {"type": "object", "patternProperties": {REDOS: {"type": "integer"}}}
    schemas.validation_errors(schema, {"aa": 1})  # warm-up
    with cpu_time() as cpu:
        assert schemas.validation_errors(schema, {EVIL: "x", "aa": "y"}) != []
    assert cpu.seconds < 0.05


def test_additional_properties_match_pattern_properties_with_re2() -> None:
    schema = {
        "type": "object",
        "patternProperties": {REDOS: {}},
        "additionalProperties": False,
    }
    schemas.validation_errors(schema, {"aaaa": 1})  # warm-up
    with cpu_time() as cpu:
        errors = schemas.validation_errors(schema, {EVIL: 1})
    assert cpu.seconds < 0.05
    assert len(errors) == 1 and "regexes" in errors[0].message
    assert schemas.validation_errors(schema, {"aaaa": 1}) == []


@pytest.mark.parametrize("pattern", [r"(a)\1", r"(?=x)y", r"(?<!x)y", "(unclosed"])
def test_a_pattern_re2_cannot_compile_is_refused(pattern: str) -> None:
    assert schema_refusal(_obj({"q": {"type": "string", "pattern": pattern}})) == (
        "schema pattern unsupported"
    )
    assert schema_refusal({"type": "object", "patternProperties": {pattern: {}}}) == (
        "schema pattern unsupported"
    )


def test_unevaluated_properties_with_pattern_properties_is_refused() -> None:
    # jsonschema evaluates that combination with Python `re`, outside any keyword hook.
    schema = {
        "type": "object",
        "patternProperties": {"^x": {}},
        "unevaluatedProperties": False,
    }
    assert schema_refusal(schema) == "schema unevaluatedProperties with patternProperties"


def test_data_keywords_are_not_read_as_schema() -> None:
    schema = _obj(
        {"q": {"type": "string", "default": {"pattern": r"(a)\1", "$ref": "http://x/"}}},
        examples=[{"$ref": "https://remote/"}],
    )
    assert schema_refusal(schema) == ""


# --------------------------------------------------------------------------- $ref rules


@pytest.mark.parametrize(
    ("ref", "reason"),
    [
        ("https://remote.test/s.json", "schema $ref not local"),
        ("other.json#/a", "schema $ref not local"),
        ("#anchor", "schema $ref not local"),
        ("#/$defs/missing", "schema $ref unresolvable"),
        ("#/properties/q/items/5", "schema $ref unresolvable"),
    ],
)
def test_ref_rules(ref: str, reason: str) -> None:
    schema = _obj({"q": {"$ref": ref}}, **{"$defs": {"a": {"type": "string"}}})
    assert schema_refusal(schema) == reason


def test_local_refs_with_escapes_resolve() -> None:
    schema = _obj(
        {"q": {"$ref": "#/$defs/a~1b"}, "r": {"$ref": "#/$defs/c%20d"}},
        **{"$defs": {"a/b": {"type": "string"}, "c d": {"type": "integer"}}},
    )
    assert schema_refusal(schema) == ""
    assert schemas.validation_errors(schema, {"q": "x", "r": 1}) == []
    assert len(schemas.validation_errors(schema, {"q": 1, "r": "x"})) == 2


@pytest.mark.parametrize(
    "defs",
    [
        {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},  # mutual
        {"a": {"$ref": "#/$defs/a"}},  # self
        {"a": {"properties": {"kids": {"items": {"$ref": "#/$defs/a"}}}}},  # recursive tree
    ],
)
def test_cyclic_ref_graphs_are_refused(defs: dict) -> None:
    assert schema_refusal(_obj({"x": {"$ref": "#/$defs/a"}}, **{"$defs": defs})) == (
        "schema $ref cycle"
    )


def test_a_ref_to_the_root_from_inside_is_a_cycle() -> None:
    assert schema_refusal(_obj({"child": {"$ref": "#"}})) == "schema $ref cycle"


@pytest.mark.parametrize("key", ["$dynamicRef", "$recursiveRef"])
def test_dynamic_refs_are_refused(key: str) -> None:
    assert schema_refusal(_obj({"q": {key: "#meta"}})) == "schema $dynamicRef unsupported"


def test_a_nested_id_is_refused_and_a_root_id_is_fine() -> None:
    nested = _obj({"q": {"$id": "https://elsewhere.test/q", "type": "string"}})
    assert schema_refusal(nested) == "schema $id not supported"
    rooted = _obj(
        {"q": {"$ref": "#/$defs/s"}},
        **{"$id": "https://tool.test/schema", "$defs": {"s": {"type": "string"}}},
    )
    assert schema_refusal(rooted) == ""
    assert len(schemas.validation_errors(rooted, {"q": 3})) == 1


def test_validation_refuses_an_unsafe_schema_itself() -> None:
    with pytest.raises(SchemaUnsafe, match="not local"):
        schemas.validation_errors(_obj({"q": {"$ref": "https://remote/"}}), {"q": 1})


# --------------------------------------------------------------------------- budget


def _bomb(levels: int = 30) -> dict[str, Any]:
    defs = {
        f"d{i}": {"allOf": [{"$ref": f"#/$defs/d{i + 1}"}, {"$ref": f"#/$defs/d{i + 1}"}]}
        for i in range(levels)
    }
    defs[f"d{levels}"] = {"type": "integer"}
    return _obj({"x": {"$ref": "#/$defs/d0"}}, **{"$defs": defs})


def test_an_exponential_ref_dag_is_stopped_by_the_budget() -> None:
    schema = _bomb()
    assert schema_refusal(schema) == ""  # a DAG, not a cycle: only the budget can stop it
    t0 = time.perf_counter()
    # A CONFORMING instance: every one of the 2**30 branches must be walked to prove it valid.
    # (A failing one is cut short by the error limit, see the next assertion.)
    with pytest.raises(SchemaBudgetExceeded):
        schemas.validation_errors(schema, {"x": 1})
    assert time.perf_counter() - t0 < 2.0
    assert len(schemas.validation_errors(schema, {"x": "s"})) == 3


def test_the_budget_is_per_validation_and_deterministic() -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    for _ in range(3):  # ~4,000 evaluations each; a shared counter would trip on run 3
        assert schemas.validation_errors(schema, list(range(4000))) == []
    with pytest.raises(SchemaBudgetExceeded):
        schemas.validation_errors(schema, list(range(12000)))


def test_a_normal_schema_gives_the_same_errors_as_plain_jsonschema() -> None:
    schema = _obj(
        {"city": {"type": "string", "minLength": 2}, "days": {"type": "integer", "maximum": 7}},
        required=["city"],
        additionalProperties=False,
    )
    for instance in ({"city": "Oslo"}, {"city": "X", "days": 9}, {"zip": 1}, {}):
        ours = [e.message for e in schemas.validation_errors(schema, instance, limit=10)]
        plain = sorted(
            (e for e in Draft202012Validator(schema).iter_errors(instance)),
            key=lambda e: [str(p) for p in e.absolute_path],
        )
        assert ours == [e.message for e in plain]


def test_errors_are_limited() -> None:
    schema = {"type": "array", "items": {"type": "string"}}
    assert len(schemas.validation_errors(schema, list(range(50)), limit=3)) == 3


def test_the_declared_draft_is_honoured() -> None:
    d4 = {
        "$schema": "http://json-schema.org/draft-04/schema#",
        "type": "object",
        "properties": {"mode": {"const": "fast"}},  # no `const` in draft 4: ignored
    }
    assert schemas.validation_errors(d4, {"mode": "slow"}) == []


# --------------------------------------------------------------------------- more schema cases

_INNER = {
    "type": "object",
    "patternProperties": {REDOS: {}},
    "unevaluatedProperties": False,
}


@pytest.mark.parametrize("name", ["default", "enum", "const", "examples"])
@pytest.mark.parametrize(
    "where",
    ["properties", "$defs", "definitions", "patternProperties", "dependentSchemas"],
)
def test_a_property_named_like_a_data_keyword_is_still_scanned(where: str, name: str) -> None:
    # Directly under a name -> schema map, "default" is a NAME, and its value is a schema.
    schema = {"type": "object", where: {name: _INNER}}
    assert schema_refusal(schema) == "schema unevaluatedProperties with patternProperties"


@pytest.mark.parametrize("name", ["default", "enum"])
def test_refs_hidden_under_data_keyword_names_are_checked(name: str) -> None:
    cycle = {"type": "object", "properties": {name: {"$ref": f"#/properties/{name}"}}}
    assert schema_refusal(cycle) == "schema $ref cycle"
    remote = {"type": "object", "properties": {name: {"$ref": "http://127.0.0.1:9/x"}}}
    assert schema_refusal(remote) == "schema $ref not local"


def test_data_keywords_in_keyword_position_are_still_data() -> None:
    schema = {"type": "object", "properties": {"q": {"default": _INNER, "enum": [_INNER]}}}
    assert schema_refusal(schema) == ""


def _unscanned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defence in depth: evaluate as if the classify-time scan had missed the schema."""
    monkeypatch.setattr(schemas, "schema_refusal", lambda schema: "")


@pytest.mark.parametrize("draft", [None, "https://json-schema.org/draft/2019-09/schema"])
def test_unevaluated_properties_match_patterns_with_re2(
    monkeypatch: pytest.MonkeyPatch, draft: str | None
) -> None:
    _unscanned(monkeypatch)
    schema = dict(_INNER, **({"$schema": draft} if draft else {}))
    # Warm-up on a conforming instance: one-time compile and validator construction (80 ms of
    # CPU observed cold in a full-suite run) is not the matching time this guard bounds.
    schemas.validation_errors(schema, {"aaaa": 1})
    with cpu_time() as cpu:
        errors = schemas.validation_errors(schema, {"a" * 33 + "b": 1})
    assert cpu.seconds < 0.05  # CPU of this thread, not wall: a loaded machine is not a ReDoS
    assert len(errors) == 1 and "Unevaluated" in errors[0].message
    assert schemas.validation_errors(schema, {"aaaa": 1}) == []  # matched by the pattern


@pytest.mark.parametrize("draft", [None, "https://json-schema.org/draft/2019-09/schema"])
def test_the_re2_cpu_guard_bites_when_the_protection_is_removed(
    monkeypatch: pytest.MonkeyPatch, draft: str | None
) -> None:
    """Positive control: with the keyword on backtracking `re`, a SMALLER adversarial input
    still costs far more CPU than the guard's bound, so the bound above can fail."""
    _unscanned(monkeypatch)
    monkeypatch.setattr(schemas, "compile_pattern", re.compile)
    schema = dict(_INNER, **({"$schema": draft} if draft else {}))
    with cpu_time() as cpu:
        schemas.validation_errors(schema, {"a" * 31 + "b": 1})
    assert cpu.seconds > 0.05 * 4


@pytest.mark.parametrize("draft", [None, "https://json-schema.org/draft/2019-09/schema"])
def test_unevaluated_properties_semantics_match_jsonschema(draft: str | None) -> None:
    from jsonschema.validators import validator_for

    schema = {
        "type": "object",
        "properties": {"a": {}},
        "allOf": [{"properties": {"b": {}}}],
        "if": {"properties": {"c": {"const": 1}}},
        "then": {"properties": {"d": {}}},
        "dependentSchemas": {"e": {"properties": {"f": {}}}},
        "unevaluatedProperties": False,
    }
    if draft:
        schema["$schema"] = draft
    plain = validator_for(schema)(schema)
    for inst in ({"a": 1, "b": 1}, {"c": 1, "d": 1}, {"c": 2, "d": 1}, {"e": 1, "f": 1}, {"z": 1}):
        ours = [e.message for e in schemas.validation_errors(schema, inst, limit=10)]
        assert ours == [e.message for e in plain.iter_errors(inst)], inst


def test_the_evaluated_keys_search_is_on_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    levels = 24  # dependentSchemas doubling: 2**24 steps inside the evaluated-keys search
    defs = {
        f"d{i}": {
            "dependentSchemas": {
                "a": {"$ref": f"#/$defs/d{i + 1}"},
                "b": {"$ref": f"#/$defs/d{i + 1}"},
            }
        }
        for i in range(levels)
    }
    defs[f"d{levels}"] = {}
    # unevaluatedProperties FIRST, and the doubling reached only through dependentSchemas
    # inside the evaluated-keys search (no counted keyword runs before it): only the
    # search's own steps can trip the budget.
    schema = {
        "unevaluatedProperties": False,
        "type": "object",
        "$defs": defs,
        "dependentSchemas": {"a": {"$ref": "#/$defs/d0"}},
    }
    t0 = time.perf_counter()
    with pytest.raises(SchemaBudgetExceeded):
        schemas.validation_errors(schema, {"a": 1, "b": 1})
    assert time.perf_counter() - t0 < 2.0


def test_no_python_re_is_reachable_from_schema_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    _unscanned(monkeypatch)
    cases = [
        ({"type": "string", "pattern": "^a+$"}, "aaa"),
        ({"type": "object", "patternProperties": {"^a": {"type": "integer"}}}, {"ab": 1}),
        (
            {"type": "object", "patternProperties": {"^a": {}}, "additionalProperties": False},
            {"b": 1},
        ),
        (_INNER, {"aa": 1, "zz": 2}),
        (dict(_INNER, **{"$schema": "https://json-schema.org/draft/2019-09/schema"}), {"zz": 2}),
        ({"type": "object", "propertyNames": {"pattern": "^[a-z]+$"}}, {"Ab": 1}),
        (
            {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "string",
                "pattern": "x",
            },
            "y",
        ),
    ]
    for schema, instance in cases:  # warm caches, then forbid Python re entirely
        schemas.validation_errors(schema, instance)

    def forbidden(*a: object, **kw: object) -> None:
        raise AssertionError("Python re used during schema evaluation")

    for fn in ("search", "match", "fullmatch", "compile", "finditer", "findall", "sub"):
        monkeypatch.setattr(re, fn, forbidden)
    for schema, instance in cases:
        schemas.validation_errors(schema, instance)


# --------------------------------------------------------------------------- follow-ups


@pytest.mark.parametrize(
    "ref",
    ["#/properties/y/default", "#/properties/y/enum/0", "#/$defs/a/examples/0", "#/const"],
)
def test_a_ref_into_data_is_refused(ref: str) -> None:
    # The target was skipped by the scan as data; evaluating it as a schema would run
    # whatever it holds unchecked.
    schema = {
        "type": "object",
        "const": {"type": "string"},
        "$defs": {"a": {"examples": [{"type": "string"}]}},
        "properties": {
            "x": {"$ref": ref},
            "y": {"default": {"type": "string"}, "enum": [{"type": "string"}]},
        },
    }
    assert schema_refusal(schema) == "schema $ref into data"


def test_a_ref_to_a_property_named_like_a_data_keyword_is_fine() -> None:
    schema = {
        "type": "object",
        "properties": {"default": {"type": "string"}, "x": {"$ref": "#/properties/default"}},
    }
    assert schema_refusal(schema) == ""


def test_the_re2_cache_and_memory_are_bounded() -> None:
    assert schemas.compile_pattern.cache_info().maxsize == 512
    # compiles under re2's default 8 MiB program budget, not under the 1 MiB cap
    big = {"type": "object", "properties": {"q": {"type": "string", "pattern": r"\pL{300}"}}}
    assert schema_refusal(big) == "schema pattern unsupported"
    assert schema_refusal({"type": "string", "pattern": r"\pL{20}"}) == ""


def test_the_jsonschema_internals_the_validator_relies_on_are_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jsonschema import Draft201909Validator

    schemas.check_jsonschema_internals()  # passes on the pinned version
    moved = dict(Draft201909Validator.VALIDATORS)
    moved["unevaluatedProperties"] = schemas._pattern  # any function outside _legacy_keywords
    monkeypatch.setattr(Draft201909Validator, "VALIDATORS", moved)
    with pytest.raises(RuntimeError, match="jsonschema"):
        schemas.check_jsonschema_internals()


def test_a_validator_without_resolver_fails_the_internals_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Draft202012Validator, "evolve", lambda self, **kw: object())
    with pytest.raises(RuntimeError, match="jsonschema"):
        schemas.check_jsonschema_internals()
