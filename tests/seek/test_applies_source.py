"""The `applies_to` search of a hosted collection: the caller's situation is looked up in what a
model wrote about each passage at indexing time, and the PASSAGE comes back, exactly as the plain
search would return it. What the model wrote is never returned."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pinq_service.applicability import ApplicabilityIndex
from pinq_service.canon import render_structured
from pinq_service.evidence import units_from
from pinq_service.sources.base import (
    APPLIES_ARG,
    SEARCH_SCHEMA,
    ToolCall,
    ToolResult,
    ToolSpec,
    search_spec,
)
from pinq_service.sources.hosted import CollectionRegistry, HostedCollection, HostedSource

ROWS = [
    {
        "id": "monument",
        "title": "Scheduled monuments",
        "text": "Works affecting a scheduled monument need consent. " * 30,
        "uri": "https://x/monument",
    },
    {"id": "minor", "title": "Minors", "text": "A minor travels with form consent."},
    {"id": "opening", "title": "Opening hours", "text": "The desk opens at nine."},
]
# one expansion per window: the first document has two
EXPANSIONS = [
    ("Heritage office", "you own land with old ruins", "the ruins of a twelfth century abbey"),
    ("you want to dig near a protected site", "my field has an abbey in it"),
    ("you travel with a child", "my teenage son", "my daughter's school trip"),
    (),
]
WRITTEN = [phrase for e in EXPANSIONS for phrase in e]


def _collection(root: Path) -> HostedCollection:
    reg = CollectionRegistry(root, unit_chars=1200)
    reg.register("acme", "rules", ROWS)
    plain = reg.get("acme", "rules")
    units = plain.retriever._units  # type: ignore[union-attr]
    assert len(units) == len(EXPANSIONS)
    index = ApplicabilityIndex(units, EXPANSIONS, corpus_id="hosted/acme/rules", corpus_hash="h")
    return replace(plain, applies=index)


def _call(src: HostedSource, timeout_s: float = 5.0, **args: Any) -> ToolResult:
    return src.call(ToolCall(src.name, "search", args), timeout_s=timeout_s)


@pytest.fixture
def src(tmp_path: Path) -> HostedSource:
    return HostedSource("hosted:rules", _collection(tmp_path))


def test_the_tool_says_it_searches_by_whom_a_passage_applies_to(src: HostedSource) -> None:
    (spec,) = src.open()
    assert spec.applies is True
    assert (spec.kind, spec.query_arg, spec.name) == ("search", "query", "search")
    assert APPLIES_ARG == "applies_to"
    props = spec.input_schema["properties"]
    assert props[APPLIES_ARG]["type"] == "boolean"
    assert spec.input_schema["required"] == ("query",)
    assert spec.input_schema["additionalProperties"] is False
    plain = SEARCH_SCHEMA["properties"]
    assert {k: props[k] for k in ("query", "k")} == dict(plain)


def test_a_tool_without_the_index_says_nothing_of_it(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "rules", ROWS)
    (spec,) = HostedSource("hosted:rules", reg.get("acme", "rules")).open()
    assert spec.applies is False
    assert render_structured(spec.input_schema) == render_structured(SEARCH_SCHEMA)
    assert search_spec("s", "d").applies is False


def test_only_a_search_tool_can_search_by_applicability() -> None:
    with pytest.raises(ValueError, match="applies"):
        ToolSpec("s", "t", "d", {}, "generic", None, True, applies=True)


def test_a_situation_finds_the_passage_and_returns_the_passage(src: HostedSource) -> None:
    situation = "abbey ruins on land I own"
    assert _call(src, query=situation, k=3).items == ()  # no wording shared with any passage
    r = _call(src, query=situation, k=3, applies_to=True)
    assert not r.is_error
    assert {i.doc_id for i in r.items} == {"monument"}
    for item in r.items:
        assert item.text and item.text in ROWS[0]["text"]
        assert (item.title, item.uri) == ("Scheduled monuments", "https://x/monument")


def test_a_passage_has_the_same_evidence_uid_through_either_search(src: HostedSource) -> None:
    plain = units_from(_call(src, query="scheduled monument consent", k=2), unit_chars=1200)
    applied = units_from(_call(src, query="abbey ruins", k=2, applies_to=True), unit_chars=1200)
    assert len(plain) == 2
    assert {u.uid: u for u in plain} == {u.uid: u for u in applied}


def test_nothing_a_model_wrote_is_returned(src: HostedSource) -> None:
    for phrase in WRITTEN:
        r = _call(src, query=phrase, k=10, applies_to=True)
        assert r.items
        shown = repr(r.items) + repr(src.open())
        assert not [w for w in WRITTEN if w in shown]


def test_a_passage_that_applies_to_nobody_is_not_found_by_its_title(src: HostedSource) -> None:
    assert _call(src, query="opening hours", k=5, applies_to=True).items == ()
    assert _call(src, query="opening hours", k=5).items[0].doc_id == "opening"


def test_k_bounds_the_search_and_has_the_same_default(src: HostedSource) -> None:
    assert len(_call(src, query="you my abbey", k=1, applies_to=True).items) == 1
    assert len(_call(src, query="you my abbey", applies_to=True).items) == 3


def test_false_is_the_plain_search(src: HostedSource) -> None:
    for q in ("scheduled monument", "abbey", "desk opens"):
        assert _call(src, query=q, applies_to=False).items == _call(src, query=q).items


@pytest.mark.parametrize("value", ["true", 1, 0, None, [True]])
def test_a_value_that_is_not_a_boolean_is_an_error(src: HostedSource, value: Any) -> None:
    r = _call(src, query="abbey", applies_to=value)
    assert r.is_error and "'applies_to' must be a boolean" in r.error and r.items == ()


def test_the_other_arguments_are_checked_as_before(src: HostedSource) -> None:
    assert "'query'" in _call(src, query=" ", applies_to=True).error
    assert "'k'" in _call(src, query="x", k=0, applies_to=True).error
    assert "unexpected argument(s): other" in _call(src, query="x", other=1, applies_to=True).error


def test_a_collection_without_the_index_refuses_the_search(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "rules", ROWS)
    src = HostedSource("hosted:rules", reg.get("acme", "rules"))
    r = _call(src, query="scheduled monument", applies_to=True)
    assert r.is_error and r.items == ()
    assert "no applicability index" in r.error
    assert _call(src, query="scheduled monument", applies_to=False).items


def test_a_slow_plain_search_does_not_refuse_the_situation_search(src: HostedSource) -> None:
    """Each search is timed on its own: they are different indexes."""
    stats = src._collection.stats
    _call(src, query="monument")
    stats.last_s = 60.0
    assert _call(src, query="monument", timeout_s=1.0).error == "timeout"
    assert not _call(src, query="abbey", timeout_s=1.0, applies_to=True).is_error


def test_the_index_needs_one_expansion_per_unit(tmp_path: Path) -> None:
    units = _collection(tmp_path).retriever._units  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="3 expansions for 4 units"):
        ApplicabilityIndex(units, EXPANSIONS[:3], corpus_id="c", corpus_hash="h")
