"""Typed results: frozen dataclasses mirroring SeekResponse, tolerant of fields they do not know.

The bodies are the service's own serialisation (`_samples`, checked against the service's models
in `service/test_parity.py`).
"""

from __future__ import annotations

import copy
import dataclasses

import pytest
from pinq_seek_client import (
    AlsoNeeded,
    Answer,
    Brief,
    Evidence,
    InvalidResponse,
    SeekResult,
    TrailStep,
    Usage,
)
from tests.seek_client._samples import ANTICIPATE, BRIEF, CITING, OMITTED, SAMPLES


def test_a_citing_response_parses_field_for_field() -> None:
    r = SeekResult.from_dict(CITING)
    assert r.run_id == CITING["run_id"]
    assert isinstance(r.answer, Answer) and r.answer.text == CITING["answer"]["text"]
    assert r.answer.citations == tuple(CITING["answer"]["citations"])
    assert r.answer.citation_map == CITING["answer"]["citation_map"]
    assert r.answer.produced is True and r.answer.hedged is False and r.answer.claims == ()
    assert r.answer.attribution_coverage is None
    assert [e.id for e in r.evidence] == [e["id"] for e in CITING["evidence"]]
    assert all(isinstance(e, Evidence) for e in r.evidence)
    assert r.evidence[0].uri is None and r.evidence[1].uri == CITING["evidence"][1]["uri"]
    assert r.evidence[1].found_by_question == 1
    assert all(isinstance(t, TrailStep) for t in r.trail)
    assert r.trail[0].tool_calls[0].status == "ok" and r.trail[0].grounding is False
    assert r.open_questions == () and r.stop_reason == "done"
    assert isinstance(r.usage, Usage) and r.usage.cost_usd == 0.0041
    assert r.usage.tokens_by_role == CITING["usage"]["tokens_by_role"]
    assert r.usage.anticipate_tool_calls is None  # absent from the body: absent here
    assert r.warnings == tuple(CITING["warnings"])
    assert r.evidence_omitted is False and r.brief is None and r.also_needed is None
    assert r.raw == CITING


def test_include_evidence_false_is_an_empty_evidence_list_with_the_flag() -> None:
    r = SeekResult.from_dict(OMITTED)
    assert r.evidence == () and r.evidence_omitted is True
    assert r.answer.citations  # the ids still resolve through get_run


def test_a_brief_response_parses_the_brief() -> None:
    r = SeekResult.from_dict(BRIEF)
    assert isinstance(r.brief, Brief)
    b = BRIEF["brief"]
    assert (r.brief.status, r.brief.complete, r.brief.answer) == ("answered", True, b["answer"])
    assert r.brief.answer_basis == "stated" and r.brief.incomplete_cause is None
    assert [f.label for f in r.brief.findings] == ["E1"]
    assert r.brief.findings[0].text == b["findings"][0]["text"]
    assert [s.evidence_id for s in r.brief.sources] == [s["evidence_id"] for s in b["sources"]]
    assert r.brief.unknown == tuple(b["unknown"]) and r.brief.n_gathered == 2
    assert (r.brief.source_chars, r.brief.sources_budget_chars) == (240, 6000)


def test_also_needed_and_its_usage_count_parse_when_present() -> None:
    r = SeekResult.from_dict(ANTICIPATE)
    assert isinstance(r.also_needed, AlsoNeeded)
    block = ANTICIPATE["also_needed"]
    assert (r.also_needed.status, r.also_needed.mode) == ("ok", "on")
    assert [i.status for i in r.also_needed.items] == ["found", "not_found"]
    assert r.also_needed.items[0].findings[0].quote == block["items"][0]["findings"][0]["quote"]
    assert r.also_needed.items[1].findings == ()
    assert [e.id for e in r.also_needed.evidence] == ["e-ms-2012"]
    assert r.also_needed.quotes_dropped == 1
    assert r.usage.anticipate_tool_calls == 2


def test_unknown_fields_are_ignored_and_kept_on_raw() -> None:
    body = copy.deepcopy(CITING)
    body["a_field_from_a_newer_server"] = {"x": 1}
    body["answer"]["confidence"] = 0.9
    body["evidence"][0]["score"] = 3.2
    body["usage"]["gpu_seconds"] = 1.5
    r = SeekResult.from_dict(body)
    assert r.raw["a_field_from_a_newer_server"] == {"x": 1}
    assert r.answer.raw["confidence"] == 0.9 and r.evidence[0].raw["score"] == 3.2
    assert r.usage.raw["gpu_seconds"] == 1.5
    assert not hasattr(r, "a_field_from_a_newer_server")  # never a field the client invents


def test_optional_fields_absent_from_an_older_body_take_the_service_defaults() -> None:
    body = copy.deepcopy(CITING)
    for key in ("evidence_omitted", "brief"):
        del body[key]
    del body["answer"]["produced"], body["answer"]["claims"], body["answer"]["citation_map"]
    del body["evidence"][0]["title"], body["evidence"][0]["uri"]
    del body["trail"][0]["note"], body["trail"][0]["grounding"]
    for key in ("cut_calls_by_role", "cost_unknown_calls", "late_telemetry_dropped"):
        del body["usage"][key]
    r = SeekResult.from_dict(body)
    assert r.evidence_omitted is False and r.brief is None
    assert r.answer.produced is False and r.answer.claims == () and r.answer.citation_map == {}
    assert r.evidence[0].title == "" and r.evidence[0].uri is None
    assert r.trail[0].note == "" and r.trail[0].grounding is False
    assert r.usage.cut_calls_by_role == {} and r.usage.cost_unknown_calls == 0


@pytest.mark.parametrize(
    "path",
    [("run_id",), ("answer",), ("answer", "text"), ("usage", "questions"), ("stop_reason",)],
)
def test_a_body_missing_a_required_field_is_an_invalid_response(path: tuple[str, ...]) -> None:
    body = copy.deepcopy(CITING)
    holder = body
    for key in path[:-1]:
        holder = holder[key]
    del holder[path[-1]]
    with pytest.raises(InvalidResponse) as info:
        SeekResult.from_dict(body)
    assert ".".join(path) in str(info.value)


def test_a_non_object_body_is_an_invalid_response() -> None:
    for body in ([], "text", None, 3):
        with pytest.raises(InvalidResponse):
            SeekResult.from_dict(body)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_results_are_frozen(name: str) -> None:
    r = SeekResult.from_dict(SAMPLES[name])
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.run_id = "run_other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.answer.text = "edited"  # type: ignore[misc]
