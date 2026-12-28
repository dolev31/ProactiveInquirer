"""The brief answerer through the driver: response, settings, health,
completeness, metrics. Fake LLMs, fake sources."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema
import pytest
from tests.seek.test_driver import (
    HAPPY,
    FakeFactory,
    FakeSource,
    clocked,
    req,
    run,
    settings,
)

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import mcp_server
from pinq_service.metrics import SeekMetrics
from pinq_service.models import BriefOut, SeekResponse
from pinq_service.sources.base import ToolResult

ITEM = re.compile(r"^<<<(E\d+) n=\w+\n(.*)\n(.*)\nE\d+ n=", re.MULTILINE)


def brief_reply(
    answer: str | None = "Tesla", *, quote_item: int = 0, unknown: list[str] | None = None
):  # type: ignore[no-untyped-def]
    """An answerer script: findings quote item `quote_item` (0-based) of what it was shown."""

    def reply(prompt: str) -> str:
        items = ITEM.findall(prompt)
        label, _, text = items[quote_item]
        return json.dumps(
            {
                "answer": answer,
                "findings": [{"item": label, "quote": text.rstrip("?")}],
                "unknown": unknown or [],
            }
        )

    return reply


CFG = dict(answerer_mode="brief")


def brief_run(script_answerer: Any, **kw: Any):  # type: ignore[no-untyped-def]
    cfg = kw.pop("cfg", None) or settings(**CFG)
    return run(req(), dict(HAPPY, answerer=script_answerer), cfg=cfg, **kw)


def assert_sources_are_labelled_like_evidence(r: SeekResponse) -> None:
    assert r.brief is not None
    assert [s.label for s in r.brief.sources] == [f"E{k}" for k in range(1, len(r.evidence) + 1)]
    for k, s in enumerate(r.brief.sources, start=1):
        assert s.evidence_id == r.evidence[k - 1].id and s.title == r.evidence[k - 1].title
    assert r.brief.n_gathered == len(r.evidence)


# ----------------------------------------------------------------------------- settings


def test_settings_know_the_brief_mode() -> None:
    s = settings(answerer_mode="brief")
    assert s.answerer_mode == "brief"
    assert (s.brief_source_chars, s.brief_sources_budget_chars) == (240, 6000)
    assert s.brief_json is False  # auto: the default answerer model is not in JSON_MODE_MODELS
    assert settings(answerer_mode="brief", brief_json_mode="on").brief_json is True
    assert settings(answerer_mode="brief", brief_json_mode="off").brief_json is False
    from pinq_service.settings import JSON_MODE_MODELS

    assert settings(answerer_model=JSON_MODE_MODELS[0]).brief_json is True


# ----------------------------------------------------------------------------- answered


def test_answered() -> None:
    out, llms, _ = brief_run(brief_reply("Tesla", unknown=["Who funded it?"]))
    r = out.response
    b = r.brief
    assert isinstance(b, BriefOut)
    assert (b.status, b.complete, b.incomplete_cause) == ("answered", True, None)
    assert b.answer == "Tesla" and b.answer_basis in ("stated", "inferred")
    assert b.unknown == ("Who funded it?",)
    assert r.answer.produced is True and r.answer.text == "Tesla"
    assert r.answer.hedged is False
    assert r.answer.citation_map == ()
    (f,) = b.findings
    assert f.label == "E1" and f.evidence_id == r.evidence[0].id == r.answer.citations[0]
    assert r.answer.citations == (f.evidence_id,)
    assert f.doc_id == r.evidence[0].doc_id and f.title == r.evidence[0].title
    assert f.text == r.evidence[0].text  # the source sentence, here the whole item
    assert (b.source_chars, b.sources_budget_chars) == (240, 6000)
    assert_sources_are_labelled_like_evidence(r)
    assert not any("not written within the deadline" in w for w in r.warnings)
    assert "seek_answer_brief" in out.prompt_hashes
    assert "seek_answer_brief_repair" in out.prompt_hashes
    assert out.prompt_hashes["nonce_scheme"] == "hmac-v1"
    assert out.stop_cause == "done" and out.cut is False
    assert out.answer_template == "n/a"
    # one call on the answerer, no draft in it
    assert len(llms.llm.prompts["answerer"]) == 1
    assert "Draft: Tesla was founded" not in llms.llm.prompts["answerer"][0]
    rec = out.persistence_record()
    assert rec["seek_brief"]["status"] == "answered" and rec["seek_brief"]["repair"] == "not_needed"


def test_the_response_is_none_outside_brief_mode() -> None:
    out, _, _ = run(req())
    assert out.response.brief is None


# ----------------------------------------------------------------------------- null answer


def test_a_null_answer_is_a_produced_hedged_answer_with_its_findings_cited() -> None:
    out, _, _ = brief_run(brief_reply(None, unknown=["Who founded it?"]))
    r = out.response
    b = r.brief
    assert b is not None
    assert (b.status, b.complete, b.incomplete_cause) == ("partial", True, None)
    assert b.answer is None and b.answer_basis is None
    assert r.answer.text == "" and r.answer.produced is True
    assert r.answer.hedged is True
    assert r.answer.citations == (r.evidence[0].id,)  # cited even though the text is ""
    assert not any("not written within the deadline" in w for w in r.warnings)
    assert out.cut is False
    assert_sources_are_labelled_like_evidence(r)


def test_a_hedge_is_dropped_to_null_by_code() -> None:
    out, _, _ = brief_run(brief_reply("It is probably Tesla, but that is not stated clearly."))
    r = out.response
    assert r.brief is not None and r.brief.answer is None and r.brief.status == "partial"
    assert r.answer.hedged is True and r.answer.produced is True
    assert out.brief["answer_dropped"] == "hedge"


# ----------------------------------------------------------------------------- cut / failed


def test_an_answer_call_cut_by_the_deadline() -> None:
    now = [1000.0]
    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, answerer=brief_reply()),
        clock=lambda: now[0],
        cfg=settings(
            answerer_mode="brief", answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0
        ),
        on_call=clocked(now, {"answerer": 12.5}),
    )
    r, b = out.response, out.response.brief
    assert b is not None
    assert (b.status, b.complete, b.incomplete_cause) == (
        "evidence_only",
        False,
        "answer call failed",
    )
    assert b.answer is None and b.findings == () and b.n_gathered == 2
    assert r.answer.produced is False and r.answer.text == "" and r.answer.hedged is True
    assert r.answer.citations == ()
    assert any("not written within the deadline" in w for w in r.warnings)
    assert out.cut is True
    assert_sources_are_labelled_like_evidence(r)


def test_an_answer_call_that_raises() -> None:
    def boom(prompt: str) -> str:
        raise ConnectionError("gateway down")

    out, _, _ = brief_run(boom)
    r, b = out.response, out.response.brief
    assert b is not None and r.stop_reason == "degraded"
    assert (b.status, b.complete, b.incomplete_cause) == (
        "evidence_only",
        False,
        "answer call failed",
    )
    assert r.answer.produced is False and r.answer.hedged is True and r.answer.citations == ()
    assert out.cut is True and out.error == "ConnectionError"
    assert_sources_are_labelled_like_evidence(r)


def test_a_stop_on_the_deadline_with_an_answer_is_incomplete() -> None:
    now = [1000.0]

    def tick(role: str) -> None:
        if role == "inquirer":
            now[0] += 3.0

    script = dict(
        HAPPY,
        inquirer=[
            f'{{"action":"ask","question":"q{i}","rationale":"r","parent_uids":[]}}'
            for i in range(8)
        ],
        answerer=brief_reply(),
    )
    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        script,
        clock=lambda: now[0],
        cfg=settings(answerer_mode="brief", answer_reserve_s=6.0, turn_estimate_s=1.0),
        on_call=tick,
    )
    b = out.response.brief
    assert b is not None and out.response.stop_reason == "deadline"
    assert (b.status, b.complete, b.incomplete_cause) == ("answered", False, "deadline")
    assert out.response.answer.produced is True


# ----------------------------------------------------------------------------- no evidence


def test_no_evidence_means_no_answer_call_and_not_found() -> None:
    def nothing(call: Any, t: float) -> ToolResult:
        return ToolResult(call=call, items=())

    factory = FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=nothing)})

    def never(prompt: str) -> str:
        raise AssertionError("no answer call without evidence")

    out, llms, _ = run(
        req(),
        dict(HAPPY, answerer=never),
        cfg=settings(**CFG),
        factory=factory,
    )
    r, b = out.response, out.response.brief
    assert b is not None and "answerer" not in llms.llm.prompts
    assert (b.status, b.complete, b.incomplete_cause) == ("not_found", True, None)
    assert b.n_gathered == 0 and b.sources == () and b.findings == ()
    assert r.answer.produced is False and r.answer.text == "" and r.answer.hedged is True
    assert r.answer.citations == ()
    assert not any("not written within the deadline" in w for w in r.warnings)


# ----------------------------------------------------------------------------- repair health


def test_a_cut_repair_leaves_the_runs_health_and_stop_reason_untouched() -> None:
    now = [1000.0]
    calls = {"n": 0}

    def tick(role: str) -> None:
        if role == "answerer_repair":
            calls["n"] += 1
            now[0] += 12.5  # the repair call runs past deadline + grace

    out, llms, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, answerer=["this is not json at all"], answerer_repair=["never read"]),
        clock=lambda: now[0],
        cfg=settings(
            answerer_mode="brief", answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0
        ),
        on_call=tick,
    )
    assert calls["n"] == 1  # the repair WAS sent, and was cut
    assert out.cut is False and out.error == "" and out.stop_cause == "done"
    assert out.response.stop_reason == "done"
    b = out.response.brief
    assert b is not None and b.complete is True and b.incomplete_cause is None
    assert b.status == "evidence_only"
    assert out.brief["repair"] == "failed" and out.brief["chosen"] == "first"
    assert any("repair" in w for w in out.response.warnings)
    # the deadline note is for a missing answer call, which this was not
    assert not any("not written within the deadline" in w for w in out.response.warnings)
    assert out.response.answer.produced is True  # the first call returned


def test_a_repair_that_works_is_chosen_and_counted() -> None:
    out, llms, _ = run(
        req(),
        dict(HAPPY, answerer=["not json"], answerer_repair=brief_reply("Tesla")),
        cfg=settings(**CFG),
    )
    assert len(llms.llm.prompts["answerer"]) == 1 and len(llms.llm.prompts["answerer_repair"]) == 1
    assert out.brief["repair"] == "sent" and out.brief["chosen"] == "repair"
    b = out.response.brief
    assert b is not None and b.status == "answered" and out.response.answer.text == "Tesla"
    assert out.cut is False


# ----------------------------------------------------------------------------- schema, metrics


def test_a_full_brief_response_validates_against_the_mcp_output_schema() -> None:
    out, _, _ = brief_run(brief_reply("Tesla", unknown=["Who funded it?"]))
    schema = mcp_server.tool_definition(settings(**CFG)).outputSchema
    assert schema is not None
    jsonschema.Draft202012Validator(schema).validate(out.response.model_dump(mode="json"))
    assert "brief" in schema["properties"]
    # and a response without a brief still validates
    plain, _, _ = run(req())
    jsonschema.Draft202012Validator(schema).validate(plain.response.model_dump(mode="json"))


def _metric(m: SeekMetrics, name: str, **labels: str) -> float:
    return m.registry.get_sample_value(name, labels) or 0.0


def test_the_four_brief_counters() -> None:
    m = SeekMetrics()
    out, _, _ = brief_run(brief_reply("Tesla"))
    m.observe("acme", out, latency_s=1.0)
    assert _metric(m, "seek_brief_status_total", status="answered", complete="true") == 1
    assert _metric(m, "seek_brief_findings_total", verdict="verified") == 1
    assert _metric(m, "seek_brief_findings_total", verdict="rejected") == 0
    assert _metric(m, "seek_brief_repairs_total", outcome="not_needed") == 1
    out, _, _ = brief_run(brief_reply("It is probably Tesla, but that is not stated clearly."))
    m.observe("acme", out, latency_s=1.0)
    assert _metric(m, "seek_brief_answer_dropped_total", why="hedge") == 1
    assert _metric(m, "seek_brief_status_total", status="partial", complete="true") == 1
    # a run outside brief mode counts nothing
    plain, _, _ = run(req())
    before = _metric(m, "seek_brief_status_total", status="answered", complete="true")
    m.observe("acme", plain, latency_s=1.0)
    assert _metric(m, "seek_brief_status_total", status="answered", complete="true") == before


@pytest.mark.parametrize("mode", ["citing", "attributed", "frozen"])
def test_other_modes_have_no_brief(mode: str) -> None:
    out, _, _ = run(req(), cfg=settings(answerer_mode=mode))
    assert out.response.brief is None and out.brief == {}


# ----------------------------------------------------------------------------- revision 3


def test_r8_the_repair_is_its_own_actor_in_every_account() -> None:
    now = [1000.0]
    out, llms, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, answerer=["this is not json at all"], answerer_repair=["never read"]),
        clock=lambda: now[0],
        cfg=settings(
            answerer_mode="brief", answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0
        ),
        on_call=lambda role: now.__setitem__(
            0, now[0] + (12.5 if role == "answerer_repair" else 0)
        ),
    )
    u = out.response.usage
    assert u.cut_calls_by_role == {"answerer_repair": 1}  # not under "answerer"
    assert "answerer" in u.tokens_by_role  # the first call
    assert out.brief["repair"] == "failed"
    assert [k["role"] for k in llms.llm.kwargs if k["role"].startswith("answerer")] == [
        "answerer",
        "answerer_repair",
    ]
    assert {k["actor"] for k in llms.llm.kwargs if k["role"] == "answerer_repair"} == {
        "answerer_repair"
    }


def test_r9_a_run_with_no_answer_call_is_still_counted() -> None:
    now = [1000.0]
    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, answerer=brief_reply()),
        clock=lambda: now[0],
        cfg=settings(
            answerer_mode="brief", answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0
        ),
        on_call=clocked(now, {"answerer": 12.5}),
    )
    b = out.response.brief
    assert b is not None and (b.status, b.complete) == ("evidence_only", False)
    assert out.brief["status"] == "evidence_only" and out.brief["repair"] is None
    m = SeekMetrics()
    m.observe("acme", out, latency_s=1.0)
    assert _metric(m, "seek_brief_status_total", status="evidence_only", complete="false") == 1


def test_r9_a_run_with_no_evidence_is_counted_not_found() -> None:
    def nothing(call: Any, t: float) -> ToolResult:
        return ToolResult(call=call, items=())

    factory = FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=nothing)})
    out, _, _ = run(req(), HAPPY, cfg=settings(**CFG), factory=factory)
    m = SeekMetrics()
    m.observe("acme", out, latency_s=1.0)
    assert _metric(m, "seek_brief_status_total", status="not_found", complete="true") == 1


def test_r14_the_incomplete_cause_names_the_role_that_failed() -> None:
    def second_fails(prompt: str, n: list[int] = [0]) -> str:  # noqa: B006
        n[0] += 1
        if n[0] == 2:
            raise ConnectionError("vllm down")
        return '{"action": "ask", "question": "Which?", "rationale": "r", "parent_uids": []}'

    out, _, _ = run(
        req(), dict(HAPPY, inquirer=second_fails, answerer=brief_reply()), cfg=settings(**CFG)
    )
    b = out.response.brief
    assert out.response.stop_reason == "degraded" and b is not None
    assert (b.complete, b.incomplete_cause) == (False, "questioner failed")

    def drafter_fails(prompt: str, n: list[int] = [0]) -> str:  # noqa: B006
        n[0] += 1
        if n[0] == 2:
            raise ConnectionError("gateway down")
        return "Draft."

    out, _, _ = run(
        req(), dict(HAPPY, drafter=drafter_fails, answerer=brief_reply()), cfg=settings(**CFG)
    )
    b = out.response.brief
    assert out.response.stop_reason == "degraded" and b is not None
    assert (b.complete, b.incomplete_cause) == (False, "drafter failed")


def test_r14_sources_unavailable_only_when_every_call_was_refused() -> None:
    from types import SimpleNamespace

    from pinq_service.deadline import RunHealth
    from pinq_service.driver import SeekDriver

    health = RunHealth()
    for refused, want in ((True, "sources unavailable"), (False, "degraded")):
        b = SeekDriver._brief_out(
            None,
            (),
            stop="degraded",
            resolver=SimpleNamespace(all_refused=refused),
            settings=settings(**CFG),
            health=health,
        )
        assert b.incomplete_cause == want and b.complete is False
