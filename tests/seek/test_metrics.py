"""Prometheus metrics on a dedicated registry, observed from real driver outcomes."""

from __future__ import annotations

import dataclasses

import prometheus_client
from tests.seek.test_driver import HAPPY, REPEATS, req, run

from pinq_service.metrics import SeekMetrics
from pinq_service.settings import Settings


def value(m: SeekMetrics, name: str, **labels: str) -> float:
    v = m.registry.get_sample_value(name, labels)
    return 0.0 if v is None else v


def test_metrics_live_on_their_own_registry() -> None:
    a, b = SeekMetrics(), SeekMetrics()  # two apps in one process do not collide
    assert a.registry is not prometheus_client.REGISTRY
    assert prometheus_client.REGISTRY.get_sample_value("seek_inflight") is None
    body, ctype = a.render()
    assert b"seek_requests_total" in body and ctype.startswith("text/plain")
    assert b is not a


def test_a_done_run_is_counted_with_its_shape() -> None:
    out, _, _ = run(req())
    m = SeekMetrics()
    m.observe("acme", out, latency_s=1.5)
    assert value(m, "seek_requests_total", tenant="acme", stop_reason="done") == 1
    assert value(m, "seek_latency_seconds_count") == 1
    assert value(m, "seek_latency_seconds_sum") == 1.5
    assert value(m, "seek_questions_sum") == out.response.usage.questions == 2
    n_calls = sum(len(t.tool_calls) for t in out.response.trail)
    assert value(m, "seek_tool_calls_total", status="ok") == n_calls > 0
    assert value(m, "seek_repeat_guard_total") == 0
    assert value(m, "seek_repeats_executed_total") == 0
    assert value(m, "seek_requests_total", tenant="acme", stop_reason="degraded") == 0
    assert value(m, "seek_citations_dropped_total") == 0


def test_guard_stops_degraded_runs_and_drops_are_counted() -> None:
    m = SeekMetrics()
    repeat, _, _ = run(req(), dict(HAPPY, inquirer=list(REPEATS)), cfg=Settings(repeat_allowance=1))
    m.observe("acme", repeat, latency_s=0.1)
    assert value(m, "seek_repeat_guard_total") == 1
    assert value(m, "seek_repeats_executed_total") == 1  # the allowed one, executed

    def boom(prompt: str) -> str:
        raise RuntimeError("drafter down")

    calls = {"n": 0}

    def drafter(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] > 1:
            return boom(prompt)
        return "draft"

    degraded, _, _ = run(req(), dict(HAPPY, drafter=drafter))
    assert degraded.response.stop_reason == "degraded"
    m.observe("acme", degraded, latency_s=0.1)
    # degraded runs are read from seek_requests_total{stop_reason="degraded"} (no duplicate)
    assert value(m, "seek_requests_total", tenant="acme", stop_reason="degraded") == 1

    dropped, _, _ = run(req(), dict(HAPPY, answerer=["X [E9].", "X [E9]."]))
    m.observe("acme", dropped, latency_s=0.1)
    assert value(m, "seek_citations_dropped_total") == dropped.citations_dropped == 1


def test_busy_refusals_errors_and_inflight() -> None:
    m = SeekMetrics()
    m.admission_refused()
    m.error("upstream_unavailable")
    with m.inflight():
        assert value(m, "seek_inflight") == 1
    assert value(m, "seek_inflight") == 0
    assert value(m, "seek_busy_refusals_total", stage="admission") == 1
    assert value(m, "seek_errors_total", code="upstream_unavailable") == 1


def test_there_is_no_duplicate_degraded_counter() -> None:
    body, _ = SeekMetrics().render()
    assert b"seek_degraded_total" not in body


def test_router_pseudo_calls_are_not_tool_calls() -> None:
    from tests.seek.test_driver import FakeFactory, FakeSource
    from tests.seek.test_resolver import GENERIC

    from pinq_service.sources.base import search_spec

    def kb(name: str) -> FakeSource:
        return FakeSource(name, [search_spec(name, "s"), dataclasses.replace(GENERIC, source=name)])

    script = dict(HAPPY, router=lambda p: "not json at all")  # invalid twice
    out, _, _ = run(req(), script, factory=FakeFactory(**{"hosted:wiki": kb}))
    statuses = [c.status for t in out.response.trail for c in t.tool_calls]
    assert "invalid_args" in statuses  # the pseudo call is in the trail ...
    m = SeekMetrics()
    m.observe("acme", out, latency_s=0.1)
    assert value(m, "seek_tool_calls_total", status="invalid_args") == 0  # ... not a tool call
    real = sum(1 for t in out.response.trail for c in t.tool_calls if c.source != "(router)")
    assert value(m, "seek_tool_calls_total", status="ok") == real


def test_the_online_quality_metrics_of_spec_section_9() -> None:
    m = SeekMetrics()
    plain, _, _ = run(req())
    m.observe("acme", plain, latency_s=0.1)
    new = [len(t.new_evidence_ids) for t in plain.response.trail]
    assert value(m, "seek_new_evidence_per_question_count") == len(new)
    assert value(m, "seek_new_evidence_per_question_sum") == sum(new)
    assert value(m, "seek_hedged_total") == 0 == value(m, "seek_malformed_total")
    assert value(m, "seek_citation_repairs_total") == 0

    hedged, _, _ = run(
        req(), dict(HAPPY, answerer=lambda p: "The evidence does not settle it [E1].")
    )
    assert not hedged.citation_repaired
    assert hedged.response.answer.hedged
    m.observe("acme", hedged, latency_s=0.1)
    assert value(m, "seek_hedged_total") == 1

    malformed, _, _ = run(
        req(),
        dict(HAPPY, inquirer=["I would ask about cities"]),
        cfg=Settings(questioner_model="q", self_hosted_models=("q",)),
    )
    m.observe("acme", malformed, latency_s=0.1)
    assert value(m, "seek_malformed_total") == 1

    repaired, _, _ = run(req(), dict(HAPPY, answerer=["X [E9].", "Tesla [E1]."]))
    m.observe("acme", repaired, latency_s=0.1)
    assert value(m, "seek_citation_repairs_total") == 1


def test_cut_and_abandoned_model_calls_are_counted() -> None:
    from pinq_service.deadline import CutCall

    out, _, _ = run(req())
    cut = dataclasses.replace(
        out,
        cut_calls=(
            CutCall("answerer", 2300, in_ledger=False, abandoned=True),
            CutCall("inquirer", 900, in_ledger=True, abandoned=False),
        ),
        abandoned_inflight=3,
    )
    m = SeekMetrics()
    m.observe("acme", cut, latency_s=2.5)
    assert value(m, "seek_llm_calls_cut_total", role="answerer") == 1
    assert value(m, "seek_llm_calls_cut_total", role="questioner") == 1
    assert value(m, "seek_llm_calls_abandoned_total") == 1
    assert value(m, "seek_llm_calls_cost_unknown_total") == 1
    assert value(m, "seek_llm_abandoned_inflight") == 3


def test_late_telemetry_of_abandoned_calls_is_a_metric() -> None:
    out, _, _ = run(req())
    late = dataclasses.replace(out, late_dropped_total=2, late_usd_total=0.5)
    m = SeekMetrics()
    m.observe("acme", late, latency_s=1.0)
    assert value(m, "seek_llm_late_telemetry_dropped") == 2
    assert value(m, "seek_llm_late_telemetry_usd") == 0.5


def test_answers_opening_with_the_evidence_are_counted() -> None:
    m = SeekMetrics()
    meta, _, _ = run(req(), dict(HAPPY, answerer=["Based on the evidence, Eberhard [E1]."]))
    direct, _, _ = run(req())
    m.observe("acme", meta, latency_s=0.1)
    m.observe("acme", direct, latency_s=0.1)
    assert value(m, "seek_meta_opening_total") == 1


def test_unhedged_meta_openings_are_counted_apart_from_the_raw_count() -> None:
    m = SeekMetrics()
    hedge, _, _ = run(req(), dict(HAPPY, answerer=["The evidence does not settle it [E1]."]))
    meta, _, _ = run(req(), dict(HAPPY, answerer=["The evidence shows Eberhard [E1]."]))
    m.observe("acme", hedge, latency_s=0.1)
    m.observe("acme", meta, latency_s=0.1)
    assert value(m, "seek_meta_opening_total") == 2
    assert value(m, "seek_meta_opening_unhedged_total") == 1


def test_attribution_coverage_and_failures_are_observed() -> None:
    from tests.seek.test_driver import ATTRIBUTED

    m = SeekMetrics()
    ok, _, _ = run(req(), ATTRIBUTED, cfg=Settings(answerer_mode="attributed"))
    failed, _, _ = run(
        req(), dict(ATTRIBUTED, attributor=["no json"]), cfg=Settings(answerer_mode="attributed")
    )
    plain, _, _ = run(req())
    for out in (ok, failed, plain):
        m.observe("acme", out, latency_s=0.1)
    assert value(m, "seek_attribution_coverage_count") == 1
    assert value(m, "seek_attribution_coverage_sum") == 1.0
    assert value(m, "seek_attribution_claim_coverage_count") == 1
    assert value(m, "seek_attribution_claim_coverage_sum") == 1.0
    assert value(m, "seek_attribution_failures_total") == 1
    assert value(m, "seek_attribution_claim_coverage_verified_count") == 1
    assert value(m, "seek_attribution_claim_coverage_verified_sum") == 1.0
    assert value(m, "seek_attribution_supported_or_disclosed_count") == 1
    assert value(m, "seek_attribution_supported_or_disclosed_sum") == 1.0


def test_attribution_re_asks_are_counted() -> None:
    from tests.seek._attr import claim_numbers, reply, row
    from tests.seek.test_driver import ATTRIBUTED

    def unresolved(prompt: str) -> str:
        return reply(*(row(j) for j in claim_numbers(prompt)))

    m = SeekMetrics()
    script = dict(ATTRIBUTED, attributor=unresolved)
    out, _, _ = run(req(), script, cfg=Settings(answerer_mode="attributed"))
    m.observe("acme", out, latency_s=0.1)
    assert value(m, "seek_attribution_reasks_total") == 1
    assert value(m, "seek_attribution_reasks_skipped_total") == 0


def test_grounding_asks_are_counted() -> None:
    from tests.seek.test_driver import CTX

    m = SeekMetrics()
    plain, _, _ = run(req())
    m.observe("acme", plain, latency_s=1.0)
    assert value(m, "seek_grounding_asks_total") == 0
    grounded, _, _ = run(req(context=CTX))
    m.observe("acme", grounded, latency_s=1.0)
    assert value(m, "seek_grounding_asks_total") == 1


def test_questioner_re_asks_are_counted() -> None:
    m = SeekMetrics()
    out, _, _ = run(req(), dict(HAPPY, inquirer=["prose", "more prose"]))
    m.observe("acme", out, latency_s=0.1)
    assert value(m, "seek_questioner_reasks_total") == 1
    assert value(m, "seek_malformed_total") == 1


def test_skipped_questioner_re_asks_are_counted_apart() -> None:
    from tests.seek.test_driver import clocked

    now = [1000.0]
    out, _, _ = run(
        req(limits={"deadline_ms": 20000}),
        dict(HAPPY, inquirer=["prose", "unused"]),
        cfg=Settings(turn_estimate_s=6.0),
        clock=lambda: now[0],
        on_call=clocked(now, {"inquirer": 9.0}),
    )
    m = SeekMetrics()
    m.observe("acme", out, latency_s=0.1)
    assert value(m, "seek_questioner_reasks_skipped_total") == 1
    assert value(m, "seek_questioner_reasks_total") == 0


def test_attribution_abstentions_are_counted() -> None:
    from tests.seek.test_driver import ATTRIBUTED

    m = SeekMetrics()
    script = dict(
        ATTRIBUTED,
        answerer=["Martin Eberhard founded Tesla. The evidence does not state who else did."],
    )
    out, _, _ = run(req(), script, cfg=Settings(answerer_mode="attributed"))
    m.observe("acme", out, latency_s=0.1)
    assert value(m, "seek_attribution_abstentions_total") == 1


def test_dossier_runs_checks_and_drops_are_counted() -> None:
    m = SeekMetrics()
    base, _, _ = run(req())
    m.observe("acme", base, latency_s=0.1)  # another format: nothing of the dossier's moves
    assert b"seek_dossier_total{" not in m.render()[0]
    record = {
        "status": "ok",
        "complete": True,
        "checks_returned": {"applies": 2, "maybe": 1},
        "dropped_unquoted": 1,
        "dropped_repeated": 0,
        "dropped_over_limit": 3,
        "instructions_dropped": 1,
        "unverified_values": ["HR-9"],
        "calls": {"planner": 1, "assessor": 1, "assessor_backup": 1},
    }
    m.observe("acme", dataclasses.replace(base, dossier=record), latency_s=0.1)
    m.observe(
        "acme",
        dataclasses.replace(base, dossier={"status": "fallback", "complete": False}),
        latency_s=0.1,
    )
    assert value(m, "seek_dossier_total", status="ok", complete="true") == 1
    assert value(m, "seek_dossier_total", status="fallback", complete="false") == 1
    assert value(m, "seek_dossier_checks_total", verdict="applies") == 2
    assert value(m, "seek_dossier_checks_total", verdict="maybe") == 1
    assert value(m, "seek_dossier_dropped_total", why="unquoted") == 1
    assert value(m, "seek_dossier_dropped_total", why="over_limit") == 3
    assert value(m, "seek_dossier_dropped_total", why="instruction") == 1
    assert b'why="repeated"' not in m.render()[0]
    asked = "true" if base.response.usage.questions else "false"
    assert value(m, "seek_dossier_questions_total", asked=asked) == 2
    assert value(m, "seek_dossier_backup_total", role="assessor") == 1
    assert b'seek_dossier_backup_total{role="planner"}' not in m.render()[0]
    assert value(m, "seek_dossier_unverified_values_total") == 1
