"""The `evidence` format inside `SeekDriver.execute`: everything up to the Answerer is the run
of any format, the Answerer is not called, and the usage says so (docs/SEEK_EVIDENCE_FORMAT.md,
"What stays the same" and "Usage and cost accounting").

The fake model has no script for the answerer in these runs (`NO_ANSWERER`): a call to it is
recorded under its role, and the run would be degraded.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.seek._evidence_helpers import (
    EVIDENCE,
    NO_ANSWERER,
    Q1,
    Q2,
    factory_of,
    nothing,
    ranked_hits,
)
from tests.seek.test_driver import (
    HAPPY,
    TENANT,
    FakeFactory,
    FakeSource,
    LLMs,
    ask,
    assert_reconciles,
    req,
    run,
    settings,
)

from pinq_service import api  # noqa: F401  (api first: app imports mcp_server)
from pinq_service.driver import SeekDriver
from pinq_service.mcp_server import summary
from pinq_service.models import FormatError
from pinq_service.sources.base import ToolCall, ToolResult, error_result


def evidence_run(**kw: Any):  # type: ignore[no-untyped-def]
    kw.setdefault("script", NO_ANSWERER)
    script = kw.pop("script")
    want = {**EVIDENCE, **kw.pop("want", {})}
    request = req(want=want, **kw.pop("request", {}))
    return run(request, script, **kw)


def both(**kw: Any):  # type: ignore[no-untyped-def]
    """The same request, sources and fake model in `citing` and in `evidence`."""
    factory = kw.pop("factory", None)
    cfg = kw.pop("cfg", None)
    citing = run(req(), HAPPY, factory=factory or FakeFactory(), cfg=cfg, **kw)
    evid = evidence_run(factory=factory or FakeFactory(), cfg=cfg, script=HAPPY, **kw)
    return citing, evid


# --------------------------------------------------------------- the answerer is not called


def test_the_answerer_is_never_called_and_the_run_ends_as_any_run_does() -> None:
    out, llms, _ = evidence_run()
    assert set(llms.llm.prompts) == {"inquirer", "drafter"}  # no "answerer", no repair
    r = out.response
    assert r.stop_reason == "done" and out.stop_cause == "done" and out.cut is False
    assert out.error == ""
    assert not any("answer" in w for w in r.warnings)


def test_no_answer_is_the_empty_unproduced_hedged_answer_with_a_retrieval_block() -> None:
    out, _, _ = evidence_run()
    r = out.response
    assert (r.answer.text, r.answer.citations, r.answer.hedged, r.answer.produced) == (
        "",
        (),
        True,
        False,
    )
    assert dict(r.answer.citation_map) == {} and r.answer.claims == ()
    assert r.brief is None and r.also_needed is None
    assert r.retrieval is not None and r.retrieval.answer == "not_requested"
    assert r.retrieval.complete is True and r.retrieval.incomplete_cause is None
    assert r.evidence_omitted is False


def test_the_format_is_recorded_and_no_answer_prompt_or_template_is_claimed() -> None:
    out, _, _ = evidence_run()
    rec = out.persistence_record()
    assert rec["seek_answer_format"] == "evidence"
    assert rec["seek_answer_template"] == "n/a"
    assert rec["seek_brief"] == {} and rec["seek_attribution"] == {}
    citing, _, _ = run(req(), HAPPY)
    assert set(out.prompt_hashes) < set(citing.prompt_hashes)  # a strict subset: nothing added
    assert "nonce_scheme" not in out.prompt_hashes  # no answer prompt was rendered
    assert set(citing.prompt_hashes) - set(out.prompt_hashes) >= {"nonce_scheme"}
    assert "answerer" not in out.reasoning_effort  # configured for a role that never ran


# ------------------------------------------------------------------- the same run up to there


def test_the_questions_the_evidence_the_trail_and_the_stop_are_the_run_of_the_other_format() -> (
    None
):
    (citing, _, _), (evid, _, _) = both()
    c, e = citing.response, evid.response
    assert [t.model_dump() for t in e.trail] == [t.model_dump() for t in c.trail]
    assert e.stop_reason == c.stop_reason == "done"
    assert e.open_questions == c.open_questions
    assert e.usage.questions == c.usage.questions and e.usage.tool_calls == c.usage.tool_calls
    assert e.usage.grounding_asks == c.usage.grounding_asks
    # nothing is cut at the default bound: the digest is the pack, in trail order
    assert {x.id: x for x in e.evidence} == {x.id: x for x in citing.evidence_full}
    assert evid.evidence_full == citing.evidence_full  # the stored pack is the whole pack
    a, b = citing.persistence_record(), evid.persistence_record()
    assert a["trajectory"]["turns"] == b["trajectory"]["turns"]
    assert a["trajectory"]["evidence"] == b["trajectory"]["evidence"]
    assert a["trajectory"]["final_draft"] == b["trajectory"]["final_draft"]
    assert (a["seek_stop_cause"], a["seek_cut"], a["seek_error"]) == (
        b["seek_stop_cause"],
        b["seek_cut"],
        b["seek_error"],
    )
    assert e.warnings == tuple(w for w in c.warnings if "citations" not in w)


def test_the_models_asked_the_same_questions_in_the_same_words() -> None:
    (_, citing_llms, _), (_, evid_llms, _) = both()
    for role in ("inquirer", "drafter"):
        assert evid_llms.llm.prompts[role] == citing_llms.llm.prompts[role], role
    assert "answerer" in citing_llms.llm.prompts and "answerer" not in evid_llms.llm.prompts


def test_the_deadline_cutoff_leaves_the_same_time_to_ask() -> None:
    """answer_reserve_s is still reserved: the formats differ after the loop, not in how long
    the Questioner may ask (test_driver's injected-clock run, in both formats)."""
    asks = [ask(f"q{i}") for i in range(8)]

    def go(fmt_kw: dict[str, Any]):  # type: ignore[no-untyped-def]
        now = [1000.0]

        def tick(role: str) -> None:
            if role == "inquirer":
                now[0] += 3.0

        common: dict[str, Any] = dict(
            clock=lambda: now[0],
            cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
            on_call=tick,
        )
        if fmt_kw:
            return evidence_run(
                request={"limits": {"deadline_ms": 10000}},
                script=dict(NO_ANSWERER, inquirer=list(asks)),
                **common,
            )
        return run(req(limits={"deadline_ms": 10000}), dict(HAPPY, inquirer=list(asks)), **common)

    citing, c_llms, _ = go({})
    evid, e_llms, _ = go({"evidence": True})
    assert evid.response.stop_reason == citing.response.stop_reason == "deadline"
    assert len(e_llms.llm.prompts["inquirer"]) == len(c_llms.llm.prompts["inquirer"]) == 1


# --------------------------------------------------------------------------- usage is honest


def test_the_skipped_answerer_has_no_usage_not_a_zero() -> None:
    (citing, _, _), (evid, _, _) = both(usd=0.01)
    c, e = citing.response.usage, evid.response.usage
    assert set(c.tokens_by_role) - set(e.tokens_by_role) == {"answerer"}
    assert set(e.tokens_by_role) <= set(c.tokens_by_role)
    assert "answerer" not in e.tokens_by_role
    assert "answerer" not in e.latency_ms_by_stage
    assert "answerer" not in e.models and "answerer_repair" not in e.models
    assert "answerer" not in e.cut_calls_by_role
    for role in e.tokens_by_role:  # the roles that ran, ran identically
        assert e.tokens_by_role[role] == c.tokens_by_role[role]
    assert e.models == {k: v for k, v in c.models.items() if k != "answerer"}
    # one fake call of 0.01 USD fewer, and no more: the cost is the calls that were made
    n_answerer_calls = sum(1 for call in citing.trajectory.calls if call.actor == "answerer")
    assert n_answerer_calls == 1
    assert round(c.cost_usd - e.cost_usd, 6) == 0.01
    assert e.cost_usd == round(sum(call.usd for call in evid.trajectory.calls), 6)
    assert not any(call.actor == "answerer" for call in evid.trajectory.calls)


def test_the_evidence_run_reconciles_and_its_terminal_usage_lacks_exactly_the_answer_call() -> None:
    """`test_turn_usage_is_real_not_a_zero_stamp`'s lesson: usage is the ledger's rows, never a
    stamp. The citing run's terminal usage is the evidence run's plus one answer call."""
    (citing, _, _), (evid, _, _) = both(usd=0.01)
    assert_reconciles(evid.trajectory)
    assert evid.trajectory.usage.usd == pytest.approx(sum(c.usd for c in evid.trajectory.calls))
    c, e = citing.trajectory.terminal_usage, evid.trajectory.terminal_usage
    assert (
        c.n_calls - e.n_calls,
        c.tok_prompt - e.tok_prompt,
        c.tok_completion - e.tok_completion,
    ) == (
        1,
        10,
        3,
    )  # the fake model bills 10 + 3 tokens a call
    assert round(c.usd - e.usd, 6) == 0.01
    assert len(citing.trajectory.calls) - len(evid.trajectory.calls) == 1


# ---------------------------------------------------------------------- the digest in a run


def test_the_digest_follows_the_trail_and_states_its_sizes() -> None:
    out, _, _ = evidence_run(factory=factory_of(ranked_hits(per_call=3, size=100)))
    r = out.response
    ids_by_q = [t.new_evidence_ids for t in r.trail]
    assert [e.id for e in r.evidence] == [i for ids in ids_by_q for i in ids]
    assert [e.found_by_question for e in r.evidence] == sorted(
        e.found_by_question for e in r.evidence
    )
    rt = r.retrieval
    assert rt is not None
    assert (rt.items_available, rt.items_returned) == (6, 6)  # two questions x three passages
    assert (rt.chars_available, rt.chars_returned) == (600, 600)
    assert rt.budget_chars == 6000


def test_a_pack_over_the_bound_is_cut_by_the_bound_and_the_cut_is_announced() -> None:
    cfg = settings(evidence_digest_chars=250)
    out, _, _ = evidence_run(factory=factory_of(ranked_hits(per_call=5, size=100)), cfg=cfg)
    r = out.response
    rt = r.retrieval
    assert rt is not None
    assert rt.budget_chars == 250 and rt.chars_returned <= 250
    assert sum(len(e.text) for e in r.evidence) == rt.chars_returned == 200
    assert (rt.items_available, rt.items_returned) == (10, 2)  # two questions x k=5 passages
    assert rt.chars_available == 1000
    # the whole pack stays in the stored run and in the trajectory: nothing is lost to the cut
    assert len(out.evidence_full) == 10 == len(out.trajectory.evidence.units)
    assert len(out.persistence_record()["trajectory"]["evidence"]["units"]) == 10
    text = summary(r)
    assert "Evidence: 2 of 10 passages, 200 of 1000 characters" in text
    assert "Cut: 8 of 10 passages are not shown" in text and "250 characters" in text


def test_the_first_question_of_the_trail_is_represented_before_the_second_gets_a_second_passage() -> (
    None
):
    cfg = settings(evidence_digest_chars=300)  # three passages of 100
    out, _, _ = evidence_run(
        factory=factory_of(ranked_hits(per_call=5, size=100)),
        cfg=cfg,
    )
    assert [t.question for t in out.response.trail] == [Q1, Q2]
    # rank 0 of both questions, then rank 1 of the first
    assert [e.found_by_question for e in out.response.evidence] == [0, 0, 1]
    assert [e.id for e in out.response.evidence][:2] == list(
        out.response.trail[0].new_evidence_ids[:2]
    )


# ---------------------------------------------------------- the adversarial runs: nothing found


def test_a_run_that_finds_nothing_has_an_explicit_empty_digest() -> None:
    out, llms, _ = evidence_run(factory=factory_of(nothing))
    r = out.response
    assert r.evidence == () and r.retrieval is not None
    assert (r.retrieval.items_available, r.retrieval.items_returned) == (0, 0)
    assert r.retrieval.complete is True
    assert r.open_questions == tuple(t.question for t in r.trail) != ()  # all unresolved
    assert "answerer" not in llms.llm.prompts
    text = summary(r)
    assert "Evidence: none. Nothing was found in the sources" in text
    assert "Unresolved (these questions added no new evidence)" in text
    assert_reconciles(out.trajectory)


def test_a_run_whose_sources_failed_does_not_say_the_information_is_missing() -> None:
    def broken(call: ToolCall, t: float) -> ToolResult:
        return error_result(call, "boom")

    out, _, _ = evidence_run(factory=factory_of(broken))
    text = summary(out.response)
    assert out.response.evidence == ()
    assert "Search problems:" in text
    assert "does not show the information is missing" in text
    assert "Nothing was found in the sources" not in text


def test_a_run_that_ends_unresolved_lists_what_it_could_not_resolve() -> None:
    def second_only(call: ToolCall, t: float) -> ToolResult:
        if "Tesla" in str(call.arguments.get("query")):
            return ranked_hits(2, 80)(call, t)
        return ToolResult(call=call, items=())

    out, _, _ = evidence_run(factory=factory_of(second_only))
    r = out.response
    assert r.open_questions == (Q1,)
    assert [t.question for t in r.trail] == [Q1, Q2]
    text = summary(r)
    assert f'Unresolved (these questions added no new evidence): "{Q1}"' in text
    assert f'Q1 "{Q1}": no new evidence' in text


# ------------------------------------------------------------ the adversarial runs: deadline


def test_a_deadline_hit_run_says_the_search_did_not_finish_and_calls_no_answerer() -> None:
    now = [1000.0]

    def tick(role: str) -> None:
        if role == "inquirer":
            now[0] += 3.0

    out, llms, _ = evidence_run(
        request={"limits": {"deadline_ms": 10000}},
        script=dict(NO_ANSWERER, inquirer=[ask(f"q{i}") for i in range(8)]),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        on_call=tick,
    )
    r = out.response
    assert r.stop_reason == "deadline"
    assert r.retrieval is not None and r.retrieval.complete is False
    assert r.retrieval.incomplete_cause == "deadline"
    assert "answerer" not in llms.llm.prompts
    assert not any("answer" in w and "deadline" in w for w in r.warnings)  # no answer was due
    assert "The search did not finish" in summary(r)
    assert_reconciles(out.trajectory)


def test_a_run_whose_sources_took_all_the_time_returns_an_empty_unfinished_digest() -> None:
    now = [1000.0]

    class SlowOpen(FakeSource):
        def open(self) -> list[Any]:
            now[0] += 5.0  # deadline 10 s, reserve 6 s: the cutoff (1004) passes while opening
            return super().open()

    llms = LLMs(NO_ANSWERER)
    d = SeekDriver(
        settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        source_factory=FakeFactory(**{"hosted:wiki": lambda n: SlowOpen(n)}),
        llm_factory=llms,
        clock=lambda: now[0],
    )
    out = d.execute(req(want=EVIDENCE, limits={"deadline_ms": 10000}), tenant=TENANT, run_id="r")
    r = out.response
    assert r.stop_reason == "deadline" and r.trail == ()
    assert r.retrieval is not None and r.retrieval.complete is False
    assert (r.retrieval.items_available, r.retrieval.items_returned) == (0, 0)
    assert llms.llm.n == 0  # no model call at all
    assert any("opening the sources" in w for w in r.warnings)
    assert "Evidence: none. The search was cut before it found anything" in summary(r)


def test_a_degraded_run_keeps_the_evidence_and_says_why_the_search_is_incomplete() -> None:
    calls = [0]

    def flaky(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:
            raise TimeoutError("drafter slow")
        return "draft"

    script = dict(NO_ANSWERER, drafter=flaky)
    out, llms, _ = evidence_run(script=script, factory=factory_of(ranked_hits(2, 80)))
    r = out.response
    assert r.stop_reason == "degraded" and out.cut is True and out.error == "TimeoutError"
    assert r.retrieval is not None and r.retrieval.complete is False
    assert r.retrieval.incomplete_cause == "drafter failed"
    assert len(r.evidence) > 0  # what was gathered is returned
    assert "answerer" not in llms.llm.prompts
    assert any(
        "the drafter failed (TimeoutError)" in w and "evidence gathered so far is returned" in w
        for w in r.warnings
    )
    assert not any("answer was not written" in w for w in r.warnings)  # none was due


# ---------------------------------------------------------------------------- the refusals


def test_the_driver_refuses_what_the_format_cannot_serve_before_any_work() -> None:
    for want in (
        {"include_evidence": False},
        {"anticipate": "on"},
        {"anticipate": "control"},
        {"brief_rule": "best"},
    ):
        with pytest.raises(FormatError):
            evidence_run(want=want)
    with pytest.raises(FormatError):
        evidence_run(cfg=settings(answerer_mode="frozen"))


def test_a_script_that_would_answer_is_never_asked_to() -> None:
    out, llms, _ = evidence_run(script=dict(HAPPY, answerer=["SHOULD NOT BE USED"]))
    assert "answerer" not in llms.llm.prompts
    assert out.response.answer.text == ""
