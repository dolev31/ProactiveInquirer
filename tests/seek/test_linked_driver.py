"""The `linked` phase inside `SeekDriver.execute` (docs/SEEK_LINKED.md), with the
fake models and sources of test_driver.py and a fake document source (`_linked_fixtures`).

"Off is identical" is test_linked_off.py's (goldens recorded at the commit before this work).
Here: ON changes nothing but adds the block, the phase calls no model, reads only the evidence,
degrades inside the deadline, and its failure never fails the run.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.seek._anticipate_base import HOSTED, NEED, TENANT
from tests.seek._linked_fixtures import Doc, catalog_source
from tests.seek.test_anticipate_driver import PHASE as ANTICIPATE_SCRIPT
from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import HAPPY, STOP, FakeFactory, FakeLLM, LLMs, ask

from pinq_service import driver as driver_mod
from pinq_service.driver import SeekDriver, SeekOutcome
from pinq_service.models import FormatError, SeekRequest, SeekResponse
from pinq_service.settings import Settings

CONTEXT = "The caller knows Tesla makes it."
MAIN_ROLES = {"inquirer", "drafter", "answerer"}

WARRANTY = Doc(
    "war-1",
    "Warranty Policy",
    "Tesla is the company that makes the Model S. Warranty claims are subject to the conditions "
    "in Export Control Procedure.",
)
EXPORT = Doc(
    "exp-1",
    "Export Control Procedure",
    "Exports of vehicles need a licence from Customs. Applications are filed within ten days.",
)
DOCS = [WARRANTY, EXPORT]
PLAIN = Doc("plain-1", "Model Facts", "Tesla is the company that makes the Model S.")


def run(
    linked: str | None = None,
    *,
    docs: list[Doc] | None = None,
    mode: str = "citing",
    extra: dict[str, Any] | None = None,
    want: dict[str, Any] | None = None,
    limits: dict[str, Any] | None = None,
    context: str = CONTEXT,
    need: str = NEED,
    on_call: Any = None,
    clock: Any = None,
    **cfg: Any,
) -> tuple[SeekOutcome, FakeLLM, FakeFactory]:
    """`_anticipate_base.off_run`'s run over the catalog source, with want.linked set."""
    script: dict[str, Any] = dict(HAPPY)
    if mode == "brief":
        script["answerer"] = brief_reply("Martin Eberhard")
        cfg.setdefault("answerer_mode", "brief")
    script.update(extra or {})
    catalog = DOCS if docs is None else docs
    factory = FakeFactory(**{"hosted:wiki": lambda n: catalog_source(n, catalog)})
    llms = LLMs(script, on_call=on_call)
    driver = SeekDriver(
        Settings(**cfg),
        source_factory=factory,
        llm_factory=llms,
        clock=clock or (lambda: 0.0),
    )
    body: dict[str, Any] = {"need": need, "context": context, "sources": [HOSTED]}
    w = dict(want or {})
    if linked is not None:
        w["linked"] = linked
    if w:
        body["want"] = w
    if limits:
        body["limits"] = limits
    out = driver.execute(SeekRequest.model_validate(body), tenant=TENANT, run_id="run-1")
    return out, llms.llm, factory


def without_linked(out: SeekOutcome) -> dict[str, Any]:
    d = out.response.model_dump(mode="json")
    d.pop("linked", None)
    return d


def source_calls(factory: FakeFactory) -> int:
    return len(factory.built["hosted:wiki"].calls)


# ------------------------------------------------------------------- on: one block, nothing else


@pytest.mark.parametrize("mode", ["citing", "brief"])
def test_on_adds_the_block_and_changes_no_other_byte_of_the_response(mode: str) -> None:
    off, _, _ = run(None, mode=mode)
    on, _, _ = run("on", mode=mode)
    assert "linked" not in off.response.model_dump(mode="json")
    assert without_linked(on) == off.response.model_dump(mode="json")  # frozen clock: all of it
    assert on.response.model_dump_json().count('"linked"') == 1
    b = on.response.linked
    assert b is not None and b.status == "ok" and b.version == "linked-v1"
    assert (b.found, b.shown, b.tool_calls) == (1, 1, 1)
    (link,) = b.links
    assert (link.status, link.target_doc_id, link.quote) == ("found", "exp-1", EXPORT.text)
    assert (link.source_doc_id, link.kind) == ("war-1", "subject_to")


def test_on_leaves_the_answer_the_evidence_the_trail_and_the_counts_as_off_has_them() -> None:
    off, _, _ = run(None)
    on, _, _ = run("on")
    a, b = on.response, off.response
    assert a.answer == b.answer and a.evidence == b.evidence and a.trail == b.trail
    assert (a.stop_reason, a.open_questions, a.warnings) == (
        b.stop_reason,
        b.open_questions,
        b.warnings,
    )
    assert a.usage == b.usage  # questions, tool_calls, tokens, cost, latency stages, models
    assert (on.stop_cause, on.cut, on.error) == (off.stop_cause, off.cut, off.error)
    # the caller's context is asked first (a grounding ask), then the run's own two questions
    assert len(a.trail) == 3 and a.usage.questions == 3 and a.usage.tool_calls == 3
    assert a.usage.grounding_asks == 1


# What an ordinary (citing or brief) format returned for `run("on")` before
# the evidence-format fix to `already_read` (the sha of the block's canonical JSON, of the stored
# `seek_linked` record, and of the `Linked:` text). The fix is about what the caller was SHOWN;
# these formats show the whole pack, so nothing here may move.
ORDINARY_BLOCK_SHA = (
    "b3978d33643fd9fbc61efad56d36993e360eb3e639b44b8c3bb141e379f90300"  # pragma: allowlist secret
)
ORDINARY_RECORD_SHA = (
    "8be9edee30a4747fa04139b6a73f9378f53cc0e124a7267be392545218707c0a"  # pragma: allowlist secret
)
ORDINARY_TEXT_SHA = (
    "4263d51d2bb87c2c95b4115bada4d1485f0bbf055c47971a9cc89c878003731d"  # pragma: allowlist secret
)


@pytest.mark.parametrize("mode", ["citing", "brief"])
def test_an_ordinary_formats_block_record_and_text_are_the_commit_befores(mode: str) -> None:
    from tests.seek._anticipate_base import canon, sha

    from pinq_service.brief_render import render_linked

    out, _, _ = run("on", mode=mode)
    block = out.response.linked
    assert block is not None
    assert sha(canon(block.model_dump(mode="json"))) == ORDINARY_BLOCK_SHA
    assert sha(canon(out.persistence_record()["seek_linked"])) == ORDINARY_RECORD_SHA
    assert sha(render_linked(block) or "") == ORDINARY_TEXT_SHA
    assert all(ln.source_shown is None for ln in block.links)
    assert "source_shown" not in out.response.model_dump_json()  # absent, not null


def test_the_phase_calls_no_model_and_the_bill_does_not_move() -> None:
    off, _, _ = run(None)
    on, llm, _ = run("on")
    assert set(llm.prompts) == MAIN_ROLES
    assert on.response.usage.tokens_by_role == off.response.usage.tokens_by_role
    assert on.response.usage.cost_usd == off.response.usage.cost_usd
    assert on.phase_calls == ()
    rec = on.persistence_record()
    assert "seek_phase_calls" not in rec  # nothing to bill: no model call


def test_the_stored_record_gains_seek_linked_and_nothing_else() -> None:
    off, _, _ = run(None)
    on, _, _ = run("on")
    rec, rec_off = on.persistence_record(), off.persistence_record()
    assert set(rec) - set(rec_off) == {"seek_linked"} and set(rec_off) <= set(rec)
    for key in set(rec_off) - {"response"}:
        assert rec[key] == rec_off[key], key  # the trajectory, the hashes, the efforts: as off
    stored = dict(rec["response"])
    assert stored.pop("linked")["status"] == "ok"
    assert stored == rec_off["response"]
    assert SeekResponse.model_validate(rec["response"]) == on.response  # a stored run reads back
    lk = rec["seek_linked"]
    assert lk == on.linked
    assert (lk["version"], lk["status"], lk["found"], lk["shown"], lk["tool_calls"]) == (
        "linked-v1",
        "ok",
        1,
        1,
        1,
    )
    assert [t["index"] for t in lk["trail"]] == [3]  # after the run's own three questions
    assert [t["question"] for t in lk["trail"]] == ["Export Control Procedure"]
    assert EXPORT.text not in json.dumps(lk)  # ids and counts, not text
    assert "seek_linked" not in rec_off


def test_a_named_off_adds_nothing() -> None:
    off, _, f_off = run(None)
    named, _, f_named = run("off")
    assert named.response.model_dump_json() == off.response.model_dump_json()
    assert named.persistence_record()["trajectory"] == off.persistence_record()["trajectory"]
    assert "seek_linked" not in named.persistence_record() and named.linked == {}
    assert source_calls(f_named) == source_calls(f_off)


def test_the_phases_lookups_are_the_only_extra_source_calls() -> None:
    _, _, f_off = run(None)
    _, _, f_on = run("on")
    assert source_calls(f_on) == source_calls(f_off) + 1


def test_a_spent_tool_budget_does_not_stop_the_lookups_or_change_the_counts() -> None:
    off, _, _ = run(None, limits={"max_tool_calls": 2})
    on, _, _ = run("on", limits={"max_tool_calls": 2})
    assert on.response.usage.tool_calls == off.response.usage.tool_calls == 2
    assert on.response.linked is not None and on.response.linked.links[0].status == "found"


def test_include_evidence_false_hides_evidence_not_the_block() -> None:
    on, _, _ = run("on", want={"include_evidence": False})
    assert on.response.evidence_omitted and on.response.evidence == ()
    assert on.response.linked is not None and on.response.linked.shown == 1
    assert on.persistence_record()["response"]["evidence"]  # the stored run keeps it all


# ------------------------------------------------------- only the evidence is read, nothing else


def test_a_cue_in_the_need_the_context_the_questions_or_the_answer_is_not_scanned() -> None:
    cue = "subject to the conditions in Export Control Procedure"
    out, _, _ = run(
        "on",
        docs=[PLAIN],
        need=f"Who founded the company that makes the Model S? See Customs Handling Policy, {cue}.",
        context=f"See Customs Handling Policy. Pay is {cue}. Refer to POL-104.",
        extra={
            "inquirer": [ask(f"Which company makes the Model S, {cue}?"), STOP],
            "answerer": lambda prompt: f"Tesla [E1]. It is {cue}; see Customs Handling Policy.",
        },
    )
    b = out.response.linked
    assert b is not None and b.status == "ok"
    assert (b.found, b.shown, b.links) == (0, 0, ())  # an explicit empty block
    assert b.tool_calls == 0
    assert cue in out.response.answer.text or "Customs" in out.response.answer.text


def test_a_cue_in_the_evidence_alone_is_followed() -> None:
    out, _, _ = run("on", docs=[WARRANTY, EXPORT])
    assert out.response.linked is not None and out.response.linked.found == 1


# ----------------------------------------------------------------------------- the deadline


def late_after_the_answer(now: list[float], at: float) -> Any:
    def hook(role: str) -> None:
        if role == "answerer":
            now[0] = at

    return hook


def test_under_linked_min_s_it_returns_the_references_without_looking_them_up() -> None:
    now = [0.0]
    on, _, f_on = run(
        "on", on_call=late_after_the_answer(now, 52.5), clock=lambda: now[0]
    )  # 7.5 s left of 60: under linked_min_s (8)
    now_off = [0.0]
    off, _, f_off = run(
        None, on_call=late_after_the_answer(now_off, 52.5), clock=lambda: now_off[0]
    )
    assert without_linked(on) == off.response.model_dump(mode="json")
    b = on.response.linked
    assert b is not None and b.status == "partial" and b.found == 1
    (link,) = b.links
    assert (link.status, link.reason, link.resolved) == (
        "not_searched",
        "the deadline came first",
        False,
    )
    assert "7.5 s were left" in b.note and "linked_min_s" in b.note
    assert source_calls(f_on) == source_calls(f_off)  # not one source call


def test_with_the_time_left_it_looks_them_up() -> None:
    now = [0.0]
    on, _, f_on = run("on", on_call=late_after_the_answer(now, 40.0), clock=lambda: now[0])
    b = on.response.linked
    assert b is not None and b.status == "ok" and b.links[0].status == "found"


def test_past_the_cutoff_nothing_is_sent_and_the_run_is_still_whole() -> None:
    now = [0.0]
    on, _, f_on = run(
        "on",
        on_call=late_after_the_answer(now, 55.0),  # past deadline - answer_reserve_s, 5 s left
        clock=lambda: now[0],
        linked_min_s=0.0,  # the gate is open: the Resolver's own cutoff refuses
    )
    b = on.response.linked
    assert b is not None and b.status == "partial"
    assert b.links[0].status == "not_searched"
    assert on.response.stop_reason == "done" or on.response.stop_reason == "deadline"


# ------------------------------------------------------------------- a failure never fails the run


def test_a_bug_in_the_phase_is_contained_as_a_failed_block(monkeypatch: pytest.MonkeyPatch) -> None:
    off, _, _ = run(None)

    def boom(**kw: Any) -> Any:
        raise RuntimeError("secret detail that must not reach the response")

    monkeypatch.setattr(driver_mod, "run_linked", boom)
    on, _, _ = run("on")
    assert without_linked(on) == off.response.model_dump(mode="json")  # warnings included
    b = on.response.linked
    assert b is not None and b.status == "failed" and b.links == ()
    assert "RuntimeError" in b.note and "secret detail" not in on.response.model_dump_json()
    assert on.persistence_record()["seek_linked"]["status"] == "failed"


def test_no_evidence_is_a_skipped_block_and_no_lookup() -> None:
    off, _, f_off = run(None, docs=[])
    on, _, f_on = run("on", docs=[])
    assert without_linked(on) == off.response.model_dump(mode="json")
    b = on.response.linked
    assert b is not None and b.status == "skipped_no_evidence" and b.links == ()
    assert "no evidence" in b.note and source_calls(f_on) == source_calls(f_off)


# --------------------------------------------------------------------------------- with others


def test_with_also_needed_both_blocks_arrive_and_their_trails_do_not_overlap() -> None:
    script = {k: v for k, v in ANTICIPATE_SCRIPT.items()}
    off, _, _ = run(None)
    both, llm, _ = run("on", want={"anticipate": "on"}, extra=script)
    assert both.response.also_needed is not None and both.response.linked is not None
    anti = both.persistence_record()["seek_anticipation"]["trail"]
    lnk = both.persistence_record()["seek_linked"]["trail"]
    assert [t["index"] for t in anti] == [3, 4] and [t["index"] for t in lnk] == [5]
    assert both.response.trail == off.response.trail  # the run's own, both ways
    assert both.response.linked.links[0].status == "found"
    assert set(llm.prompts) == MAIN_ROLES | {"anticipator", "reader"}  # only also_needed's


# ------------------------------------------------------------------------------- the server


@pytest.mark.parametrize("mode", ["frozen", "attributed"])
@pytest.mark.parametrize("named", ["on", "off"])
def test_a_research_server_refuses_a_named_mode(mode: str, named: str) -> None:
    with pytest.raises(FormatError, match=r"research mode.*want\.linked"):
        run(named, answerer_mode=mode)
