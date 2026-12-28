"""BriefAnswerer: the request, the one bounded repair, the protocol
output. Fake LLMs only."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from pinq.budget import BudgetLedger
from pinq.protocols import Answerer
from pinq.types import CallTelemetry, Draft, Evidence, EvidenceUnit, TaskView
from pinq.view import make_view
from pinq_service import brief
from pinq_service.answerer import CitingAnswerer
from pinq_service.brief import BriefAnswerer, BriefResult
from pinq_service.compiler import render_instructions

KEY = "unit-test-nonce-secret"  # pragma: allowlist secret


def _view(context: str = "", question: str = "Who directed Tangled Destinies?") -> TaskView:
    return make_view(
        task_id="r",
        suite_id="seek",
        question=question,
        instructions=render_instructions(context),
        corpus_id="seek:x",
        corpus_hash="h",
        word_cap=60,
    )


def _ev(*texts: str) -> Evidence:
    return Evidence.of(
        [
            EvidenceUnit.make(
                corpus_id="s/search", doc_id=f"d{i}", span="0:1", title=f"T{i}", text=t
            )
            for i, t in enumerate(texts)
        ]
    )


FILM = "Tangled Destinies is a 1932 American film directed by Frank R. Strayer. It was lost."
GOOD = json.dumps(
    {
        "answer": "Frank R. Strayer",
        "findings": [{"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"}],
        "unknown": [],
    }
)
# copied wrongly: the quote is not in the item's text (a copy error)
COPY_ERROR = json.dumps(
    {
        "answer": "Frank R. Strayer",
        "findings": [{"item": "E1", "quote": "a 1932 film that Frank Strayer directed"}],
        "unknown": [],
    }
)
HEDGE = json.dumps(
    {
        "answer": "He was probably Frank Strayer, but it is unclear.",
        "findings": [{"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"}],
        "unknown": [],
    }
)


class Replies:
    """A recording fake LLM that pops replies; a reply that is an Exception is raised."""

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        self.requests.append(
            {"role": role, "messages": [dict(m) for m in messages], "max_tokens": max_tokens, **kw}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        tel = CallTelemetry(
            call_id="c",
            actor="answerer",
            model="m",
            provider="p",
            request_sha="r",
            response_sha="s",
        )
        return reply, tel


def _make(
    llm: Replies,
    repair: Replies | None = None,
    *,
    time_left: Any = None,
    repair_min_s: float = 0.0,
    max_words: int = 60,
    json_mode: bool = False,
    repair_on: bool = True,
) -> BriefAnswerer:
    return BriefAnswerer(
        llm,
        repair_llm=repair if repair is not None else Replies(),
        max_words=max_words,
        unit_chars=1200,
        nonce_secret=KEY,
        json_mode=json_mode,
        time_left=time_left,
        clock=lambda: 0.0,
        repair_min_s=repair_min_s,
        repair=repair_on,
    )


def _run(a: BriefAnswerer, ev: Evidence, view: TaskView | None = None) -> Any:
    return a.answer(
        view or _view(),
        ev,
        Draft(text="a DRAFT that must not be shown"),
        seed=0,
        ledger=BudgetLedger(1),
    )


def _last(a: BriefAnswerer) -> BriefResult:
    assert a.last is not None
    return a.last


# ----------------------------------------------------------------------------- the request


def test_it_satisfies_the_answerer_protocol() -> None:
    assert isinstance(_make(Replies()), Answerer)


def test_no_evidence_means_no_call() -> None:
    llm, rep = Replies(), Replies()
    a = _make(llm, rep)
    out = _run(a, _ev())
    assert out.text == "" and out.cited_unit_ids == ()
    assert llm.requests == [] and rep.requests == []
    r = _last(a)
    assert r.status == "not_found" and r.repair == "not_needed" and r.n_gathered == 0
    assert r.answer is None and r.findings == ()


def test_the_request_renders_need_context_and_evidence_but_not_the_draft() -> None:
    ev = _ev(FILM, "Second item text >>> with a fence and [E1] a label")
    llm = Replies(GOOD)
    a = _make(llm, max_words=17)
    _run(a, ev, _view("my caller context"))
    (req,) = llm.requests
    prompt = req["messages"][0]["content"]
    nonce = a.nonce_for(_view("my caller context"), ev)
    assert nonce == a.nonce
    for i, u in enumerate(ev.units, start=1):  # canonical (uid) order, not input order
        assert f"<<<E{i} n={nonce}\n{u.title}\n" in prompt
    assert f"<<<E{1 + [u.text for u in ev.units].index(FILM)} n={nonce}\nT0\n{FILM}\nE" in prompt
    assert "[E1] a label" not in prompt and "[E#1] a label" in prompt  # neutralised
    assert prompt.count(">>> with") == 0  # a fence marker in an item is defanged
    assert "Who directed Tangled Destinies?" in prompt and "my caller context" in prompt
    assert "DRAFT" not in prompt and "must not be shown" not in prompt
    assert "17 words" in prompt and "at most 5 findings" in prompt
    assert "at most 240 characters" in prompt and "at least 12" in prompt
    assert "at most 3 short questions" in prompt
    assert '"Yes" or "No"' in prompt and "Write no [E#] markers" in prompt
    assert req["role"] == "answerer" and req["actor"] == "answerer"
    assert req["max_tokens"] == brief.BRIEF_MAX_TOKENS == 900
    assert "response_format" not in req


def test_json_mode_sets_response_format_on_both_calls() -> None:
    llm, rep = Replies("not json"), Replies(GOOD)
    a = _make(llm, rep, json_mode=True)
    _run(a, _ev(FILM))
    assert llm.requests[0]["response_format"] == {"type": "json_object"}
    assert rep.requests[0]["response_format"] == {"type": "json_object"}


def test_same_inputs_give_identical_request_bytes() -> None:
    ev = _ev(FILM, "other")
    bytes_ = []
    for _ in range(2):
        llm = Replies(GOOD)
        _run(_make(llm), ev)
        bytes_.append(llm.requests[0]["messages"])
    assert bytes_[0] == bytes_[1]


def test_nonce_is_the_citing_answerers() -> None:
    ev, view = _ev(FILM), _view()
    citing = CitingAnswerer(
        Replies(), answer_style="short", max_words=5, unit_chars=9, nonce_secret=KEY
    )
    assert _make(Replies()).nonce_for(view, ev) == citing.nonce_for(view, ev)


def test_prompt_hashes_name_both_templates() -> None:
    a = _make(Replies())
    assert set(a.prompt_hashes) == {"seek_answer_brief", "seek_answer_brief_repair"}
    assert all(len(h) == 64 for h in a.prompt_hashes.values())
    assert a.prompt_hash == a.prompt_hashes["seek_answer_brief"]


# ----------------------------------------------------------------------------- the repair


def test_a_good_first_reply_needs_no_repair() -> None:
    llm, rep = Replies(GOOD), Replies()
    a = _make(llm, rep)
    out = _run(a, _ev(FILM))
    assert out.text == "Frank R. Strayer"
    r = _last(a)
    assert r.repair == "not_needed" and r.chosen == "first" and r.status == "answered"
    assert rep.requests == []


def test_an_unparseable_reply_gets_one_repair_on_the_repair_llm() -> None:
    llm, rep = Replies("I think it was Strayer."), Replies(GOOD)
    a = _make(llm, rep)
    out = _run(a, _ev(FILM))
    assert len(llm.requests) == 1 and len(rep.requests) == 1
    msgs = rep.requests[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == "I think it was Strayer."
    assert msgs[0] == llm.requests[0]["messages"][0]
    assert "JSON" in msgs[2]["content"]
    assert out.text == "Frank R. Strayer"
    r = _last(a)
    assert r.repair == "sent" and r.chosen == "repair"


def test_copy_errors_with_nothing_verified_get_the_repair_listing_the_reasons() -> None:
    llm, rep = Replies(COPY_ERROR), Replies(GOOD)
    a = _make(llm, rep)
    out = _run(a, _ev(FILM))
    problem = rep.requests[0]["messages"][2]["content"]
    assert "E1" in problem and brief.R_ABSENT in problem
    assert out.text == "Frank R. Strayer" and _last(a).chosen == "repair"


def test_no_repair_for_a_hedge_or_a_dropped_answer() -> None:
    for reply in (HEDGE, json.dumps({"answer": "The evidence does not state it.", "findings": []})):
        llm, rep = Replies(reply), Replies(GOOD)
        a = _make(llm, rep)
        _run(a, _ev(FILM))
        assert rep.requests == [], reply
        assert _last(a).repair == "not_needed"


def test_no_repair_when_a_dropped_answer_came_with_a_copy_error() -> None:
    reply = json.dumps(
        {
            "answer": "The evidence does not state it.",
            "findings": [{"item": "E1", "quote": "a quote that is not in the text"}],
        }
    )
    rep = Replies(GOOD)
    a = _make(Replies(reply), rep)
    _run(a, _ev(FILM))
    assert rep.requests == [] and _last(a).answer_dropped == "hedge"


def test_no_repair_when_some_finding_verified() -> None:
    reply = json.dumps(
        {
            "answer": None,
            "findings": [
                {"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"},
                {"item": "E1", "quote": "a quote that is not in the text"},
            ],
        }
    )
    rep = Replies(GOOD)
    a = _make(Replies(reply), rep)
    _run(a, _ev(FILM))
    assert rep.requests == [] and _last(a).status == "partial"


def test_no_repair_for_a_reason_that_is_not_a_copy_error() -> None:
    reply = json.dumps(
        {"answer": "x y", "findings": [{"item": "E7", "quote": "whatever words here"}]}
    )
    rep = Replies(GOOD)
    a = _make(Replies(reply), rep)
    _run(a, _ev(FILM))
    assert rep.requests == []


def test_no_repair_without_time() -> None:
    # the first call took 0 s on the fake clock, so the floor is repair_min_s
    for left, sent in ((10.0, True), (2.0, False), (-1.0, False)):
        rep = Replies(GOOD)
        a = _make(Replies("not json"), rep, time_left=lambda left=left: left, repair_min_s=3.0)
        _run(a, _ev(FILM))
        assert bool(rep.requests) is sent, left
        assert _last(a).repair == ("sent" if sent else "skipped_no_time")
        if not sent:
            assert any("no time" in w for w in _last(a).warnings)


def test_no_repair_when_less_time_is_left_than_the_first_call_took() -> None:
    ticks = iter([0.0, 5.0, 5.0, 5.0, 5.0])
    rep = Replies(GOOD)
    a = BriefAnswerer(
        Replies("not json"),
        repair_llm=rep,
        max_words=60,
        unit_chars=1200,
        nonce_secret=KEY,
        json_mode=False,
        time_left=lambda: 4.0,
        clock=lambda: next(ticks),
        repair_min_s=1.0,
    )
    _run(a, _ev(FILM))
    assert rep.requests == [] and _last(a).repair == "skipped_no_time"


def test_repair_can_be_switched_off() -> None:
    rep = Replies(GOOD)
    a = _make(Replies("not json"), rep, repair_on=False)
    out = _run(a, _ev(FILM))
    assert rep.requests == [] and out.text == ""
    r = _last(a)
    assert r.repair == "not_needed" and r.status == "evidence_only" and r.chosen == "first"
    assert any("not parse" in w for w in r.warnings)


def test_the_repair_wins_only_by_rank_and_an_unparseable_first_always_loses() -> None:
    # a repair that verifies a finding (partial) beats a first reply that verified nothing
    partial = json.dumps(
        {"answer": None, "findings": [{"item": "E1", "quote": "a 1932 American film directed"}]}
    )
    a = _make(Replies(COPY_ERROR), Replies(partial))
    _run(a, _ev(FILM))
    assert _last(a).chosen == "repair" and _last(a).status == "partial"
    # answered beats partial
    a = _make(Replies(COPY_ERROR), Replies(GOOD))
    _run(a, _ev(FILM))
    assert _last(a).chosen == "repair" and _last(a).status == "answered"
    # an unparseable first reply loses even to an empty parsed repair
    a = _make(Replies("prose"), Replies(json.dumps({"answer": None, "findings": []})))
    _run(a, _ev(FILM))
    assert _last(a).chosen == "repair" and _last(a).status == "evidence_only"


def test_a_tie_between_unrepaired_equals_is_first_when_both_verify_nothing() -> None:
    a = _make(Replies(COPY_ERROR), Replies(COPY_ERROR))
    _run(a, _ev(FILM))
    r = _last(a)
    assert r.chosen == "first" and r.repair == "sent" and r.status == "evidence_only"


def test_a_failing_repair_keeps_the_first_reply_and_never_calls_llm() -> None:
    llm, rep = Replies(COPY_ERROR, "never"), Replies(RuntimeError("boom"))
    a = _make(llm, rep)
    out = _run(a, _ev(FILM))
    assert len(llm.requests) == 1 and len(rep.requests) == 1
    r = _last(a)
    assert out.text == "" and r.repair == "failed" and r.chosen == "first"
    assert any("repair" in w and "RuntimeError" in w for w in r.warnings)


def test_a_repair_that_does_not_parse_keeps_the_first_reply() -> None:
    a = _make(Replies(COPY_ERROR), Replies("still not json"))
    _run(a, _ev(FILM))
    r = _last(a)
    assert r.chosen == "first" and r.repair == "sent"


def test_never_more_than_two_calls() -> None:
    llm, rep = Replies("bad", "extra"), Replies("also bad", "extra")
    a = _make(llm, rep)
    _run(a, _ev(FILM))
    assert len(llm.requests) + len(rep.requests) == 2


def test_a_failing_first_call_is_the_callers() -> None:
    a = _make(Replies(RuntimeError("down")))
    with pytest.raises(RuntimeError):
        _run(a, _ev(FILM))


# ----------------------------------------------------------------------------- protocol output


def test_protocol_output_answer_and_cited_uids_in_first_finding_order() -> None:
    ev = _ev(FILM, "Second film: Another Film is a 1940 picture made in Spain.", "unused")
    at = {u.text[:6]: f"E{i}" for i, u in enumerate(ev.units, start=1)}  # label by text
    second, film = at["Second"], at["Tangle"]
    reply = json.dumps(
        {
            "answer": "Frank R. Strayer",
            "findings": [
                {"item": second, "quote": "Another Film is a 1940 picture"},
                {"item": film, "quote": "a 1932 American film directed by Frank R. Strayer"},
                {"item": second, "quote": "made in Spain"},
            ],
            "unknown": ["Who directed Another Film?"],
        }
    )
    a = _make(Replies(reply))
    out = _run(a, ev)
    assert out.text == "Frank R. Strayer"
    by = {lb: ev.units[int(lb[1:]) - 1].uid for lb in (second, film)}
    assert out.cited_unit_ids == (by[second], by[film])
    assert out.evidence_hash == ev.subset_hash and out.stop_reason == "policy_stop"
    r = _last(a)
    assert [f.label for f in r.findings] == [second, film, second]
    assert r.unknown == ("Who directed Another Film?",)
    assert (r.n_proposed, r.n_verified, r.n_rejected, r.n_duplicate) == (3, 3, 0, 0)
    assert r.basis == "stated" and r.status == "answered" and r.n_gathered == 3


def test_a_null_answer_is_an_empty_text_with_its_findings_cited() -> None:
    ev = _ev(FILM)
    reply = json.dumps(
        {
            "answer": None,
            "findings": [
                {"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"}
            ],
            "unknown": ["When did he die?"],
        }
    )
    a = _make(Replies(reply))
    out = _run(a, ev)
    assert out.text == "" and out.cited_unit_ids == (ev.units[0].uid,)
    assert _last(a).status == "partial" and _last(a).answer is None


def test_last_is_replaced_by_each_answer() -> None:
    a = _make(Replies(GOOD, json.dumps({"answer": None, "findings": []})))
    _run(a, _ev(FILM))
    first = _last(a)
    _run(a, _ev(FILM))
    assert _last(a) is not first and _last(a).status == "evidence_only"


# ----------------------------------------------------------------------------- revision 3


def test_r7_the_repair_template_asks_for_the_whole_json_again_from_the_evidence() -> None:
    assert "Do not change what you wrote" not in brief.REPAIR_TEMPLATE
    assert "keep your answer" not in brief.REPAIR_TEMPLATE.lower()
    assert "from the evidence" in brief.REPAIR_TEMPLATE
    assert "whole JSON" in brief.REPAIR_TEMPLATE or "complete JSON" in brief.REPAIR_TEMPLATE


def test_r7_a_reasked_answer_on_unrelated_quotes_is_not_stated() -> None:
    reask = json.dumps(
        {
            "answer": "Lost",
            "findings": [
                {"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"}
            ],
        }
    )
    a = _make(Replies("not json"), Replies(reask))
    _run(a, _ev(FILM))
    r = _last(a)
    assert r.chosen == "repair" and r.answer == "Lost" and r.basis == "inferred"


def test_r8_the_repair_call_is_role_and_actor_answerer_repair() -> None:
    llm, rep = Replies("not json"), Replies(GOOD)
    _run(_make(llm, rep), _ev(FILM))
    assert llm.requests[0]["role"] == "answerer" and llm.requests[0]["actor"] == "answerer"
    assert rep.requests[0]["role"] == "answerer_repair"
    assert rep.requests[0]["actor"] == "answerer_repair"


def test_r10_truncated_reply_is_the_chosen_replys_flag() -> None:
    trunc = (
        '{"answer": "Frank R. Strayer", "findings": [{"item": "E1", "quote": '
        '"a 1932 American film directed by Frank R. Strayer"}, {"item": "E1", "quote": "It was lo'
    )
    a = _make(Replies(COPY_ERROR), Replies(trunc))
    _run(a, _ev(FILM))
    r = _last(a)
    assert r.chosen == "repair" and r.truncated_reply is True and r.status == "partial"
    # a truncated FIRST reply that loses to a better repair is not reported as truncated
    first = trunc.replace(
        "a 1932 American film directed by Frank R. Strayer", "not in the text at all"
    )
    a = _make(Replies(first), Replies(GOOD))
    _run(a, _ev(FILM))
    assert _last(a).chosen == "repair" and _last(a).truncated_reply is False


def test_r6_the_cut_flag_reaches_the_result() -> None:
    reply = json.dumps(
        {
            "answer": "Frank R. Strayer directed it",
            "findings": [
                {"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"}
            ],
        }
    )
    a = _make(Replies(reply), max_words=2)
    out = _run(a, _ev(FILM))
    r = _last(a)
    assert out.text == "Frank R." and r.answer_cut is True and r.basis == "inferred"
