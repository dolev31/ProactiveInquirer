"""One request in the `dossier` format through the real driver, with scripted models and fake
sources: the order of its steps, what the caller gets, and what happens when a step fails."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.seek.test_driver import STOP, TENANT, FakeFactory, FakeSource, LLMs, ask, req

from pinq_service import dossier as d
from pinq_service.deadline import DeadlineExceeded
from pinq_service.driver import SeekDriver
from pinq_service.events import Event
from pinq_service.models import FormatError, SeekRequest
from pinq_service.settings import Settings
from pinq_service.sources.base import (
    APPLIES_ARG,
    ResultItem,
    ToolCall,
    ToolResult,
    error_result,
    search_spec,
)

NEED = "How do I get consent to dig a trench?"
CONTEXT = "I live beside the ruins of a 12th-century abbey. My neighbour lends me an excavator."
Q1 = "Which form is needed to dig?"
DOCS = {
    "dig": ("Digging", "Consent to dig is requested on form D-10. See the Fees Schedule."),
    "fees": ("Fees Schedule", "The fee for consent to dig is £85.20."),
    "monument": ("Scheduled monuments", "Work near a scheduled monument needs statement M-77."),
    "pond": ("Ponds", "A pond needs no consent."),
    "machine": ("Plant", "If an excavator over 8 t is used, a banksman must be present."),
}
# what a query finds, in rank order (every other query finds nothing)
PLAIN = {NEED: ("dig", "pond"), Q1: ("dig",), "Fees Schedule": ("fees",), "excavator": ("machine",)}
APPLIES = {"I live beside the ruins of a 12th-century abbey.": ("monument",)}


def library(calls: list[ToolCall] | None = None) -> Callable[[ToolCall, float], ToolResult]:
    def behaviour(call: ToolCall, t: float) -> ToolResult:
        if calls is not None:
            calls.append(call)
        table = APPLIES if call.arguments.get(APPLIES_ARG) else PLAIN
        found = table.get(str(call.arguments["query"]), ())
        return ToolResult(
            call=call,
            items=tuple(ResultItem(text=DOCS[i][1], doc_id=i, title=DOCS[i][0]) for i in found),
        )

    return behaviour


ALWAYS = Settings(dossier_questioner="always")


def settling(prompt: str) -> str:
    """`judge`, which finds that the passages settle the request."""
    return json.dumps({**json.loads(judge(prompt)), "settled": True})


def judge(prompt: str) -> str:
    """An assessor that says what is true of DOCS, by the label each passage has in the prompt."""
    says = {
        "D-10": ("answers", "File form D-10.", "Consent to dig is requested on form D-10."),
        "£85.20": ("applies", "Pay £85.20.", "The fee for consent to dig is £85.20."),
        "M-77": ("applies", "Attach statement M-77.", DOCS["monument"][1]),
        "no consent": ("no", "", ""),
        "banksman": ("maybe", "If it is over 8 t, have a banksman.", DOCS["machine"][1]),
    }
    entries, answer = [], ""
    for block in prompt.split("<<<E")[1:]:
        label = f"E{block.split(' ', 1)[0]}"
        for key, (verdict, do, quote) in says.items():
            if key in block:
                entries.append({"passage": label, "verdict": verdict, "do": do, "quote": quote})
                if key == "D-10":
                    answer = f"File form D-10 [{label}]."
    return json.dumps({"passages": entries, "answer": answer, "missing": ["how long it takes"]})


def searches(*queries: str) -> str:
    return json.dumps({"searches": [{"kind": "reference", "query": q} for q in queries]})


SCRIPT: dict[str, Any] = {
    "inquirer": [ask(Q1), STOP],
    "drafter": lambda p: "draft",
    d.PLANNER_ROLE: [searches("Fees Schedule", "excavator")],
    d.ASSESSOR_ROLE: judge,
}


class Run:
    def __init__(
        self,
        script: dict[str, Any] | None = None,
        *,
        applies: bool = True,
        settings: Settings | None = None,
        behaviour: Any = None,
        on_call: Callable[[str], None] | None = None,
        clock: Callable[[], float] | None = None,
        **request: Any,
    ) -> None:
        self.calls: list[ToolCall] = []
        spec = dataclasses.replace(search_spec("hosted:wiki", "search"), applies=applies)
        source = FakeSource("hosted:wiki", [spec], behaviour=behaviour or library(self.calls))
        self.llms = LLMs(SCRIPT | (script or {}), on_call=on_call, usd=0.001)
        kw: dict[str, Any] = {"clock": clock} if clock else {}
        driver = SeekDriver(
            settings or Settings(),
            source_factory=FakeFactory(**{"hosted:wiki": lambda n: source}),
            llm_factory=self.llms,
            **kw,
        )
        self.events: list[Event] = []
        body = {"need": NEED, "context": CONTEXT, "want": {"format": "dossier"}} | request
        self.request: SeekRequest = req(**body)
        self.out = driver.execute(self.request, tenant=TENANT, run_id="r1", sink=self.events.append)
        self.r = self.out.response

    @property
    def roles(self) -> list[str]:
        return [k["role"] for k in self.llms.llm.kwargs]


def test_what_only_the_user_can_say_is_neither_missing_nor_a_reason_to_ask_the_documents() -> None:
    """A fact about the person stood under `missing`: the agent read that the documents do not say
    it, and the service asked the documents for it, up to 20 times."""
    body: dict[str, Any] = {"passages": [], "no": ["E1"], "missing": [], "settled": True}
    body["answer"] = "File form D-10 [E1]."
    question = "Is the hoist mains-powered?"
    a = d.parse_assessment(json.dumps(body | {"ask_user": [question, "", 3, question]}), 1)
    assert a is not None and a.settled and a.missing == () and a.ask_user == (question,)
    many = d.parse_assessment(json.dumps(body | {"ask_user": [f"Q{i}?" for i in range(9)]}), 1)
    assert many is not None and len(many.ask_user) == d.MISSING_MAX
    for bad in (None, "Is it?", {"a": 1}):
        b = d.parse_assessment(json.dumps(body | {"ask_user": bad}), 1)
        assert b is not None and b.ask_user == ()


def test_the_answer_what_else_applies_and_what_is_missing() -> None:
    r = Run().r
    assert r.answer.text == "File form D-10 [E1]." and r.answer.produced and not r.answer.hedged
    assert r.dossier is not None and r.dossier.status == "ok" and r.dossier.complete
    assert [(c.verdict, c.label, c.doc_id, c.instruction) for c in r.dossier.checks] == [
        ("applies", "E2", "monument", "Attach statement M-77."),
        ("applies", "E3", "fees", "Pay £85.20."),
        ("maybe", "E4", "machine", "If it is over 8 t, have a banksman."),
    ]
    assert all(c.quote in DOCS[c.doc_id][1] for c in r.dossier.checks)
    assert r.dossier.missing == ("how long it takes",) == r.open_questions
    assert r.dossier.verdicts == {"answers": 1, "applies": 2, "maybe": 1, "no": 1}


def test_the_evidence_is_what_the_result_cites_in_label_order() -> None:
    r = Run().r
    assert r.dossier is not None
    assert [e.doc_id for e in r.evidence] == ["dig", "monument", "fees", "machine"]
    assert dict(r.answer.citation_map) == {f"E{i}": e.id for i, e in enumerate(r.evidence, 1)}
    assert (r.dossier.passages_found, r.dossier.passages_judged) == (5, 5)
    assert (r.dossier.passages_cited, r.dossier.passages_shown) == (4, 4)


def test_the_steps_run_in_the_documented_order() -> None:
    run = Run(settings=ALWAYS)
    assert [t.note for t in run.r.trail] == [
        d.NOTE_FLOOR,
        d.NOTE_SITUATION,
        "",  # the grounding ask: the context, looked up by the service as in every format
        "",
        d.NOTE_FOLLOW_UP,
        d.NOTE_FOLLOW_UP,
    ]
    assert run.r.trail[0].question == NEED
    assert run.roles[-2:] == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert "answerer" not in run.roles


def test_the_applicability_index_is_asked_only_where_there_is_one() -> None:
    with_index, without = Run(), Run(applies=False)
    assert any(c.arguments.get(APPLIES_ARG) for c in with_index.calls)
    assert not any(c.arguments.get(APPLIES_ARG) for c in without.calls)
    assert "monument" not in {e.doc_id for e in without.r.evidence}
    assert d.NOTE_SITUATION not in {t.note for t in without.r.trail}


@pytest.mark.usefixtures("eight_questions")
def test_the_questioner_sees_nothing_of_the_format() -> None:
    """The loop is the loop of every other format: the same prompts to the Questioner and the
    drafter, in the same order."""
    ours = Run().llms.llm.prompts
    script = {"answerer": lambda p: "a"}
    theirs = Run(script, want={"format": "citing"}).llms.llm.prompts
    assert ours["inquirer"] == theirs["inquirer"]
    assert ours["drafter"] == theirs["drafter"]


# ------------------------------------------------------------- when the Questioner is needed


def test_a_request_that_the_first_reading_settles_needs_no_question() -> None:
    run = Run({d.ASSESSOR_ROLE: settling})
    assert run.roles == [d.PLANNER_ROLE, d.ASSESSOR_ROLE]
    assert run.r.dossier is not None and run.r.dossier.settled and run.r.dossier.complete
    assert (run.r.stop_reason, run.r.usage.questions) == ("done", 0)
    assert [c.doc_id for c in run.r.dossier.checks] == ["monument", "fees", "machine"]


@pytest.mark.usefixtures("auto_order")
def test_one_that_it_does_not_settle_is_asked_about_and_everything_is_read_again() -> None:
    """Q1 finds the fee, which nothing else finds, its name included: only the second reading can
    return it."""
    found = {**PLAIN, Q1: ("fees",), "Fees Schedule": ()}

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        ids = (
            APPLIES.get(str(call.arguments["query"]), ())
            if call.arguments.get(APPLIES_ARG)
            else (found.get(str(call.arguments["query"]), ()))
        )
        items = tuple(ResultItem(text=DOCS[i][1], doc_id=i, title=DOCS[i][0]) for i in ids)
        return ToolResult(call=call, items=items)

    # one plan: the questions are the search before a second reading (test_dossier_again.py)
    run = Run({d.PLANNER_ROLE: [searches("excavator")]}, behaviour=behaviour)
    first, second = (i for i, role in enumerate(run.roles) if role == d.ASSESSOR_ROLE)
    assert first < run.roles.index("inquirer") < second
    r = run.r
    assert r.dossier is not None and not r.dossier.settled and r.dossier.complete
    assert [c.doc_id for c in r.dossier.checks] == ["monument", "fees", "machine"]
    assert r.dossier.passages_judged == r.dossier.passages_found == 5
    assert run.out.dossier["searches"] == ["Fees Schedule", "excavator"]  # the name once, not twice


@pytest.mark.usefixtures("eight_questions")
def test_questions_that_find_nothing_new_are_not_followed_by_a_second_reading() -> None:
    run = Run()  # Q1 finds the passage that the need found
    assert "inquirer" in run.roles and run.roles.count(d.ASSESSOR_ROLE) == 1
    assert run.r.dossier is not None and run.r.dossier.complete


def _new_passage(call: ToolCall, t: float) -> ToolResult:
    """`library`, and Q1 finds the pond's passage for the first time."""
    if call.arguments["query"] == NEED:
        return ToolResult(
            call=call, items=(ResultItem(text=DOCS["dig"][1], doc_id="dig", title="D"),)
        )
    if call.arguments["query"] == Q1:
        return ToolResult(
            call=call, items=(ResultItem(text=DOCS["pond"][1], doc_id="pond", title="P"),)
        )
    return library()(call, t)


@pytest.mark.usefixtures("auto_order")
def test_when_the_second_reading_fails_the_first_is_returned_and_says_so() -> None:
    replies: list[Any] = [judge]
    script = {
        d.ASSESSOR_ROLE: lambda p: replies.pop()(p) if replies else boom(p),
        d.ASSESSOR_BACKUP_ROLE: boom,
        d.PLANNER_ROLE: [searches("Fees Schedule")],
    }
    r = Run(script, behaviour=_new_passage).r
    assert r.dossier is not None and r.dossier.status == "ok" and not r.dossier.complete
    assert r.answer.text == "File form D-10 [E1]."
    assert "what the questions found since was not judged" in r.dossier.not_done[-1]


@pytest.mark.usefixtures("eight_questions")
def test_without_time_for_a_question_the_first_reading_is_the_result() -> None:
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += 40.0 if role == d.PLANNER_ROLE else 0.0

    run = Run(on_call=tick, clock=clock, limits={"deadline_ms": 60000})
    assert "inquirer" not in run.roles
    assert run.r.dossier is not None and run.r.dossier.status == "ok"
    assert "no question was asked after the first reading" in run.r.dossier.not_done[-1]
    assert run.r.stop_reason == "deadline"


@pytest.mark.parametrize(
    ("reply", "settled"),
    [
        ({"settled": True}, True),
        ({"settled": False}, False),
        ({"settled": "yes"}, True),  # not a boolean: an answer, and nothing missing
        ({}, True),
        ({"missing": ["the fee"]}, False),
        ({"settled": True, "missing": ["the size of the excavator"]}, True),
        ({"settled": True, "answer": ""}, False),
        ({"settled": True, "answer": "File form D-10 and D-11 [E1]."}, False),  # D-11: nowhere
    ],
)
def test_what_counts_as_settled(reply: dict[str, Any], settled: bool) -> None:
    body = {"passages": [], "no": ["E1"], "answer": "File form D-10 [E1].", "missing": []}
    script = {d.ASSESSOR_ROLE: lambda p: json.dumps(body | reply)}
    run = Run(script, settings=Settings(dossier_max_questions=0))
    assert run.r.dossier is not None and run.r.dossier.settled is settled


@pytest.mark.usefixtures("eight_questions")
def test_the_stored_trajectory_is_the_questions_alone() -> None:
    record = Run().out.persistence_record()
    assert {c["actor"] for c in record["trajectory"]["calls"]} == {"inquirer", "drafter"}
    assert {c["actor"] for c in record["seek_phase_calls"]} == {"planner", "assessor"}


# ------------------------------------------------------------------------------- failures


def boom(prompt: str) -> str:
    raise RuntimeError("upstream said https://user:secret@host")


def test_a_failed_planner_costs_the_searches_only_it_would_have_made() -> None:
    """Not the document that the need's own passage names: no model is asked for that one."""
    r = Run({d.PLANNER_ROLE: boom, d.PLANNER_BACKUP_ROLE: boom}).r
    assert r.dossier is not None and r.dossier.status == "ok" and not r.dossier.complete
    assert r.stop_reason == "done"  # the run is not degraded by it
    (said,) = r.dossier.not_done
    assert (
        "planner failed (RuntimeError; its backup: RuntimeError)" in said and "secret" not in said
    )
    assert [c.doc_id for c in r.dossier.checks] == ["monument", "fees"]


def test_a_failed_assessor_returns_the_passages_and_says_so() -> None:
    r = Run({d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: boom}).r
    assert r.dossier is not None and r.dossier.status == "fallback"
    assert r.answer.text == "" and not r.answer.produced
    assert r.retrieval is not None and r.retrieval.items_returned == len(r.evidence) == 5
    assert r.dossier.passages_shown == 5
    assert any("assessor failed" in x for x in r.dossier.not_done)


def test_the_stored_run_counts_the_passages_a_fallback_showed() -> None:
    record = Run({d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: boom}).out.persistence_record()
    assert record["seek_dossier"]["passages_shown"] == 5


def test_a_malformed_reply_is_asked_for_once_more() -> None:
    replies = ["I think so", None]

    def second_time(prompt: str) -> str:
        return replies.pop(0) or judge(prompt)

    run = Run({d.ASSESSOR_ROLE: second_time})
    assert run.r.dossier is not None and run.r.dossier.status == "ok"
    assert run.roles.count(d.ASSESSOR_ROLE) == 2
    assert run.out.dossier["calls"][d.ASSESSOR_ROLE] == 2


# A provider whose content filter declines a request sends an empty reply, and sends it again.
@pytest.mark.parametrize("fails", [boom, lambda p: "", lambda p: "I think so"])
def test_a_model_that_cannot_judge_is_followed_by_the_backup_model(fails: Any) -> None:
    run = Run({d.ASSESSOR_ROLE: fails, d.ASSESSOR_BACKUP_ROLE: settling})
    assert run.r.dossier is not None and run.r.dossier.status == "ok" and run.r.dossier.complete
    assert run.r.answer.text == "File form D-10 [E1]."
    assert run.roles[-1] == d.ASSESSOR_BACKUP_ROLE
    assert run.r.usage.models[d.ASSESSOR_BACKUP_ROLE] == Settings().answerer_model
    assert run.r.usage.tokens_by_role[d.ASSESSOR_BACKUP_ROLE] > 0
    assert run.out.dossier["calls"][d.ASSESSOR_BACKUP_ROLE] == 1
    prompts = run.llms.llm.prompts  # asked afresh: the first model's prompt, nothing of its reply
    assert prompts[d.ASSESSOR_BACKUP_ROLE] == prompts[d.ASSESSOR_ROLE][:1]


def test_an_empty_reply_is_not_asked_for_again_of_the_same_model() -> None:
    run = Run({d.ASSESSOR_ROLE: lambda p: "", d.ASSESSOR_BACKUP_ROLE: judge})
    assert run.roles.count(d.ASSESSOR_ROLE) == 1


@pytest.mark.usefixtures("auto_order")
def test_the_planner_has_the_backup_too() -> None:
    script = {d.PLANNER_ROLE: boom, d.PLANNER_BACKUP_ROLE: [searches("Fees Schedule")]}
    run = Run(script)
    assert run.r.dossier is not None and run.r.dossier.complete
    assert run.out.dossier["searches"] == ["Fees Schedule"]


@pytest.mark.parametrize("named", ["none", "m/a"])
def test_without_a_second_model_the_format_falls_back(named: str) -> None:
    """With none, or with the role's own model as its backup, nothing else is asked."""
    s = Settings(dossier_assessor_model="m/a", dossier_backup_model=named)
    run = Run({d.ASSESSOR_ROLE: lambda p: ""}, settings=s)
    assert run.r.dossier is not None and run.r.dossier.status == "fallback"
    assert not any("backup" in role for role in run.roles)
    assert "the assessor failed (its reply was empty)" in run.r.dossier.not_done[-1]


def test_when_both_fail_both_are_named() -> None:
    run = Run({d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: lambda p: "no"})
    assert run.r.dossier is not None and run.r.dossier.status == "fallback"
    said = "the assessor failed (RuntimeError; its backup: its reply was not in the form asked for)"
    assert said in run.r.dossier.not_done[-1]


@pytest.mark.parametrize(("took", "backup"), [(30.0, True), (63.0, False)])
def test_a_call_that_was_cut_is_tried_on_another_model_while_there_is_time(
    took: float, backup: bool
) -> None:
    """A role's own model is cut after its share of the time (`OWN_SHARE`), so a cut alone does
    not mean that the deadline has come."""
    clock = Clock()

    def cut(prompt: str) -> str:
        clock.t += took
        raise DeadlineExceeded("assessor", "cut")

    script = {d.ASSESSOR_ROLE: cut, d.ASSESSOR_BACKUP_ROLE: settling}
    run = Run(script, clock=clock, limits={"deadline_ms": 60000})
    assert (d.ASSESSOR_BACKUP_ROLE in run.roles) is backup


def test_a_role_s_own_model_leaves_time_for_its_backup() -> None:
    clock = Clock()
    both = d.leaving_time_for_the_backup(lambda role: 50.0, Settings(), clock)
    assert both(d.SCREENER_ROLE) == pytest.approx(d.SCREEN_MAX_S * d.OWN_SHARE)
    assert both(d.SCREENER_BACKUP_ROLE) == pytest.approx(d.SCREEN_MAX_S * (1 - d.OWN_SHARE))
    clock.t = 49.0  # the share is of the time left, never past the limit
    assert 49.0 < both(d.SCREENER_ROLE) < 50.0
    clock.t = 55.0
    assert both(d.SCREENER_ROLE) == 50.0  # the planner's and the assessor's: test_dossier_own_first
    alone = Settings(dossier_backup_model="none")
    assert d.leaving_time_for_the_backup(lambda role: 20.0, alone, Clock())(d.PLANNER_ROLE) == 20.0


@pytest.mark.usefixtures("eight_questions")
def test_a_dead_questioner_still_gives_the_caller_the_floor_and_the_situation() -> None:
    r = Run({"inquirer": boom}).r
    assert r.stop_reason == "degraded"
    assert r.dossier is not None and r.dossier.status == "ok" and not r.dossier.complete
    assert r.answer.text.startswith("File form D-10")
    assert "monument" in [c.doc_id for c in r.dossier.checks]
    assert "did not finish (questioner failed)" in r.dossier.not_done[0]


def test_nothing_found_is_said_and_costs_no_verdict_call() -> None:
    run = Run(behaviour=lambda call, t: ToolResult(call=call, items=()))
    assert run.r.dossier is not None and run.r.dossier.status == "no_evidence"
    assert d.ASSESSOR_ROLE not in run.roles
    assert run.r.answer.hedged and not run.r.evidence


def test_a_dead_source_is_a_warning_and_not_a_finding_that_nothing_exists() -> None:
    r = Run(behaviour=lambda call, t: error_result(call, "HTTP 500")).r
    assert r.dossier is not None and r.dossier.status == "no_evidence"
    assert any("failed: no call succeeded" in w for w in r.warnings)


# ------------------------------------------------------------------------------- the clock


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.mark.parametrize(
    ("slow", "seconds", "planned", "status"),
    [
        ("inquirer", 1.0, True, "ok"),
        ("inquirer", 50.0, False, "ok"),  # no time to follow up, still time to judge
        ("inquirer", 60.0, False, "fallback"),  # no time for either
    ],
)
def test_each_step_needs_the_time_it_is_given(
    slow: str, seconds: float, planned: bool, status: str
) -> None:
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += seconds if role == slow else 0.0

    run = Run(on_call=tick, clock=clock, limits={"deadline_ms": 60000}, settings=ALWAYS)
    assert (d.PLANNER_ROLE in run.roles) is planned
    assert run.r.dossier is not None and run.r.dossier.status == status


def test_the_questions_stop_early_enough_for_the_format_s_own_steps() -> None:
    s = Settings()
    assert s.dossier_cutoff_reserve_s(60.0) == 25.0
    assert s.dossier_cutoff_reserve_s(30.0) == 15.0  # at most half
    assert s.dossier_cutoff_reserve_s(8.0) == s.answer_reserve_s  # never under the reserve


# ------------------------------------------------------------------------------- the controls


def test_the_controls_bound_what_they_name() -> None:
    s = Settings(dossier_follow_ups=1, dossier_max_checks=1, dossier_other_chars=1000)
    r = Run(settings=s).r
    assert r.dossier is not None
    assert [t.note for t in r.trail].count(d.NOTE_FOLLOW_UP) == 1
    assert len(r.dossier.checks) == 1 and r.dossier.dropped_over_limit == 1
    assert [e.doc_id for e in r.evidence][-1] in {"pond", "fees"}  # others, unlabelled
    assert len(r.evidence) > r.dossier.passages_cited


def test_the_questions_can_be_turned_off_and_the_other_steps_still_run() -> None:
    run = Run(settings=Settings(dossier_max_questions=0))
    assert set(run.roles) == {d.PLANNER_ROLE, d.ASSESSOR_ROLE}  # no Questioner, no drafter
    assert run.r.stop_reason == "done" and run.r.usage.questions == 0
    assert run.r.usage.grounding_asks == 0
    assert [t.note for t in run.r.trail][:2] == [d.NOTE_FLOOR, d.NOTE_SITUATION]
    assert run.r.dossier is not None and run.r.dossier.complete and run.r.answer.produced


def test_the_format_s_question_limit_binds_beside_the_request_s() -> None:
    asked = [
        Run(settings=Settings(dossier_max_questions=n), limits={"max_questions": m}).r.usage
        for n, m in ((1, 8), (16, 1))
    ]
    assert [u.questions - u.grounding_asks for u in asked] == [1, 1]


def test_no_follow_up_means_no_planner_call() -> None:
    run = Run(settings=Settings(dossier_follow_ups=0))
    assert d.PLANNER_ROLE not in run.roles
    assert run.r.dossier is not None and run.r.dossier.complete  # turned off is not "not done"


def test_passages_over_the_bound_are_counted_and_not_shown() -> None:
    r = Run(settings=Settings(dossier_passage_chars=len(DOCS["dig"][1]))).r
    assert r.dossier is not None
    assert [e.doc_id for e in r.evidence] == ["dig"]
    assert (r.dossier.passages_cited, r.dossier.passages_shown) == (4, 1)
    assert len(r.dossier.checks) == 3  # each still has its quote


def test_a_caller_s_tool_call_limit_binds_the_format_s_own_searches() -> None:
    run = Run(limits={"max_tool_calls": 2})
    assert len(run.calls) == 2 == run.r.usage.tool_calls
    assert any("max_tool_calls reached" in w for w in run.r.warnings)


def test_each_role_runs_on_its_own_model_and_is_named_in_the_usage() -> None:
    s = Settings(dossier_planner_model="m/p", dossier_assessor_model="m/a")
    usage = Run(settings=s).r.usage
    assert (usage.models["planner"], usage.models["assessor"]) == ("m/p", "m/a")
    assert "answerer" not in usage.models
    assert usage.tokens_by_role["planner"] > 0 and usage.tokens_by_role["assessor"] > 0


# ------------------------------------------------------------------------------- the record


@pytest.mark.usefixtures("auto_order")
def test_the_stored_run_holds_the_steps_and_every_call_that_was_paid_for() -> None:
    run = Run()
    record = run.out.persistence_record()
    assert record["seek_answer_format"] == "dossier"
    assert record["seek_dossier"]["searches"] == ["Fees Schedule", "excavator"]
    assert [c["actor"] for c in record["seek_phase_calls"]] == ["planner", "assessor"]
    paid = record["trajectory"]["calls"] + record["seek_phase_calls"]
    assert sum(c["usd"] for c in paid) == pytest.approx(run.r.usage.cost_usd)
    assert {d.FOLLOW_UP_TEMPLATE.name, d.VERDICTS_TEMPLATE.name} <= set(record["prompt_hashes"])


def test_every_other_format_stores_and_returns_nothing_of_it() -> None:
    run = Run({"answerer": lambda p: "File D-10 [E1]."}, want={"format": "citing"})
    record = run.out.persistence_record()
    assert "seek_dossier" not in record and "dossier" not in record["response"]
    assert not any(c.arguments.get(APPLIES_ARG) for c in run.calls)
    assert not {n for n in record["prompt_hashes"] if "dossier" in n}


# ------------------------------------------------------------------------------- the request


@pytest.mark.parametrize("extra", [{"anticipate": "on"}, {"linked": "on"}, {"brief_rule": "best"}])
def test_the_format_refuses_what_it_already_does(extra: dict[str, str]) -> None:
    want = req(want={"format": "dossier"} | extra).want
    with pytest.raises(FormatError, match="dossier"):
        want.answer_format(Settings())
        want.anticipate_mode(Settings())
        want.linked_mode(Settings())


def test_a_caller_may_leave_the_passages_out() -> None:
    run = Run(want={"format": "dossier", "include_evidence": False})
    assert run.r.evidence == () and run.r.evidence_omitted
    assert run.r.dossier is not None and run.r.dossier.checks[0].quote
    assert len(run.out.persistence_record()["response"]["evidence"]) == 5  # stored whole
