"""SeekDriver: one request through the UNCHANGED research loop, with fake LLMs per role and
fake sources (plus one run through a real hosted collection)."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from tests.seek import _attr as attr

import pinq.loop
from pinq.budget import BudgetLedger
from pinq.types import CallTelemetry
from pinq_expt.components import FrozenLLMAnswerer, LLMDrafter
from pinq_expt.policies.prompted import PromptedInquirer
from pinq_service import compiler
from pinq_service import driver as driver_mod
from pinq_service.driver import (
    BuiltSource,
    DefaultSourceFactory,
    NoUsableSources,
    SeekDriver,
    SimpleTenant,
    UpstreamUnavailable,
    source_names,
)
from pinq_service.events import Event
from pinq_service.models import LimitsError, SeekRequest
from pinq_service.settings import Settings
from pinq_service.sources.base import (
    ResultItem,
    SourceError,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
    search_spec,
)

REPO = Path(__file__).resolve().parents[2]
TENANT = SimpleTenant(id="acme")

# ----------------------------------------------------------------- fakes


def ask(q: str) -> str:
    return json.dumps({"action": "ask", "question": q, "rationale": "r", "parent_uids": []})


STOP = json.dumps({"action": "stop", "rationale": "enough"})
Script = Mapping[str, list[str] | Callable[[str], str]]


class FakeLLM:
    """Scripted per role; records into the run's ledger like MeteredClient does."""

    def __init__(
        self,
        ledger: BudgetLedger,
        script: Script,
        *,
        usd: float = 0.0,
        on_call: Callable[[str], None] | None = None,
    ) -> None:
        self.ledger = ledger
        self.script = {k: (list(v) if isinstance(v, list) else v) for k, v in script.items()}
        self.usd = usd
        self.on_call = on_call
        self.prompts: dict[str, list[str]] = {}
        self.kwargs: list[dict[str, Any]] = []
        self.n = 0

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        prompt = "\n".join(str(m["content"]) for m in messages)
        self.prompts.setdefault(role, []).append(prompt)
        self.kwargs.append({"role": role, "seed": seed, "max_tokens": max_tokens, **kw})
        if self.on_call is not None:
            self.on_call(role)
        handler = self.script[role]
        text = handler(prompt) if callable(handler) else handler.pop(0)
        self.n += 1
        tel = CallTelemetry(
            call_id=f"c{self.n}",
            actor=kw.get("actor", role),
            model=f"model-{role}",
            provider="fake",
            # content-derived, like MeteredClient's: the same request has the same sha
            request_sha=hashlib.sha256(
                json.dumps(
                    {"role": role, "messages": messages, "seed": seed, "max_tokens": max_tokens},
                    sort_keys=True,
                    default=str,
                ).encode()
            ).hexdigest(),
            response_sha="s",
            tok_prompt=10,
            tok_completion=3,
            usd=self.usd,
            wall_ms=7,
        )
        self.ledger.record_call(tel)
        return text, tel


class LLMs:
    """An LLMFactory that keeps the clients it built."""

    def __init__(self, script: Script, **kw: Any) -> None:
        self.script, self.kw = script, kw
        self.built: list[FakeLLM] = []

    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = FakeLLM(ledger, self.script, **self.kw)
        self.built.append(llm)
        return llm

    @property
    def llm(self) -> FakeLLM:
        (only,) = self.built
        return only


def search_hits(call: ToolCall, t: float) -> ToolResult:
    q = str(call.arguments.get("query"))
    return ToolResult(
        call=call,
        items=(ResultItem(text=f"Document about {q}", doc_id=f"doc:{q}", uri=f"https://d/{q}"),),
    )


class FakeSource:
    def __init__(
        self,
        name: str,
        specs: list[ToolSpec] | None = None,
        *,
        behaviour: Callable[[ToolCall, float], ToolResult] = search_hits,
        open_error: Exception | None = None,
    ) -> None:
        self.name = name
        self.max_concurrency = 4
        self.specs = specs if specs is not None else [search_spec(name, "fake search")]
        self.behaviour = behaviour
        self.open_error = open_error
        self.opened = self.closed = 0
        self.calls: list[ToolCall] = []

    def open(self) -> list[ToolSpec]:
        self.opened += 1
        if self.open_error is not None:
            raise self.open_error
        return list(self.specs)

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        self.calls.append(call)
        return self.behaviour(call, timeout_s)

    def close(self) -> None:
        self.closed += 1


class FakeFactory:
    """Builds a FakeSource per spec, by the spec's (explicit or default) name."""

    def __init__(self, **kinds: Callable[[str], FakeSource]) -> None:
        self.kinds = kinds
        self.built: dict[str, FakeSource] = {}
        self.open_timeouts: list[float] = []

    def build(self, spec: Any, *, name: str, tenant: Any, open_timeout_s: float) -> BuiltSource:
        self.open_timeouts.append(open_timeout_s)
        make = self.kinds.get(name, lambda n: FakeSource(n))
        src = make(name)
        self.built[name] = src
        return BuiltSource(src, f"fake:{name}")


def req(**kw: Any) -> SeekRequest:
    body: dict[str, Any] = {
        "need": "Who founded the company that makes the Model S?",
        "sources": [{"type": "hosted", "collection": "wiki"}],
    }
    body.update(kw)
    return SeekRequest.model_validate(body)


def settings(**kw: Any) -> Settings:
    return Settings(**kw)


def drafter_reply(prompt: str) -> str:
    return "Draft: Tesla was founded by Martin Eberhard."


def markers_resolve(r: Any) -> bool:
    """Every marker left in the text is in citation_map, and
    every citation_map value is a cited evidence id."""
    cmap = dict(r.answer.citation_map)
    markers = set(re.findall(r"\[(E\d+)\]", r.answer.text))
    return markers == set(cmap) and set(cmap.values()) <= set(r.answer.citations)


def assert_reconciles(traj: Any) -> None:
    """The trajectory's turn usage plus terminal usage equals its calls (pinq invariant)."""
    turn_usage = sum((t.usage for t in traj.turns), start=type(traj.usage)())
    led = BudgetLedger(cap=1)
    for c in traj.calls:
        led.record_call(c)
    assert led.reconcile(turn_usage, traj.terminal_usage)


def cite_all(prompt: str) -> str:
    """The answerer's reply: one sentence citing every evidence item it was shown."""
    labels = re.findall(r"^<<<(E\d+) n=", prompt, re.MULTILINE)
    markers = "".join(f"[{x}]" for x in labels)
    return (
        "Martin Eberhard and Marc Tarpenning founded Tesla"
        + (f" {markers}" if markers else "")
        + "."
    )


HAPPY: dict[str, Any] = {
    "inquirer": [ask("Which company makes the Model S?"), ask("Who founded Tesla?"), STOP],
    "drafter": drafter_reply,
    "answerer": cite_all,
}


def run(
    request: SeekRequest,
    script: Script = HAPPY,
    *,
    factory: Any = None,
    sink: Callable[[Event], None] | None = None,
    clock: Callable[[], float] | None = None,
    cfg: Settings | None = None,
    **llm_kw: Any,
):  # type: ignore[no-untyped-def]
    llms = LLMs(script, **llm_kw)
    factory = factory or FakeFactory()
    kw: dict[str, Any] = {}
    if clock is not None:
        kw["clock"] = clock
    d = SeekDriver(cfg or settings(), source_factory=factory, llm_factory=llms, **kw)
    outcome = d.execute(request, tenant=TENANT, run_id="run-1", sink=sink or (lambda e: None))
    return outcome, llms, factory


# ----------------------------------------------------------------- the loop is the research loop


def test_driver_does_not_modify_research_loop() -> None:
    assert driver_mod.run_loop is pinq.loop.run_loop
    assert Path(inspect.getsourcefile(driver_mod.run_loop) or "").resolve() == (
        REPO / "src" / "pinq" / "loop.py"
    )


def test_components_are_the_trained_arm() -> None:
    """The inquirer_trained arm: PromptedInquirer with the inquirer_prompted template, the
    LLM Drafter and the frozen Answerer."""
    comps = driver_mod.trained_components(
        FakeLLM(BudgetLedger(cap=1), HAPPY), BudgetLedger(1), 1200
    )
    assert type(comps.inquirer) is PromptedInquirer
    assert comps.inquirer.prompt_name == "inquirer_prompted"
    assert not comps.inquirer.may_ask_user
    assert type(comps.drafter) is LLMDrafter
    assert type(comps.answerer) is FrozenLLMAnswerer


# ----------------------------------------------------------------- happy path


def test_happy_path_returns_answer_citations_trail_and_usage() -> None:
    events: list[Event] = []
    out, llms, factory = run(req(), sink=events.append)
    r = out.response
    assert r.run_id == "run-1"
    assert r.stop_reason == "done"
    assert r.answer.text == "Martin Eberhard and Marc Tarpenning founded Tesla [E1][E2]."
    assert r.answer.hedged is False
    assert [t.question for t in r.trail] == [
        "Which company makes the Model S?",
        "Who founded Tesla?",
    ]
    assert [[(c.source, c.tool, c.status) for c in t.tool_calls] for t in r.trail] == [
        [("hosted:wiki", "search", "ok")],
        [("hosted:wiki", "search", "ok")],
    ]
    ev_ids = [e.id for e in r.evidence]
    assert len(ev_ids) == 2
    assert [t.new_evidence_ids for t in r.trail] == [(ev_ids[0],), (ev_ids[1],)]
    assert [e.found_by_question for e in r.evidence] == [0, 1]
    assert r.evidence[0].source == "hosted:wiki"
    assert r.evidence[0].doc_id == "doc:Which company makes the Model S?"
    assert r.evidence[0].uri == "https://d/Which company makes the Model S?"
    assert r.evidence[0].text == "Document about Which company makes the Model S?"
    # Citing answerer (the default): per-claim markers, E-numbered in canonical uid order.
    canonical = sorted(ev_ids)
    assert r.answer.citations == tuple(canonical)
    assert r.answer.citation_map == (("E1", canonical[0]), ("E2", canonical[1]))
    assert r.evidence_omitted is False
    assert markers_resolve(r)
    assert r.open_questions == ()
    assert r.usage.questions == 2
    assert r.usage.tool_calls == 2
    assert set(r.usage.tokens_by_role) == {"questioner", "drafter", "answerer"}
    assert r.usage.tokens_by_role["questioner"] == 3 * 13
    assert r.usage.models["questioner"] == settings().questioner_model
    assert {"questioner", "drafter", "answerer", "retrieve", "total"} <= set(
        r.usage.latency_ms_by_stage
    )
    assert r.warnings == ()
    assert factory.built["hosted:wiki"].closed == 1
    assert [e.kind for e in events] == [
        "started",
        "question",
        "evidence",
        "draft",
        "question",
        "evidence",
        "draft",
        "stopped",
        "answer",
    ]
    assert dict(events[0].data) == {"run_id": "run-1"}
    assert dict(events[-2].data) == {"reason": "done"}
    assert events[-1].data["run_id"] == "run-1"
    assert out.template_version == "seek-instr-v4"
    assert out.view.instructions == compiler.GENERIC_INSTRUCTIONS  # no context: the generic one
    assert "inquirer_prompted" in out.prompt_hashes


def test_evidence_ids_in_response_equal_the_trajectory_units() -> None:
    out, _, _ = run(req())
    assert out.trajectory is not None
    assert {e.id for e in out.response.evidence} == set(out.trajectory.evidence.uids)
    assert len(out.response.evidence) == len(out.trajectory.evidence.units)


def test_include_evidence_false_omits_the_list_keeps_citations_and_flags_it() -> None:
    out, _, _ = run(req(want={"include_evidence": False}))
    r = out.response
    assert r.evidence == () and r.evidence_omitted is True
    assert out.trajectory is not None
    assert set(r.answer.citations) == set(out.trajectory.evidence.uids)
    assert dict(r.answer.citation_map)  # the markers still resolve to evidence ids


def test_frozen_mode_is_the_paper_answerer_and_says_what_its_citations_mean() -> None:
    script = dict(HAPPY, answerer=["Martin Eberhard and Marc Tarpenning founded Tesla."])
    out, llms, _ = run(req(), script, cfg=settings(answerer_mode="frozen"))
    r = out.response
    assert r.answer.text == "Martin Eberhard and Marc Tarpenning founded Tesla."
    assert out.trajectory is not None
    assert set(r.answer.citations) == set(out.trajectory.evidence.uids)  # all evidence shown
    assert r.answer.citation_map == ()
    assert "citations: evidence shown, not per-claim" in r.warnings
    assert "answerer_frozen" in out.prompt_hashes
    assert len(llms.llm.prompts["answerer"]) == 1


def test_answer_style_reaches_the_answerer_and_never_the_questioner() -> None:
    out, llms, _ = run(req(want={"answer_style": "list", "max_words": 77}))
    (answer_prompt,) = llms.llm.prompts["answerer"]
    assert "a list, one item per line." in answer_prompt and "77 words" in answer_prompt
    for p in llms.llm.prompts["inquirer"]:
        assert "one item per line" not in p and "77" not in p
    assert "seek_answer_citing" in out.prompt_hashes


def test_citing_answer_repair_is_one_call_and_its_warning_is_reported() -> None:
    script = dict(HAPPY, answerer=["Founded by Eberhard [E9].", "Founded by Eberhard [E9]."])
    out, llms, _ = run(req(), script)
    assert len(llms.llm.prompts["answerer"]) == 2
    assert out.response.answer.text == "Founded by Eberhard."
    assert out.response.answer.citations == ()
    assert any("citations repaired/dropped" in w for w in out.response.warnings)


def test_final_redraft_costs_no_second_drafter_call() -> None:
    _, llms, _ = run(req())
    # 2 asks: per ask one resolve + one draft; the loop's final draft is a memo hit.
    assert len(llms.llm.prompts["drafter"]) == 4


def test_hedged_answer_is_an_open_question_and_questions_without_new_evidence_too() -> None:
    def same_doc(call: ToolCall, t: float) -> ToolResult:
        return ToolResult(call=call, items=(ResultItem(text="the one doc", doc_id="d"),))

    script = dict(HAPPY, answerer=["Tesla [E1]; the evidence does not specify the founders."])
    out, _, _ = run(
        req(),
        script,
        factory=FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=same_doc)}),
    )
    r = out.response
    assert r.answer.hedged is True
    assert r.open_questions == ("Who founded Tesla?", r.answer.text)


def test_word_cap_applies_to_the_answer() -> None:
    script = dict(HAPPY, answerer=["one [E1] two three four five six"])
    out, _, _ = run(req(want={"max_words": 4}), script)
    assert out.response.answer.text == "one [E1] two three four"  # markers are not words


# ----------------------------------------------------------------- stops


# A question, its first repeat, its second repeat: the default allowance (1) executes the
# first repeat and stops on the second.
REPEATS = [ask("Who founded Tesla?"), ask("who founded tesla"), ask("WHO founded Tesla?!")]


def test_repeat_guard_stop_with_no_allowance_the_v1_guard() -> None:
    script = dict(HAPPY, inquirer=[ask("Who founded Tesla?"), ask("who founded tesla")])
    out, llms, factory = run(req(), script, cfg=settings(repeat_allowance=0))
    assert out.response.stop_reason == "repeat_guard"
    assert [t.question for t in out.response.trail] == ["Who founded Tesla?"]
    assert len(factory.built["hosted:wiki"].calls) == 1  # the repeat was never sent
    assert out.response.answer.text  # a stopped run still answers
    assert out.repeats_executed == 0


def test_the_default_allowance_is_the_v1_guard() -> None:
    """Settings.repeat_allowance is 0 by default (measured, not adopted)."""
    assert settings().repeat_allowance == 0
    out, _, factory = run(req(), dict(HAPPY, inquirer=list(REPEATS)))
    assert out.response.stop_reason == "repeat_guard"
    assert len(factory.built["hosted:wiki"].calls) == 1 and out.repeats_executed == 0


def test_an_allowance_of_one_executes_one_repeat_then_stops_on_the_next() -> None:
    """Settings.repeat_allowance reaches the guard: the first repeat is executed and charged
    as research executes it (sent to the sources, one question), the second stops the run."""
    out, llms, factory = run(
        req(), dict(HAPPY, inquirer=list(REPEATS)), cfg=settings(repeat_allowance=1)
    )
    r = out.response
    assert r.stop_reason == "repeat_guard"
    assert [t.question for t in r.trail] == ["Who founded Tesla?", "who founded tesla"]
    assert r.usage.questions == 2
    assert [c.arguments["query"] for c in factory.built["hosted:wiki"].calls] == [
        "Who founded Tesla?",
        "who founded tesla",
    ]
    assert len(out.trajectory.turns) == 2
    assert out.repeats_executed == 1
    assert out.persistence_record()["seek_repeats_executed"] == 1
    assert r.answer.text


def test_a_policy_that_moves_on_after_a_repeat_ends_done() -> None:
    script = dict(
        HAPPY,
        inquirer=[
            ask("Who founded Tesla?"),
            ask("who founded tesla"),
            ask("Which company makes the Model S?"),
            STOP,
        ],
    )
    out, _, _ = run(req(), script, cfg=settings(repeat_allowance=1))
    assert out.response.stop_reason == "done"
    assert len(out.response.trail) == 3
    assert out.repeats_executed == 1


def test_a_run_without_repeats_records_zero() -> None:
    out, _, _ = run(req())
    assert out.repeats_executed == 0
    assert out.persistence_record()["seek_repeats_executed"] == 0


def test_deadline_stop_with_an_injected_clock() -> None:
    now = [1000.0]

    def tick(role: str) -> None:
        if role == "inquirer":
            now[0] += 3.0

    script = dict(HAPPY, inquirer=[ask(f"q{i}") for i in range(8)])
    # deadline 10 s, reserve 6 s: cutoff at t = 1004. The guard asks only while one more turn
    # fits: at 1000 (estimate 1 s) yes; at 1003 the first turn took 3 s, 1006 >= 1004, no.
    out, llms, _ = run(
        req(limits={"deadline_ms": 10000}),
        script,
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        on_call=tick,
    )
    assert out.response.stop_reason == "deadline"
    assert len(llms.llm.prompts["inquirer"]) == 1
    assert out.response.answer.text
    assert out.cut is False  # stopped in time: nothing was cut


# ----------------------------------------------------------------- deadline-bounded LLM calls


def clocked(now: list[float], costs: Mapping[str, float]) -> Callable[[str], None]:
    """on_call hook: each call of `role` takes costs[role] seconds of the injected clock."""

    def tick(role: str) -> None:
        now[0] += costs.get(role, 0.0)

    return tick


def test_every_role_but_the_answerer_is_bounded_by_the_cutoff() -> None:
    now = [1000.0]
    llms = LLMs(HAPPY)
    d = SeekDriver(
        settings(answer_reserve_s=6.0, answer_grace_s=2.0),
        source_factory=FakeFactory(),
        llm_factory=llms,
        clock=lambda: now[0],
    )
    limit = d._limits(deadline_at=1030.0)
    assert [limit(r) for r in ("inquirer", "drafter", "router")] == [1024.0] * 3
    assert limit("answerer") == 1032.0


def test_drafter_call_cut_by_the_deadline_ends_as_deadline_and_still_answers() -> None:
    now = [1000.0]
    # deadline 10 s, reserve 6 s: cutoff at 1004. The second resolve call runs past it.
    calls = [0]

    def drafter(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:  # resolve of the second question
            now[0] += 5.0
        return "draft"

    script = dict(HAPPY, drafter=drafter)
    events: list[Event] = []
    out, llms, factory = run(
        req(limits={"deadline_ms": 10000}),
        script,
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        sink=events.append,
    )
    r = out.response
    assert r.stop_reason == "deadline"
    assert r.answer.text == "Martin Eberhard and Marc Tarpenning founded Tesla [E1][E2]."
    assert len(r.evidence) == 2  # the cut question's evidence is kept
    assert set(r.answer.citations) <= {e.id for e in r.evidence}
    assert r.answer.citations and markers_resolve(r)
    # The cut is absorbed at the seam: the research loop completed and the run is scorable.
    assert out.cut is True and out.stop_cause == "deadline" and out.error == ""
    traj = out.trajectory
    assert [t.action.text for t in traj.turns] == [
        "Which company makes the Model S?",
        "Who founded Tesla?",
    ]
    assert traj.turns[1].response_text == ""  # the cut resolve
    assert set(traj.evidence.uids) == {e.id for e in r.evidence}
    assert traj.final_draft is not None and traj.outcome.answer is not None
    assert_reconciles(traj)
    assert factory.built["hosted:wiki"].closed == 1
    assert [e.kind for e in events][-2:] == ["stopped", "answer"]


def test_questioner_call_cut_by_the_deadline_is_a_deadline_stop() -> None:
    now = [1000.0]
    costs = [1.0, 5.0]  # the second questioner call runs past the cutoff (1004)

    def tick(role: str) -> None:
        if role == "inquirer":
            now[0] += costs.pop(0)

    script = dict(HAPPY, inquirer=[ask("q0"), ask("q1"), ask("q2")])
    out, llms, _ = run(
        req(limits={"deadline_ms": 10000}),
        script,
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        on_call=tick,
    )
    assert out.response.stop_reason == "deadline"
    assert len(out.response.trail) == 1
    assert len(llms.llm.prompts["inquirer"]) == 2  # the second was sent, then cut
    assert out.response.answer.text
    assert out.cut is True and out.trajectory.outcome.answer is not None


def test_answerer_within_its_grace_answers() -> None:
    now = [1000.0]
    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0),
        on_call=clocked(now, {"answerer": 11.5}),  # ends at 1011.5 < 1012
    )
    assert out.response.stop_reason == "done"
    assert out.response.answer.text


def test_answerer_past_deadline_and_grace_returns_no_answer() -> None:
    now = [1000.0]
    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0),
        on_call=clocked(now, {"answerer": 12.5}),
    )
    r = out.response
    # The Questioner stopped on its own first: stop_reason reports why asking stopped (the
    # first cause); the missed answer is the empty, hedged text and a warning.
    assert r.stop_reason == "done"
    assert r.answer.text == "" and r.answer.hedged is True
    assert len(r.evidence) == 2
    assert any("answer" in w and "deadline" in w for w in r.warnings)
    assert out.cut is True


def test_max_questions_stop_maps_from_the_loop_budget() -> None:
    script = dict(HAPPY, inquirer=[ask(f"q{i}") for i in range(8)])
    out, llms, _ = run(req(limits={"max_questions": 2}), script)
    assert out.response.stop_reason == "max_questions"
    assert out.response.usage.questions == 2
    assert len(out.response.trail) == 2


def test_questioner_may_stop_on_its_own_after_its_last_allowed_question() -> None:
    """max_turns = max_questions + 1: the STOP after the last question is the policy's, so
    the run is "done", not "max_questions"."""
    out, llms, _ = run(req(limits={"max_questions": 2}))  # HAPPY: ask, ask, stop
    assert out.response.stop_reason == "done"
    assert len(llms.llm.prompts["inquirer"]) == 3


def test_server_limit_caps_max_questions() -> None:
    script = dict(HAPPY, inquirer=[ask(f"q{i}") for i in range(8)])
    out, _, _ = run(
        req(limits={"max_questions": 5}),
        script,
        cfg=settings(max_questions_limit=3, default_max_questions=3),
    )
    assert out.response.usage.questions == 3
    assert out.response.stop_reason == "max_questions"


def test_max_tool_calls_stop() -> None:
    script = dict(HAPPY, inquirer=[ask(f"q{i}") for i in range(8)])
    out, llms, _ = run(req(limits={"max_tool_calls": 1}), script)
    assert out.response.stop_reason == "max_tool_calls"
    assert out.response.usage.tool_calls == 1
    # The second act asked; with no tool call left the guard stopped it (checked after act).
    assert len(llms.llm.prompts["inquirer"]) == 2
    assert len(out.response.trail) == 1


def test_stop_after_the_tool_budget_ran_out_is_done() -> None:
    script = dict(HAPPY, inquirer=[ask("q0"), STOP])
    out, _, _ = run(req(limits={"max_tool_calls": 1}), script)
    assert out.response.stop_reason == "done"


def test_cost_stop() -> None:
    script = dict(HAPPY, inquirer=[ask(f"q{i}") for i in range(8)])
    out, llms, _ = run(req(limits={"max_cost_usd": 0.5}), script, usd=0.1)
    assert out.response.stop_reason == "cost"
    assert out.response.usage.cost_usd >= 0.5


def test_tenant_cost_default_applies() -> None:
    script = dict(HAPPY, inquirer=[ask(f"q{i}") for i in range(8)])
    llms = LLMs(script, usd=0.1)
    d = SeekDriver(settings(), source_factory=FakeFactory(), llm_factory=llms)
    out = d.execute(req(), tenant=SimpleTenant(id="acme", max_cost_usd=0.35), run_id="r")
    assert out.response.stop_reason == "cost"


SELF_HOSTED = dict(questioner_model="qwen3-8b-qd", self_hosted_models=("qwen3-8b-qd",))


def test_malformed_questioner_reply_stops_with_a_warning() -> None:
    """The trained (self-hosted) Questioner keeps the paper's malformed policy: STOP."""
    script = dict(HAPPY, inquirer=["I think we should search for the founder."])
    out, llms, _ = run(req(), script, cfg=settings(**SELF_HOSTED))
    assert out.response.stop_reason == "done"
    assert any("malformed" in w or "not a valid action" in w for w in out.response.warnings)
    assert len(llms.llm.prompts["inquirer"]) == 1  # never re-asked
    assert out.questioner_reasks == 0


# ----------------------------------------------------------------- degraded and errors


def test_answerer_exception_after_a_turn_returns_a_degraded_response() -> None:
    def boom(prompt: str) -> str:
        raise ConnectionError("gateway down")

    events: list[Event] = []
    script = dict(HAPPY, answerer=boom)
    out, _, factory = run(req(), script, sink=events.append)
    r = out.response
    assert r.stop_reason == "degraded"
    assert r.answer.text == "" and r.answer.hedged is True and r.answer.citations == ()
    assert len(r.evidence) == 2
    assert len(r.trail) == 2
    assert any("ConnectionError" in w for w in r.warnings)
    assert out.trajectory.outcome.answer is not None  # the loop completed: scorable
    assert out.cut is True and out.error == "ConnectionError" and out.stop_cause == "degraded"
    assert_reconciles(out.trajectory)
    assert factory.built["hosted:wiki"].closed == 1
    assert [e.kind for e in events][-2:] == ["stopped", "answer"]
    assert events[-2].data["reason"] == "degraded"


def test_drafter_exception_mid_run_is_degraded() -> None:
    calls = [0]

    def flaky(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:
            raise TimeoutError("drafter slow")
        return "draft"

    out, _, _ = run(req(), dict(HAPPY, drafter=flaky))
    assert out.response.stop_reason == "degraded"
    assert len(out.response.evidence) >= 1


def test_exception_before_any_turn_is_raised_and_sources_are_closed() -> None:
    def boom(prompt: str) -> str:
        raise ConnectionError("questioner down")

    factory = FakeFactory()
    with pytest.raises(UpstreamUnavailable) as info:
        run(req(), dict(HAPPY, inquirer=boom), factory=factory)
    assert (info.value.stage, info.value.exc_class) == ("questioner", "ConnectionError")
    assert info.value.__cause__ is None and info.value.__suppress_context__
    assert factory.built["hosted:wiki"].closed == 1


def test_upstream_unavailable_carries_no_upstream_text() -> None:
    def boom(prompt: str) -> str:
        raise ConnectionError(
            "litellm.APIConnectionError: "
            "https://user:pw@gateway.internal:4000/v1?key=k refused"  # pragma: allowlist secret
        )

    with pytest.raises(UpstreamUnavailable) as info:
        run(req(), dict(HAPPY, inquirer=boom))
    text = str(info.value) + repr(info.value) + repr(info.value.args)
    for leaked in ("gateway.internal", "https://", "refused", "pw", "litellm"):
        assert leaked not in text, leaked


def test_a_drafter_failure_before_any_question_names_its_stage() -> None:
    def boom(prompt: str) -> str:
        raise TimeoutError("drafter down")

    with pytest.raises(UpstreamUnavailable) as info:
        run(req(), dict(HAPPY, inquirer=[STOP], drafter=boom))
    assert info.value.stage == "drafter"


def test_limits_error_propagates_before_any_source_is_built() -> None:
    factory = FakeFactory()
    with pytest.raises(LimitsError):
        run(req(limits={"deadline_ms": 2000}), factory=factory, cfg=settings(answer_reserve_s=6.0))
    assert factory.built == {}


def test_no_usable_sources_raises_and_closes_every_built_source() -> None:
    refused = ToolSpec("mcp:x", "rm", "", {"type": "object"}, "generic", None, False, "destructive")
    factory = FakeFactory(
        **{
            "hosted:wiki": lambda n: FakeSource(n, open_error=SourceError(f"{n}: unreachable")),
            "mcp:x": lambda n: FakeSource(n, [refused]),
        }
    )
    request = req(
        sources=[
            {"type": "hosted", "collection": "wiki"},
            {"type": "mcp", "url": "https://x/mcp", "name": "mcp:x"},
        ]
    )
    with pytest.raises(NoUsableSources) as info:
        run(request, factory=factory)
    assert any("unreachable" in w for w in info.value.warnings)
    assert any("mcp:x/rm" in w and "destructive" in w for w in info.value.warnings)
    assert factory.built["hosted:wiki"].closed == 1  # open() raised: still closed
    assert factory.built["mcp:x"].closed == 1


def test_no_sources_at_all_raises() -> None:
    llms = LLMs(HAPPY)
    d = SeekDriver(settings(), source_factory=FakeFactory(), llm_factory=llms)
    with pytest.raises(NoUsableSources):
        d.execute(SeekRequest(need="n"), tenant=TENANT, run_id="r")


def test_tenant_default_sources_are_used_when_the_request_names_none() -> None:
    from pinq_service.models import HostedSourceSpec

    factory = FakeFactory()
    d = SeekDriver(settings(), source_factory=factory, llm_factory=LLMs(HAPPY))
    tenant = SimpleTenant(
        id="acme", default_sources=(HostedSourceSpec(type="hosted", collection="kb"),)
    )
    out = d.execute(SeekRequest(need="n"), tenant=tenant, run_id="r")
    assert out.response.stop_reason == "done"
    assert "hosted:kb" in factory.built


def test_failed_sources_refused_tools_and_dropped_parts_are_warnings() -> None:
    refused = ToolSpec("mcp:x", "rm", "", {"type": "object"}, "generic", None, False, "destructive")

    def with_image(call: ToolCall, t: float) -> ToolResult:
        r = search_hits(call, t)
        return ToolResult(call=call, items=r.items, dropped=1)

    factory = FakeFactory(
        **{
            "mcp:x": lambda n: FakeSource(n, [search_spec(n, ""), refused], behaviour=with_image),
            "http:down": lambda n: FakeSource(
                n, open_error=SourceError(f"{n}: egress denied: private")
            ),
        }
    )
    request = req(
        sources=[
            {"type": "mcp", "url": "https://x/mcp", "name": "mcp:x"},
            {"type": "http", "url": "https://down/s", "name": "http:down"},
        ]
    )
    out, _, _ = run(request, factory=factory)
    w = out.response.warnings
    assert any("egress denied" in x for x in w)
    assert any("mcp:x/rm" in x and "destructive" in x for x in w)
    assert any("mcp:x" in x and "dropped" in x for x in w)
    assert out.response.stop_reason == "done"


def test_a_raising_sink_does_not_end_the_run() -> None:
    def bad(e: Event) -> None:
        raise BrokenPipeError

    out, _, _ = run(req(), sink=bad)
    assert out.response.stop_reason == "done"


def test_tool_errors_are_statuses_not_failures() -> None:
    factory = FakeFactory(
        **{
            "hosted:wiki": lambda n: FakeSource(
                n, behaviour=lambda c, t: error_result(c, "timeout")
            )
        }
    )
    out, _, _ = run(req(), factory=factory)
    assert [c.status for t in out.response.trail for c in t.tool_calls] == ["timeout", "timeout"]
    assert out.response.evidence == ()
    assert out.response.stop_reason == "done"


# ----------------------------------------------------------------- the router


WEATHER = ToolSpec(
    "mcp:wx",
    "get_weather",
    "Weather for a city",
    {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    "generic",
    None,
    True,
)


def wx_source(name: str) -> FakeSource:
    def weather(call: ToolCall, t: float) -> ToolResult:
        return ToolResult(call=call, items=(ResultItem(text=f"Rain in {call.arguments['city']}"),))

    return FakeSource(name, [WEATHER], behaviour=weather)


def test_router_routes_generic_tools_without_seeing_the_context() -> None:
    script = dict(
        HAPPY,
        inquirer=[ask("What is the weather in Oslo?"), STOP],
        router=[
            json.dumps({"calls": [{"tool": "mcp:wx/get_weather", "arguments": {"city": "Oslo"}}]})
        ],
        answerer=["Rain [E1]."],
    )
    request = req(
        need="weather for my trip",
        context="CONFIDENTIAL: the board meets in Bergen on Friday",
        sources=[{"type": "mcp", "url": "https://wx/mcp", "name": "mcp:wx"}],
    )
    out, llms, factory = run(request, script, factory=FakeFactory(**{"mcp:wx": wx_source}))
    assert [c.arguments for c in factory.built["mcp:wx"].calls] == [{"city": "Oslo"}]
    assert out.response.evidence[0].text == "Rain in Oslo"
    router_prompts = "\n".join(llms.llm.prompts["router"])
    assert "weather for my trip" in router_prompts
    assert "CONFIDENTIAL" not in router_prompts and "Bergen" not in router_prompts
    assert "router" in out.response.usage.tokens_by_role
    assert out.response.usage.models["router"] == settings().router_model


def test_router_failure_does_not_degrade_the_run() -> None:
    def boom(prompt: str) -> str:
        raise TimeoutError("router slow")

    script = dict(HAPPY, inquirer=[ask("q1"), STOP], router=boom, answerer=["x [E1]"])
    request = req(
        sources=[
            {"type": "hosted", "collection": "wiki"},
            {"type": "mcp", "url": "https://wx/mcp", "name": "mcp:wx"},
        ]
    )
    out, _, _ = run(request, script, factory=FakeFactory(**{"mcp:wx": wx_source}))
    assert out.response.stop_reason == "done"
    assert any("router" in w and "TimeoutError" in w for w in out.response.warnings)
    assert [(c.source, c.status) for c in out.response.trail[0].tool_calls] == [
        ("hosted:wiki", "ok"),
        ("(router)", "error"),
    ]


def test_generic_tools_alone_with_router_calls_zero_are_not_usable() -> None:
    request = req(sources=[{"type": "mcp", "url": "https://wx/mcp", "name": "mcp:wx"}])
    with pytest.raises(NoUsableSources):
        run(request, factory=FakeFactory(**{"mcp:wx": wx_source}), cfg=settings(router_calls=0))


# ----------------------------------------------------------------- invariants


def test_questioner_prompts_contain_no_limit_values_over_a_whole_run() -> None:
    """The questioner sees no limit values, end to end: every questioner prompt."""
    script = dict(HAPPY, inquirer=[ask("first question"), ask("second question"), STOP])
    out, llms, _ = run(
        req(
            limits={
                "max_questions": 13,
                "max_tool_calls": 37,
                "deadline_ms": 27731,
                "max_cost_usd": 4.913,
            }
        ),
        script,
        cfg=settings(max_questions_limit=16),
    )
    prompts = llms.llm.prompts["inquirer"]
    assert len(prompts) == 3
    q_kwargs = [k for k in llms.llm.kwargs if k["role"] == "inquirer"]
    blob = "\n".join(prompts) + repr(q_kwargs)
    for value in ("27731", "27.731", "4.913", "37", "13"):
        assert value not in blob, value


def test_one_question_charge_per_accepted_ask_and_the_ledger_reconciles() -> None:
    out, _, _ = run(req())
    traj = out.trajectory
    assert traj is not None
    asks = [t for t in traj.turns]
    assert out.response.usage.questions == len(asks) == 2
    turn_usage = sum((t.usage for t in traj.turns), start=type(traj.usage)())
    led = BudgetLedger(cap=1)
    for c in traj.calls:
        led.record_call(c)
    assert led.reconcile(turn_usage, traj.terminal_usage)


def test_source_names_default_and_stay_unique() -> None:
    specs = SeekRequest.model_validate(
        {
            "need": "n",
            "sources": [
                {"type": "hosted", "collection": "wiki"},
                {"type": "hosted", "collection": "wiki"},
                {"type": "http", "url": "https://Search.Example.com:8443/q"},
                {"type": "mcp", "url": "https://[2001:db8::1]/mcp"},
                {"type": "hosted", "collection": "kb", "name": "hosted:wiki-2"},
            ],
        }
    ).sources
    assert specs is not None
    assert source_names(specs) == [
        "hosted:wiki",
        "hosted:wiki-3",
        "http:search.example.com",
        "mcp:2001:db8::1",
        "hosted:wiki-2",
    ]


# ----------------------------------------------------------------- the default factory


def test_default_factory_runs_a_real_hosted_collection(tmp_path: Path) -> None:
    cfg = settings(collections_dir=tmp_path / "collections")
    factory = DefaultSourceFactory.from_settings(cfg)
    factory.registry.register(
        "acme",
        "wiki",
        [
            {"id": "tesla", "text": "Tesla, Inc. makes the Model S electric car."},
            {"id": "founders", "text": "Tesla was founded by Martin Eberhard and Marc Tarpenning."},
            {"id": "noise", "text": "The okapi is a mammal native to the Congo."},
        ],
    )
    out, _, _ = run(req(), factory=factory, cfg=cfg)
    r = out.response
    assert r.stop_reason == "done"
    # the first question found the Model S paragraph (evidence is in E-number order, so
    # discovery is read from found_by_question, not from position)
    assert next(e for e in r.evidence if e.doc_id == "tesla").found_by_question == 0
    assert {e.doc_id for e in r.evidence} >= {"tesla", "founders"}

    # Another tenant cannot reach acme's collection: the source fails, nothing is usable.
    d = SeekDriver(cfg, source_factory=factory, llm_factory=LLMs(HAPPY))
    with pytest.raises(NoUsableSources) as info:
        d.execute(req(), tenant=SimpleTenant(id="other"), run_id="r2")
    assert any("unknown collection" in w for w in info.value.warnings)


def test_default_factory_builds_each_singleton_once(tmp_path: Path) -> None:
    cfg = settings(collections_dir=tmp_path)
    f = DefaultSourceFactory.from_settings(cfg)
    built = [
        f.build(s, name=f"mcp:{i}", tenant=TENANT, open_timeout_s=1.0)
        for i, s in enumerate(
            SeekRequest.model_validate(
                {
                    "need": "n",
                    "sources": [
                        {"type": "mcp", "url": "https://a/mcp"},
                        {"type": "http", "url": "https://b/s"},
                    ],
                }
            ).sources
            or ()
        )
    ]
    mcp_src, http_src = (b.source for b in built)
    assert mcp_src._slots is f.mcp_slots  # type: ignore[attr-defined]
    assert mcp_src._egress is f.egress is http_src._egress  # type: ignore[attr-defined]
    assert "a/mcp" in built[0].identity and "b/s" in built[1].identity
    for b in built:
        b.source.close()


def test_response_hedged_uses_the_service_hedges() -> None:
    script = dict(HAPPY, answerer=["The evidence does not settle who founded Tesla [E1][E2]."])
    out, _, _ = run(req(), script)
    assert out.response.answer.hedged is True


# ----------------------------------------------------------------- review follow-ups


def test_one_draft_event_per_question_even_without_new_evidence() -> None:
    def same_doc(call: ToolCall, t: float) -> ToolResult:
        return ToolResult(call=call, items=(ResultItem(text="the one doc", doc_id="d"),))

    events: list[Event] = []
    run(
        req(),
        factory=FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=same_doc)}),
        sink=events.append,
    )
    seq = [
        (e.kind, e.data["index"], e.data.get("cached"))
        for e in events
        if e.kind in ("question", "evidence", "draft")
    ]
    assert seq == [
        ("question", 0, None),
        ("evidence", 0, None),
        ("draft", 0, False),
        ("question", 1, None),
        ("evidence", 1, None),
        ("draft", 1, True),
    ]


def test_the_first_cause_is_kept_when_a_later_call_is_cut() -> None:
    now = [1000.0]
    script = dict(HAPPY, inquirer=list(REPEATS))
    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        script,
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0),
        on_call=clocked(now, {"answerer": 20.0}),
    )
    r = out.response
    assert r.stop_reason == "repeat_guard"
    assert r.answer.text == "" and r.answer.hedged is True
    assert any("not written within the deadline" in w for w in r.warnings)


def test_an_empty_answer_is_hedged() -> None:
    out, _, _ = run(req(), dict(HAPPY, answerer=["   "]), cfg=settings(answerer_mode="frozen"))
    assert out.response.answer.text == "" and out.response.answer.hedged is True


def test_opening_sources_past_the_cutoff_asks_nothing() -> None:
    now = [1000.0]

    class SlowOpen(FakeSource):
        def open(self) -> list[ToolSpec]:
            now[0] += 5.0  # deadline 10 s, reserve 6 s: the cutoff (1004) passes while opening
            return super().open()

    llms = LLMs(HAPPY)
    d = SeekDriver(
        settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        source_factory=FakeFactory(**{"hosted:wiki": lambda n: SlowOpen(n)}),
        llm_factory=llms,
        clock=lambda: now[0],
    )
    out = d.execute(req(limits={"deadline_ms": 10000}), tenant=TENANT, run_id="r")
    r = out.response
    assert r.stop_reason == "deadline"
    assert r.answer.text == "" and r.answer.hedged is True
    assert any("opening the sources" in w for w in r.warnings)
    assert llms.llm.n == 0  # no LLM call at all
    assert out.trajectory.turns == () and out.stop_cause == "deadline"


def test_a_hanging_source_cannot_push_a_run_past_deadline_and_grace() -> None:
    """probe2, in real time: the tool wait ends at the cutoff, the cut resolve is refused,
    and the answer is written inside deadline + answer_grace_s."""
    import threading
    import time

    release = threading.Event()

    def never(call: ToolCall, t: float) -> ToolResult:
        release.wait(10.0)
        return ToolResult(call=call, items=())

    cfg = settings(
        call_timeout_s=3.0, answer_reserve_s=0.5, answer_grace_s=0.5, turn_estimate_s=0.2
    )
    try:
        t0 = time.monotonic()
        out, _, _ = run(
            req(limits={"deadline_ms": 2000}),
            factory=FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=never)}),
            cfg=cfg,
        )
        elapsed = time.monotonic() - t0
    finally:
        release.set()
    assert elapsed < 2.0 + 0.5
    assert out.response.stop_reason == "deadline"
    assert [c.status for t in out.response.trail for c in t.tool_calls] == ["timeout"]


def test_prompt_hashes_are_full_sha256() -> None:
    request = req(
        sources=[
            {"type": "hosted", "collection": "wiki"},
            {"type": "mcp", "url": "https://wx/mcp", "name": "mcp:wx"},
        ]
    )
    script = dict(HAPPY, inquirer=[STOP], router=[json.dumps({"calls": []})])
    out, _, _ = run(request, script, factory=FakeFactory(**{"mcp:wx": wx_source}))
    assert "seek_router" in out.prompt_hashes and "seek_answer_citing" in out.prompt_hashes
    hashes = dict(out.prompt_hashes)
    assert hashes.pop("nonce_scheme") == "hmac-v1"
    assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values())


def test_the_nonce_secret_reaches_no_prompt_and_no_log(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    secret = "distinctive-nonce-secret-7731"  # pragma: allowlist secret # gitleaks:allow
    caplog.set_level(logging.DEBUG)
    out, llms, _ = run(req(), cfg=settings(answer_nonce_secret=secret))
    blob = repr(llms.llm.prompts) + repr(llms.llm.kwargs) + caplog.text
    assert secret not in blob
    assert secret not in repr(settings(answer_nonce_secret=secret))
    assert out.response.answer.citations


def test_production_needs_its_own_nonce_secret() -> None:
    from pinq_service.settings import SettingsError

    base = dict(questioner_model="qwen3-8b-qd", llm_base_url="https://gateway.example/v1")
    with pytest.raises(SettingsError, match="ANSWER_NONCE_SECRET"):
        settings(**base).require_production()
    real = "a-real-deployment-secret"  # pragma: allowlist secret
    settings(**base, answer_nonce_secret=real).require_production()


# ----------------------------------------------------------------- failures of one role


def test_a_run_where_every_call_was_refused_is_degraded() -> None:
    """probe5: abandoned calls of a hostile run hold the shared slots; a later run whose
    every call is refused must not report a confident 'done' on zero evidence."""
    import threading

    from pinq_service import resolver as resolver_mod
    from pinq_service.resolver import CallLimiter

    limiter = CallLimiter(total=2, per_tenant=2)
    release = threading.Event()

    def never(call: ToolCall, t: float) -> ToolResult:
        release.wait(10.0)
        return ToolResult(call=call, items=())

    cfg = settings(call_timeout_s=0.2)
    old = resolver_mod.STRAGGLER_GRACE_S
    resolver_mod.STRAGGLER_GRACE_S = 0.05
    try:
        hostile = SeekDriver(
            cfg,
            source_factory=FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=never)}),
            llm_factory=LLMs(HAPPY),
            limiter=limiter,
        )
        hostile.execute(req(), tenant=SimpleTenant(id="acme"), run_id="h")
        d = SeekDriver(cfg, source_factory=FakeFactory(), llm_factory=LLMs(HAPPY), limiter=limiter)
        out = d.execute(req(), tenant=SimpleTenant(id="acme"), run_id="g")
    finally:
        release.set()
        resolver_mod.STRAGGLER_GRACE_S = old
    r = out.response
    assert r.stop_reason == "degraded"
    assert r.evidence == ()
    assert all(t.note for t in r.trail)
    assert any("refused" in w and "busy" in w for w in r.warnings)
    assert out.busy_refusals == sum(len(t.tool_calls) for t in r.trail) > 0  # for metrics


def test_another_tenant_keeps_its_share() -> None:
    import threading

    from pinq_service import resolver as resolver_mod
    from pinq_service.resolver import CallLimiter

    limiter = CallLimiter(total=2, per_tenant=1)
    release = threading.Event()

    def never(call: ToolCall, t: float) -> ToolResult:
        release.wait(10.0)
        return ToolResult(call=call, items=())

    cfg = settings(call_timeout_s=0.2)
    old = resolver_mod.STRAGGLER_GRACE_S
    resolver_mod.STRAGGLER_GRACE_S = 0.05
    try:
        bad = FakeFactory(**{"hosted:wiki": lambda n: FakeSource(n, behaviour=never)})
        SeekDriver(cfg, source_factory=bad, llm_factory=LLMs(HAPPY), limiter=limiter).execute(
            req(), tenant=SimpleTenant(id="hostile"), run_id="h"
        )
        d = SeekDriver(cfg, source_factory=FakeFactory(), llm_factory=LLMs(HAPPY), limiter=limiter)
        out = d.execute(req(), tenant=SimpleTenant(id="good"), run_id="g")
    finally:
        release.set()
        resolver_mod.STRAGGLER_GRACE_S = old
    assert out.response.stop_reason == "done" and len(out.response.evidence) == 2


def test_the_default_limiter_uses_the_per_tenant_setting() -> None:
    d = SeekDriver(
        settings(max_inflight_per_tenant=3), source_factory=FakeFactory(), llm_factory=LLMs(HAPPY)
    )
    assert d.limiter._per_tenant == 3


def test_a_bug_inside_the_resolver_after_a_question_is_degraded() -> None:
    """probe6: an exception from inside Resolver.search mid-run is a degraded run with the
    evidence so far, not an escape."""
    from pinq_service import resolver as resolver_mod

    orig = resolver_mod.units_from
    n = [0]

    def flaky(result: Any, **kw: Any) -> Any:
        n[0] += 1
        if n[0] == 2:
            raise UnicodeError("odd bytes from a source")
        return orig(result, **kw)

    resolver_mod.units_from = flaky
    try:
        out, _, _ = run(req())
    finally:
        resolver_mod.units_from = orig
    r = out.response
    assert r.stop_reason == "degraded"
    assert len(r.evidence) == 1  # the first question's
    assert any("UnicodeError" in w for w in r.warnings)
    assert out.error == "UnicodeError"
    # Absorbed inside the Retriever seam: the loop completed and its trajectory is the real
    # one, with both asked questions as turns (not the driver's last-resort stub).
    assert len(out.trajectory.turns) == 2 and out.trajectory.stop_reason != "error"


def test_a_resolver_bug_on_the_first_question_is_still_degraded() -> None:
    """The question was asked (and charged): after it, a failure is degraded, not raised."""
    from pinq_service import resolver as resolver_mod

    orig = resolver_mod.units_from

    def broken(result: Any, **kw: Any) -> Any:
        raise UnicodeError("odd")

    resolver_mod.units_from = broken
    try:
        out, _, _ = run(req())
    finally:
        resolver_mod.units_from = orig
    assert out.response.stop_reason == "degraded"


def test_a_drafter_failure_still_gets_an_answer_from_the_evidence() -> None:
    """The answerer does not share the failed role's fate; it answers what was found."""
    calls = [0]

    def flaky(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:
            raise TimeoutError("drafter slow")
        return "draft"

    out, llms, _ = run(req(), dict(HAPPY, drafter=flaky))
    r = out.response
    assert r.stop_reason == "degraded"
    assert r.answer.text and r.answer.produced is True
    assert len(llms.llm.prompts["answerer"]) == 1
    assert any("TimeoutError" in w for w in r.warnings)


def test_a_questioner_failure_mid_run_still_gets_an_answer() -> None:
    def second_fails(prompt: str, n: list[int] = [0]) -> str:  # noqa: B006
        n[0] += 1
        if n[0] == 2:
            raise ConnectionError("vllm down")
        return ask("Which company makes the Model S?")

    out, _, _ = run(req(), dict(HAPPY, inquirer=second_fails))
    assert out.response.stop_reason == "degraded"
    assert out.response.answer.produced and out.response.answer.text


def test_the_deadline_warning_only_when_no_answer_was_written() -> None:
    """probe4: the answer was written, only the citation repair was cut."""
    from pinq_service.deadline import DeadlineExceeded

    calls = [0]

    def answerer(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 2:
            raise DeadlineExceeded("answerer")
        return "Founded by Eberhard [E9] and Tarpenning [E1]."

    out, _, _ = run(req(), dict(HAPPY, answerer=answerer))
    r = out.response
    assert r.answer.text == "Founded by Eberhard and Tarpenning [E1]."
    assert r.answer.produced is True
    assert not any("not written within the deadline" in w for w in r.warnings)


def test_produced_is_false_when_no_answer_was_written() -> None:
    def boom(prompt: str) -> str:
        raise ConnectionError("gateway down")

    out, _, _ = run(req(), dict(HAPPY, answerer=boom))
    assert out.response.answer.produced is False and out.response.answer.text == ""


# ----------------------------------------------------------------- more failure paths


def test_the_persistence_record_carries_the_service_stop_and_cut() -> None:
    out, _, _ = run(req())
    rec = out.persistence_record()
    json.dumps(rec)  # plain JSON
    assert rec["seek_stop_cause"] == "done" and rec["seek_cut"] is False
    assert rec["trajectory"]["stop_reason"] == "policy_stop"
    assert rec["template_version"] == out.template_version
    assert rec["prompt_hashes"] == out.prompt_hashes
    assert rec["response"] == out.response.model_dump(mode="json")
    assert len(rec["trajectory"]["turns"]) == 2


def test_the_persistence_record_carries_the_profile() -> None:
    out, _, _ = run(req())
    assert out.persistence_record()["seek_profile"] == "custom"
    out, _, _ = run(req(), cfg=settings(profile="gateway"))
    assert out.persistence_record()["seek_profile"] == "gateway"
    assert out.persistence_record()["seek_profile_overrides"] == {}
    # what ran differently from the profile is recorded beside it, never hidden by it
    out, _, _ = run(req(), cfg=settings(profile="gateway", answerer_reasoning_effort="none"))
    assert out.persistence_record()["seek_profile_overrides"] == {
        "answerer_reasoning_effort": "none"
    }


def test_guard_forced_stops_are_recorded_as_error() -> None:
    script = dict(HAPPY, inquirer=list(REPEATS))
    out, _, _ = run(req(), script)
    assert out.trajectory.stop_reason == "policy_stop"  # run_loop's, untouched
    rec = out.persistence_record()
    assert rec["trajectory"]["stop_reason"] == "error"
    assert rec["seek_stop_cause"] == "repeat_guard"


def test_a_fallback_draft_is_not_stamped_on_a_turn_with_other_evidence() -> None:
    now = [1000.0]
    calls = [0]

    def drafter(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:  # the second question's resolve runs past the cutoff
            now[0] += 5.0
        return "draft"

    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, drafter=drafter),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
    )
    rec = out.persistence_record()
    t0, t1 = rec["trajectory"]["turns"]
    assert t0["draft_sha"] and not t0.get("seek_draft_fallback")
    assert t1["draft_sha"] == "" and t1["draft_text"] == "" and t1["seek_draft_fallback"] is True
    assert rec["trajectory"]["final_draft"] is None
    assert rec["trajectory"]["seek_final_draft_fallback"] is True
    assert rec["seek_cut"] is True and rec["seek_stop_cause"] == "deadline"
    assert rec["trajectory"]["stop_reason"] == "error"


def test_the_empty_trajectory_of_a_run_that_never_asked_is_recorded_as_error() -> None:
    now = [1000.0]

    class SlowOpen(FakeSource):
        def open(self) -> list[ToolSpec]:
            now[0] += 5.0
            return super().open()

    d = SeekDriver(
        settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
        source_factory=FakeFactory(**{"hosted:wiki": lambda n: SlowOpen(n)}),
        llm_factory=LLMs(HAPPY),
        clock=lambda: now[0],
    )
    out = d.execute(req(limits={"deadline_ms": 10000}), tenant=TENANT, run_id="r")
    rec = out.persistence_record()
    assert rec["trajectory"]["stop_reason"] == "error" and rec["trajectory"]["turns"] == []
    assert rec["seek_stop_cause"] == "deadline"


def test_a_turn_zero_stop_is_persisted_as_policy_stop() -> None:
    out, _, _ = run(req(), dict(HAPPY, inquirer=[STOP]))
    assert out.response.stop_reason == "done" and out.trajectory.turns == ()
    assert out.persistence_record()["trajectory"]["stop_reason"] == "policy_stop"


def test_a_turn_whose_resolve_was_cut_is_marked() -> None:
    now = [1000.0]
    calls = [0]

    def drafter(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:  # the second question's resolve runs past the cutoff
            now[0] += 5.0
        return "draft"

    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, drafter=drafter),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
    )
    t0, t1 = out.persistence_record()["trajectory"]["turns"]
    assert "seek_resolve_cut" not in t0
    assert t1["seek_resolve_cut"] is True and t1["response_text"] == ""


# ----------------------------------------------------------------- what the edge needs


def test_the_persistence_record_keeps_the_full_evidence_the_caller_omitted() -> None:
    """GET /v1/runs/{id} returns the stored run with its full evidence."""
    out, _, _ = run(req(want={"include_evidence": False}))
    assert out.response.evidence == () and out.response.evidence_omitted is True
    stored = out.persistence_record()["response"]
    assert {e["id"] for e in stored["evidence"]} == set(out.trajectory.evidence.uids)
    assert stored["evidence_omitted"] is False
    assert all(e["text"] for e in stored["evidence"])
    full, _, _ = run(req())
    assert stored["evidence"] == full.persistence_record()["response"]["evidence"]
    assert stored["answer"] == out.response.model_dump(mode="json")["answer"]


def test_the_outcome_counts_citations_dropped() -> None:
    clean, _, _ = run(req())
    assert clean.citations_dropped == 0
    script = dict(HAPPY, answerer=["By Eberhard [E9][E8].", "By Eberhard [E9][E8][E9]."])
    out, _, _ = run(req(), script)
    assert out.response.answer.citations == ()
    assert out.citations_dropped == 2  # E9 and E8 named no evidence item and were stripped
    assert clean.busy_refusals == 0


# ----------------------------------------------------------------- gate-1 parity mode


def seeds_by_role(llm: FakeLLM) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for k in llm.kwargs:
        seeds = out.setdefault(k["role"], [])
        if k["role"] == "inquirer" or k["seed"] not in seeds:
            seeds.append(k["seed"])
    return out


def _research_view() -> Any:
    from pinq.view import make_view

    return make_view(
        task_id="2hop__77_88",
        suite_id="musique",
        question="Who founded the company that makes the Model S?",
        instructions="Answer the question using a closed pool of 20 paragraphs.",
        corpus_id="musique_v1",
        corpus_hash="c0ffee",
        word_cap=30,
    )


def _research_pool() -> dict[str, Any]:
    import dataclasses

    from pinq.types import EvidenceUnit

    def unit(i: int, title: str, text: str) -> EvidenceUnit:
        u = EvidenceUnit.make(
            corpus_id="musique_v1",
            doc_id=f"2hop__77_88:{i}",
            span=f"0:{len(text)}",
            title=title,
            text=text,
        )
        return dataclasses.replace(u, score=float(i) + 0.5)

    return {
        "doc:Which company makes the Model S?": unit(3, "Tesla", "Tesla makes the Model S."),
        "doc:Who founded Tesla?": unit(9, "Tesla, Inc.", "Tesla was founded by Eberhard."),
    }


def test_without_parity_the_run_is_compiled_production_and_seed_zero() -> None:
    out, llms, _ = run(req())
    view = out.trajectory.view
    assert (view.suite_id, view.task_id) == ("seek", "run-1")
    assert view.instructions == compiler.GENERIC_INSTRUCTIONS
    assert seeds_by_role(llms.llm) == {"inquirer": [0, 1, 2], "drafter": [0], "answerer": [0]}
    assert out.template_version == "seek-instr-v4" and "seek_instructions" in out.prompt_hashes
    assert {u.corpus_id for u in out.trajectory.evidence.units} == {"hosted:wiki/search"}


def test_parity_mode_runs_the_research_view_units_and_seed() -> None:
    from pinq_service.driver import PARITY_TEMPLATE_VERSION, ResearchParity

    view, pool = _research_view(), _research_pool()
    parity = ResearchParity(
        view=view, units_of=lambda r: tuple(pool[i.doc_id] for i in r.items), seed=3
    )
    llms = LLMs(HAPPY)
    d = SeekDriver(
        settings(answerer_mode="frozen"),
        source_factory=FakeFactory(),
        llm_factory=llms,
        parity=parity,
    )
    out = d.execute(req(), tenant=TENANT, run_id="run-1")
    traj = out.trajectory
    assert traj.view == view
    # The Questioner sees the suite's own instructions, as in the paper's runs.
    assert all(view.instructions in p for p in llms.llm.prompts["inquirer"])
    # The run's seed, as run_loop hands it out (the Questioner adds its ask count).
    assert seeds_by_role(llms.llm) == {"inquirer": [3, 4, 5], "drafter": [3], "answerer": [3]}
    assert [u for u in traj.evidence.units] == list(pool.values())
    assert [u.score for u in traj.evidence.units] == [3.5, 9.5]
    assert [e.id for e in out.response.evidence] == [u.uid for u in pool.values()]
    assert out.template_version == PARITY_TEMPLATE_VERSION
    assert "seek_instructions" not in out.prompt_hashes
    assert out.stop_cause == "done" and traj.stop_reason == "policy_stop"


def test_parity_mode_is_off_unless_given() -> None:
    import inspect as _inspect

    sig = _inspect.signature(SeekDriver.__init__)
    assert sig.parameters["parity"].default is None


def test_only_the_gate_harness_names_the_parity_seams() -> None:
    """Parity mode is reachable from the gate harness only: no production module but the
    two that define the seam names it, and the app builds its driver without it."""
    import re as _re

    pattern = _re.compile(r"ResearchParity|units_of=|parity=")
    users = sorted(
        str(f.relative_to(REPO))
        for root in ("src", "scripts")
        for f in (REPO / root).rglob("*.py")
        if pattern.search(f.read_text(encoding="utf-8", errors="replace"))
    )
    assert users == [
        "scripts/seek/gate.py",
        "src/pinq_service/driver.py",
        "src/pinq_service/resolver.py",
    ]


def test_the_app_builds_its_driver_without_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from pinq_service.api import create_app
    from pinq_service.probe import ProbeResult

    s = settings(
        runstore_dir=tmp_path / "runs",
        tenants_file=tmp_path / "tenants.json",
        collections_dir=tmp_path / "collections",
    )
    (tmp_path / "tenants.json").write_text(json.dumps({"tenants": []}))
    app = create_app(
        s,
        llm_factory=LLMs(HAPPY),
        source_factory=FakeFactory(),
        probe=lambda: ProbeResult(True, "ok"),
    )
    with TestClient(app):
        drv = app.state.service.driver
        assert isinstance(drv, SeekDriver) and drv._parity is None


def test_the_default_factory_gives_mcp_sources_the_tenant_s_session_share() -> None:
    from pinq_service.models import McpSourceSpec

    s = settings(max_mcp_sessions=10, max_mcp_sessions_per_tenant=3)
    factory = DefaultSourceFactory(
        s,
        registry=None,  # type: ignore[arg-type]
        egress=object(),  # type: ignore[arg-type]
        mcp_slots=driver_mod.session_slots(s.max_mcp_sessions, s.max_mcp_sessions_per_tenant),
    )
    spec = McpSourceSpec.model_validate({"type": "mcp", "url": "https://kb.example/mcp/"})
    built = factory.build(spec, name="kb", tenant=SimpleTenant(id="acme"), open_timeout_s=1.0)
    assert built.source._tenant == "acme"  # type: ignore[attr-defined]
    assert factory.mcp_slots.per_tenant == 3 and factory.mcp_slots.total == 10


def test_the_default_factory_bounds_a_cold_hosted_index_by_the_open_timeout() -> None:
    from pinq_service.models import HostedSourceSpec

    seen: list[Any] = []

    class Registry:
        def get(self, tenant: str, name: str, **kw: Any) -> Any:
            seen.append((tenant, name, kw))
            raise SourceError(f"collection {name!r} is loading")

    factory = DefaultSourceFactory(
        settings(),
        registry=Registry(),  # type: ignore[arg-type]
        egress=object(),  # type: ignore[arg-type]
        mcp_slots=None,
    )
    spec = HostedSourceSpec.model_validate({"type": "hosted", "collection": "wiki"})
    with pytest.raises(SourceError, match="loading"):
        factory.build(spec, name="hosted:wiki", tenant=SimpleTenant(id="acme"), open_timeout_s=2.5)
    assert seen == [("acme", "wiki", {"timeout_s": 2.5})]


def test_the_response_evidence_is_in_e_number_order() -> None:
    """evidence[k-1] is the item the answer calls E<k> (the answerer numbers the evidence in
    its canonical order), so a caller can read a marker without citation_map."""
    script = dict(
        HAPPY,
        inquirer=[ask("Who founded Tesla?"), ask("Which company makes the Model S?"), STOP],
    )
    out, _, _ = run(req(), script)
    ev = out.response.evidence
    assert [e.id for e in ev] == [u.uid for u in out.trajectory.evidence.units]
    cmap = dict(out.response.answer.citation_map)
    assert cmap  # the citing answerer cited every item
    for marker, uid in cmap.items():
        assert ev[int(marker[1:]) - 1].id == uid


# ----------------------------------------------------------------- non-ASCII markers


def test_lenticular_markers_resolve_in_the_response() -> None:
    """gpt-oss-120b's `【E#】` is a citation, normalized to `[E#]`, and every
    marker left in the text resolves through citation_map."""
    script = dict(HAPPY, answerer=["Founded by Eberhard【E1】 and Tarpenning 【E2】."])
    out, llms, _ = run(req(), script)
    r = out.response
    assert len(llms.llm.prompts["answerer"]) == 1
    assert r.answer.text == "Founded by Eberhard[E1] and Tarpenning [E2]."
    assert markers_resolve(r) and len(r.answer.citation_map) == 2
    assert not any("citations repaired" in w for w in r.warnings)
    assert out.citations_dropped == 0 and out.citation_repaired is False


def test_unresolvable_markers_reach_the_dropped_citations_metric() -> None:
    """A reply whose markers could not be resolved (junk, in any bracket) is counted in
    `seek_citations_dropped_total`, not silently stripped."""
    from pinq_service.metrics import SeekMetrics

    reply = "Founded by Eberhard 【E1 p. 4】 and Tarpenning [E2]."
    out, _, _ = run(req(), dict(HAPPY, answerer=[reply]))
    assert out.response.answer.text == "Founded by Eberhard and Tarpenning [E2]."
    assert out.citations_dropped == 1
    m = SeekMetrics()
    m.observe("acme", out, latency_s=1.0)
    assert m.registry.get_sample_value("seek_citations_dropped_total") == 1.0


# ----------------------------------------------------------------- the hard deadline

FAST = dict(answer_reserve_s=0.5, answer_grace_s=0.3, turn_estimate_s=0.2)


def _blocking(release: threading.Event, first: str | None = None) -> Callable[[str], str]:
    """An answerer that ignores every timeout: its first reply is `first` (when given), and
    the next call blocks until released (5 s at most, so a red run ends)."""
    calls = [0]

    def answer(prompt: str) -> str:
        calls[0] += 1
        if first is not None and calls[0] == 1:
            return first
        release.wait(5.0)
        return "too late [E1]."

    return answer


def _wait_for_llm_workers(timeout: float = 2.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end and any(
        t.name.startswith("seek-llm-") for t in threading.enumerate()
    ):
        time.sleep(0.01)


def test_a_blocked_answer_call_returns_within_deadline_plus_grace() -> None:
    release = threading.Event()
    script = dict(HAPPY, inquirer=[ask("q0"), STOP], answerer=_blocking(release))
    t0 = time.monotonic()
    try:
        out, _, _ = run(req(limits={"deadline_ms": 2000}), script, cfg=settings(**FAST))
    finally:
        release.set()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0 + 0.3 + 0.25, f"{elapsed - 2.3:.2f} s past deadline + grace"
    r = out.response
    assert r.answer.produced is False and out.cut is True
    assert any("answer" in w and "deadline" in w for w in r.warnings)


def test_a_blocked_repair_call_returns_within_deadline_plus_grace() -> None:
    """The shape of a live run: the first answer cites nothing, the repair call is sent (no floor,
    the first call was quick) and hangs; the run returns on time with the first reply."""
    release = threading.Event()
    script = dict(
        HAPPY,
        inquirer=[ask("q0"), STOP],
        answerer=_blocking(release, first="Founded by Eberhard."),
    )
    cfg = settings(**FAST, answer_repair_min_s=0.0)
    t0 = time.monotonic()
    try:
        out, llms, _ = run(req(limits={"deadline_ms": 2000}), script, cfg=cfg)
    finally:
        release.set()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0 + 0.3 + 0.25, f"{elapsed - 2.3:.2f} s past deadline + grace"
    r = out.response
    assert len(llms.llm.prompts["answerer"]) == 2  # the repair was sent, then abandoned
    assert r.answer.text == "Founded by Eberhard."
    assert any("repair call failed (DeadlineExceeded)" in w for w in r.warnings)


def test_an_abandoned_answer_call_is_in_the_run_s_accounting() -> None:
    """The cut call's wall time is in latency_ms_by_stage, it is counted per role in
    usage, and its cost is reported as unknown, never silently omitted."""
    release = threading.Event()
    script = dict(HAPPY, inquirer=[ask("q0"), STOP], answerer=_blocking(release))
    try:
        out, llms, _ = run(req(limits={"deadline_ms": 2000}), script, cfg=settings(**FAST))
    finally:
        release.set()
    # The abandoned call then replies and records its telemetry, as MeteredClient does: it
    # must not reach the run's ledger, which the run (and the gate's reconcile) already read.
    _wait_for_llm_workers()
    assert len(llms.llm.ledger.calls) == len(out.trajectory.calls)
    assert not any(c.actor == "answerer" for c in llms.llm.ledger.calls)
    u = out.response.usage
    assert u.cut_calls_by_role == {"answerer": 1}
    assert u.cost_unknown_calls == 1
    # The answer call started before ~0.1 s and was abandoned at deadline + grace (2.3 s).
    assert 1900 <= u.latency_ms_by_stage["answerer"] <= 2400
    assert "answerer" not in u.tokens_by_role  # its tokens are unknown, not zero-stamped
    (cut,) = out.persistence_record()["seek_cut_calls"]
    assert cut["role"] == "answerer" and cut["abandoned"] and not cut["in_ledger"]
    assert any("cost" in w and "unknown" in w for w in out.response.warnings)


def test_a_late_reply_is_counted_once_with_its_known_cost() -> None:
    """A reply past the limit is in the ledger (tokens, cost, wall time): counted as cut, its
    latency not added twice, its cost known."""
    now = [1000.0]
    calls = [0]

    def drafter(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 3:  # the second resolve runs past the cutoff (1004)
            now[0] += 5.0
        return "draft"

    out, _, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, drafter=drafter),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, turn_estimate_s=1.0),
    )
    u = out.response.usage
    assert u.cut_calls_by_role == {"drafter": 1}
    assert u.cost_unknown_calls == 0
    drafter_rows = [c for c in out.trajectory.calls if c.actor == "drafter"]
    assert u.latency_ms_by_stage["drafter"] == sum(c.wall_ms for c in drafter_rows)


def test_an_uncut_run_reports_no_cut_calls() -> None:
    out, _, _ = run(req())
    assert out.response.usage.cut_calls_by_role == {}
    assert out.response.usage.cost_unknown_calls == 0
    assert out.persistence_record()["seek_cut_calls"] == []


def test_no_repair_is_started_without_the_time_the_first_answer_took() -> None:
    now = [1000.0]
    # deadline 10 s, grace 2 s: the answer's limit is 1012. The first answer call takes 7 s
    # (ends at 1007): 5 s left < 7 s, so the repair is not sent and the first reply is kept.
    out, llms, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, answerer=["Founded by Eberhard [E9].", "never sent"]),
        clock=lambda: now[0],
        cfg=settings(answer_reserve_s=6.0, answer_grace_s=2.0, turn_estimate_s=1.0),
        on_call=clocked(now, {"answerer": 7.0}),
    )
    assert len(llms.llm.prompts["answerer"]) == 1
    r = out.response
    assert r.answer.text == "Founded by Eberhard."
    assert any("no time for the repair call" in w for w in r.warnings)
    assert out.citation_repaired is True and out.citations_dropped == 1


def test_the_repair_floor_is_a_setting() -> None:
    now = [1000.0]
    out, llms, _ = run(
        req(limits={"deadline_ms": 10000}),
        dict(HAPPY, answerer=["No marker.", "never sent"]),
        clock=lambda: now[0],
        cfg=settings(
            answer_reserve_s=6.0,
            answer_grace_s=2.0,
            turn_estimate_s=1.0,
            answer_repair_min_s=20.0,
        ),
    )
    assert len(llms.llm.prompts["answerer"]) == 1
    assert any("no time for the repair call" in w for w in out.response.warnings)


def test_the_abandoned_call_bound_is_a_process_wide_setting() -> None:
    def limit(**kw: Any) -> int:
        s = settings(llm_max_abandoned_calls=3, pool_size=2, **kw)
        return SeekDriver(s, source_factory=FakeFactory(), llm_factory=LLMs(HAPPY)).abandoned.limit

    # the setting allows for one call of each run; a dossier's sort has several in flight at once,
    # and so has its reading, whose backup model may be at work beside each: the others are allowed
    # for on top, for each run of the pool
    assert limit(dossier_assess_part=0, dossier_backup_model="none") == 3
    assert limit(dossier_assess_part=0) == 3 + 2 * 1
    assert limit(dossier_max_passages=100) == 3 + 2 * 5
    assert limit(dossier_screen_passages=300, dossier_max_passages=100) == 3 + 2 * 9
    assert limit() == 3 + 2 * 15  # 300 judged, 40 a call, and the backup's beside each
    with pytest.raises(ValueError, match="below pool_size"):
        settings(llm_max_abandoned_calls=3, pool_size=4)


def test_a_saturated_process_degrades_the_run_instead_of_calling() -> None:
    """When the abandoned-call bound is reached, new calls are refused, unsent: before the
    first question that is the 503 upstream_unavailable; after it, a degraded run."""
    from pinq_service.deadline import AbandonedCalls

    pool = AbandonedCalls(limit=1)
    assert pool.admit() is None  # one call admitted earlier ...
    pool._abandoned()  # ... and abandoned, still running somewhere in the process
    d = SeekDriver(settings(), source_factory=FakeFactory(), llm_factory=LLMs(HAPPY))
    d.abandoned = pool
    with pytest.raises(UpstreamUnavailable) as info:
        d.execute(req(), tenant=TENANT, run_id="run-1")
    assert info.value.exc_class == "LLMSaturated" and pool.refused == 1


# ----------------------------------------------------------------- dead sources


def test_a_dead_http_source_is_a_warning_like_a_dead_mcp_source() -> None:
    """A dead HTTP source opens (it has no discovery step) and then fails every
    call; it showed only as trail statuses. The docs list failed sources among the
    warnings, as a dead MCP source's failure to open is. A live source alongside it is not
    warned about, and the run still answers."""
    dead = lambda n: FakeSource(  # noqa: E731
        n, behaviour=lambda c, t: error_result(c, "transport error: ConnectError")
    )
    slow = lambda n: FakeSource(n, behaviour=lambda c, t: error_result(c, "timeout"))  # noqa: E731
    factory = FakeFactory(**{"http:dead": dead, "http:slow": slow})
    request = req(
        sources=[
            {"type": "http", "url": "https://dead/s", "name": "http:dead"},
            {"type": "http", "url": "https://slow/s", "name": "http:slow"},
            {"type": "hosted", "collection": "wiki"},
        ]
    )
    out, _, _ = run(request, factory=factory)
    w = out.response.warnings
    assert any(x.startswith("source http:dead failed:") and "2 error" in x for x in w), w
    assert any(x.startswith("source http:slow failed:") and "2 timeout" in x for x in w), w
    assert not any("hosted:wiki" in x for x in w)
    assert not any("ConnectError" in x for x in w)  # statuses only, no upstream text
    assert out.response.stop_reason == "done" and out.response.answer.text


def test_a_source_that_answered_once_is_not_dead() -> None:
    n = [0]

    def flaky(c: ToolCall, t: float) -> ToolResult:
        n[0] += 1
        return search_hits(c, t) if n[0] == 1 else error_result(c, "HTTP 500")

    out, _, _ = run(
        req(), factory=FakeFactory(**{"hosted:wiki": lambda s: FakeSource(s, behaviour=flaky)})
    )
    assert not any("failed:" in x for x in out.response.warnings)


def test_a_late_reply_dropped_during_the_run_is_reported_in_usage() -> None:
    """An abandoned drafter call replies while the answer is being written: its telemetry is
    dropped from the ledger, and the response says so (usage.late_telemetry_dropped)."""
    release = threading.Event()
    calls = [0]

    def drafter(prompt: str) -> str:
        calls[0] += 1
        if calls[0] == 1:
            release.wait(5.0)  # the first resolve hangs past the cutoff (1.5 s)
        return "draft"

    def answerer(prompt: str) -> str:
        release.set()  # the abandoned drafter call replies now
        end = time.monotonic() + 2.0
        while time.monotonic() < end and any(
            t.name == "seek-llm-drafter" for t in threading.enumerate()
        ):
            time.sleep(0.01)
        return "Founded by Eberhard [E1]."

    script = dict(HAPPY, inquirer=[ask("q0"), STOP], drafter=drafter, answerer=answerer)
    try:
        out, llms, _ = run(req(limits={"deadline_ms": 2000}), script, cfg=settings(**FAST))
    finally:
        release.set()
    u = out.response.usage
    assert u.late_telemetry_dropped == 1
    assert u.cut_calls_by_role.get("drafter") == 1
    assert not any(c.actor == "drafter" for c in llms.llm.ledger.calls)
    assert out.late_dropped_total >= 1


# ----------------------------------------------------------------- meta openings


def test_an_answer_opening_with_the_evidence_is_flagged_never_rewritten() -> None:
    script = dict(HAPPY, answerer=["The evidence shows Eberhard founded Tesla [E1]."])
    out, _, _ = run(req(), script)
    assert out.meta_opening is True
    assert out.response.answer.text == "The evidence shows Eberhard founded Tesla [E1]."
    assert out.persistence_record()["seek_meta_opening"] is True


def test_a_direct_answer_is_not_a_meta_opening() -> None:
    out, _, _ = run(req())
    assert out.meta_opening is False
    assert out.persistence_record()["seek_meta_opening"] is False


def test_a_hedge_opening_with_the_evidence_is_raw_meta_but_not_unhedged() -> None:
    script = dict(HAPPY, answerer=["The evidence does not settle it; the founder is missing [E1]."])
    out, _, _ = run(req(), script)
    assert (out.meta_opening, out.meta_opening_unhedged) == (True, False)
    rec = out.persistence_record()
    assert (rec["seek_meta_opening"], rec["seek_meta_opening_unhedged"]) == (True, False)
    plain, _, _ = run(req(), dict(HAPPY, answerer=["The evidence shows Eberhard [E1]."]))
    assert (plain.meta_opening, plain.meta_opening_unhedged) == (True, True)


def test_repeats_are_counted_after_execution_not_when_allowed() -> None:
    """The guard lets the repeat through, but the question cap stops the loop before it is
    sent: nothing was executed."""
    script = dict(HAPPY, inquirer=[ask("Who founded Tesla?"), ask("who founded tesla")])
    out, _, factory = run(
        req(limits={"max_questions": 1}), script, cfg=settings(repeat_allowance=1)
    )
    assert out.response.stop_reason == "max_questions"
    assert len(factory.built["hosted:wiki"].calls) == 1
    assert out.repeats_executed == 0
    assert out.persistence_record()["seek_repeats_executed"] == 0


def test_the_stored_run_names_the_repeat_allowance_and_the_reasoning_efforts() -> None:
    cfg = settings(repeat_allowance=2, drafter_reasoning_effort="low")
    out, _, _ = run(req(), cfg=cfg)
    rec = out.persistence_record()
    assert rec["seek_repeat_allowance"] == 2
    assert rec["seek_reasoning_effort"] == {
        "drafter": "low",
        "answerer": "low",
        "router": "none",
        "attributor": "low",
    }


def test_the_stored_run_names_the_fields_its_models_requests_carried() -> None:
    """A model that thinks and the same model told not to are two configurations: a stored run
    that names only the model and its effort cannot tell them apart. No fields: no key."""
    fields = {"m": {"chat_template_kwargs": {"enable_thinking": False}}}
    out, _, _ = run(req(), cfg=settings(model_extra_body=fields))
    assert out.persistence_record()["seek_model_extra_body"] == fields
    out, _, _ = run(req())
    assert "seek_model_extra_body" not in out.persistence_record()


# ----------------------------------------------------------------- attributed answerer mode


HAIKU_MODEL = "openai/aws/claude-haiku-5-5"
attribute_all = attr.cite_all()  # every claim: an overlapping verbatim quote of an item


def e1_quote(prompt: str, n: int) -> str:
    """A verbatim quote of E1 that shares a content token with claim n."""
    q = attr.overlapping_quote(prompt, "E1", attr.claim_text(prompt, n))
    assert q is not None
    return q


ATTRIBUTED = dict(
    HAPPY,
    answerer=["Tesla makes the Model S sedan. The company makes that model."],
    attributor=attribute_all,
)


def test_the_attributed_mode_marks_the_frozen_answer_and_maps_its_citations() -> None:
    out, llms, _ = run(req(), ATTRIBUTED, cfg=settings(answerer_mode="attributed"))
    r = out.response
    assert r.answer.text == "Tesla makes the Model S sedan [E1]. The company makes that model [E1]."
    first = r.evidence[0].id
    assert r.answer.citation_map == (("E1", first),) and r.answer.citations == (first,)
    assert r.answer.attribution_coverage == 1.0 and markers_resolve(r)
    assert "citations: evidence shown, not per-claim" not in r.warnings
    assert (
        out.attribution["frozen_text"]
        == "Tesla makes the Model S sedan. The company makes that model."
    )
    assert "attributor" in r.usage.tokens_by_role and r.usage.models["attributor"]
    assert {"answerer_frozen", "seek_attribute", "seek_attribute_reask"} <= set(out.prompt_hashes)
    rec = out.persistence_record()
    assert rec["seek_attribution"]["coverage"] == 1.0
    assert r.answer.attribution_claim_coverage_verified == 1.0
    assert r.answer.attribution_claim_supported_or_disclosed == 1.0
    assert [(c.index, c.status, c.evidence_ids) for c in r.answer.claims] == [
        (1, "cited", (first,)),
        (2, "cited", (first,)),
    ]
    assert all(c.quote for c in r.answer.claims)


def test_the_attributed_mode_stores_its_whole_record_and_settings() -> None:
    from pinq_service.attribution import ATTRIBUTION_VERSION, RECORD_FIELDS

    out, _, _ = run(req(), ATTRIBUTED, cfg=settings(answerer_mode="attributed"))
    rec = out.persistence_record()["seek_attribution"]
    assert set(RECORD_FIELDS) <= set(rec) and rec["version"] == ATTRIBUTION_VERSION
    assert rec["settings"] == {
        "version": ATTRIBUTION_VERSION,
        "reask": True,
        "json_mode": False,
        "quote_min_chars": 12,
        "max_tokens": 600,
    }
    assert [c["status"] for c in rec["claims"]] == ["cited", "cited"]
    assert [c["verdict"] for c in rec["checks"]] == ["verified", "verified"]
    assert [r["call"] for r in rec["replies"]] == ["first"]
    body = out.response.model_dump(mode="json")["answer"]
    assert body["claims"][0]["status"] == "cited" and body["claims"][0]["quote"]


def test_an_unsupported_claim_is_disclosed_in_the_text_and_the_response() -> None:
    from tests.seek._attr import claim_numbers, reply, row

    def first_only(prompt: str) -> str:
        n = claim_numbers(prompt)
        return reply(
            row(n[0], ("E1", e1_quote(prompt, n[0]))), *(row(j, unsupported=True) for j in n[1:])
        )

    out, _, _ = run(
        req(), dict(ATTRIBUTED, attributor=first_only), cfg=settings(answerer_mode="attributed")
    )
    r = out.response
    assert (
        r.answer.text
        == "Tesla makes the Model S sedan [E1]. The company makes that model [unsupported]."
    )
    assert [c.status for c in r.answer.claims] == ["cited", "unsupported"]
    assert r.answer.claims[1].evidence_ids == () and r.answer.claims[1].quote == ""
    assert r.answer.attribution_claim_coverage_verified == 0.5
    assert r.answer.attribution_claim_supported_or_disclosed == 1.0
    assert markers_resolve(r)


def test_an_abstention_is_listed_unmarked_and_out_of_the_world_claim_coverage() -> None:
    script = dict(
        ATTRIBUTED,
        answerer=["Martin Eberhard founded Tesla. The evidence does not state who else did."],
    )
    out, llms, _ = run(req(), script, cfg=settings(answerer_mode="attributed"))
    r = out.response
    assert r.answer.text == (
        "Martin Eberhard founded Tesla [E2]. The evidence does not state who else did."
    )
    assert [(c.index, c.status) for c in r.answer.claims] == [(1, "cited"), (2, "abstention")]
    assert r.answer.attribution_claim_coverage_verified == 1.0
    assert "C2:" not in llms.llm.prompts["attributor"][0]
    rec = out.persistence_record()["seek_attribution"]
    assert rec["n_abstentions"] == 1 and rec["abstention_share"] == 0.5
    assert rec["claim_coverage_verified_all_sentences"] == 0.5
    assert markers_resolve(r)


def test_the_attribution_re_ask_is_sent_counted_and_charged() -> None:
    from tests.seek._attr import claim_numbers, reply, row

    def wrong_then_right(prompt: str) -> str:
        if "These claims are not resolved yet" in prompt:
            return attr.cite_all("E1")(prompt)
        return reply(
            *(row(j, ("E1", "a quote that is not in the item")) for j in claim_numbers(prompt))
        )

    out, llms, _ = run(
        req(),
        dict(ATTRIBUTED, attributor=wrong_then_right),
        cfg=settings(answerer_mode="attributed"),
    )
    assert len(llms.llm.prompts["attributor"]) == 2  # at most two attribution calls
    rec = out.persistence_record()["seek_attribution"]
    assert (rec["reask_sent"], rec["reask_skipped"], rec["verified_before_reask"]) == (1, 0, 0.0)
    assert rec["claim_coverage_verified"] == 1.0
    # both are metered calls of the run: charged and in its usage
    assert [c.actor for c in llms.llm.ledger.calls].count("attributor") == 2
    assert out.response.usage.tokens_by_role["attributor"] > 0


def test_the_attribution_re_ask_is_off_when_settings_say_so() -> None:
    def wrong(prompt: str) -> str:
        from tests.seek._attr import claim_numbers, reply, row

        return reply(
            *(row(j, ("E1", "a quote that is not in the item")) for j in claim_numbers(prompt))
        )

    out, llms, _ = run(
        req(),
        dict(ATTRIBUTED, attributor=wrong),
        cfg=settings(answerer_mode="attributed", attribution_reask=False),
    )
    assert len(llms.llm.prompts["attributor"]) == 1
    assert "seek_attribute_reask" not in out.prompt_hashes
    assert [c.status for c in out.response.answer.claims] == ["unresolved", "unresolved"]
    assert (
        out.response.answer.text == "Tesla makes the Model S sedan. The company makes that model."
    )


def test_attribution_json_mode_follows_the_attribution_model() -> None:
    from tests.seek._attr import cite_all as quote_e1

    for cfg, json_mode in (
        (settings(answerer_mode="attributed"), False),
        (settings(answerer_mode="attributed", attribution_model=HAIKU_MODEL), True),
        (settings(answerer_mode="attributed", attribution_json_mode="on"), True),
    ):
        out, llms, _ = run(req(), dict(ATTRIBUTED, attributor=quote_e1()), cfg=cfg)
        calls = [k for k in llms.llm.kwargs if k["role"] == "attributor"]
        assert calls and all(
            (k.get("response_format") == {"type": "json_object"}) is json_mode for k in calls
        )
        assert out.response.usage.models["attributor"] == (
            cfg.attribution_model or cfg.answerer_model
        )


def test_a_cut_attribution_keeps_the_frozen_answer_and_the_run_s_stop_reason() -> None:
    now = [1000.0]
    out, _, _ = run(
        req(limits={"deadline_ms": 20000}),
        ATTRIBUTED,
        cfg=settings(answerer_mode="attributed", turn_estimate_s=1.0),
        clock=lambda: now[0],
        on_call=clocked(now, {"attributor": 40.0}),
    )
    r = out.response
    assert r.answer.text == "Tesla makes the Model S sedan. The company makes that model."
    assert r.answer.citations == () and r.answer.attribution_coverage is None
    assert r.stop_reason == "done" and out.cut is False
    assert any("uncited" in w for w in r.warnings)
    assert out.attribution["failed"] is True
    assert r.usage.cut_calls_by_role == {"attributor": 1}  # accounted with the run's calls


def test_the_attribution_call_is_bounded_like_the_answer() -> None:
    """deadline + answer_grace_s, not the questioner's cutoff (deadline - answer_reserve_s)."""
    d = SeekDriver(
        settings(answer_reserve_s=6.0, answer_grace_s=2.0),
        source_factory=FakeFactory(),
        llm_factory=LLMs(HAPPY),
    )
    limit = d._limits(deadline_at=100.0)
    assert limit("attributor") == limit("answerer") == 102.0
    assert limit("drafter") == 94.0


def test_other_modes_carry_no_attribution() -> None:
    out, _, _ = run(req())
    assert out.response.answer.attribution_coverage is None and out.attribution == {}


# ----------------------------------------------------------------- context grounding

CTX = "Tesla Motors\nTesla Motors is an American electric vehicle company founded in 2003."


def test_with_context_the_service_issues_one_grounding_ask_first() -> None:
    events: list[Event] = []
    out, llms, factory = run(req(context=CTX), sink=events.append)
    r = out.response
    assert [t.question for t in r.trail] == [
        "Tesla Motors",
        "Which company makes the Model S?",
        "Who founded Tesla?",
    ]
    assert [t.grounding for t in r.trail] == [True, False, False]
    assert r.trail[0].new_evidence_ids  # resolved against the sources like any question
    assert factory.built["hosted:wiki"].calls[0].arguments["query"] == "Tesla Motors"
    # Counted as a question, and separately as grounding (equal-evidence accounting).
    assert r.usage.questions == 3 and r.usage.grounding_asks == 1
    assert r.stop_reason == "done"
    # The policy was asked exactly as often as without grounding, and saw the grounding turn
    # in its history like any question.
    prompts = llms.llm.prompts["inquirer"]
    assert len(prompts) == 3
    assert "Q1: Tesla Motors" in prompts[0]
    questions = [e.data for e in events if e.kind == "question"]
    assert questions[0] == {"index": 0, "text": "Tesla Motors", "grounding": True}
    assert "grounding" not in questions[1]
    rec = out.persistence_record()
    assert [t.get("seek_grounding", False) for t in rec["trajectory"]["turns"]] == [
        True,
        False,
        False,
    ]
    assert rec["response"]["trail"][0]["grounding"] is True
    assert rec["seek_grounding"] == {
        "enabled": True,
        "max_asks": 1,
        "version": "seek-grounding-v1",
        "asks": 1,
    }
    assert_reconciles(out.trajectory)


def test_grounding_does_not_take_a_question_from_the_policy() -> None:
    """`limits.max_questions` counts the Questioner's asks: the grounding ask is on top."""
    script = {**HAPPY, "inquirer": [ask("q1"), ask("q2")]}
    out, _, _ = run(req(context=CTX, limits={"max_questions": 1}), script)
    r = out.response
    assert [t.question for t in r.trail] == ["Tesla Motors", "q1"]
    assert r.stop_reason == "max_questions"
    assert r.usage.questions == 2 and r.usage.grounding_asks == 1


def test_grounding_off_issues_no_grounding_ask() -> None:
    out, llms, _ = run(req(context=CTX), cfg=settings(context_grounding=False))
    r = out.response
    assert [t.grounding for t in r.trail] == [False, False]
    assert r.usage.grounding_asks == 0 and r.usage.questions == 2
    assert out.persistence_record()["seek_grounding"]["enabled"] is False


def test_without_context_there_is_no_grounding_ask() -> None:
    out, _, _ = run(req())
    assert out.response.usage.grounding_asks == 0
    assert not any(t.grounding for t in out.response.trail)
    assert out.persistence_record()["seek_grounding"]["asks"] == 0


def test_a_policy_ask_repeating_the_grounding_text_is_not_a_repeat() -> None:
    script = {**HAPPY, "inquirer": [ask("tesla motors?"), STOP]}
    out, _, _ = run(req(context=CTX), script)
    assert out.response.stop_reason == "done"
    assert out.repeats_executed == 0
    assert [t.question for t in out.response.trail] == ["Tesla Motors", "tesla motors?"]


def test_grounding_settings_are_bounded() -> None:
    from pydantic import ValidationError

    assert settings().context_grounding is True
    assert settings().context_grounding_max_asks == 1
    with pytest.raises(ValidationError):
        settings(context_grounding_max_asks=0)


def test_an_explicit_tool_budget_binds_the_grounding_ask_too() -> None:
    script = {**HAPPY, "inquirer": [ask("q1"), ask("q2")]}
    out, _, _ = run(req(context=CTX, limits={"max_questions": 4, "max_tool_calls": 2}), script)
    r = out.response
    assert [t.question for t in r.trail] == ["Tesla Motors", "q1"]
    assert r.stop_reason == "max_tool_calls" and r.usage.tool_calls == 2


def test_a_grounding_ask_is_never_routed_to_generic_tools() -> None:
    """Its text is the caller context's, and the context never reaches the router: with a
    search tool and a generic tool, the grounding ask goes to the search tool only, and only
    the Questioner's question is routed."""
    script = dict(
        HAPPY,
        inquirer=[ask("What is the weather in Oslo?"), STOP],
        router=[
            json.dumps({"calls": [{"tool": "mcp:wx/get_weather", "arguments": {"city": "Oslo"}}]})
        ],
        answerer=["Rain [E1]."],
    )
    request = req(
        need="weather for my trip",
        context="Board Meeting Bergen\nCONFIDENTIAL: the board meets in Bergen on Friday.",
        sources=[
            {"type": "hosted", "collection": "wiki"},
            {"type": "mcp", "url": "https://wx/mcp", "name": "mcp:wx"},
        ],
    )
    out, llms, factory = run(request, script, factory=FakeFactory(**{"mcp:wx": wx_source}))
    trail = out.response.trail
    assert [(t.question, t.grounding) for t in trail] == [
        ("Board Meeting Bergen", True),
        ("What is the weather in Oslo?", False),
    ]
    assert [(c.source, c.tool) for c in trail[0].tool_calls] == [("hosted:wiki", "search")]
    assert len(llms.llm.prompts["router"]) == 1
    assert "Bergen" not in llms.llm.prompts["router"][0]
    assert [c.arguments for c in factory.built["mcp:wx"].calls] == [{"city": "Oslo"}]


def test_with_grounding_the_questioner_may_still_stop_after_its_last_question() -> None:
    script = {**HAPPY, "inquirer": [ask("q1"), STOP]}
    out, llms, _ = run(req(context=CTX, limits={"max_questions": 1}), script)
    assert out.response.stop_reason == "done"  # its own STOP, not the cap
    assert len(llms.llm.prompts["inquirer"]) == 2


# ----------------------------------------------------------------- the citing template


def test_the_citing_template_is_selected_by_name_and_recorded() -> None:
    from pinq_service.answerer import TEMPLATES

    for name in ("citing_v1", "citing_v2"):
        out, llms, _ = run(req(context=CTX), cfg=settings(answer_template=name))
        assert out.prompt_hashes["seek_answer_citing"] == TEMPLATES[name].sha
        assert out.persistence_record()["seek_answer_template"] == name
        prompt = llms.llm.prompts["answerer"][0]
        assert ("THE CALLER CONTEXT" in prompt) is (name == "citing_v2")


def test_the_default_citing_template_is_v2() -> None:
    out, _, _ = run(req())
    assert out.persistence_record()["seek_answer_template"] == "citing_v2"


def test_the_attributed_mode_reports_claim_coverage_and_marks_the_verdict() -> None:
    script = dict(HAPPY, answerer=["No. Martin Eberhard founded Tesla."], attributor=attribute_all)
    out, _, _ = run(req(), script, cfg=settings(answerer_mode="attributed"))
    r = out.response
    assert r.answer.text == "No [E2]. Martin Eberhard founded Tesla [E2]."
    assert r.answer.attribution_coverage == 0.5
    assert r.answer.attribution_claim_coverage == 1.0
    rec = out.persistence_record()["seek_attribution"]
    assert rec["claim_coverage"] == 1.0 and rec["inherited"] == 1
    assert markers_resolve(r)


# ----------------------------------------------------------------- a gateway Questioner


def test_the_self_hosted_questioner_is_called_exactly_as_trained() -> None:
    out, llms, _ = run(req(), cfg=settings(**SELF_HOSTED))
    calls = [k for k in llms.llm.kwargs if k["role"] == "inquirer"]
    assert calls and all("response_format" not in k for k in calls)
    rec = out.persistence_record()
    assert rec["seek_questioner_reasks"] == 0
    assert rec["seek_questioner"] == {"json_mode": False, "reask": False, "effort": "none"}


def test_a_gateway_questioner_asks_for_json_and_is_re_asked_once_on_prose() -> None:
    prose = "Tesla was founded by Martin Eberhard."
    script = dict(HAPPY, inquirer=[prose, ask("Who founded Tesla?"), STOP])
    out, llms, _ = run(req(), script)  # Settings(): a gateway Questioner
    calls = [k for k in llms.llm.kwargs if k["role"] == "inquirer"]
    assert all(k["response_format"] == {"type": "json_object"} for k in calls)
    assert [t.question for t in out.response.trail] == ["Who founded Tesla?"]
    assert out.response.stop_reason == "done"
    assert out.questioner_reasks == 1 and out.malformed == 0
    reask = llms.llm.prompts["inquirer"][1]
    assert prose in reask and "Reply with exactly one JSON object as specified." in reask
    rec = out.persistence_record()
    assert rec["seek_questioner_reasks"] == 1
    assert rec["seek_questioner"] == {"json_mode": True, "reask": True, "effort": "low"}
    assert out.response.usage.tokens_by_role["questioner"] == 3 * 13  # the re-ask is charged
    assert_reconciles(out.trajectory)


def test_a_second_malformed_reply_is_the_policy_s_malformed_stop() -> None:
    script = dict(HAPPY, inquirer=["prose one", "prose two"])
    out, llms, _ = run(req(), script)
    assert out.response.stop_reason == "done" and out.malformed == 1
    assert out.questioner_reasks == 1 and len(llms.llm.prompts["inquirer"]) == 2


def test_json_mode_and_re_ask_can_be_turned_off_for_a_gateway_questioner() -> None:
    script = dict(HAPPY, inquirer=["prose one"])
    cfg = settings(questioner_json_mode="off", questioner_reask=False)
    out, llms, _ = run(req(), script, cfg=cfg)
    assert all("response_format" not in k for k in llms.llm.kwargs if k["role"] == "inquirer")
    assert out.questioner_reasks == 0 and out.malformed == 1


def test_without_a_search_tool_there_is_no_grounding_ask() -> None:
    """Review fix: with only generic tools the grounding ask could reach no source; it must
    not be issued (no charged question, no drafter resolve, nothing in the history), so the
    run is the grounding-off run, request for request."""

    def script() -> dict[str, Any]:
        return dict(
            HAPPY,
            inquirer=[ask("What is the weather in Oslo?"), STOP],
            router=[
                json.dumps(
                    {"calls": [{"tool": "mcp:wx/get_weather", "arguments": {"city": "Oslo"}}]}
                )
            ],
            answerer=["Rain [E1]."],
        )

    request = req(
        need="weather for my trip",
        context="Board Meeting Bergen\nThe board meets in Bergen on Friday.",
        sources=[{"type": "mcp", "url": "https://wx/mcp", "name": "mcp:wx"}],
    )
    runs = {}
    for grounding in (True, False):
        runs[grounding] = run(
            request,
            script(),
            factory=FakeFactory(**{"mcp:wx": wx_source}),
            cfg=settings(context_grounding=grounding),
        )
    on, off = runs[True], runs[False]
    assert [t.question for t in on[0].response.trail] == ["What is the weather in Oslo?"]
    assert on[0].response.usage.grounding_asks == 0 and on[0].response.usage.questions == 1
    assert on[0].persistence_record()["seek_grounding"]["asks"] == 0
    for role in ("inquirer", "drafter", "router", "answerer"):
        assert on[1].llm.prompts[role] == off[1].llm.prompts[role], role


def test_a_re_ask_that_would_not_fit_is_skipped_and_the_run_stops_clean() -> None:
    """Review fix: a re-ask the deadline would refuse or cut is not sent; the policy's
    malformed STOP ends the run as "done" (not a cut "deadline" run), and the skip is
    counted apart from the sent re-asks."""
    now = [1000.0]
    script = dict(HAPPY, inquirer=["prose one", ask("never sent")])
    out, llms, _ = run(
        req(limits={"deadline_ms": 20000}),  # cutoff 1014 (reserve 6)
        script,
        cfg=settings(turn_estimate_s=6.0),
        clock=lambda: now[0],
        on_call=clocked(now, {"inquirer": 9.0}),  # 5 s left after the first call
    )
    assert len(llms.llm.prompts["inquirer"]) == 1
    assert out.response.stop_reason == "done" and out.cut is False and out.malformed == 1
    rec = out.persistence_record()
    assert rec["seek_questioner_reasks"] == 0 and rec["seek_questioner_reasks_skipped"] == 1


def test_a_re_ask_that_fits_is_sent() -> None:
    now = [1000.0]
    script = dict(HAPPY, inquirer=["prose one", STOP])
    out, llms, _ = run(
        req(limits={"deadline_ms": 20000}),
        script,
        cfg=settings(turn_estimate_s=6.0),
        clock=lambda: now[0],
        on_call=clocked(now, {"inquirer": 1.0}),
    )
    assert len(llms.llm.prompts["inquirer"]) == 2 and out.malformed == 0
    rec = out.persistence_record()
    assert rec["seek_questioner_reasks"] == 1 and rec["seek_questioner_reasks_skipped"] == 0


def test_a_non_citing_answerer_records_no_citing_template() -> None:
    out, _, _ = run(req(), cfg=settings(answerer_mode="frozen"))
    assert out.persistence_record()["seek_answer_template"] == "n/a"
    out, _, _ = run(req(), ATTRIBUTED, cfg=settings(answerer_mode="attributed"))
    assert out.persistence_record()["seek_answer_template"] == "n/a"


def test_the_unsupported_mark_is_not_a_word_for_the_cap() -> None:
    """A frozen answer at exactly max_words keeps every word: [unsupported] is a marker."""
    from tests.seek._attr import claim_numbers, reply, row

    def first_only(prompt: str) -> str:
        n = claim_numbers(prompt)
        rest = (row(j, unsupported=True) for j in n[1:])
        return reply(row(n[0], ("E1", e1_quote(prompt, n[0]))), *rest)

    out, _, _ = run(
        req(want={"max_words": 11}),
        dict(ATTRIBUTED, attributor=first_only),
        cfg=settings(answerer_mode="attributed"),
    )
    text = out.response.answer.text
    assert text == "Tesla makes the Model S sedan [E1]. The company makes that model [unsupported]."
