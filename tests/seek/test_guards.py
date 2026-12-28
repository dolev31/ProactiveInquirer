"""GuardedInquirer: the production stops (deadline, cost, tool budget, repeat) wrapped around
the trained Questioner without the Questioner ever seeing a limit."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import pytest

from pinq.types import Ask, CallTelemetry, State, Stop, TaskView, Turn
from pinq.view import make_view
from pinq_expt.policies.prompted import PromptedInquirer
from pinq_service.guards import GuardedInquirer, normalize_question


def _view(instructions: str = "") -> TaskView:
    return make_view(
        task_id="run-1",
        suite_id="seek",
        question="Who founded the company that makes the Model S?",
        instructions=instructions,
        corpus_id="seek:abc",
        corpus_hash="h",
        word_cap=60,
    )


def _state(*asked: str) -> State:
    s = State(view=_view())
    for i, q in enumerate(asked):
        s = s.with_turn(Turn(turn_idx=i, action=Ask(text=q)))
    return s


class Scripted:
    """An inner Inquirer that returns scripted actions and records every call it receives."""

    policy_id = "scripted"

    def __init__(self, *actions: Any) -> None:
        self.actions = list(actions)
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.resets: list[tuple[TaskView, int]] = []

    def reset(self, view: TaskView, seed: int) -> None:
        self.resets.append((view, seed))

    def act(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.actions.pop(0)


class Exploding:
    policy_id = "exploding"

    def reset(self, view: TaskView, seed: int) -> None:
        pass

    def act(self, s: State) -> Any:
        raise AssertionError("the inner policy must not be called")


def _guard(inner: Any, **kw: Any) -> GuardedInquirer:
    args: dict[str, Any] = dict(
        clock=lambda: 100.0,
        deadline_at=200.0,
        answer_reserve_s=6.0,
        cost_probe=lambda: 0.0,
        max_cost_usd=None,
        turn_estimate_s=0.0,
    )
    args.update(kw)
    g = GuardedInquirer(inner, **args)
    g.reset(_view(), 0)
    return g


# ----------------------------------------------------------------- normalize


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Who founded Tesla?", "who founded tesla"),
        ("Who  founded\tTesla ?!", "WHO FOUNDED TESLA."),
        ("Ｗho founded Tesla?", "who founded tesla"),  # NFKC: fullwidth W
        ("what's the GDP of France", "whats the gdp of france?"),
        ("Straße", "STRASSE"),  # casefold, not lower
    ],
)
def test_normalize_question_identifies_variants(a: str, b: str) -> None:
    assert normalize_question(a) == normalize_question(b)


def test_normalize_question_keeps_distinct_questions_distinct() -> None:
    assert normalize_question("Who founded Tesla?") != normalize_question("Who founded SpaceX?")
    assert normalize_question("") == ""


# ----------------------------------------------------------------- deadline / cost / budget


def test_deadline_stop_fires_before_calling_inner() -> None:
    g = _guard(Exploding(), clock=lambda: 194.0, deadline_at=200.0, answer_reserve_s=6.0)
    a = g.act(_state())
    assert isinstance(a, Stop)
    assert g.cause == "deadline"


def test_no_deadline_stop_when_a_turn_still_fits() -> None:
    inner = Scripted(Ask(text="q1"))
    g = _guard(
        inner, clock=lambda: 187.99, deadline_at=200.0, answer_reserve_s=6.0, turn_estimate_s=6.0
    )
    assert g.act(_state()) == Ask(text="q1")
    assert g.cause is None


def test_the_first_turn_needs_the_configured_turn_estimate() -> None:
    """Time left must cover the answer reserve AND one more turn: 188 + 6 >= 200 - 6."""
    g = _guard(
        Exploding(),
        clock=lambda: 188.0,
        deadline_at=200.0,
        answer_reserve_s=6.0,
        turn_estimate_s=6.0,
    )
    assert isinstance(g.act(_state()), Stop)
    assert g.cause == "deadline"


def test_later_turns_use_the_ewma_of_this_runs_turns() -> None:
    now = [100.0]
    inner = Scripted(*[Ask(text=f"q{i}") for i in range(5)])
    g = _guard(
        inner, clock=lambda: now[0], deadline_at=120.0, answer_reserve_s=2.0, turn_estimate_s=1.0
    )
    g.act(_state())  # t=100: 100 + 1 < 118
    now[0] = 108.0  # the first turn took 8 s
    assert isinstance(g.act(_state("q0")), Ask)  # 108 + 8 = 116 < 118
    now[0] = 110.0  # 2 s: EWMA = 0.5 * 2 + 0.5 * 8 = 5
    assert isinstance(g.act(_state("q0", "q1")), Ask)  # 110 + 5 = 115 < 118
    now[0] = 114.0  # 4 s: EWMA = 4.5; 114 + 4.5 >= 118
    assert isinstance(g.act(_state("q0", "q1", "q2")), Stop)
    assert g.cause == "deadline"
    assert g.turn_estimate == pytest.approx(4.5)


def test_cost_stop_fires_before_calling_inner() -> None:
    g = _guard(Exploding(), cost_probe=lambda: 0.50, max_cost_usd=0.50)
    assert isinstance(g.act(_state()), Stop)
    assert g.cause == "cost"


def test_cost_below_ceiling_and_no_ceiling_pass_through() -> None:
    g = _guard(Scripted(Ask(text="q")), cost_probe=lambda: 0.49, max_cost_usd=0.50)
    assert isinstance(g.act(_state()), Ask)
    g = _guard(Scripted(Ask(text="q")), cost_probe=lambda: 1e9, max_cost_usd=None)
    assert isinstance(g.act(_state()), Ask)
    assert g.cause is None


def test_tool_budget_exhausted_and_inner_stop_is_done() -> None:
    """The tool budget is checked AFTER the inner act: a policy that stops on its own was
    not stopped by the budget."""
    stop = Stop()
    g = _guard(Scripted(stop), tool_budget_exhausted=lambda: True)
    assert g.act(_state()) is stop
    assert g.cause is None


def test_tool_budget_exhausted_and_inner_ask_is_max_tool_calls() -> None:
    inner = Scripted(Ask(text="a new question"))
    g = _guard(inner, tool_budget_exhausted=lambda: True)
    assert isinstance(g.act(_state()), Stop)
    assert g.cause == "max_tool_calls"
    assert len(inner.calls) == 1


def test_tool_budget_left_passes_the_ask_through() -> None:
    ask = Ask(text="a new question")
    g = _guard(Scripted(ask), tool_budget_exhausted=lambda: False)
    assert g.act(_state()) is ask


def test_a_repeat_with_no_tool_budget_left_is_a_repeat() -> None:
    g = _guard(Scripted(Ask(text="q1")), tool_budget_exhausted=lambda: True, repeat_allowance=0)
    g.act(_state("Q1?"))
    assert g.cause == "repeat_guard"


def test_deadline_outranks_cost() -> None:
    g = _guard(Exploding(), clock=lambda: 1e9, cost_probe=lambda: 1e9, max_cost_usd=0.1)
    g.act(_state())
    assert g.cause == "deadline"


# ----------------------------------------------------------------- repeat


@pytest.mark.parametrize(
    "variant", ["who founded tesla", "WHO FOUNDED TESLA?!", " Who founded  Tesla . "]
)
def test_repeat_stop_with_punctuation_and_case_variants(variant: str) -> None:
    g = _guard(Scripted(Ask(text=variant)), repeat_allowance=0)
    a = g.act(_state("Who founded Tesla?"))
    assert isinstance(a, Stop)
    assert g.cause == "repeat_guard"


def test_non_repeat_passes_through_unchanged() -> None:
    ask = Ask(text="When was Tesla founded?", rationale="r", parent_uids=("u1",))
    g = _guard(Scripted(ask))
    assert g.act(_state("Who founded Tesla?")) is ask
    assert g.cause is None


def test_inner_stop_passes_through_without_a_cause() -> None:
    stop = Stop()
    g = _guard(Scripted(stop))
    assert g.act(_state("q")) is stop
    assert g.cause is None


def test_reset_clears_cause_and_resets_inner() -> None:
    inner = Scripted(Ask(text="q"), Ask(text="other"))
    g = _guard(inner, repeat_allowance=0)
    g.act(_state("q"))
    assert g.cause == "repeat_guard"
    view = _view()
    g.reset(view, 7)
    assert g.cause is None
    assert inner.resets[-1] == (view, 7)


# ----------------------------------------------------------------- repeat allowance (v2)


def test_the_default_allowance_is_the_settings_default() -> None:
    """One default: GuardedInquirer's equals Settings.repeat_allowance's (0: guard v2 was
    measured and not adopted)."""
    from pinq_service.settings import Settings

    default = Settings.model_fields["repeat_allowance"].default
    assert default == 0
    assert inspect.signature(GuardedInquirer).parameters["repeat_allowance"].default == default
    g = _guard(Scripted(Ask(text="q")))
    assert isinstance(g.act(_state("q")), Stop)
    assert g.cause == "repeat_guard" and g.repeats_allowed == 0


def test_allowance_zero_stops_on_the_first_repeat() -> None:
    g = _guard(Scripted(Ask(text="Q?")), repeat_allowance=0)
    assert isinstance(g.act(_state("q")), Stop)
    assert g.cause == "repeat_guard" and g.repeats_allowed == 0


def test_allowance_one_executes_one_repeat_then_stops_on_the_next() -> None:
    repeat = Ask(text="who founded tesla")
    inner = Scripted(repeat, Ask(text="Who founded Tesla?!"))
    g = _guard(inner, repeat_allowance=1)
    # The first repeat goes through unchanged: the loop executes and charges it.
    assert g.act(_state("Who founded Tesla?")) is repeat
    assert g.cause is None and g.repeats_allowed == 1
    # The second repeat of the same question is beyond the allowance.
    assert isinstance(g.act(_state("Who founded Tesla?", "who founded tesla")), Stop)
    assert g.cause == "repeat_guard" and g.repeats_allowed == 1


def test_the_allowance_is_per_distinct_question() -> None:
    a_again, b_again = Ask(text="a"), Ask(text="b")
    g = _guard(Scripted(a_again, Ask(text="c"), b_again), repeat_allowance=1)
    assert g.act(_state("a")) is a_again
    assert g.act(_state("a", "a")) == Ask(text="c")  # a new question resets nothing
    assert g.act(_state("a", "a", "c", "b")) is b_again  # b's own first repeat
    assert g.cause is None and g.repeats_allowed == 2


def test_a_larger_allowance_counts_each_repeat() -> None:
    g = _guard(Scripted(Ask(text="q"), Ask(text="q"), Ask(text="q")), repeat_allowance=2)
    assert isinstance(g.act(_state("q")), Ask)
    assert isinstance(g.act(_state("q", "q")), Ask)
    assert isinstance(g.act(_state("q", "q", "q")), Stop)
    assert g.cause == "repeat_guard" and g.repeats_allowed == 2


def test_an_allowed_repeat_still_meets_the_tool_budget() -> None:
    """A repeat the allowance lets through is an ordinary ask from there on: with no tool
    call left it stops max_tool_calls, and it was not executed."""
    g = _guard(Scripted(Ask(text="q")), repeat_allowance=1, tool_budget_exhausted=lambda: True)
    assert isinstance(g.act(_state("q")), Stop)
    assert g.cause == "max_tool_calls" and g.repeats_allowed == 0


def test_reset_clears_the_repeat_count() -> None:
    g = _guard(Scripted(Ask(text="q")), repeat_allowance=1)
    g.act(_state("q"))
    assert g.repeats_allowed == 1
    g.reset(_view(), 0)
    assert g.repeats_allowed == 0


def test_the_allowance_never_reaches_the_policy() -> None:
    """Budget-blind: with any allowance the inner act receives the loop's State, unchanged,
    and nothing else."""
    for allowance in (0, 1, 5):
        inner = Scripted(Ask(text="new"))
        g = _guard(inner, repeat_allowance=allowance)
        s = _state("q", "q")
        g.act(s)
        assert inner.calls == [((s,), {})]


def test_a_negative_allowance_is_refused() -> None:
    with pytest.raises(ValueError, match="repeat_allowance"):
        _guard(Scripted(), repeat_allowance=-1)


# ----------------------------------------------------------------- what the inner policy sees


def test_inner_receives_the_state_and_nothing_else() -> None:
    inner = Scripted(Ask(text="q"))
    g = _guard(inner, cost_probe=lambda: 0.1, max_cost_usd=3.0)
    s = _state()
    g.act(s)
    assert inner.calls == [((s,), {})]


def test_act_signature_takes_only_state() -> None:
    params = list(inspect.signature(GuardedInquirer.act).parameters)
    assert params == ["self", "s"]


def test_policy_id_is_the_inner_policy_id() -> None:
    assert _guard(Scripted()).policy_id == "scripted"


class CapturingLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.kwargs: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        self.prompts.extend(str(m["content"]) for m in messages)
        self.kwargs.append({"role": role, "seed": seed, "max_tokens": max_tokens, **kw})
        tel = CallTelemetry(
            call_id="c",
            actor="inquirer",
            model="m",
            provider="p",
            request_sha="r",
            response_sha="s",
        )
        return self.reply, tel


DISTINCTIVE = ("27731", "27.731", "4.913", "1027.731")


def test_questioner_prompt_contains_no_limit_values() -> None:
    """The limits live in the guard, never in the prompt."""
    llm = CapturingLLM('{"action": "ask", "question": "Who founded Tesla?", "rationale": "x"}')
    inner = PromptedInquirer(llm)
    g = GuardedInquirer(
        inner,
        clock=lambda: 1000.0,
        deadline_at=1000.0 + 27.731,  # deadline_ms = 27731
        answer_reserve_s=6.0,
        cost_probe=lambda: 0.0,
        max_cost_usd=4.913,
        tool_budget_exhausted=lambda: False,
    )
    g.reset(_view(), 0)
    a = g.act(_state())
    assert isinstance(a, Ask)
    assert llm.prompts, "the real policy must have been called"
    rendered = "\n".join(llm.prompts) + repr(llm.kwargs)
    for value in DISTINCTIVE:
        assert value not in rendered


def test_a_failure_after_a_question_is_a_degraded_stop() -> None:
    from pinq_service.deadline import RunHealth

    class Down:
        policy_id = "down"

        def reset(self, view: TaskView, seed: int) -> None:
            pass

        def act(self, s: State) -> Any:
            raise ConnectionError("questioner down")

    health = RunHealth()
    g = _guard(Down(), health=health)
    assert isinstance(g.act(_state("an earlier question")), Stop)
    assert g.cause == "degraded"
    assert health.failure == ("questioner", "ConnectionError")


def test_a_recorded_cut_or_failure_stops_before_the_inner_act() -> None:
    from pinq_service.deadline import RunHealth

    health = RunHealth()
    health.cut("drafter")
    g = _guard(Exploding(), health=health)
    assert isinstance(g.act(_state("q")), Stop) and g.cause == "deadline"
    health = RunHealth()
    health.fail("drafter", TimeoutError())
    g = _guard(Exploding(), health=health)
    assert isinstance(g.act(_state("q")), Stop) and g.cause == "degraded"


def test_inner_call_cut_by_the_deadline_is_a_deadline_stop() -> None:
    from pinq_service.deadline import DeadlineExceeded

    class Cut:
        policy_id = "cut"

        def reset(self, view: TaskView, seed: int) -> None:
            pass

        def act(self, s: State) -> Any:
            raise DeadlineExceeded("inquirer")

    g = _guard(Cut())
    assert isinstance(g.act(_state()), Stop)
    assert g.cause == "deadline"


def test_other_inner_exceptions_propagate() -> None:
    class Down:
        policy_id = "down"

        def reset(self, view: TaskView, seed: int) -> None:
            pass

        def act(self, s: State) -> Any:
            raise ConnectionError("questioner down")

    with pytest.raises(ConnectionError):  # before any question: the caller's
        _guard(Down()).act(_state())


# ----------------------------------------------------------------- context grounding


def _grounded(inner: Any, asks: tuple[str, ...] = ("Anna Margarete Stegmann",), **kw: Any):  # type: ignore[no-untyped-def]
    return _guard(inner, grounding=asks, **kw)


def test_the_grounding_ask_comes_first_and_the_policy_is_not_called() -> None:
    from pinq_service.grounding import GROUNDING_RATIONALE

    g = _grounded(Exploding())
    a = g.act(_state())
    assert a == Ask(text="Anna Margarete Stegmann", rationale=GROUNDING_RATIONALE)
    assert g.last_grounding and g.grounding_issued == 1 and g.cause is None


def test_after_the_grounding_asks_the_policy_acts_on_the_loop_state() -> None:
    inner = Scripted(Ask(text="When was Mouloud Feraoun born?"))
    g = _grounded(inner, asks=("A", "B"))
    assert g.act(_state()).text == "A"
    assert g.act(_state("A")).text == "B"
    s = _state("A", "B")
    assert g.act(s) == Ask(text="When was Mouloud Feraoun born?")
    assert inner.calls == [((s,), {})]  # the State, and nothing else
    assert not g.last_grounding and g.grounding_issued == 2


def test_a_policy_ask_equal_to_the_grounding_ask_is_not_a_repeat() -> None:
    """The grounding ask is the service's: it never counts toward the policy's repeats."""
    again = Ask(text="anna margarete stegmann?")
    g = _grounded(Scripted(again), repeat_allowance=0)
    assert g.act(_state()).text == "Anna Margarete Stegmann"
    assert g.act(_state("Anna Margarete Stegmann")) is again
    assert g.cause is None and g.repeats_allowed == 0


def test_the_policy_repeating_its_own_ask_after_grounding_is_still_stopped() -> None:
    g = _grounded(Scripted(Ask(text="Who?")), repeat_allowance=0)
    g.grounding_issued = 1  # as after the grounding act
    assert isinstance(g.act(_state("Anna Margarete Stegmann", "who")), Stop)
    assert g.cause == "repeat_guard"


def test_the_grounding_ask_meets_the_deadline_cost_and_tool_budget() -> None:
    g = _grounded(Exploding(), clock=lambda: 195.0)
    assert isinstance(g.act(_state()), Stop) and g.cause == "deadline"
    g = _grounded(Exploding(), cost_probe=lambda: 1.0, max_cost_usd=0.5)
    assert isinstance(g.act(_state()), Stop) and g.cause == "cost"
    g = _grounded(Exploding(), tool_budget_exhausted=lambda: True)
    assert isinstance(g.act(_state()), Stop) and g.cause == "max_tool_calls"
    assert g.grounding_issued == 0


def test_reset_restarts_the_grounding() -> None:
    g = _grounded(Scripted(Ask(text="x")))
    g.act(_state())
    g.reset(_view(), 0)
    assert g.grounding_issued == 0 and not g.last_grounding
    assert g.act(_state()).text == "Anna Margarete Stegmann"


def test_no_grounding_by_default() -> None:
    inner = Scripted(Ask(text="q"))
    g = _guard(inner)
    assert g.act(_state()) == Ask(text="q") and g.grounding_issued == 0
