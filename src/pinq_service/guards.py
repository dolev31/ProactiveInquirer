"""GuardedInquirer: the production stops, wrapped around the trained Questioner.

The Questioner is used as trained: `act(s: State)` and nothing else, so it
never sees a deadline, a ceiling or a cost (CONTRIBUTING.md: a budget-aware policy confounds STOP
with the cap). Every limit the service adds is checked HERE, outside the policy:

1. BEFORE the inner `act`, in this order:
   - a failure absorbed earlier in the run (`RunHealth.failure`) -> Stop, cause "degraded";
     a call cut by its deadline (`RunHealth.cut_role`) -> Stop, cause "deadline";
   - deadline: one more turn must fit before the cutoff, `clock() + turn_estimate >=
     deadline_at - answer_reserve_s` -> Stop, cause "deadline" (the reserve keeps time for
     the final answer). `turn_estimate` is the EWMA (alpha 0.5) of this run's completed
     turns, one turn being the time from one `act` to the next (act + retrieval + drafts);
     before any turn completed it is `turn_estimate_s`;
   - cost: `max_cost_usd` set and `cost_probe() >= max_cost_usd` -> Stop, cause "cost".
   A stop here costs no Questioner call.
2. The inner `act`. Its LLM call cut by the deadline (`deadline.DeadlineExceeded`) -> Stop,
   cause "deadline". Any other exception after the first question -> recorded in
   `RunHealth` and Stop, cause "degraded"; before the first question it propagates (the
   driver reports it as UpstreamUnavailable).
3. AFTER it, for an Ask only (an inner Stop is the policy's own and passes through):
   - repeat: its `normalize_question` text equals that of an earlier ask in `s.history`.
     Up to `repeat_allowance` repeats PER DISTINCT QUESTION are let through: the loop then
     executes and charges the repeat exactly as research does (the research loop has no
     repeat guard), and the Questioner sees what it returned in its next state. Beyond the
     allowance -> Stop, cause "repeat_guard". `repeat_allowance = 0` is the v1 guard (stop
     on the first repeat). Why not 0: the Questioner decodes at temperature 0, so re-asking
     it in the SAME state reproduces the same question, but an executed repeat changes the
     state (its retrieval and the Drafter's reply join the history), and the trained policy
     often moves on from there. Measured on StrategyQA: on the 31 units the v1 guard
     stopped, coverage was 0.725 against the research recipe's 0.821 (5.13 asks against
     6.48). The cost: each allowed repeat is one more question (a retrieval, a resolve and a
     redraft), never more than `repeat_allowance` per distinct question and never past
     `max_questions`. `repeats_allowed` counts the repeats let through (reset per run); the
     loop may still not execute one (the question cap binds first), so the driver counts
     what was executed from the trajectory (`SeekOutcome.repeats_executed`). The default
     allowance is Settings.repeat_allowance's.
     Nothing about repeats reaches the policy: it receives the loop's State, unchanged;
   - tool budget: `tool_budget_exhausted()` -> Stop, cause "max_tool_calls" (the question
     could not be sent to any source). Checked after the act so that a Questioner that was
     done anyway stops as "done", not as a ceiling.

**Context grounding** (`grounding`, from `grounding.grounding_asks`; empty without caller
context or with `Settings.context_grounding` off). The first `len(grounding)` acts that pass
the checks of step 1 return the service's grounding asks, one per act, instead of calling
the policy: `Ask(text, rationale=GROUNDING_RATIONALE)`, after the tool-budget check of step
3 (no repeat check: the asks are distinct by construction). They are the ONLY asks the
service issues. The loop executes, charges and records each like any ask, so the policy
then sees the grounding turn in its State (question, the Drafter's reply, the evidence and
the draft), as it would see a question of its own; nothing marks it there. It costs no
Questioner call, and the inner policy's own call sequence (its seeds) is unchanged.
`last_grounding` says whether the most recent act was a grounding ask (the Resolver marks
its trail entry and question event); `grounding_issued` counts them. The policy's repeat
check reads only its OWN asks (`s.history` after the grounding turns): a policy question
that repeats the grounding text is not a repeat.

`cause` stays None when the inner policy stopped (or asked) on its own; the driver maps the
loop's own stop reason in that case. The loop sees an ordinary `Stop`. The first cause is
kept: nothing later in the run overwrites it.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence

from pinq.protocols import Inquirer
from pinq.types import Action, Ask, State, Stop, TaskView
from pinq_service.deadline import DeadlineExceeded, RunHealth
from pinq_service.grounding import GROUNDING_RATIONALE
from pinq_service.models import StopCause
from pinq_service.settings import Settings

DEFAULT_REPEAT_ALLOWANCE: int = Settings.model_fields["repeat_allowance"].default


def normalize_question(text: str) -> str:
    """NFKC, casefolded, punctuation and symbols removed, whitespace runs collapsed."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(
        " " if ch.isspace() else ch
        for ch in folded
        if ch.isspace() or unicodedata.category(ch)[0] not in ("P", "S")
    )
    return " ".join(kept.split())


class GuardedInquirer:
    """Satisfies `pinq.protocols.Inquirer`; see the module docstring for the stop order."""

    def __init__(
        self,
        inner: Inquirer,
        *,
        clock: Callable[[], float],
        deadline_at: float,
        answer_reserve_s: float,
        cost_probe: Callable[[], float],
        max_cost_usd: float | None,
        tool_budget_exhausted: Callable[[], bool] = lambda: False,
        turn_estimate_s: float = 6.0,
        health: RunHealth | None = None,
        repeat_allowance: int = DEFAULT_REPEAT_ALLOWANCE,
        grounding: Sequence[str] = (),
    ) -> None:
        if repeat_allowance < 0:
            raise ValueError(f"repeat_allowance must be >= 0, not {repeat_allowance}")
        self.inner = inner
        self.policy_id = inner.policy_id
        self._clock = clock
        self._cutoff = deadline_at - answer_reserve_s
        self._cost_probe = cost_probe
        self._max_cost_usd = max_cost_usd
        self._tool_budget_exhausted = tool_budget_exhausted
        self._turn_estimate_s = turn_estimate_s
        self._ewma: float | None = None
        self._last_act: float | None = None
        self.health = health if health is not None else RunHealth()
        self.cause: StopCause | None = None
        self._repeat_allowance = repeat_allowance
        self.repeats_allowed = 0  # repeats let through this run (the loop may not run one)
        self._grounding = tuple(grounding)
        self.grounding_issued = 0  # grounding asks returned this run (the first turns)
        self.last_grounding = False  # the most recent act returned a grounding ask

    @property
    def turn_estimate(self) -> float:
        return self._ewma if self._ewma is not None else self._turn_estimate_s

    def reset(self, view: TaskView, seed: int) -> None:
        self.cause = None
        self.repeats_allowed = 0
        self.grounding_issued = 0
        self.last_grounding = False
        self._ewma = self._last_act = None
        self.inner.reset(view, seed)

    def _stop(self, cause: StopCause) -> Stop:
        if self.cause is None:
            self.cause = cause
        return Stop(reason=cause)

    def act(self, s: State) -> Action:
        self.last_grounding = False
        now = self._clock()
        if self._last_act is not None:
            took = now - self._last_act
            self._ewma = took if self._ewma is None else 0.5 * took + 0.5 * self._ewma
        if self.health.failure is not None:
            return self._stop("degraded")
        if self.health.cut_role is not None:
            return self._stop("deadline")
        if now + self.turn_estimate >= self._cutoff:
            return self._stop("deadline")
        if self._max_cost_usd is not None and self._cost_probe() >= self._max_cost_usd:
            return self._stop("cost")
        self._last_act = now
        if self.grounding_issued < len(self._grounding):
            if self._tool_budget_exhausted():
                return self._stop("max_tool_calls")
            text = self._grounding[self.grounding_issued]
            self.grounding_issued += 1
            self.last_grounding = True
            return Ask(text=text, rationale=GROUNDING_RATIONALE)
        try:
            action = self.inner.act(s)
        except DeadlineExceeded:
            return self._stop("deadline")
        except Exception as e:
            if not s.history:
                raise
            self.health.fail("questioner", e)
            return self._stop("degraded")
        if isinstance(action, Ask):
            q = normalize_question(action.text)
            own = s.asks[self.grounding_issued :]  # the policy's asks, not the grounding ones
            earlier = sum(1 for a in own if normalize_question(a.text) == q)
            # `earlier - 1` repeats of q were already executed; this would be one more.
            if earlier > self._repeat_allowance:
                return self._stop("repeat_guard")
            if self._tool_budget_exhausted():
                return self._stop("max_tool_calls")
            if earlier:
                self.repeats_allowed += 1
        return action
