"""`dossier_missing_rounds`: with `dossier_questioner` "directed", what a last call still misses is searched for again and
read by one more last call, up to that many times. A fact that stands behind three others can only be named when the one
before it is known. One round, the default, is `directed` as it was before the option (`PINNED`)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest
from pydantic import ValidationError
from tests.seek.test_dossier_random import PASSAGE, SEEDS, One, one
from tests.seek.test_dossier_run import Clock, Run, searches
from tests.seek.test_driver import STOP, ask

from pinq_service import dossier as d
from pinq_service.models import DossierOut
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult


def test_what_is_missing_is_written_so_that_it_can_be_looked_up() -> None:
    line = next(x for x in d.LAST_TEMPLATE.text.splitlines() if x.startswith('- "missing"'))
    assert 'put in the names that the passages gave, not "that city" or "this person"' in line


# what a last call may say of a passage that a reader judged: added after `PINNED` was printed
NO_LONGER_HOLDS = (
    " Also one that the readers judged, when another passage shows that it no longer holds: a form "
    "that was withdrawn, a rule that was replaced."
)


def test_a_last_call_may_say_that_a_judged_passage_no_longer_holds() -> None:
    """Else it is asked for a "no" only for the passages that nobody judged, and cannot take an answer back."""
    line = next(x for x in d.LAST_TEMPLATE.text.splitlines() if x.startswith('- "no"'))
    assert line.endswith(NO_LONGER_HOLDS)


def whole(x: One) -> list[Any]:
    """What leaves a run and what is stored of it, with the clock stopped. Calls made side by side are sorted."""
    stored = x.out.persistence_record()
    calls = [{**c, "call_id": ""} for c in stored.pop("seek_phase_calls", None) or []]
    prompts = {role: sorted(ps) for role, ps in x.llms.llm.prompts.items()}
    return [prompts, x.out.response.model_dump(mode="json"), stored, sorted(calls, key=str)]


def digest(faults: float, asks: int, **settings: Any) -> str:
    """Of the runs in which no reading had only an earlier answer: how that is told has changed since
    (tests/seek/test_dossier_withdrawn.py). The last call has the prompt that it had then: what a
    scripted model says depends on every word."""
    sha, n = hashlib.sha256(), 0
    text = d.LAST_TEMPLATE.text.replace(NO_LONGER_HOLDS, "")
    then = replace(d.LAST_TEMPLATE, text=text, sha=hashlib.sha256(text.encode()).hexdigest())
    for seed in SEEDS:
        kw = {"dossier_max_questions": asks} | settings
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(d, "LAST_TEMPLATE", then)
            x = one(seed, (faults, faults), clock=lambda: 1000.0, **kw)
        if {"earlier", "withdrawn"} & {r["answered"] for r in x.out.dossier["readings"]}:
            continue
        n += 1
        sha.update(json.dumps(whole(x), sort_keys=True, default=str).encode())
    return f"{n} {sha.hexdigest()[:20]}"


# (how often a model fails, questions allowed) -> of 40 random runs, how many count and their digest,
# with the code from before the option: printed there by `python -m tests.seek.test_dossier_rounds`
PINNED = {
    (0.0, 0): "39 036e693f9c55bc3c0928",  # pragma: allowlist secret
    (0.08, 0): "39 3a2ef8a1e18a7f02f0b1",  # pragma: allowlist secret
    (0.0, 3): "36 c636cd283ab116a62c8b",  # pragma: allowlist secret
    (0.08, 3): "37 08140c1c1e85739754f1",  # pragma: allowlist secret
}


@pytest.mark.parametrize(("faults", "asks"), PINNED)
def test_one_round_is_directed_as_it_was(faults: float, asks: int) -> None:
    assert digest(faults, asks) == PINNED[faults, asks]


# ------------------------------------------------------------------- facts that stand in a row

NEED = "Where was the head of the abbey warden's employer born?"
FACTS = (
    "The warden of the abbey is Ada Holm.",
    "Ada Holm is employed by Lund Water.",
    "The head of Lund Water is Per Falk.",
    "Per Falk was born in Ystad.",
)
MISSING = ("Who employs Ada Holm", "Who is the head of Lund Water", "Where Per Falk was born")
FINDS = dict(zip((NEED, *MISSING), FACTS, strict=True))


def in_a_row(call: ToolCall, t: float) -> ToolResult:
    """Each fact is found only by a search with the name that the one before it gives."""
    text = FINDS.get(str(call.arguments["query"]))
    if not text or call.arguments.get(APPLIES_ARG):
        return ToolResult(call=call, items=())
    item = ResultItem(text=text, doc_id=f"f{FACTS.index(text)}", title="F")
    return ToolResult(call=call, items=(item,))


def shown(prompt: str) -> dict[int, str]:
    return {int(m[1]): m[4] for m in PASSAGE.finditer(prompt)}


def follows(prompt: str) -> str:
    """Knows what it is shown, and says what comes next."""
    at = {text: f"E{n}" for n, text in shown(prompt).items()}
    k = max(FACTS.index(x) for x in at if x in FACTS)
    entries = [
        {"passage": e, "verdict": "answers", "do": [], "quote": x}
        for x, e in at.items()
        if x in FACTS
    ]
    said: dict[str, Any] = {
        "answer": f"{FACTS[k]} [{at[FACTS[k]]}]",
        "missing": list(MISSING[k : k + 1]),
    }
    said |= {"settled": k == len(FACTS) - 1, "passages": entries}
    return json.dumps(said | {"no": [e for x, e in at.items() if x not in FACTS]})


def round_of(prompt: str) -> int:
    """0: the first verdicts; then the last call of each round, which is shown one fact more."""
    return len(shown(prompt)) - 1


def run(rounds: int, assessor: Any = follows, *, asks: int = 0, **kw: Any) -> Run:
    own: dict[str, Any] = {"dossier_questioner": "directed", "dossier_max_questions": asks}
    settings = Settings(**own | {"dossier_missing_rounds": rounds} | kw.pop("settings", {}))
    script = {
        d.PLANNER_ROLE: [searches()],
        d.ASSESSOR_ROLE: assessor,
        d.ASSESSOR_BACKUP_ROLE: assessor,
        "inquirer": [ask("Is there anything else?"), STOP],
    }
    kw = {"behaviour": in_a_row, "need": NEED, "context": ""} | kw
    return Run(script, settings=settings, **kw)


def block(r: Run) -> DossierOut:
    assert r.r.dossier is not None and r.r.dossier.status == "ok"
    return r.r.dossier


def readings(r: Run) -> list[dict[str, Any]]:
    return r.out.dossier["readings"]  # type: ignore[no-any-return]


@pytest.mark.parametrize("rounds", [1, 2, 3, 4])
def test_each_round_reaches_one_fact_further(rounds: int) -> None:
    """At most 2 + rounds model calls in a row; a settled answer ends them."""
    r, last = run(rounds), min(rounds, 3)
    assert r.roles == [d.PLANNER_ROLE] + [d.ASSESSOR_ROLE] * (1 + last)
    assert FACTS[last] in r.r.answer.text
    b = block(r)
    assert b.settled is (last == 3) and b.complete and b.not_done == ()
    assert b.missing == MISSING[last : last + 1]
    assert b.passages_found == b.passages_judged == last + 1
    assert [t.question for t in r.r.trail if t.note == d.NOTE_MISSING] == list(MISSING[:last])
    assert f"f{last}" in {e.doc_id for e in r.r.evidence}


def test_the_stored_run_has_a_record_of_each_round() -> None:
    r = run(4)
    got = readings(r)
    assert [x["round"] for x in got] == [1, 2, 3]
    assert [(x["searches"], x["last"], x["new"]) for x in got] == [(1, 1, 1)] * 3
    assert [len(x["last_read"]) for x in got] == [2, 3, 4]
    assert got[0]["parts"] == 1 and "parts" not in got[1]
    assert [x["settled"] for x in got] == [False, False, True]
    assert [x["missing"] for x in got] == [1, 1, 0]
    assert [len(x["verdicts"]) for x in got] == [2, 3, 4]
    assert [len(x["cited"]) for x in got[:2]] == [1, 1]
    assert [x["calls"] for x in got] == [2, 1, 1]
    assert {x["answered"] for x in got} == {"yes"}
    (one_round,) = readings(run(1))
    assert "round" not in one_round  # as it was


def test_the_rounds_come_before_the_questions_and_not_after_them() -> None:
    late = "The keeper of the abbey is Ada Holm."

    def finds_more(call: ToolCall, t: float) -> ToolResult:
        if str(call.arguments["query"]) == "Is there anything else?":
            return ToolResult(call=call, items=(ResultItem(text=late, doc_id="late", title="L"),))
        return in_a_row(call, t)

    r = run(2, asks=4, behaviour=finds_more)
    assert [x.get("round") for x in readings(r)] == [1, 2, None]
    ends = [i for i, role in enumerate(r.roles) if role == d.ASSESSOR_ROLE]
    asked = r.roles.index("inquirer")
    assert [i < asked for i in ends] == [True, True, True, False]


def test_what_was_searched_for_already_is_no_reason_for_a_round() -> None:
    def says_it_again(prompt: str) -> str:
        said = json.loads(follows(prompt))
        if round_of(prompt):
            said |= {"missing": [f"  {MISSING[0].upper()}? "], "settled": False}
        return json.dumps(said)

    r = run(4, says_it_again)
    assert r.roles.count(d.ASSESSOR_ROLE) == 2 and block(r).complete
    assert [x["round"] for x in readings(r)] == [1]


def test_a_search_that_finds_nothing_new_ends_the_rounds() -> None:
    def never_found(prompt: str) -> str:
        said = json.loads(follows(prompt))
        if round_of(prompt):
            said |= {"missing": ["Something else"], "settled": False}
        return json.dumps(said)

    r = run(4, never_found)
    assert r.roles.count(d.ASSESSOR_ROLE) == 2
    assert block(r).complete and block(r).missing == ("Something else",)
    first, second = readings(r)
    assert (first["round"], first["searches"], first["last"]) == (1, 1, 1)
    assert (second["round"], second["searches"], second["calls"]) == (2, 1, 0)
    assert "last" not in second


def test_a_passage_that_a_last_call_has_read_is_not_new_again() -> None:
    """It saw everything together: other words for the same thing must not buy another look at the same page."""

    def finds_the_same(call: ToolCall, t: float) -> ToolResult:
        if str(call.arguments["query"]).startswith("Again") and not call.arguments.get(APPLIES_ARG):
            items = (ResultItem(text="Of no use.", doc_id="n", title="N"),)
            return ToolResult(call=call, items=items)
        return in_a_row(call, t)

    n = iter(range(99))

    def again(prompt: str) -> str:
        said = json.loads(follows(prompt))
        return json.dumps(said | {"missing": [f"Again {next(n)}"], "settled": False})

    r = run(4, again, behaviour=finds_the_same)
    assert r.roles.count(d.ASSESSOR_ROLE) == 2
    assert block(r).verdicts == {"answers": 1, "no": 1} and block(r).complete


def test_a_passage_left_unread_in_one_round_is_read_when_the_next_finds_it() -> None:
    """The first round finds 24 and reads 20; the second finds one of the other four, and three stay unread."""
    pages = [ResultItem(text=f"Page {i}.", doc_id=f"p{i}", title="P") for i in range(24)]

    def many(call: ToolCall, t: float) -> ToolResult:
        found = {"Some": pages[:12], "More": pages[12:], "The last": pages[-1:]}.get(
            str(call.arguments["query"])
        )
        if found is None or call.arguments.get(APPLIES_ARG):
            return in_a_row(call, t)
        return ToolResult(call=call, items=tuple(found))

    def asks_for(prompt: str) -> str:
        n = len(shown(prompt))
        missing = {1: ["Some", "More"], 21: ["The last"]}.get(n, [])
        return json.dumps(json.loads(follows(prompt)) | {"missing": missing, "settled": False})

    r = run(3, asks_for, behaviour=many, settings={"k": 30})
    b = block(r)
    assert [x["new"] for x in readings(r)] == [20, 1]
    assert (b.passages_found, b.passages_judged) == (25, 22)
    (said,) = b.not_done
    assert said.startswith("3 of the 24 passages found for what was missing were not read")


# ----------------------------------------------------------------- what ends the rounds, and is said


@pytest.mark.parametrize(
    ("first_s", "last_s", "said"),
    [
        (5.0, 30.0, "what was still missing was not searched for: too little time was left"),
        (16.0, 21.0, "what was missing was not searched for in full: 2 of 4 searches did not finish (timeout)"),
    ],
    ids=["another call would not fit", "the searches would take the last call's time"],
)  # fmt: skip
def test_too_little_time_for_another_round_is_named(
    first_s: float, last_s: float, said: str
) -> None:
    clock, takes = Clock(), iter([first_s, last_s])

    def tick(role: str) -> None:
        clock.t += next(takes) if role == d.ASSESSOR_ROLE else 0.0

    settings = {"dossier_llm_timeout_s": 120.0, "dossier_backup_model": "none"}
    r = run(4, clock=clock, on_call=tick, limits={"deadline_ms": 60_000}, settings=settings)
    b = block(r)
    assert r.roles.count(d.ASSESSOR_ROLE) == 2 and b.not_done == (said,)
    assert not b.complete and not b.settled and b.missing == (MISSING[1],)
    assert FACTS[1] in r.r.answer.text


def test_the_cost_limit_before_another_round_is_named() -> None:
    r = run(4, limits={"max_cost_usd": 0.003})  # the plan, the verdicts, one last call
    assert r.roles.count(d.ASSESSOR_ROLE) == 2
    said = "what was still missing was not searched for: the cost limit was reached"
    assert block(r).not_done == (said,) and block(r).missing == (MISSING[1],)


def test_the_limit_of_tool_calls_before_another_round_is_named() -> None:
    calls = run(1).r.usage.tool_calls
    r = run(4, limits={"max_tool_calls": calls})
    assert r.r.usage.tool_calls == calls and r.roles.count(d.ASSESSOR_ROLE) == 2
    (said,) = block(r).not_done
    assert said.startswith("what was missing was not searched for in full: ")
    assert said.endswith("searches did not finish (max_tool_calls was reached)")


@pytest.mark.parametrize("asks", [0, 4])
def test_a_round_that_fails_leaves_the_result_of_the_one_before(asks: int) -> None:
    def fails(prompt: str) -> str:
        if round_of(prompt) == 2:
            raise RuntimeError("scripted")
        return follows(prompt)

    r = run(4, fails, asks=asks)
    b = block(r)
    assert FACTS[1] in r.r.answer.text and not b.settled and b.missing == (MISSING[1],)
    said = "1 passage found for what was missing was not judged: the assessor failed"
    assert b.not_done[0].startswith(said)
    assert b.passages_found - b.passages_judged == 1
    assert [("last" in x) for x in readings(r)] == [True, False]
    assert ("inquirer" in r.roles) is bool(asks)


@pytest.mark.parametrize("later", [False, True])
def test_an_empty_answer_of_a_round_replaces_none_and_a_later_answer_does(later: bool) -> None:
    def nothing(prompt: str) -> str:
        n = round_of(prompt)
        empty = n == 2 or (n > 2 and not later)
        return json.dumps(
            json.loads(follows(prompt)) | ({"answer": "", "settled": False} if empty else {})
        )

    r = run(4, nothing)
    assert r.roles.count(d.ASSESSOR_ROLE) == 4
    b = block(r)
    assert (d.STANDS in b.not_done) is not later and b.settled is later
    assert FACTS[3 if later else 1] in r.r.answer.text
    assert [x["answered"] for x in readings(r)] == ["yes", "earlier", "yes" if later else "earlier"]


def test_the_rounds_are_of_directed_only() -> None:
    auto = {"dossier_questioner": "auto"}
    assert digest(0.08, 3, **auto, dossier_missing_rounds=4) == digest(0.08, 3, **auto)


def test_the_operator_may_ask_for_one_to_four() -> None:
    assert Settings().dossier_missing_rounds == 1
    for n in (0, 5):
        with pytest.raises(ValidationError):
            Settings(dossier_missing_rounds=n)


if __name__ == "__main__":
    for key in ((0.0, 0), (0.08, 0), (0.0, 3), (0.08, 3)):
        got = {digest(*key) for _ in range(3)}
        print(f'    {key}: "{" ".join(got)}",  # pragma: allowlist secret')
