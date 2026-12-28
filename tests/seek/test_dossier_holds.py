"""What a later reading may not lose, and what must be said (found in a review of
`DOSSIER_QUESTIONER=directed`):
an answer, a rule that applied, what is missing, a question to the person; and every passage that was found and that no
call judged. The scripted assessor is truthful: it reports only what the passages that it is shown say."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import pytest
from tests.seek.test_dossier_run import Clock, Run, searches
from tests.seek.test_driver import STOP, ask

from pinq_service import dossier as d
from pinq_service.models import DossierOut
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult

PASSAGE = re.compile(r"<<<E(\d+) n=([0-9a-f]+)\n([^\n]*)\n(.*?)\nE\1 n=\2>>>", re.S)
NEED = "How do I get a mooring permit?"
CASE = "I own a boat of 12 m in the old harbour."
ANSWER = "A mooring permit is requested on form MP-7 at the harbour office."
SAID = "File form MP-7 at the harbour office [E{}]."
MISSING = "How long the permit takes"
QUESTION = "Which notice {} says how long it takes?"

Behaviour = Callable[[ToolCall, float], ToolResult]


def rule(i: int) -> ResultItem:
    return ResultItem(text=f"Rule {i}: every boat owner must do thing {i}.", doc_id=f"r{i}", title=f"Rule {i}")  # fmt: skip


def notice(tag: str, i: int) -> ResultItem:
    return ResultItem(text=f"Notice {tag}{i} about something else.", doc_id=f"n{tag}{i}", title=f"Notice {tag}{i}")  # fmt: skip


def world(
    rules: int, answer_at: int, found: Callable[[str], list[ResultItem]] = lambda q: []
) -> Behaviour:
    """The request finds 10 rules; the situation finds the others, and the passage with the answer at place
    `answer_at` of them; what any other search finds is `found`'s."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query, items = str(call.arguments["query"]), list[ResultItem]()
        if query == NEED and not call.arguments.get(APPLIES_ARG):
            items = [rule(i) for i in range(min(rules, 10))]
        elif query.startswith("I own"):
            items = [rule(i) for i in range(10, rules)]
            items.insert(answer_at, ResultItem(text=ANSWER, doc_id="permit", title="Mooring"))
        elif not call.arguments.get(APPLIES_ARG):
            items = found(query)
        return ToolResult(call=call, items=tuple(items[: int(call.arguments["k"])]))

    return behaviour


def notices(n: int) -> Callable[[str], list[ResultItem]]:
    return lambda q: [notice("m", i) for i in range(n)] if q == MISSING else []


def truthful(prompt: str) -> str:
    shown = {int(m[1]): m[4] for m in PASSAGE.finditer(prompt)}
    entries, no, answer = [], [], ""
    for n, text in shown.items():
        entry = {"passage": f"E{n}", "verdict": "applies", "quote": text}
        if text == ANSWER:
            answer = SAID.format(n)
            entries.append(entry | {"verdict": "answers", "do": ["File form MP-7."]})
        elif text.startswith("Rule"):
            entries.append(entry | {"do": [text.split(": ")[1]]})
        else:
            no.append(f"E{n}")
    return json.dumps(
        {"answer": answer, "missing": [MISSING], "settled": False, "passages": entries, "no": no}
    )


def last(prompt: str) -> bool:
    return "NOT JUDGED YET" in prompt


def run(
    behaviour: Behaviour,
    assessor: Callable[[str], str] = truthful,
    *,
    asks: int = 0,
    mode: str = "directed",
    settings: dict[str, Any] | None = None,
    **kw: Any,
) -> Run:
    script = {
        d.PLANNER_ROLE: lambda p: searches(),
        d.ASSESSOR_ROLE: assessor,
        d.ASSESSOR_BACKUP_ROLE: assessor,
        "inquirer": [*(ask(QUESTION.format(i)) for i in range(asks)), STOP],
    }
    own = {"dossier_questioner": mode, "dossier_max_questions": 8 if asks else 0}
    s = Settings(**own | (settings or {}))  # type: ignore[arg-type]
    return Run(script, settings=s, behaviour=behaviour, need=NEED, context=CASE, **kw)


def block(r: Run) -> DossierOut:
    assert r.r.dossier is not None and r.r.dossier.status == "ok"
    return r.r.dossier


def stands(r: Run) -> None:
    """The answer that a call gave is in the result, with its passage."""
    said = re.search(r"File form MP-7 at the harbour office \[(E\d+)\]\.", r.r.answer.text)
    assert said, r.r.answer.text
    cited = dict(r.r.answer.citation_map)[said[1]]
    assert {e.id: e.doc_id for e in r.r.evidence}[cited] == "permit"


# --------------------------------------------------------------------- 1. the answer


@pytest.mark.parametrize(
    ("rules", "answer_at", "new", "part"),
    [(30, 25, 10, 40), (5, 2, 10, 20), (10, 8, 5, 0), (39, 28, 12, 20)],
    ids=["far down", "small parts", "one call for all", "more than fit"],
)
def test_the_last_call_reads_the_passage_that_the_answer_rests_on(
    rules: int, answer_at: int, new: int, part: int
) -> None:
    r = run(world(rules, answer_at, notices(new)), settings={"dossier_assess_part": part})
    stands(r)
    assert block(r).complete, block(r).not_done


def test_the_new_passages_take_no_place_from_what_matters() -> None:
    prompts: list[str] = []

    def keeps(prompt: str) -> str:
        prompts.append(prompt)
        return truthful(prompt)

    r = run(world(30, 25, notices(10)), keeps)
    assert len(PASSAGE.findall(prompts[-1])) == 31 + 10
    (reading,) = r.out.dossier["readings"]
    assert (reading["new"], reading["no_room"]) == (10, 0)


@pytest.mark.parametrize("asks", [0, 4])
def test_what_does_not_fit_is_chosen_by_weight_keeps_its_verdict_and_is_counted(asks: int) -> None:
    """21 passages matter and a call reads 5 of them: the one that the answer cites is among them."""
    prompts: list[str] = []

    def keeps(prompt: str) -> str:
        prompts.append(prompt)
        return truthful(prompt)

    found = notices(3) if not asks else lambda q: [notice("q", 1)] if q in ASKED else []
    r = run(world(20, 9, found), keeps, asks=asks, settings={"dossier_assess_part": 5})
    assert last(prompts[-1]) and ANSWER in prompts[-1]
    stands(r)
    assert block(r).verdicts["applies"] == 20 and block(r).verdicts["answers"] == 1
    assert r.out.dossier["readings"][-1]["no_room"] == 21 - 5


@pytest.mark.parametrize("mode", ["directed", "auto"])
@pytest.mark.parametrize(("n", "part"), [(20, 5), (29, 20)])
def test_the_stored_run_says_which_passages_the_last_call_read(
    mode: str, n: int, part: int
) -> None:
    prompts: list[str] = []

    def keeps(prompt: str) -> str:
        """No part answers alone, so what may matter is read together in every order."""
        prompts.append(prompt)
        said = json.loads(truthful(prompt))
        return json.dumps(said | {"answer": said["answer"] or "Do as the rules say."})

    r = run(world(n, 9, notices(3)), keeps, mode=mode, settings={"dossier_assess_part": part})
    (reading,) = r.out.dossier["readings"]
    texts = {e.id: e.text for e in r.out.evidence_full}
    assert [texts[uid] for uid in reading["last_read"]] == [
        m[4] for m in PASSAGE.finditer(prompts[-1])
    ]
    may = {uid for uid, _ in reading["verdicts"]}
    assert len(may - {*reading["last_read"]}) == reading["no_room"] == n + 1 - part


ASKED = [QUESTION.format(i) for i in range(4)]


def test_after_the_questions_the_answer_s_passage_is_read_too() -> None:
    r = run(
        world(30, 25, lambda q: [notice(q[14], i) for i in range(12)] if q in ASKED else []), asks=4
    )
    stands(r)


def none_when(late: Callable[[str], bool]) -> Callable[[str], str]:
    """A reader that is truthful, and gives every part an answer; but none to the `late` prompts."""

    def assessor(prompt: str) -> str:
        said = json.loads(truthful(prompt))
        said["answer"] = "" if late(prompt) else said["answer"] or "A rule applies [E1]."
        return json.dumps(said)

    return assessor


@pytest.mark.parametrize("mode", ["directed", "auto", "always"])
def test_an_empty_answer_of_the_last_call_does_not_replace_the_parts(mode: str) -> None:
    """The defect was in every order. Of 1,158 stored `auto` requests on MuSiQue (gpt-oss-120b, nemotron-nano) 28 had
    an earlier answer and none in the result: 26 of a later reading, 2 of a reading's last call."""
    late = none_when(lambda p: len(PASSAGE.findall(p)) == 15)  # after two parts of 11
    stands_and_says_so(run(world(21, 5), late, mode=mode, settings={"dossier_assess_part": 15}))


@pytest.mark.parametrize("mode", ["directed", "auto"])
def test_an_empty_answer_after_the_questions_does_not_replace_the_first(mode: str) -> None:
    late = none_when(lambda p: "Notice q1" in p)
    found = lambda q: [notice("q", 1)] if q in ASKED else []  # noqa: E731
    stands_and_says_so(run(world(5, 2, found), late, asks=1, mode=mode))


def stands_and_says_so(r: Run) -> None:
    stands(r)
    b = block(r)
    assert not b.settled and not b.complete and d.STANDS in b.not_done
    assert b.missing == (MISSING,)
    assert r.out.dossier["readings"][-1]["answered"] == "earlier"


# ---------------------------------------------------- 2, 5. what was found and not read


def test_new_passages_that_the_last_call_does_not_read_are_named() -> None:
    three = ["How long the permit takes", "What the permit costs", "Who signs the permit"]

    def misses_three(prompt: str) -> str:
        return json.dumps(json.loads(truthful(prompt)) | {"missing": three})

    found = lambda q: [notice(str(three.index(q)), i) for i in range(12)] if q in three else []  # noqa: E731
    r = run(world(5, 2, found), misses_three)
    b = block(r)
    left = b.passages_found - b.passages_judged
    assert left > 0 and not b.complete
    (said,) = [x for x in b.not_done if "were not read" in x]
    assert said.startswith(f"{left} of the {left + d.LAST_NEW} passages found for what was missing")


def test_a_passage_judged_before_and_found_again_is_not_said_to_be_unread() -> None:
    """25 notices that the first reading called "no" are found again: the last call reads 20 of them, and nobody is
    told that the other 5 were not read."""
    again = [notice("m", i) for i in range(25)]

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query = str(call.arguments["query"])
        if query.startswith("I own") and not call.arguments.get(APPLIES_ARG):
            return ToolResult(call=call, items=())
        if query.startswith("I own"):
            answer = ResultItem(text=ANSWER, doc_id="permit", title="Mooring")
            return ToolResult(call=call, items=(answer, *again))
        items = again if query == MISSING else [rule(1)] if query == NEED else []
        return ToolResult(call=call, items=tuple(items))

    r = run(behaviour)
    assert block(r).complete, block(r).not_done
    assert block(r).passages_judged == block(r).passages_found


@pytest.mark.parametrize("asks", [0, 1])
def test_the_service_never_judges_more_than_it_says(asks: int) -> None:
    """`DOSSIER_MAX_PASSAGES=7`: 6 are judged, one of the new ones has room, and the others are named."""
    found = lambda q: [notice("x", i) for i in range(6)] if q in (MISSING, *ASKED) else []  # noqa: E731
    r = run(world(5, 2, found), asks=asks, settings={"dossier_max_passages": 7})
    b = block(r)
    assert b.passages_judged == 7 and not b.complete
    stands(r)
    assert b.verdicts["applies"] == 5  # and no rule lost its place to a new passage
    named = sum(int(x.split(" ", 1)[0]) for x in b.not_done)
    assert named == b.passages_found - b.passages_judged, b.not_done


# ----------------------------------------------- 3, 4. a call or a search that was not made


def last_fails(prompt: str) -> str:
    if last(prompt) or len(PASSAGE.findall(prompt)) == 2:
        raise RuntimeError("the scripted model failed")
    texts = {int(m[1]): m[4] for m in PASSAGE.finditer(prompt)}
    n = min(texts)
    entry = {"passage": f"E{n}", "verdict": "applies", "do": ["Do it."], "quote": texts[n]}
    said = {"answer": f"Partly this [E{n}].", "missing": [MISSING], "settled": False}
    return json.dumps(said | {"passages": [entry], "no": [f"E{i}" for i in texts if i != n]})


@pytest.mark.parametrize("mode", ["directed", "auto"])
def test_a_last_call_that_fails_is_named(mode: str) -> None:
    """Two parts have an answer each, and the call that reads what matters of both fails."""
    b = block(run(world(39, 5), last_fails, mode=mode, settings={"dossier_assess_part": 25}))
    said = "what may matter was not read together: the assessor failed (RuntimeError; its backup: RuntimeError)"
    assert said in b.not_done and not b.complete
    if mode == "directed":
        assert b.missing == (MISSING,)


def test_after_a_last_call_that_fails_the_questioner_is_asked() -> None:
    r = run(world(39, 5), last_fails, asks=1, settings={"dossier_assess_part": 25})
    assert "inquirer" in r.roles
    assert r.r.answer.text.startswith("Partly this [E1]. Partly this [E2].")


def test_a_search_for_what_is_missing_that_the_cost_limit_stops_is_named() -> None:
    r = run(world(5, 2, notices(5)), limits={"max_cost_usd": 0.002})
    b = block(r)
    assert not [t for t in r.r.trail if t.note == d.NOTE_MISSING] and b.missing == (MISSING,)
    assert b.not_done == ("what was missing was not searched for: the cost limit was reached",)


def test_and_so_is_one_that_there_is_no_time_for() -> None:
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += 34.0 if role == d.ASSESSOR_ROLE else 0.0

    r = run(
        world(5, 2, notices(5)),
        settings={"dossier_llm_timeout_s": 120.0},
        clock=clock,
        on_call=tick,
        limits={"deadline_ms": 60000},
    )
    said = "what was missing was not searched for: too little time was left"
    assert block(r).not_done == (said,)


# --------------------------------------------------------------- 6. after the questions


def part_fails(prompt: str) -> str:
    """The part without the answer fails; the others ask the person something, and the last call does not."""
    texts = [m[4] for m in PASSAGE.finditer(prompt)]
    if not last(prompt) and ANSWER not in texts:
        raise RuntimeError("the scripted model failed")
    said = json.loads(truthful(prompt))
    return json.dumps(
        said if last(prompt) else said | {"ask_user": ["Is the boat longer than 9 m?"]}
    )


def test_after_the_questions_each_count_is_of_what_it_says() -> None:
    """41 passages in two parts, and one fails. The question finds one more. The later call reads it and 19 of those
    that the first reading lost, and what is left of them is named as what it is."""
    found = lambda q: [notice("q", 1)] if q in ASKED else []  # noqa: E731
    r = run(world(40, 2, found), part_fails, asks=1, settings={"dossier_assess_part": 21})
    b = block(r)
    assert b.passages_found - b.passages_judged == 1
    assert b.not_done == (
        "1 passage was not judged in the first reading: the assessor failed (RuntimeError; "
        "its backup: RuntimeError)",
    )
    assert b.ask_user == ("Is the boat longer than 9 m?",)


@pytest.mark.parametrize("fails", [False, True])
def test_a_passage_that_was_cited_without_a_verdict_is_shown_once_after_the_questions(
    fails: bool,
) -> None:
    """The first reading's answer cites the passage and gives no verdict on it: it is judged now, not shown twice."""
    prompts: list[str] = []

    def cites_without_a_verdict(prompt: str) -> str:
        prompts.append(prompt)
        said = json.loads(truthful(prompt))
        if not last(prompt):
            said["passages"] = [e for e in said["passages"] if e["verdict"] != "answers"]
        elif fails:
            raise RuntimeError("scripted")
        return json.dumps(said)

    found = lambda q: [notice("q", i) for i in range(3)] if q in ASKED else []  # noqa: E731
    r = run(world(8, 3, found), cites_without_a_verdict, asks=1)
    shown = [m[4] for m in PASSAGE.finditer(prompts[-1])]
    assert last(prompts[-1]) and shown.count(ANSWER) == 1 and len(shown) == len(set(shown))
    stands(r)
    b = block(r)
    if fails:
        assert b.not_done[-1].startswith(
            "3 passages found since the first reading were not judged: "
        )
        assert b.passages_found - b.passages_judged == 3 + 1
        assert "1 passage was read and got no verdict" in b.not_done
    else:
        assert b.verdicts["answers"] == 1 and b.passages_judged == b.passages_found
