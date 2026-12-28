"""An earlier answer when a later reading gives none (found in a second review).
It is withdrawn when the later reply calls a passage that it cites "no": a form that was withdrawn since is not told as the answer. It stands when
nothing speaks against it, and then every text says on the answer's own line that it is an earlier reading's."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from pinq_seek_client import SeekResult, render_summary
from tests.seek.test_dossier_random import PASSAGE
from tests.seek.test_dossier_run import Run, searches
from tests.seek.test_dossier_screen import keeps
from tests.seek.test_driver import STOP, ask

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import brief_render, mcp_server
from pinq_service import dossier as d
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult

NEED = "How do I get a parking permit?"
MISS = "Whether form MP-1 is in use"
NEXT = "What replaced form MP-1"
QUESTION = "Is form MP-1 still used?"
OLD = "Apply for the permit on form MP-1 at the town hall."
NEW = "Form MP-1 was withdrawn on 1 May; no permit is given any more on form MP-1."
OTHER = "Forms are handed in at the town hall before noon."
NOISE = "The canteen of the town hall opens at noon."
NO_SOURCE = " (none)"
NOT_SAID = "The passages do not say."
TITLES = {OLD: "Permits", NEW: "Changes", OTHER: "Hours", NOISE: "Canteen"}


def finds(**where: str) -> Callable[[ToolCall, float], ToolResult]:
    """The request finds the old passage; `where`: which text the search for `miss`, `next` or the `question` finds."""
    by_query = {NEED: OLD} | {
        {"miss": MISS, "next": NEXT, "question": QUESTION}[k]: v for k, v in where.items()
    }

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        text = None if call.arguments.get(APPLIES_ARG) else by_query.get(call.arguments["query"])
        items = [ResultItem(text=text, doc_id=TITLES[text], title=TITLES[text])] if text else []
        return ToolResult(call=call, items=tuple(items))

    return behaviour


def reader(
    *,
    says_no: bool = True,
    verdict: str = "answers",
    then: str = "",
    missing: str = NEXT,
    source: str = "",
    then_source: str = "",
) -> Callable[[str], str]:
    """Answers from the old passage alone. Beside any other it gives the answer `then`; beside the one that withdraws the
    form it calls the old one "no" (`says_no`). `source`, `then_source`: what stands for the label, NO_SOURCE for none."""

    def assessor(prompt: str) -> str:
        at = {m[4]: f"E{m[1]}" for m in PASSAGE.finditer(prompt)}
        old = {"passage": at.get(OLD), "verdict": verdict, "do": ["Apply on form MP-1."]}
        noise = [at.pop(NOISE)] if NOISE in at else []
        if set(at) == {OLD}:
            return json.dumps(
                {
                    "answer": f"Apply on form MP-1 {source or f'[{at[OLD]}]'}.".replace(
                        NO_SOURCE, ""
                    ),
                    "missing": [MISS],
                    "settled": False,
                    "passages": [old | {"quote": OLD}],
                    "no": noise,
                }
            )
        entries = [
            {"passage": label, "verdict": "applies", "do": [], "quote": text}
            for text, label in at.items()
            if text != OLD
        ]
        gone = says_no and NEW in at and OLD in at
        return json.dumps(
            {
                "answer": f"{then} {then_source or f'[{at[NEW]}]'}".replace(NO_SOURCE, "")
                if then and NEW in at
                else "",
                "missing": [missing] if missing else [],
                "settled": False,
                "passages": entries,
                "no": [*noise, *([at[OLD]] if gone else [])],
            }
        )

    return assessor


def run(
    mode: str,
    behaviour: Callable[[ToolCall, float], ToolResult],
    assessor: Callable[[str], str],
    *,
    asks: int = 0,
    plan: tuple[str, ...] = (),
    sorter: Callable[[str], str] | None = None,
    **settings: Any,
) -> Run:
    own: dict[str, Any] = {"dossier_questioner": mode, "dossier_max_questions": 8 if asks else 0}
    script = {
        d.PLANNER_ROLE: lambda p: searches(*plan),
        d.ASSESSOR_ROLE: assessor,
        d.ASSESSOR_BACKUP_ROLE: assessor,
        "inquirer": [*[ask(QUESTION)] * asks, STOP],
    } | ({d.SCREENER_ROLE: sorter} if sorter else {})
    s = Settings(**own | settings)
    return Run(script, settings=s, behaviour=behaviour, need=NEED, context="")


def last_call(assessor: Callable[[str], str]) -> Run:
    return run("directed", finds(miss=NEW), assessor)


def after_a_question(mode: str) -> Callable[[Callable[[str], str]], Run]:
    return lambda assessor: run(mode, finds(question=NEW), assessor, asks=1)


def second_round(assessor: Callable[[str], str]) -> Run:
    """The first round finds what does not answer; what is missing after it is what withdraws the form."""
    return run("directed", finds(miss=OTHER, next=NEW), assessor, dossier_missing_rounds=2)


LATER = {
    "auto, after a question": after_a_question("auto"),
    "directed, the last call": last_call,
    "directed, after the questions": after_a_question("directed"),
    "directed, a second round": second_round,
}


def texts(r: Run) -> str:
    """The text of the result, which the service, its MCP tool and the client write alike."""
    text = mcp_server.summary(r.r)
    assert text == brief_render.render_dossier(r.r)
    assert text == render_summary(SeekResult.from_dict(json.loads(r.r.model_dump_json())))
    return text


def verdict_of(r: Run, text: str) -> str:
    uid = next(e.id for e in r.out.evidence_full if e.text == text)
    return dict(r.out.dossier["verdict_of"])[uid]


@pytest.mark.parametrize("where", LATER)
def test_an_answer_whose_passage_a_later_reading_calls_no_is_withdrawn(where: str) -> None:
    r = LATER[where](reader())
    b, a = r.r.dossier, r.r.answer
    assert b is not None and (a.text, a.produced, a.hedged) == ("", False, True)
    assert OLD not in [e.text for e in r.r.evidence]  # what is cited is cited by a rule
    assert not b.settled and b.missing == (NEXT,) and d.STANDS not in b.not_done
    assert r.r.warnings.count(d.WITHDRAWN) == 1
    assert verdict_of(r, OLD) == "no" and verdict_of(r, NEW) == "applies"
    assert [c.quote for c in b.checks if "Apply" in c.quote or "Apply" in c.instruction] == []
    text = texts(r)
    assert text.splitlines()[0] == (
        "Answer: the passages found do not answer this. An earlier answer was withdrawn after more "
        "was read."
    )
    assert "Apply" not in text and NEW in text
    assert r.out.dossier["readings"][-1]["answered"] == "withdrawn"


@pytest.mark.parametrize("where", LATER)
def test_an_answer_that_nothing_speaks_against_stands_and_is_told_as_an_earlier_one(
    where: str,
) -> None:
    r = LATER[where](reader(says_no=False))
    b, a = r.r.dossier, r.r.answer
    assert b is not None and a.text == "Apply on form MP-1 [E1]." and a.produced and a.hedged
    assert dict(a.citation_map)["E1"] == next(e.id for e in r.r.evidence if e.text == OLD)
    assert not b.settled and not b.complete and b.not_done.count(d.STANDS) == 1
    assert b.missing == (MISS, NEXT)  # of the reading whose answer it is, then of the later one
    assert d.WITHDRAWN not in r.r.warnings
    assert texts(r).splitlines()[0] == (
        "Answer, of an earlier reading; a later reading of more passages gave none, so check it: "
        "Apply on form MP-1 [E1]."
    )
    assert r.out.dossier["readings"][-1]["answered"] == "earlier"


@pytest.mark.parametrize("where", LATER)
def test_a_later_answer_is_told_as_any_other(where: str) -> None:
    r = LATER[where](reader(then="No permit is given any more."))
    assert r.r.answer.text.startswith("No permit is given any more. [E") and not r.r.answer.hedged
    assert r.r.dossier is not None and d.STANDS not in r.r.dossier.not_done
    assert d.WITHDRAWN not in r.r.warnings and texts(r).startswith("Answer: No permit")
    assert "Apply on form" not in texts(r).partition("Passages (quoted")[0]
    assert r.out.dossier["readings"][-1]["answered"] == "yes"


@pytest.mark.parametrize("where", LATER)
def test_a_rule_that_applied_stays_when_the_answer_that_cites_it_is_withdrawn(where: str) -> None:
    r = LATER[where](reader(verdict="applies"))
    assert r.r.answer.text == "" and d.WITHDRAWN in r.r.warnings
    assert verdict_of(r, OLD) == "applies"


def test_missing_has_what_every_reading_named_once_and_in_order_when_an_answer_stands() -> None:
    """A later reading that names the same again adds nothing, and one that names nothing takes nothing away."""
    for named, missing in ((MISS, (MISS,)), ("", (MISS,)), ("The fee", (MISS, "The fee"))):
        r = last_call(reader(says_no=False, missing=named))
        assert r.r.dossier is not None and r.r.dossier.missing == missing, named
    r = second_round(lambda p: reader(says_no=False, missing="The fee" if NEW in p else NEXT)(p))
    assert r.r.dossier is not None and r.r.dossier.missing == (MISS, NEXT, "The fee")


IN_DIRECTED = [k for k in LATER if k.startswith("directed")]


@pytest.mark.parametrize("source", [NO_SOURCE, "[E99]"])  # no label, and one that no passage has
@pytest.mark.parametrize("says_no", [True, False])
@pytest.mark.parametrize("where", IN_DIRECTED)
def test_a_later_answer_without_a_source_counts_as_none(
    where: str, says_no: bool, source: str
) -> None:
    """ "The passages do not say." is no answer: the earlier one is withdrawn or stands by the same rule."""
    r = LATER[where](reader(says_no=says_no, then=NOT_SAID, then_source=source))
    assert r.r.dossier is not None and NOT_SAID not in texts(r)
    if says_no:
        assert r.r.answer.text == "" and d.WITHDRAWN in r.r.warnings
        assert r.r.dossier.missing == (NEXT,)
    else:
        assert r.r.answer.text == "Apply on form MP-1 [E1]." and r.r.answer.hedged
        assert r.r.dossier.missing == (MISS, NEXT)


@pytest.mark.parametrize("source", [NO_SOURCE, "[E99]"])
@pytest.mark.parametrize("says_no", [True, False])
@pytest.mark.parametrize("where", LATER)
def test_an_earlier_answer_without_a_source_does_not_stand(
    where: str, says_no: bool, source: str
) -> None:
    r = LATER[where](reader(says_no=says_no, source=source))
    assert r.r.answer.text == "" and r.r.answer.hedged and r.r.dossier is not None
    assert d.STANDS not in r.r.dossier.not_done and d.WITHDRAWN not in r.r.warnings
    assert texts(r).splitlines()[0] == "Answer: the passages found do not answer this."
    assert r.r.dossier.missing == (NEXT,)
    assert r.out.dossier["readings"][-1]["answered"] == "no"


def test_the_only_answer_without_a_source_is_none_in_directed_and_what_it_misses_is_kept() -> None:
    """Nothing more is found, so there is no other call. In `auto` it is told as it always was, never as settled."""
    r = run("directed", finds(), reader(source=NO_SOURCE))
    assert r.roles.count(d.ASSESSOR_ROLE) == 1 and r.r.dossier is not None
    assert (r.r.answer.text, r.r.dossier.missing) == ("", (MISS,))
    assert "The sources do not say: " in texts(r)
    r = run("auto", finds(), reader(source=NO_SOURCE))
    assert r.r.answer.text.startswith("Apply on form MP-1") and r.r.dossier is not None
    assert not r.r.dossier.settled


def test_what_is_missing_after_an_answer_that_stands_is_still_searched_for() -> None:
    """The next round searches for what the last call named."""
    r = second_round(reader(says_no=False))
    assert [t.question for t in r.r.trail if t.note == d.NOTE_MISSING] == [MISS, NEXT]


def test_a_withdrawn_answer_is_not_told_when_a_later_round_gives_one() -> None:
    """The first round withdraws it, the second finds what replaced the form."""

    def assessor(prompt: str) -> str:
        if OTHER not in prompt:
            return reader()(prompt)
        label = next(m[1] for m in PASSAGE.finditer(prompt) if m[4] == OTHER)
        said = {"passage": f"E{label}", "verdict": "answers", "do": [], "quote": OTHER}
        return json.dumps({"answer": f"Go before noon [E{label}].", "missing": [], "settled": True, "passages": [said]})  # fmt: skip

    r = run("directed", finds(miss=NEW, next=OTHER), assessor, dossier_missing_rounds=2)
    assert r.r.answer.text.startswith("Go before noon") and not r.r.answer.hedged
    assert d.WITHDRAWN not in r.r.warnings
    assert [x["answered"] for x in r.out.dossier["readings"]] == ["withdrawn", "yes"]


# ------------------------------------------------ the parts of one reading, read together


def finds_all(*texts: str) -> Callable[[ToolCall, float], ToolResult]:
    """The request finds `texts` in this order, and no other search finds anything."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        found = texts if call.arguments["query"] == NEED else ()
        if call.arguments.get(APPLIES_ARG):
            found = ()
        items = [ResultItem(text=x, doc_id=TITLES[x], title=TITLES[x]) for x in found]
        return ToolResult(call=call, items=tuple(items))

    return behaviour


def parts(*, says_no: bool, mode: str = "auto") -> Run:
    """The request finds what withdraws the form, a passage of no use, and the old passage: two calls read them, and one
    more reads together what may matter."""

    return run(mode, finds_all(NEW, NOISE, OLD), reader(says_no=says_no), dossier_assess_part=2)


@pytest.mark.parametrize("mode", ["auto", "directed"])
def test_the_call_that_reads_the_parts_together_withdraws_an_answer_too(mode: str) -> None:
    r = parts(says_no=True, mode=mode)
    prompts = r.llms.llm.prompts[d.ASSESSOR_ROLE]
    assert len(prompts) == 3 and NEW in prompts[-1] and OLD in prompts[-1]
    assert r.r.answer.text == "" and d.WITHDRAWN in r.r.warnings
    assert verdict_of(r, OLD) == "no" and "Apply" not in texts(r)


@pytest.mark.parametrize("mode", ["auto", "directed"])
def test_a_part_s_answer_stands_when_the_call_that_reads_them_together_gives_none(
    mode: str,
) -> None:
    r = parts(says_no=False, mode=mode)
    assert r.r.answer.text == "Apply on form MP-1 [E1]." and r.r.answer.hedged
    assert texts(r).startswith("Answer, of an earlier reading;")


@pytest.mark.parametrize("mode", ["auto", "directed"])
def test_a_part_s_answer_without_a_source_is_no_part_of_what_stands(mode: str) -> None:
    """One part answers with a source, the other says that its passages do not say."""

    def assessor(prompt: str) -> str:
        said = json.loads(reader(says_no=False)(prompt))
        return json.dumps(said | ({"answer": NOT_SAID} if OLD not in prompt else {}))

    r = run(mode, finds_all(NEW, NOISE, OLD), assessor, dossier_assess_part=2)
    assert len(r.llms.llm.prompts[d.ASSESSOR_ROLE]) == 3
    assert r.r.answer.text == "Apply on form MP-1 [E1]." and r.r.answer.hedged


# ------------------------------------------------------------ whether to ask; the limit


def test_the_questioner_is_asked_when_the_answer_is_an_earlier_one() -> None:
    """The last call has no answer and names nothing missing: an answer that only stands does not end the request."""

    def nothing_missing(prompt: str) -> str:
        return json.dumps(json.loads(reader(says_no=False, missing="")(prompt)) | {"missing": []})

    r = parts_of(nothing_missing, asks=1)
    assert r.roles.count("inquirer") >= 1 and r.r.answer.hedged


def parts_of(assessor: Callable[[str], str], asks: int) -> Run:
    def behaviour(call: ToolCall, t: float) -> ToolResult:
        found = [NEW, NOISE, OLD] if call.arguments["query"] == NEED else []
        items = [ResultItem(text=x, doc_id=TITLES[x], title=TITLES[x]) for x in found]
        return ToolResult(call=call, items=() if call.arguments.get(APPLIES_ARG) else tuple(items))

    return run("directed", behaviour, assessor, asks=asks, dossier_assess_part=2)


@pytest.mark.parametrize("mode", ["auto", "directed"])
def test_a_passage_that_an_answer_cites_is_never_cut(mode: str) -> None:
    """The answer cites a passage that its reply has no verdict for, and that ranks behind those that the question
    finds. At the service's limit it is read again all the same, and the answer keeps its source."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query, items = call.arguments["query"], list[ResultItem]()
        if not call.arguments.get(APPLIES_ARG) and query == NEED:
            items = [note(0), note(1)]
        elif not call.arguments.get(APPLIES_ARG) and query == "permits":
            items = [note(2), note(3), ResultItem(text=OLD, doc_id="Permits", title="P")]
        elif not call.arguments.get(APPLIES_ARG) and query == QUESTION:
            items = [note(i) for i in range(4, 12)]
        return ToolResult(call=call, items=tuple(items))

    def assessor(prompt: str) -> str:
        at = {m[4]: f"E{m[1]}" for m in PASSAGE.finditer(prompt)}
        first = OLD in at and not any(note(i).text in at for i in range(4, 12))
        answer = f"Apply on form MP-1 [{at[OLD]}]." if first else ""
        no = [label for text, label in at.items() if text != OLD]
        return json.dumps({"answer": answer, "missing": [MISS], "settled": False, "passages": [], "no": no})  # fmt: skip

    r = run(mode, behaviour, assessor, asks=1, plan=("permits",), dossier_max_passages=5)
    prompts = r.llms.llm.prompts[d.ASSESSOR_ROLE]
    assert len(prompts) == 2 and OLD in prompts[1]
    assert r.r.answer.text == "Apply on form MP-1 [E1]." and r.r.answer.hedged
    assert [e.text for e in r.r.evidence] == [OLD]
    assert r.r.dossier is not None and r.r.dossier.passages_judged <= 5


def test_a_passage_that_an_answer_cites_takes_no_place_when_there_is_room() -> None:
    """With the sort on, the cited passage can rank behind all that is sorted. It is read again, and so is each other
    passage of the first reading, for which there is room."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        query = call.arguments["query"]
        first = {NEED: 0, "permits": 10, "forms": 20, QUESTION: 30, "one": 40}.get(query)
        if first is None or call.arguments.get(APPLIES_ARG):
            return ToolResult(call=call, items=())
        items = [note(i) for i in range(first, first + (1 if query == "one" else 10))]
        if query == "forms":
            items[9] = ResultItem(text=OLD, doc_id="Permits", title="P")
        return ToolResult(call=call, items=tuple(items))

    def assessor(prompt: str) -> str:
        at = {m[4]: f"E{m[1]}" for m in PASSAGE.finditer(prompt)}
        answer = f"Apply on form MP-1 [{at[OLD]}]." if note(30).text not in at else ""
        no = [label for text, label in at.items() if text != OLD]
        return json.dumps({"answer": answer, "missing": [MISS], "settled": False, "passages": [], "no": no})  # fmt: skip

    limits = {"dossier_screen_passages": 31, "dossier_max_passages": 30, "dossier_assess_part": 0}
    plan = ("permits", "forms", "one")
    r = run("auto", behaviour, assessor, asks=1, plan=plan, sorter=keeps("form MP-1"), **limits)
    before, after = (
        {m[4] for m in PASSAGE.finditer(p)} for p in r.llms.llm.prompts[d.ASSESSOR_ROLE]
    )
    assert OLD in before and before < after and len(after) <= 30
    assert r.r.answer.text == "Apply on form MP-1 [E1]."


def note(i: int) -> ResultItem:
    return ResultItem(text=f"Note {i} about something else.", doc_id=f"n{i}", title=f"Note {i}")
