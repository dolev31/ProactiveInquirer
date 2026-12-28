"""What the third independent review of the `dossier` format found, each by its own
reproduction: a product code read as a citation, an answer lost with a part of a second reading,
a call's brackets removed, and rules over the limit that the text did not mention."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from tests.seek._dossier_fakes import shown
from tests.seek.test_dossier_run import (
    APPLIES_ARG,
    CONTEXT,
    DOCS,
    NEED,
    STOP,
    ResultItem,
    Run,
    ToolCall,
    ToolResult,
    ask,
    searches,
)

from pinq_service import dossier as d
from pinq_service import markers
from pinq_service.brief_render import render_dossier
from pinq_service.settings import Settings


def _pump(passage: str, answer: str, do: str = "", missing: str = "") -> Run:
    """A request whose first passage says `passage`, and 12 more, E2 to E13, that do not apply."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        items: tuple[ResultItem, ...] = ()
        if call.arguments["query"] == NEED and not call.arguments.get(APPLIES_ARG):
            rest = (
                ResultItem(text=f"Filler {i} about ponds.", doc_id=f"f{i}", title=f"Filler {i}")
                for i in range(12)
            )
            items = (ResultItem(text=passage, doc_id="pump", title="Pumps"), *rest)
        return ToolResult(call=call, items=items)

    def reply(prompt: str) -> str:
        entries: list[dict[str, Any]] = [
            {"passage": f"E{n}", "verdict": "no"} for n in shown(prompt)
        ]
        verdict = "applies" if do else "answers"
        entries[0] |= {"verdict": verdict, "do": do or "x", "quote": passage}
        gaps = [missing] if missing else []
        body = {"passages": entries, "answer": answer, "missing": gaps, "settled": True}
        return json.dumps(body)

    script = {d.ASSESSOR_ROLE: reply, d.PLANNER_ROLE: lambda p: searches()}
    return Run(script, settings=Settings(dossier_max_questions=0), behaviour=behaviour, context="")


@pytest.mark.parametrize(
    "passage",
    [
        "Petrol for the pump may hold at most 10 % ethanol.",  # the code is the model's own
        "Fill the pump with E-10 petrol only.",
        "Fill the pump with petrol grade E 10 only.",
        "Fill the pump with \uff25\uff11\uff10 petrol only.",
    ],
)
def test_a_product_code_is_a_word_and_not_a_citation(passage: str) -> None:
    run = _pump(passage, "Fill the pump with E10 petrol [E1].")
    assert run.r.answer.text == "Fill the pump with E10 petrol [E1]."
    assert len(run.r.answer.citations) == 1
    assert run.r.dossier is not None
    if "10 %" in passage:  # no passage has this code: said, and the request is not settled
        assert run.r.dossier.unverified_values == ("e10",) and not run.r.dossier.settled


def test_a_requirement_does_not_lose_its_codes() -> None:
    run = _pump(
        "Petrol for the pump may hold at most 10 % ethanol.",
        "The pump is in the yard [E1].",
        do="Do not use E5 or E10 in the pump.",
    )
    assert run.r.dossier is not None
    said = [c.instruction for c in run.r.dossier.checks]
    assert "Do not use or in the pump." not in said and not any("E10" in s for s in said)


def test_a_passage_that_was_judged_irrelevant_is_not_what_a_bare_label_cites() -> None:
    run = _pump("The pump is in the yard.", "The pump is in the yard (see E1). Use fuel (see E9).")
    assert run.r.answer.text == "The pump is in the yard (see [E1]). Use fuel (see E9)."
    assert run.r.dossier is not None and run.r.dossier.unverified_values == ("e9",)


@pytest.mark.parametrize("call", ["Call init() before connect().", "Use the form ( ) for it."])
def test_brackets_that_held_no_label_stay(call: str) -> None:
    run = _pump(call, "Workers are threads [E1].", do=call)
    assert run.r.dossier is not None and [c.instruction for c in run.r.dossier.checks] == [call]


def test_a_gap_that_names_a_passage_loses_the_label_and_keeps_its_codes() -> None:
    run = _pump(
        "The pump is in the yard.",
        "The pump is in the yard [E1].",
        missing="whether E10 petrol is allowed (see E1)",
    )
    assert run.r.dossier is not None
    assert run.r.dossier.missing == ("whether E10 petrol is allowed",)


def test_an_enumeration_s_bracket_does_not_close_the_sentence_s() -> None:
    text = "1) File D-10. 2) Pay the fee (see [E1])."
    assert markers.normalize(text, {"E1"}) == text


# ------------------------------------------------------------------ a second reading that loses a part

ASKED = "What about ponds?"
LONG = CONTEXT + "".join(f" Detail number {i} matters." for i in range(7))


def _second_loses(what: str) -> Run:
    """The first reading answers and does not settle; after a question, the part of the second
    that has the passage with `what` in it gets no verdict from any try."""
    asked = False

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        nonlocal asked
        q, items = str(call.arguments["query"]), list[ResultItem]()
        if call.arguments.get(APPLIES_ARG):
            if q != NEED:
                tag = re.sub(r"\W", "", q)[-9:]
                items = [
                    ResultItem(text=f"Rule {tag}{i} on ponds.", doc_id=f"{tag}{i}", title="Ponds")
                    for i in range(30)
                ]
                if q.startswith("I live"):
                    items[3] = ResultItem(text=DOCS["monument"][1], doc_id="monument", title="M")
        elif q == NEED:
            items = [ResultItem(text=DOCS["dig"][1], doc_id="dig", title="Digging")]
        elif q == ASKED:
            asked = True
            items = [ResultItem(text="A new pond needs a fence.", doc_id="new", title="New")]
        return ToolResult(call=call, items=tuple(items[: int(call.arguments["k"])]))

    def assessor(prompt: str) -> str:
        entries: list[dict[str, Any]] = []
        answer = ""
        passages = shown(prompt)
        if asked and any(what in text for _, text in passages.values()):
            return "no json"
        for n, (_, text) in passages.items():
            verdict = "answers" if "D-10" in text else "applies" if "M-77" in text else "no"
            do = ["Attach M-77."] if verdict == "applies" else ["File D-10."]
            entry: dict[str, Any] = {"passage": f"E{n}", "verdict": verdict}
            entries.append(entry if verdict == "no" else entry | {"do": do, "quote": text})
            if verdict == "answers":
                answer = f"File form D-10 [E{n}]."
        body = {"passages": entries, "answer": answer, "missing": ["how long"], "settled": False}
        return json.dumps(body)

    script = {
        "inquirer": [ask(ASKED), STOP],
        d.ASSESSOR_ROLE: assessor,
        d.ASSESSOR_BACKUP_ROLE: assessor,
        d.PLANNER_ROLE: lambda p: searches(),
    }
    return Run(script, settings=Settings(), behaviour=behaviour, context=LONG)


@pytest.mark.usefixtures("eight_questions")
def test_a_part_that_a_second_reading_loses_keeps_the_first_one_s_answer_and_verdicts() -> None:
    run = _second_loses("D-10")
    b = run.r.dossier
    assert b is not None and "inquirer" in run.roles
    assert run.r.answer.text == "File form D-10 [E1]." and not b.settled
    cited = dict(run.r.answer.citation_map)["E1"]
    assert next(e.doc_id for e in run.r.evidence if e.id == cited) == "dig"
    assert "do not answer this" not in render_dossier(run.r)
    assert [c.doc_id for c in b.checks] == ["monument"]
    assert not any("-" in line.split(" passages")[0] for line in b.not_done)
    # only what no reading judged is named: the passage found since, if it was in that part
    assert b.passages_judged >= b.passages_found - 1


# ------------------------------------------------------------------ rules over the limit


def test_the_text_says_how_many_rules_were_left_out() -> None:
    def all_apply(prompt: str) -> str:
        entries = [
            {"passage": f"E{n}", "verdict": "applies", "do": f"Do {text}", "quote": text}
            for n, (_, text) in shown(prompt).items()
        ]
        return json.dumps({"passages": entries, "answer": "Yes.", "missing": [], "settled": True})

    quiet = Settings(dossier_max_questions=0, dossier_max_checks=2)
    run = Run({d.ASSESSOR_ROLE: all_apply}, settings=quiet)
    assert run.r.dossier is not None and (n := run.r.dossier.dropped_over_limit) > 0
    text = render_dossier(run.r)
    assert f"{n} more" in text.split("Passages (quoted")[0]
    full = Run({d.ASSESSOR_ROLE: all_apply}, settings=Settings(dossier_max_questions=0))
    assert " more " not in render_dossier(full.r).split("Passages (quoted")[0]
