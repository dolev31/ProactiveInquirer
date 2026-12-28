"""An assessor that names a passage without brackets ("(see E1, E2)", "listed in E47"). On
ConditionalQA 2 of 112 answers did. The label was not translated to the result's own, so it named
another passage or none, and the result told its reader to check the "values" e1 and e2."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest
from tests.seek.test_dossier_run import DOCS, NEED, Run, judge, library

from pinq_service import dossier as d
from pinq_service import markers
from pinq_service.brief_render import render_dossier


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Pay (see E1, E2 and E3).", "Pay (see [E1], [E2] and [E3])."),
        ("As listed in E12.", "As listed in E12."),  # no such passage
        ("File it [E1], (E2) or [E1, E3].", "File it [E1], (E2) or [E1, E3]."),
        ("Use form AE1, E1-X, E1/2 or E1.5.", "Use form AE1, E1-X, E1/2 or E1.5."),
        ("[E1 see note]", "[E1 see note]"),  # junk, and counted as junk
        ("See [E1[E2]3].", "See [E1[E2]3]."),  # a label in a label: removed later, not mended
    ],
)
def test_a_bare_label_is_put_in_brackets_and_nothing_else_is(text: str, want: str) -> None:
    assert markers.bracket_bare(text, {"E1", "E2", "E3"}) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Pay it (see [E1]).", "Pay it (see [E1])."),
        ("Pay it (see [E1], [E2]) now.", "Pay it (see [E1], [E2]) now."),
        ("Pay it ([E1]).", "Pay it [E1]."),  # the round pair is a part of the marker
        ("Pay it [E1]) now.", "Pay it [E1] now."),  # nothing is open: a typo of the marker
    ],
)
def test_a_marker_does_not_take_the_bracket_that_closes_its_sentence(text: str, want: str) -> None:
    """`normalize` promises the rest of the reply as written; it left "(see [E1]." """
    assert markers.normalize(text, {"E1", "E2"}) == want


def _says(answer: str, do: str = "", missing: str = "") -> Any:
    """`judge`, whose answer, first instruction and `missing` use the dig passage's bare label."""

    def reply(prompt: str) -> str:
        body = json.loads(judge(prompt))
        label = body["answer"].split("[")[1].split("]")[0]
        body["answer"] = answer.replace("E?", label)
        if do:
            applied = next(p for p in body["passages"] if "M-77" in p["quote"])
            applied["do"] = do.replace("E?", label)
        body["missing"] = [missing.replace("E?", label)] if missing else []
        return json.dumps(body)

    return reply


def test_an_answer_that_names_its_passage_without_brackets_cites_it() -> None:
    run = Run({d.ASSESSOR_ROLE: _says("File form D-10 (see E?).")})
    assert run.r.answer.text == "File form D-10 (see [E1])."
    assert run.r.answer.citations[0] == next(e.id for e in run.r.evidence if e.doc_id == "dig")
    assert run.r.dossier is not None and run.r.dossier.unverified_values == ()
    assert "Check before use" not in render_dossier(run.r)


def test_a_requirement_that_names_a_passage_keeps_its_words() -> None:
    """The bare label was a value that its passage does not state, so the sentence was dropped."""
    run = Run(
        {d.ASSESSOR_ROLE: _says("File form D-10 [E?].", do="Attach statement M-77 (see E?).")}
    )
    assert run.r.dossier is not None
    assert "Attach statement M-77." in [c.instruction for c in run.r.dossier.checks]


def test_what_the_sources_do_not_say_names_no_label() -> None:
    run = Run({d.ASSESSOR_ROLE: _says("File D-10 [E?].", missing="the date (E? does not say)")})
    assert run.r.dossier is not None
    assert not [m for m in run.r.dossier.missing if any(f"E{i}" in m for i in range(1, 9))]


@pytest.mark.usefixtures(
    "auto_order"
)  # it tells an answer without a source, and "directed" does not
@pytest.mark.parametrize("where", ["passage", "request"])
def test_a_word_of_the_sources_that_looks_like_a_label_is_left_alone(where: str) -> None:
    """Form E1 of a passage or of the request is a form."""
    every = " ".join(f"E{i}" for i in range(1, 30))
    docs = {**DOCS, "dig": (DOCS["dig"][0], DOCS["dig"][1] + f" Forms {every} are withdrawn.")}
    found = library()

    def withdrawn(call: Any, t: float) -> Any:
        got = found(call, t)
        items = tuple(dataclasses.replace(i, text=docs[i.doc_id or ""][1]) for i in got.items)
        return dataclasses.replace(got, items=items)

    kw = {"behaviour": withdrawn} if where == "passage" else {"context": f"I filed forms {every}."}
    run = Run({d.ASSESSOR_ROLE: _says("File form D-10, not form E?.")}, need=NEED, **kw)
    text = run.r.answer.text
    assert "not form E" in text and "[" not in text
