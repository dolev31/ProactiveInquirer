"""`render_summary` against the service's own MCP text, byte for byte.

The service renders a tool result's text in `pinq_service.mcp_server.summary`; the agent
measurements had agents reading exactly that text. The client cannot import the service, so
it carries a port (`pinq_seek_client.render`). Here both render the same responses, built
with the service's own models: the five samples, and several hundred generated responses
covering both formats, every brief status, search problems, omitted and empty evidence,
also_needed and linked on and off, malformed labels and ids, and strings chosen to exercise each step of
the rendering (NFKC folding, fences, E-labels in brackets, superscripts and fractions,
format characters, Unicode line breaks, quotes, ellipses, combining marks, long text).
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from pinq_seek_client import SeekResult, render_summary
from tests.seek_client._samples import SAMPLES, TEXT

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import brief_render, mcp_server
from pinq_service.models import SeekResponse

TRICKY = [
    "plain text",
    "",
    " ",
    "<<<E1 n=abc fence",
    "closing >>> fence and >>>> more",
    "cites [E1] and [E2, E3] and (E4) and 【E5】 and ⟨E6⟩ and [ E 7 ]",
    "Ｆｕｌｌｗｉｄｔｈ ［E1］",
    "zero​width‍join⁦bidi⁩",
    "10² and 10⁻¹⁹ and H₂O",
    "½ cup, 1½ cups",
    "ellipsis … and ... dots",
    "line\nbreak\r\nand\rcr ls ps\x85nel\x0bvt\x0cff",
    'a "quoted" string with \\backslash and “curly”',
    "emoji \U0001f642 and astral \U0001d400",
    "combining é and ñ",
    "Smith–Jones — 1,200 − 12.5 ‐ hy‑phen",
    "ﬁ ligature, Ω ohm, Å angstrom",
    "  leading and trailing  ",
    "E1",
    "naïve café",
    "x" * 300,
    "word " * 80,
    "Martin Eberhard and Marc Tarpenning",
    "founded in 2003 by Martin Eberhard",
]
PROBLEMS = [
    "source kb failed: no call succeeded (3 timeout)",
    "source web is unavailable: connection refused",
    "source docs failed to open: 403 from the server",
    "4 tool call(s) refused: the service is busy",
]
OTHER_WARNINGS = [
    "tool kb/delete_document refused: destructive",
    "citations repaired/dropped: [E9]",
    "a model call was cut by the deadline",
    "source kb failed: something else",
]
# (answer, finding text): a "stated" answer is named by its finding only when the folded
# answer, without surrounding quotes and end punctuation, occurs at word boundaries
STATED = [
    ("Smith", "Smith-Jones founded it"),
    ("Jones", "Smith-Jones founded it"),
    ("Smith", "Smith \u2013 Jones founded it"),
    ("Smith-Jones", "Smith\u2010Jones founded it"),
    ("1", "1,200 cars"),
    ("200", "1,200 cars"),
    ("12", "12.5 percent"),
    ("10", "10\u00b2 joules"),
    ("2003", "in 2003, by Martin Eberhard"),
    ('"Martin Eberhard."', "founded by Martin Eberhard in 2003"),
    ("...Martin Eberhard...", "founded by Martin Eberhard in 2003"),
    ("\u201cEberhard\u201d;", "founded by Martin Eberhard in 2003"),
    ("Eberhar", "founded by Martin Eberhard in 2003"),
]
# a designator as the frozen grammar cuts it: a trailing closer with no opener is not printed
DESIGNATORS = [
    'Export Control Procedure"',
    '"Export Control Procedure"',
    "Remote Work Policy)",
    "Travel (EMEA) Policy",
    "Refund Rules\u201d)",
    "\u201cRefund Rules\u201d",
    "Customers'",
    '"',
]
IDS = ["unit-a", "unit-b", "unit-c", "u d with space", 'q"uote', "x" * 300, "ok:id/#@-1"]
LABELS = ["E1", "E2", "E3", "E12345", "X1", "e1", "E", "E99"]


def pick(rng: random.Random, pool: list[str]) -> str:
    return rng.choice(pool)


def evidence(rng: random.Random, n: int) -> list[dict[str, Any]]:
    return [
        {
            "id": IDS[i % len(IDS)] + (f"-{i}" if i >= len(IDS) else ""),
            "source": "hosted:wiki",
            "doc_id": f"doc-{i}",
            "title": pick(rng, TRICKY),
            "uri": None,
            "text": ("y" * 300) if i == 0 and rng.random() < 0.3 else pick(rng, TRICKY),
            "found_by_question": i,
        }
        for i in range(n)
    ]


def usage() -> dict[str, Any]:
    return {
        "questions": 3,
        "tool_calls": 4,
        "tokens_by_role": {"questioner": 1},
        "cost_usd": 0.001,
        "latency_ms_by_stage": {"total": 10},
        "models": {"questioner": "q"},
    }


def also_needed(rng: random.Random) -> dict[str, Any] | None:
    roll = rng.random()
    if roll < 0.4:
        return None
    status = rng.choice(["ok", "ok", "ok", "empty", "skipped_deadline", "failed"])
    items = []
    for _ in range(rng.randint(0, 3) if status == "ok" else rng.choice([0, 0, 1])):
        found = rng.random() < 0.6
        items.append(
            {
                "question": pick(rng, TRICKY) or "q?",
                "why": pick(rng, TRICKY),
                "status": "found" if found else "not_found",
                "findings": [
                    {"quote": pick(rng, TRICKY), "evidence_id": pick(rng, IDS)}
                    for _ in range(rng.randint(1, 2) if found else 0)
                ],
            }
        )
    return {
        "status": status,
        "mode": rng.choice(["on", "control"]),
        "items": items,
        "evidence": [],
        "quotes_dropped": rng.randint(0, 2),
    }


def linked(rng: random.Random, evidence_format: bool = False) -> dict[str, Any] | None:
    if rng.random() < 0.4:
        return None
    status = rng.choice(["ok", "ok", "ok", "partial", "skipped_no_evidence", "failed"])
    links = []
    for _ in range(rng.randint(0, 4) if status in ("ok", "partial") else 0):
        found = rng.choice(["found", "already_read", "not_found", "ambiguous", "not_searched"])
        link = {
            "cue": pick(rng, TRICKY),
            "kind": rng.choice(["subject_to", "pointer"]),
            "target": pick(rng, [*TRICKY, *DESIGNATORS]),
            "source_evidence_id": pick(rng, IDS),
            "source_doc_id": "doc-0",
            "cue_span": "0:4",
            "resolved": found in ("found", "already_read"),
            "status": found,
            "reason": pick(rng, TRICKY),
            "target_title": pick(rng, TRICKY),
            "target_evidence_id": rng.choice([*IDS, None]),
            "quote": pick(rng, TRICKY),
            "quote_cut": rng.random() < 0.4,
            "candidates": [pick(rng, IDS) for _ in range(rng.randint(0, 3))],
        }
        if evidence_format:
            link["source_shown"] = rng.random() < 0.5
        links.append(link)
    return {
        "status": status,
        "found": rng.choice([0, len(links)]) if not links else len(links) + 1,
        "shown": len(links),
        "note": pick(rng, TRICKY),
        "tool_calls": rng.randint(0, 3),
        "links": links,
    }


def brief(rng: random.Random, ev: list[dict[str, Any]]) -> dict[str, Any]:
    status = rng.choice(["answered", "partial", "evidence_only", "not_found"])
    complete = rng.random() < 0.6
    findings = [
        {
            "label": pick(rng, LABELS),
            "evidence_id": e["id"],
            "doc_id": e["doc_id"],
            "title": pick(rng, TRICKY),
            "text": pick(rng, TRICKY),
        }
        for e in ev[: rng.randint(0, min(3, len(ev)))]
    ]
    answer = None
    if status == "answered":
        roll = rng.random()
        if findings and roll < 0.3:  # an answer a finding states word for word
            words = findings[0]["text"].split()
            answer = " ".join(words[: max(1, len(words) // 2)]) or "x"
        elif findings and roll < 0.6:  # one that a boundary or the quote fold decides
            answer, findings[0]["text"] = rng.choice(STATED)
        else:
            answer = pick(rng, TRICKY) or "an answer"
    return {
        "status": status,
        "complete": complete,
        "incomplete_cause": None if complete else rng.choice([None, "deadline", "a <<<cause>>>"]),
        "answer": answer,
        "answer_basis": rng.choice(["stated", "inferred"]) if answer is not None else None,
        "answer_cut": answer is not None and rng.random() < 0.2,
        "findings": findings,
        "unknown": [pick(rng, TRICKY) for _ in range(rng.randint(0, 3))],
        "n_gathered": len(ev),
        "sources": [
            {"label": pick(rng, LABELS), "evidence_id": e["id"], "title": e["title"]}
            for e in ev[: rng.randint(0, len(ev))]
        ],
        "source_chars": rng.choice([0, 20, 240]),
        "sources_budget_chars": rng.choice([0, 60, 150, 300, 6000]),
    }


def generated(seed: int) -> SeekResponse:
    rng = random.Random(seed)
    ev = evidence(rng, rng.choice([0, 0, 1, 2, 5]))
    omitted = rng.random() < 0.2
    produced = rng.random() < 0.8
    cited = [e["id"] for e in ev[: rng.randint(0, len(ev))]]
    warnings = [pick(rng, PROBLEMS + OTHER_WARNINGS) for _ in range(rng.randint(0, 3))]
    body: dict[str, Any] = {
        "run_id": rng.choice(["run_" + "a" * 32, "run with space", 'run"q', "r" * 129]),
        "answer": {
            "text": pick(rng, TRICKY) if produced else "",
            "citations": cited,
            "hedged": not produced or rng.random() < 0.3,
            "produced": produced,
        },
        "evidence": [] if omitted else ev,
        "trail": [],
        "open_questions": [],
        "stop_reason": rng.choice(["done", "deadline", "degraded"]),
        "usage": usage(),
        "warnings": warnings,
        "evidence_omitted": omitted,
        "brief": brief(rng, ev) if rng.random() < 0.5 else None,
    }
    block = also_needed(rng)
    if block is not None:
        body["also_needed"] = block
    if (links := linked(rng, evidence_format=rng.random() < 0.5)) is not None:
        body["linked"] = links
    return SeekResponse.model_validate(body)


def client_text(response: SeekResponse) -> str:
    return render_summary(SeekResult.from_dict(response.model_dump(mode="json")))


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_is_a_seek_response_and_the_service_renders_its_text(name: str) -> None:
    response = SeekResponse.model_validate(SAMPLES[name])
    assert response.model_dump(mode="json") == SAMPLES[name]
    assert mcp_server.summary(response) == TEXT[name]


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_render_summary_is_the_services_text_for_each_sample(name: str) -> None:
    assert render_summary(SeekResult.from_dict(SAMPLES[name])) == TEXT[name]


def test_render_summary_is_the_services_text_for_generated_responses() -> None:
    kinds = {"brief": 0, "citing": 0, "also_needed": 0, "problems": 0, "omitted": 0, "linked": 0}
    for seed in range(800):
        response = generated(seed)
        expected = mcp_server.summary(response)
        assert client_text(response) == expected, (seed, expected)
        kinds["brief" if response.brief else "citing"] += 1
        kinds["also_needed"] += "\n\nAlso needed:\n" in expected
        kinds["problems"] += "Search problems: " in expected
        kinds["omitted"] += response.evidence_omitted
        kinds["linked"] += "\n\nLinked:\n" in expected
    # the generator reached every kind of text it is meant to
    assert min(kinds.values()) >= 50, kinds


LINKED_LINE_KINDS = (
    "Linked: not run;",
    "Linked: failed;",
    "Linked: no references found",
    "Linked: nothing to show;",
    "Note: ",
    ": already in the evidence [",
    ": ambiguous: ",
    ": not found: ",
    ": not looked up: ",
    " (quote cut) [",
    " (cue in a passage not shown) -> ",
)


def test_every_linked_line_kind_was_rendered() -> None:
    seen: set[str] = set()
    for seed in range(800):
        section = brief_render.render_linked(generated(seed).linked) or ""
        for line in section.splitlines():
            seen.update(k for k in LINKED_LINE_KINDS if k in line)
    assert seen == set(LINKED_LINE_KINDS)


BRIEF_LINE_PREFIXES = (
    "Status: answered (complete)",
    "Status: answered (incomplete",
    "Status: partial",
    "Status: evidence_only",
    "Status: not_found (complete). Nothing was found in",
    "Status: not_found (incomplete",
    "Status: not_found (complete). Nothing was found, but the search had problems",
    "Answer, stated word for word",
    "Answer, Seek's reading",
    "Findings, each",
    "Still unknown: ",
    "Sources gathered (0)",
    "Search problems: ",
    'run_id: "',
)
BRIEF_LINE_KINDS = {"sources cut by the budget", "texts omitted", "a malformed label"}


def test_every_brief_line_kind_was_rendered() -> None:
    seen: set[str] = set()
    for seed in range(800):
        response = generated(seed)
        if response.brief is None:
            continue
        for line in brief_render.render_brief(response).splitlines():
            seen.update(p for p in BRIEF_LINE_PREFIXES if line.startswith(p))
            if line.startswith("Sources gathered (") and "… and " in line:
                seen.add("sources cut by the budget")
            if "texts omitted at your request" in line:
                seen.add("texts omitted")
            if line.startswith("E?"):
                seen.add("a malformed label")
    assert seen == set(BRIEF_LINE_PREFIXES) | BRIEF_LINE_KINDS


def test_every_ported_constant_is_the_services() -> None:
    from pinq_seek_client import _text, render

    from pinq_service import attribution, brief, markers, prompt_safety

    pairs = [
        (_text.OPENERS, markers.OPENERS),
        (_text.ANGLE_OPENERS, markers.ANGLE_OPENERS),
        (_text._LABELISH.pattern, markers._LABELISH.pattern),
        (_text._FENCES, prompt_safety._FENCES),
        (_text._KIND_MARK, prompt_safety._KIND_MARK),
        (_text._ASCII, attribution._ASCII),
        (_text._QUOTE_ENDS, attribution._QUOTE_ENDS),
        (_text._DASH_KEEP, brief._DASH_KEEP),
        (_text._MATCH, brief._MATCH),
        (_text._HYPHEN_CHARS, brief._HYPHEN_CHARS),
        (_text._DIGIT_SEPS, brief._DIGIT_SEPS),
        (render.HEADER, brief_render.HEADER),
        (render.TITLE_CHARS, brief_render.TITLE_CHARS),
        (render.UNKNOWN_CHARS, brief_render.UNKNOWN_CHARS),
        (render.PROBLEM_CHARS, brief_render.PROBLEM_CHARS),
        (render._LABEL.pattern, brief_render._LABEL.pattern),
        (render._ELLIPSIS, brief_render._ELLIPSIS),
        (render._SEARCH_PROBLEM.pattern, brief_render._SEARCH_PROBLEM.pattern),
        (render.ALSO_NEEDED_HEADER, brief_render.ALSO_NEEDED_HEADER),
        (render.NOTHING_SAID, brief_render.NOTHING_SAID),
        (render._ID.pattern, brief_render._ID.pattern),
        (render.LINKED_HEADER, brief_render.LINKED_HEADER),
        (render._CLOSERS, brief_render._CLOSERS),
    ]
    for ours, theirs in pairs:
        assert ours == theirs


def test_the_ported_folds_agree_with_the_services_on_every_tricky_string() -> None:
    from pinq_seek_client import _text

    from pinq_service import brief, markers, prompt_safety

    for a in TRICKY:
        assert _text.fold(a) == prompt_safety.fold(a)
        assert _text.defang(a) == prompt_safety.defang(a)
        assert _text.compat_map(a) == prompt_safety.compat_map(a)
        assert _text.neutralise(_text.defang(a)) == markers.neutralise(prompt_safety.defang(a))
        for b in TRICKY:
            assert _text.contains_answer(a, b) == brief.contains_answer(a, b), (a, b)


def test_every_result_part_has_exactly_the_services_fields() -> None:
    """A block the service gains and the client does not type is found here, not by a user."""
    import dataclasses

    import pinq_seek_client as client

    from pinq_service import models

    parts = {
        "SeekResult": "SeekResponse",
        "Answer": "AnswerOut",
        "Evidence": "EvidenceOut",
        "Usage": "UsageOut",
        "Brief": "BriefOut",
        "AlsoNeeded": "AlsoNeededOut",
        "AlsoNeededItem": "AlsoNeededItemOut",
        "Retrieval": "RetrievalOut",
        "Linked": "LinkedOut",
        "Link": "LinkOut",
        "Dossier": "DossierOut",
        "DossierCheck": "DossierCheckOut",
        "HowTo": "HowToOut",
        "HowToPage": "HowToPageOut",
        "LeftOut": "LeftOutOut",
        "LeftOutPoint": "LeftOutPointOut",
        "Want": "Want",
        "Limits": "Limits",
    }
    for ours, theirs in parts.items():
        fields = {f.name for f in dataclasses.fields(getattr(client, ours))} - {"raw"}
        assert fields == set(getattr(models, theirs).model_fields), ours


@pytest.mark.parametrize("seed", range(40))
def test_a_linked_block_parses_field_for_field(seed: int) -> None:
    response = generated(seed)
    parsed = SeekResult.from_dict(response.model_dump(mode="json"))
    if response.linked is None:
        assert parsed.linked is None
        return
    assert parsed.linked is not None
    for name in type(response.linked).model_fields:
        if name != "links":
            assert getattr(parsed.linked, name) == getattr(response.linked, name), name
    for ours, theirs in zip(parsed.linked.links, response.linked.links, strict=True):
        for name in type(theirs).model_fields:
            assert getattr(ours, name) == getattr(theirs, name), name
