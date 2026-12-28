"""The frozen `linked-v1` cue list and the extractor (docs/SEEK_LINKED.md).

The cue list is pinned three ways: to the object the design note carries (a test reads the
note), to the hashes the note states, and to the same hashes written here, so editing v1 in
one place fails in the others. Invented sentences throughout: nothing here comes from a
benchmark.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path

import pytest

from pinq.types import EvidenceUnit
from pinq_service import linked as lk

NOTE = Path(__file__).resolve().parents[2] / "docs" / "SEEK_LINKED.md"
CUES_SHA = (
    "2e80d7a0a3ec7a9ff08820b337c656e1165c72f5fabc8646c7959e108524eaa7"  # pragma: allowlist secret
)
PHRASES_SHA = (
    "15fd104a94bccc5ae04312d1cb5ba91a07dcc86cde57ec2eb07f4238f71d1afe"  # pragma: allowlist secret
)


def canon(o: object) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def unit(text: str, doc: str = "d1", title: str = "", corpus: str = "wiki/search") -> EvidenceUnit:
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return EvidenceUnit.make(
        corpus_id=corpus, doc_id=doc, span=f"0:{len(text)}@{digest}", title=title, text=text
    )


def refs(text: str) -> list[tuple[str, str, int]]:
    """(target, family, strength) of every reference `text` holds."""
    return [(c.target, c.family, c.strength) for c in lk.extract([unit(text)]).cues]


# ------------------------------------------------------------------ the frozen cue list


def test_the_version_is_linked_v1() -> None:
    assert lk.LINKED_VERSION == "linked-v1"
    assert lk.CUES_V1["version"] == "linked-v1"


def test_the_cue_list_is_the_one_the_design_note_froze() -> None:
    text = NOTE.read_text(encoding="utf-8")
    (block,) = re.findall(r"```json\n(.*?)\n```", text, re.S)
    assert json.loads(block) == lk.CUES_V1
    assert block == canon(lk.CUES_V1)  # the note carries the canonical bytes
    assert CUES_SHA in text and PHRASES_SHA in text


def test_the_cue_list_hashes_are_pinned() -> None:
    assert hashlib.sha256(canon(lk.CUES_V1).encode()).hexdigest() == CUES_SHA
    assert lk.CUES_SHA == CUES_SHA
    assert lk.PHRASES_SHA == PHRASES_SHA
    phrases = lk.expanded_phrases()
    assert len(phrases) == 148 == len({p for _, _, p in phrases})
    flat = sorted(([f, s, p] for f, s, p in phrases), key=lambda t: t[2])
    assert hashlib.sha256(canon(flat).encode()).hexdigest() == PHRASES_SHA


def test_the_families_and_their_strengths() -> None:
    by_family = {f["id"]: f["strength"] for f in lk.CUES_V1["families"]}
    assert by_family == {
        "subject_to": 3,
        "except_unless": 3,
        "supersession": 3,
        "accordance": 2,
        "described": 1,
        "pointer": 1,
    }


def test_the_feature_calls_no_model() -> None:
    """No import of a model client, and no `llm` parameter anywhere in the phase."""
    import ast
    import inspect

    tree = ast.parse(Path(lk.__file__).read_text(encoding="utf-8"))
    imported = {
        n.module if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    banned = ("pinq_service.llm", "litellm", "pinq_adapters", "pinq_expt", "openai", "anthropic")
    assert not [m for m in imported if m and m.startswith(banned)]
    assert "llm" not in inspect.signature(lk.run_linked).parameters


# ----------------------------------------------------------------- every family, one sentence


@pytest.mark.parametrize(
    ("text", "target", "family", "strength"),
    [
        (
            "Claims are subject to the conditions in Export Control Procedure.",
            "Export Control Procedure",
            "subject_to",
            3,
        ),
        (
            "Staff may travel subject to the Travel Approval Rules.",
            "Travel Approval Rules",
            "subject_to",
            3,
        ),
        (
            "Refunds apply except as provided in the Customs Handling Policy.",
            "Customs Handling Policy",
            "except_unless",
            3,
        ),
        (
            "Unless otherwise provided in Leave Exceptions Register, leave lapses.",
            "Leave Exceptions Register",
            "except_unless",
            3,
        ),
        (
            "Notwithstanding the provisions of Emergency Powers Charter, this holds.",
            "Emergency Powers Charter",
            "except_unless",
            3,
        ),
        (
            "This memo is superseded by “Travel Policy v2”.",
            "Travel Policy v2",
            "supersession",
            3,
        ),
        (
            "Work is done in accordance with the Data Retention Standard.",
            "Data Retention Standard",
            "accordance",
            2,
        ),
        (
            "Pursuant to Records Management Directive the file is kept.",
            "Records Management Directive",
            "accordance",
            2,
        ),
        ("The tool is governed by Acceptable Use Rules.", "Acceptable Use Rules", "accordance", 2),
        (
            "Steps are as described in the Safety Training Manual.",
            "Safety Training Manual",
            "described",
            1,
        ),
        (
            "The process outlined in Vendor Onboarding Guide applies.",
            "Vendor Onboarding Guide",
            "described",
            1,
        ),
        ("See also [Onboarding Checklist] for the steps.", "Onboarding Checklist", "pointer", 1),
        ("For details refer to POL-104 before filing.", "POL-104", "pointer", 1),
        ("Please consult the Facilities Booking Guide.", "Facilities Booking Guide", "pointer", 1),
    ],
)
def test_every_family_yields_its_reference(
    text: str, target: str, family: str, strength: int
) -> None:
    assert refs(text) == [(target, family, strength)]


def test_a_cue_is_case_insensitive_and_its_text_is_the_evidence_verbatim() -> None:
    u = unit("Pay is SUBJECT TO THE CONDITIONS IN Export Control Procedure today.")
    (cue,) = lk.extract([u]).cues
    assert cue.text == "SUBJECT TO THE CONDITIONS IN Export Control Procedure"
    assert cue.family == "subject_to"
    a, b = cue.span
    assert u.text[a:b] == cue.text


def test_the_longest_cue_wins_and_the_cue_names_what_it_is() -> None:
    (c1,) = lk.extract(
        [unit("It is subject to the terms and conditions of Export Control Procedure.")]
    ).cues
    assert c1.text.startswith("subject to the terms and conditions of ")
    (c2,) = lk.extract([unit("See also Export Control Procedure.")]).cues
    assert c2.text == "See also Export Control Procedure"


# --------------------------------------------------------------------- the designator grammar


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ('see "Export Control Procedure"', "Export Control Procedure"),
        ("see “Export Control Procedure”", "Export Control Procedure"),
        ("see ‘Export Control Procedure’ now", "Export Control Procedure"),
        ("see 'Export Control Procedure' now", "Export Control Procedure"),
        ("see «Export Control Procedure»", "Export Control Procedure"),
        ("see `Export Control Procedure`", "Export Control Procedure"),
        ("see [Export Control Procedure]", "Export Control Procedure"),
        ("see [[Export Control Procedure]]", "Export Control Procedure"),
        ("see <Export Control Procedure>", "Export Control Procedure"),
        ("see “Overview”", "Overview"),  # quoted: one word is enough
        ("see the policy entitled “Remote Work Agreement”.", "Remote Work Agreement"),
        ("see the document titled Export Control Procedure.", "Export Control Procedure"),
        ("see the policy named: Export Control Procedure", "Export Control Procedure"),
        ("refer to our Export Control Procedure", "Export Control Procedure"),
        ("refer to Health and Safety Policy.", "Health and Safety Policy"),
        ("refer to Terms of Service for more", "Terms of Service"),
        ("refer to SOP_2201.", "SOP_2201"),
        ("refer to HR-12.3 here", "HR-12.3"),
        ("see doc-123 please", "doc-123"),
        ("see Export Control Procedure section 4", "Export Control Procedure"),
        ("see Export Control Procedure, and Customs Policy.", "Export Control Procedure"),
        ("see Export Control Procedure (draft)", "Export Control Procedure"),
        ("see Form 1040 Instructions today", "Form 1040 Instructions"),
        ("see Section 4.2 of the Employee Handbook.", "Employee Handbook"),
        ("see Part Time Employment Policy", "Part Time Employment Policy"),
        ("see 「個人情報保護方針」", "個人情報保護方針"),
        ("see “Règlement Général”", "Règlement Général"),
        ("refer to Política de Privacidad Global.", "Política de Privacidad Global"),
        ("see Überblick der Richtlinien", "Überblick der Richtlinien"),
    ],
)
def test_the_designator_forms(text: str, target: str) -> None:
    got = [t for t, _, _ in refs(text)]
    assert got == [target]


def test_a_capital_the_gives_two_forms() -> None:
    (c,) = lk.extract([unit("see The Export Control Procedure.")]).cues
    assert c.target == "The Export Control Procedure"
    assert c.forms == ("The Export Control Procedure", "Export Control Procedure")
    (d,) = lk.extract([unit("see the Export Control Procedure.")]).cues
    assert d.forms == ("Export Control Procedure",)


@pytest.mark.parametrize(
    "text",
    [
        'subject to "reasonable" limits',  # a scare quote
        "see [12] for the proof",  # a bibliography number
        "see Tesla",  # one capitalised word
        "you will see Alice in the lobby",  # a single name
        "please consult with Legal",  # 'with' is not a designator
        "foresee Export Control Procedure",  # not on a word boundary
        "the unsee Export Control Procedure",
        "subject to the conditions in the table below",  # lowercase
        "described in detail above",
        "see",  # nothing follows
        "see .",
        "pursuant to",
    ],
)
def test_what_is_not_a_reference(text: str) -> None:
    assert refs(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "refer to Table 3 for details",
        "see Figure 4.",
        "see Annex B",
        "see Appendix 2 below",
        "see Section 4.2 below",
        "see Section 4.2",
    ],
)
def test_a_locator_is_not_a_document(text: str) -> None:
    ex = lk.extract([unit(text)])
    assert ex.cues == () and ex.ignored == 1


def test_a_run_that_is_too_long_is_ignored_not_cut() -> None:
    nine = " ".join(["Alpha"] * 9)
    ex = lk.extract([unit(f"see {nine} end")])
    assert ex.cues == () and ex.ignored == 1
    eight = " ".join(["Alpha"] * 8)
    assert refs(f"see {eight} end") == [(eight, "pointer", 1)]


def test_all_capitals_prose_does_not_run_on() -> None:
    shout = "SEE THE TERMS OF SERVICE FOR CUSTOMERS AND PARTNERS WORLDWIDE AND ALWAYS."
    ex = lk.extract([unit(shout)])
    assert ex.cues == () and ex.ignored == 1
    (cue,) = lk.extract(
        [unit("SUBJECT TO THE TERMS AND CONDITIONS OF THE LICENSE AGREEMENT.")]
    ).cues
    assert (cue.family, cue.forms) == ("subject_to", ("THE LICENSE AGREEMENT", "LICENSE AGREEMENT"))


def test_a_cue_inside_a_quotation_or_a_negation_is_still_surfaced() -> None:
    assert refs("This does not apply subject to the conditions in Export Control Procedure.") == [
        ("Export Control Procedure", "subject_to", 3)
    ]
    # The frozen grammar ends a run at `, ; : . ! ? )` only, so a closing quote glued to the last
    # word stays on the displayed designator; the normal form (what resolution compares) strips it.
    quoted = refs('He wrote "see Export Control Procedure" in the margin.')
    assert [(lk.normal_form(t), f, s) for t, f, s in quoted] == [
        ("export control procedure", "pointer", 1)
    ]


def test_every_reference_in_a_unit_in_order() -> None:
    text = (
        "Pay is subject to the conditions in Export Control Procedure. "
        "See Customs Handling Policy. In accordance with Data Retention Standard."
    )
    assert [t for t, _, _ in refs(text)] == [
        "Export Control Procedure",
        "Customs Handling Policy",
        "Data Retention Standard",
    ]


def test_offsets_index_the_unit_text() -> None:
    text = "Intro text. Pay is subject to the conditions in Export Control Procedure. " * 3
    u = unit(text)
    for cue in lk.extract([u]).cues:
        a, b = cue.span
        assert u.text[a:b] == cue.text
        assert cue.unit_uid == u.uid and cue.doc_id == "d1"


# ------------------------------------------------------------------------ order and purity


def test_extraction_is_a_function_of_the_set_of_units() -> None:
    units = [
        unit(f"Item {i}: see Policy Number{chr(65 + i)} Handbook and more text.", doc=f"d{i}")
        for i in range(8)
    ]
    base = lk.extract(units)
    assert len(base.cues) == 8
    for seed in range(5):
        shuffled = list(units)
        random.Random(seed).shuffle(shuffled)
        assert lk.extract(shuffled) == base
    assert lk.extract([*units, *units]) == base  # a unit twice is one


# --------------------------------------------------------------------- bounded cost


def test_one_very_long_unit_is_scanned_to_its_cap_only() -> None:
    filler = "lorem ipsum dolor sit amet " * 400_000  # ~10.8 million characters
    u = unit(f"see Export Control Procedure. {filler} see Late Reference Document.")
    ex = lk.extract([u])
    limits = lk.CUES_V1["limits"]
    assert ex.scanned_chars == limits["unit_scan_chars"] == 20_000
    assert ex.truncated is True
    assert [c.target for c in ex.cues] == ["Export Control Procedure"]  # the late one is not seen


def test_many_units_are_scanned_to_the_total_cap() -> None:
    units = [unit(f"filler {i} " + "x" * 1100, doc=f"d{i}") for i in range(600)]
    ex = lk.extract(units)
    assert ex.scanned_chars <= lk.CUES_V1["limits"]["scan_chars"] == 200_000
    assert ex.truncated is True


def test_the_number_of_cues_is_capped() -> None:
    text = " ".join(f"See Report{chr(65 + i % 26)}{i} Handbook." for i in range(500))
    assert len(text) < 20_000
    ex = lk.extract([unit(text)])
    assert len(ex.cues) <= lk.CUES_V1["limits"]["max_cues"] == 100
    assert ex.truncated is True


@pytest.mark.parametrize(
    "pathological",
    [
        "Aa " * 400_000,
        "see " * 300_000,
        "subject to the " * 100_000,
        "see " + "Alpha " * 200_000,
        "see " + "“" * 200_000,
        "[" * 300_000,
        "POL-" * 200_000,
    ],
)
def test_pathological_text_costs_bounded_time(pathological: str) -> None:
    t0 = time.perf_counter()
    ex = lk.extract([unit(pathological)])
    assert time.perf_counter() - t0 < 5.0
    assert ex.scanned_chars <= 20_000
