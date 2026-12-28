"""Citations and the answer's word cap; hedge detection in parity with the paper's metric."""

from __future__ import annotations

import re

import pytest

from pinq.types import Answer
from pinq_service import citations
from pinq_service.citations import cap_words, count_words, finalize, is_hedged


def _answer(text: str, *cited: str) -> Answer:
    return Answer(text=text, evidence_hash="h", cited_unit_ids=cited)


def test_valid_citations_are_kept_in_order_without_duplicates() -> None:
    text, cited, warnings = finalize(
        _answer("Paris.", "u2", "u1", "u2"), {"u1", "u2"}, max_words=60
    )
    assert (text, cited, warnings) == ("Paris.", ["u2", "u1"], [])


def test_unknown_ids_are_dropped_with_a_warning_naming_them() -> None:
    _, cited, warnings = finalize(_answer("x", "u1", "ghost", "u3"), {"u1"}, max_words=60)
    assert cited == ["u1"]
    assert len(warnings) == 1
    assert "ghost" in warnings[0] and "u3" in warnings[0] and "2" in warnings[0]


def test_word_cap_truncates_on_word_boundaries_and_keeps_layout() -> None:
    # Words are whitespace tokens, as FrozenLLMAnswerer counts them ("-" is one).
    text, _, _ = finalize(_answer("one two\nthree four\nfive"), set(), max_words=3)
    assert text == "one two\nthree"
    text, _, _ = finalize(_answer("- one\n- two"), set(), max_words=3)
    assert text == "- one\n-"
    text, _, _ = finalize(_answer("  a b  "), set(), max_words=5)
    assert text == "a b"
    text, _, _ = finalize(_answer("a b c"), set(), max_words=3)
    assert text == "a b c"


def test_hedge_list_parity_with_the_paper_metric() -> None:
    """pinq_service may not import pi_eval; this test may. The phrase list is a copy and must
    stay one."""
    from pi_eval.metrics import quality

    assert citations._HEDGE.pattern == quality._HEDGE.pattern
    assert citations._HEDGE.flags == quality._HEDGE.flags
    assert re.compile(r"\b(?:" + "|".join(citations.HEDGE_PATTERNS) + r")\b").pattern == (
        quality._HEDGE.pattern
    )


@pytest.mark.parametrize(
    "text",
    [
        "Paris; the evidence does not specify the year.",
        "It cannot be determined from the evidence.",
        "No information about the founder.",
        "",
        "   ",
        "Not Guilty",
        "The No. 1 Ladies' Detective Agency",
        "Insufficient evidence to say.",
    ],
)
def test_is_hedged_agrees_with_the_paper_metric(text: str) -> None:
    from pi_eval.metrics.quality import is_hedged as paper_is_hedged

    assert is_hedged(text) == paper_is_hedged(text)


def test_word_cap_does_not_count_citation_markers() -> None:
    text, _, _ = finalize(_answer("a [E1] b [E2][E3] c d"), set(), max_words=3)
    assert text == "a [E1] b [E2][E3] c"
    assert citations.cap_words("x [E1], y.", 1) == "x [E1],"
    assert citations.count_words("a [E1] b [E2][E3] c") == 3


@pytest.mark.parametrize(
    "text",
    [
        "The evidence does not settle the question; the founding date is missing.",
        "Unknown: the evidence lacks the founder's name.",
        "There is not enough evidence to say.",
        "The year cannot be determined from the evidence.",
        "The founder is not stated in the evidence.",
        "The evidence does not contain the founding year.",
        "It names the city, but what is missing is the year.",
    ],
)
def test_service_hedges_cover_the_citing_prompt_wording(text: str) -> None:
    assert citations.is_hedged_service(text)


def test_service_hedges_extend_the_paper_list_without_changing_it() -> None:
    assert citations.is_hedged_service("It cannot be determined from the evidence.")
    assert not citations.is_hedged_service("Paris is the capital of France.")
    assert not citations.is_hedged_service("")
    assert set(citations.SERVICE_HEDGE_PATTERNS).isdisjoint(citations.HEDGE_PATTERNS)


@pytest.mark.parametrize(
    "text",
    [
        "Patients with the mutation lack the enzyme lactase [E2].",
        "The missing piece is the 1998 merger; Tesla is missing from the list [E1].",
        "Doctors cannot tell the twins apart without DNA tests [E1].",
        "The fuel tank is missing a cap, which caused the leak [E3].",
        "Elon Musk is CEO [E1].",
    ],
)
def test_factual_sentences_are_not_service_hedges(text: str) -> None:
    assert not citations.is_hedged_service(text)


def test_every_service_hedge_names_the_evidence_or_the_information() -> None:
    for pattern in citations.SERVICE_HEDGE_PATTERNS:
        assert "evidence" in pattern or "information" in pattern, pattern


# ----------------------------------------------------------------- meta openings


@pytest.mark.parametrize(
    "text",
    [
        "The evidence does not settle whether llamas can give birth twice.",
        "The evidence shows that X [E1].",
        "  The provided evidence indicates no [E2].",
        "Based on the evidence, yes [E1].",
        "According to the evidence, the answer is no.",
        "According to the sources, it opened in 1932.",
        "From the evidence provided, X.",
        "Given the evidence, no.",
        "The retrieved documents say X [E1].",
        "**The evidence** shows X.",
        "THE EVIDENCE: X.",
        "Per the sources above, X.",
        "Based on the documents provided, no.",
        "From the provided passages, X.",
    ],
)
def test_meta_openings_are_detected(text: str) -> None:
    from pinq_service.citations import opens_with_meta

    assert opens_with_meta(text)


@pytest.mark.parametrize(
    "text",
    [
        "Yes. The evidence [E1] shows X.",
        "No. Allen founded it [E1].",
        "Evidence-based medicine began in 1992 [E1].",
        "The Eiffel Tower opened in 1889 [E2].",
        "The sources of the Nile are in Uganda [E1].",  # "sources" is content here
        "Paul Allen [E1].",
        "From documents found in the tomb, scholars date it to 1320 BC [E1].",
        "From the documents found in the tomb, it dates to 1320 BC [E1].",
        "Given the information age, yes.",
        "Based on documents from 1920, no [E2].",
        "",
        "   ",
    ],
)
def test_direct_answers_are_not_meta_openings(text: str) -> None:
    from pinq_service.citations import opens_with_meta

    assert not opens_with_meta(text)


@pytest.mark.parametrize(
    ("text", "raw", "unhedged"),
    [
        ("The evidence shows Allen founded it [E1].", True, True),
        ("The evidence does not settle it: the founding year is missing.", True, False),
        ("No. Allen founded it [E1].", False, False),
        ("", False, False),
    ],
)
def test_a_meta_opening_that_hedges_is_not_counted_as_unhedged(
    text: str, raw: bool, unhedged: bool
) -> None:
    """The prompt allows exactly one opening about the evidence: the hedge. The measure is a
    meta opening that is NOT a hedge; the raw count stays available under its own name."""
    from pinq_service.citations import meta_opening_unhedged, opens_with_meta

    assert opens_with_meta(text) is raw
    assert meta_opening_unhedged(text) is unhedged


def test_the_unsupported_mark_is_not_a_word() -> None:
    """The attributed answerer's disclosure mark counts like an [E#] marker: never a word,
    so a frozen answer at its cap keeps every word when a claim is marked."""
    assert count_words("He died in Paris [unsupported].") == 4
    assert cap_words("He died in Paris [unsupported].", 4) == "He died in Paris [unsupported]."
