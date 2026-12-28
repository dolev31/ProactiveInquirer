"""pinq_service.markers: the one module that knows what a citation marker looks like."""

from __future__ import annotations

import re

import pytest

from pinq_service import markers
from pinq_service.answerer import _unlabel


def test_the_fold_keeps_length_so_spans_map_back() -> None:
    text = "［Ｅ２］ 10² ﬁ​【E1】 \U0001d404"
    folded = markers.fold(text)
    assert len(folded) == len(text)
    assert folded.startswith("[E2] 102") and "​" not in folded


def test_every_opener_has_a_closer_and_none_folds_to_ascii() -> None:
    assert len(markers.OPENERS) == len(markers.CLOSERS) == len(markers.PAIRS)
    for o, c in markers.PAIRS[1:]:
        assert markers.fold(o) == o and markers.fold(c) == c  # NFKC leaves them as they are


@pytest.mark.parametrize(("o", "c"), markers.PAIRS)
def test_every_pair_is_read_stripped_and_neutralised_on_input(o: str, c: str) -> None:
    marker = f"{o}E2{c}"
    assert markers.used(f"x {marker}.") == ["E2"]
    assert markers.normalize(f"x {marker}.", {"E2"}) == "x [E2]."
    assert markers.strip(f"x {marker}.") == "x."
    # The evidence side: the same bracket cannot pose as a label in the prompt. (It used to
    # be removed; now the label itself is made unreadable, `E#2`, so the property that
    # matters is that the REPLY parser reads nothing in it, whatever the bracket.)
    neutral = _unlabel(f"x {marker} y")
    assert not re.search(r"\[\s*E\s*\d", markers.fold(neutral))
    assert markers.used(neutral) == [] and markers.junk(neutral) == 0
    assert "E#2" in neutral


def test_junk_is_counted_in_any_bracket_and_groups_are_not() -> None:
    assert markers.junk("a [E1 see note] b 【E2 ibid】 c [E3] d 【E4】") == 2
    assert markers.junk("no markers") == 0


def test_the_normalized_form_is_ascii_only() -> None:
    assert markers.MARKER.fullmatch("[E12]")
    assert not markers.MARKER.search("【E12】")


# ----------------------------------------------------------------- angles, nesting


@pytest.mark.parametrize(
    "text",
    [
        "Basis ⟨e1, e2⟩ spans the plane [E1].",  # a basis in maths notation
        "The state ⟨E1⟩ is the ground state [E1].",
        "Pairs ⟪E2⟫ and 〈E3〉 [E1].",
        "Ranges ⦑E2⦒ ⦓E2⦔ ⦕E2⦖ [E1].",
    ],
)
def test_angle_brackets_are_text_not_citation_markers(text: str) -> None:
    """Angle brackets carry inner products, states and tuples in answers about maths and
    physics: in a reply they are content, never markers (gpt-oss writes 【】, not angles)."""
    assert markers.used(text) == ["E1"]
    assert markers.normalize(text, {"E1", "E2", "E3"}) == text
    assert markers.strip(text) == text.replace(" [E1]", "")
    assert markers.junk(text) == 0


@pytest.mark.parametrize("opener", ["⟨", "⟪", "〈", "⦑", "⦓", "⦕"])
def test_angle_openers_are_still_neutralised_in_untrusted_input(opener: str) -> None:
    """Input side: evidence text is not trusted, and an angle-bracketed label is still
    rewritten so it cannot read as a fence label to the model."""
    neutral = _unlabel(f"x {opener}E2 y")
    assert "E#2" in neutral and markers.used(neutral) == []


def test_a_junk_span_never_swallows_a_valid_marker_inside_it() -> None:
    text = "[E1 see [E2] here] tail"
    assert "[E2]" in markers.normalize(text, {"E1", "E2"})
    assert markers.used(text) == ["E2"]


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("See [E1[E99]23].", "See."),
        ("See [E1[E99]2].", "See."),  # E12 is a passage, and not one the reply names
        ("See [E[E99]2].", "See."),
        ("See (E1[E99]2).", "See."),
        ("See [E[E99][E98]77] and [E2].", "See and [E2]."),
        ("See [E1 as [E99] says].", "See."),
        ("See [E1 as [E2] says].", "See [E1 as [E2] says]."),  # a valid one inside is kept
    ],
)
def test_no_marker_is_made_by_removing_another(reply: str, text: str) -> None:
    known = {f"E{i}" for i in range(1, 13)}
    got = markers.normalize(reply, known)
    assert got == text
    assert set(markers.used(got)) <= set(markers.used(reply)) & known
