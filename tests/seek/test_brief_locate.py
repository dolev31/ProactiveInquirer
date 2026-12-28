"""Locating a model's quote in the item's RAW text: word boundaries, the source
sentence shown instead of the model's words, offsets exact through NFKC expansions."""

from __future__ import annotations

import random
import sys
import unicodedata

import pytest

from pinq_service import brief
from pinq_service.attribution import QUOTE_MIN_CHARS, fold_quote
from pinq_service.brief import Located, locate_in_source
from pinq_service.prompt_safety import compat_char


def _ok(quote: str, raw: str, title: str = "T") -> Located:
    got = locate_in_source(quote, raw, title)
    assert isinstance(got, Located), got
    return got


def test_a_quote_inside_a_longer_word_is_not_in_the_text() -> None:
    got = locate_in_source("son of John Smith", "He was the grandson of John Smith.", "T")
    assert got == "not in the item's text"
    assert got == brief.R_ABSENT
    # ... and the same words at a word boundary are found
    assert isinstance(
        locate_in_source("son of John Smith", "He was a son of John Smith.", "T"), Located
    )


def test_the_negation_sentence_is_shown_whole() -> None:
    raw = "X was not born in 1932. He lived in Rome."
    got = _ok("born in 1932", raw)
    assert got.shown == "X was not born in 1932."
    assert raw[got.start : got.end] == "born in 1932"


def test_case_whitespace_and_curly_quotes_match() -> None:
    raw = "Intro. The  BRIDGE\n opened in\t1932 and he said “hello there” to all."
    got = _ok("the bridge opened in 1932", raw)
    assert raw[got.start : got.end] == "The  BRIDGE\n opened in\t1932"
    got = _ok('said "hello there" to all', raw)
    assert raw[got.start : got.end].startswith("said “hello")
    # a trailing period and surrounding quote marks of the quote are not part of the match
    assert raw[_ok('"The bridge opened in 1932."', raw).start :].startswith("The")


def test_ligature_offsets_map_to_the_raw_character() -> None:
    raw = "The ﬁnal ﬁlm was made."
    got = _ok("the final film was made", raw)
    assert "ﬁ" in raw[got.start : got.end]
    assert raw[got.start : got.end] == "The ﬁnal ﬁlm was made"
    assert fold_quote(raw[got.start : got.end]) == "the final film was made"


def test_superscript_expansion_maps_exactly() -> None:
    # a superscript keeps its meaning ("x^2"); it is not flattened to "x2"
    raw = "The area is x² plus y in all cases."
    got = _ok("area is x^2 plus y", raw)
    assert raw[got.start : got.end] == "area is x² plus y"
    assert locate_in_source("area is x2 plus y", raw, "T") == brief.R_ABSENT


def test_a_match_that_ends_inside_an_expansion_is_could_not_locate() -> None:
    # U+2474 folds to "(1)": a quote ending at its "(" cuts the one raw character in two
    raw = "please see this item \u2474 here today"
    assert locate_in_source("please see this item (", raw, "T") == brief.R_UNLOCATED
    got = _ok("please see this item (1) here", raw)
    assert raw[got.start : got.end] == "please see this item \u2474 here"


def test_decomposed_accents_verify_against_the_composed_quote() -> None:
    raw = "the cafe\u0301 is open now"  # NFD: it normalises per combining sequence
    got = _ok("the caf\u00e9 is open", raw)
    assert raw[got.start : got.end] == "the cafe\u0301 is open"


def test_format_characters_in_the_raw_text_are_skipped() -> None:
    raw = "He was born in 19\u200b32 in Rome."
    got = _ok("born in 1932", raw)
    assert raw[got.start : got.end] == "born in 19\u200b32"


def test_title_only_too_short_and_too_long_are_rejected_with_their_reasons() -> None:
    assert locate_in_source(
        "Tangled Destinies", "A film from 1932 by Strayer.", "Tangled Destinies"
    ) == (brief.R_TITLE_ONLY)
    assert locate_in_source("a" * (QUOTE_MIN_CHARS - 1), "a" * 50, "T") == brief.R_TOO_SHORT
    assert locate_in_source("", "x", "T") == brief.R_TOO_SHORT
    assert locate_in_source('"..."', "x", "T") == brief.R_TOO_SHORT
    long = "word " * 60
    assert len(fold_quote(long).strip()) > brief.BRIEF_QUOTE_MAX_CHARS
    assert locate_in_source(long, long * 2, "T") == brief.R_TOO_LONG
    exact = ("w" * 9 + " ") * 24  # 240 characters with its trailing space
    assert isinstance(locate_in_source(exact, exact + "tail", "T"), Located)
    assert locate_in_source(exact + "wwww", exact + "wwww", "T") == brief.R_TOO_LONG


def test_widening_a_match_in_a_long_sentence_is_capped_and_centred() -> None:
    left = "alpha " * 100
    right = " omega" * 100
    raw = f"{left}born in 1932 in Paris{right}."
    assert len(raw) > 1000
    got = _ok("born in 1932 in Paris", raw)
    assert len(got.shown) <= brief.BRIEF_FINDING_SHOW_CHARS == 400
    # the sentence's start, a gap, then the window around the match
    assert got.shown.startswith("alpha alpha") and got.shown.endswith("…")
    head, window = got.shown.split(" … ", 1)
    assert "born in 1932 in Paris" in window
    before = window.index("born in")
    after = len(window) - (before + len("born in 1932 in Paris"))
    assert abs(before - after) <= 14  # centred, up to the word-boundary trim and the final mark
    assert raw[got.start : got.end] == "born in 1932 in Paris"


def test_widening_near_the_sentence_start_cuts_only_the_right() -> None:
    raw = "Born in 1932 in Paris" + " omega" * 200 + "."
    got = _ok("born in 1932 in paris", raw)
    assert not got.shown.startswith("…") and got.shown.endswith("…")
    assert got.shown.startswith("Born in 1932 in Paris")
    assert len(got.shown) <= 400


def test_the_shown_text_is_the_source_not_the_quote() -> None:
    raw = "Tangled Destinies is a 1932 American film directed by Frank R. Strayer. It was lost."
    got = _ok("a 1932 american film", raw)
    assert got.shown == "Tangled Destinies is a 1932 American film directed by Frank R. Strayer."


def test_a_match_spanning_two_sentences_shows_both() -> None:
    raw = "One. Alpha ends here. Beta starts there. Last."
    got = _ok("ends here. beta starts", raw)
    assert got.shown == "Alpha ends here. Beta starts there."


@pytest.mark.parametrize("raw", ["", "   ", "short"])
def test_empty_text_has_nothing_to_locate(raw: str) -> None:
    assert locate_in_source("born in 1932 in Paris", raw, "T") == brief.R_ABSENT


# ----------------------------------------------------------------------------- revision 3


@pytest.mark.parametrize(
    ("raw", "quote"),
    [
        (
            "It is not true, as claimed by Jones et al. that the drug cures cancer.",
            "that the drug cures cancer",
        ),
        (
            "He was never, according to a report by Acme Inc. a member of the Communist Party.",
            "a member of the Communist Party",
        ),
        (
            "No evidence, despite claims in vol. 3 of the series, shows he was born in 1932.",
            "3 of the series, shows he was born in 1932",
        ),
        (
            "He did not, contrary to approx. two dozen reports, die in Paris in 1950.",
            "two dozen reports, die in Paris in 1950",
        ),
    ],
)
def test_r1_a_widened_sentence_never_drops_a_preceding_negation(raw: str, quote: str) -> None:
    got = _ok(quote, raw)
    assert got.shown == raw  # the whole sentence: "not", "never", "No evidence", "did not"


def test_r1_a_real_sentence_break_still_breaks() -> None:
    raw = "He was born in Rome. Later he moved to Paris in 1950. He died there."
    assert _ok("moved to Paris in 1950", raw).shown == "Later he moved to Paris in 1950."


def test_r1_a_long_sentence_keeps_its_real_start_and_marks_the_gap() -> None:
    raw = "Alpha et al. " + "word " * 120 + "that the drug cures cancer."
    got = _ok("that the drug cures cancer", raw)
    assert got.shown.startswith("Alpha et al. word") and " … " in got.shown
    assert len(got.shown) <= 400


def test_r1_widening_invariants_hold_on_random_text() -> None:
    import random

    rng = random.Random(1)
    words = [
        "alpha",
        "b.",
        "Mr.",
        "x",
        "1932.",
        "no",
        "not",
        "Paris",
        "—",
        "end.",
        "Yes!",
        "et",
        "al.",
        "vol.",
        "3",
    ]
    for _ in range(3000):
        raw = " ".join(rng.choice(words) for _ in range(rng.randint(1, 300)))
        idx = [i for i, c in enumerate(raw) if not c.isspace()]
        a = rng.choice(idx)
        b = rng.choice([i for i in idx if a <= i < a + 200]) + 1
        shown = brief._widen(raw, a, b)
        assert shown is not None and len(shown) <= 400
        assert raw[a:b].strip("… ") in shown.replace("…", "") or raw[a:b] in shown


@pytest.mark.parametrize(
    ("raw", "quote", "span"),
    [
        (
            "The farm has an area of 10² square metres in total.",
            "an area of 10^2 square metres",
            "an area of 10² square metres",
        ),
        (
            "The farm has an area of 10² square metres in total.",
            "an area of 10² square metres",
            "an area of 10² square metres",
        ),
        (
            "The charge is 1.6×10⁻¹⁹ coulombs.",
            "The charge is 1.6×10^-19 coulombs",
            "The charge is 1.6×10⁻¹⁹ coulombs",
        ),
        (
            "He was born in 1932¹ in Lyon.",
            "He was born in 1932^1 in Lyon",
            "He was born in 1932¹ in Lyon",
        ),
        ("The molecule H₂O is water.", "The molecule H_2O is water", "The molecule H₂O is water"),
        (
            "Today it weighs ½ pound only.",
            "Today it weighs 1/2 pound only",
            "Today it weighs ½ pound only",
        ),
    ],
)
def test_r2_numbers_are_mapped_not_flattened(raw: str, quote: str, span: str) -> None:
    got = _ok(quote, raw)
    assert raw[got.start : got.end] == span


def test_r2_the_flattened_digits_do_not_match() -> None:
    raw = "The farm has an area of 10² square metres in total."
    assert locate_in_source("an area of 102 square metres", raw, "T") == brief.R_ABSENT
    assert brief.compat_map("10² 10⁻¹⁹ 1932¹ H₂O ½") == "10^2 10^-19 1932^1 H_2O 1/2"
    assert brief.compat_map("plain text, 12 and é") == "plain text, 12 and é"


def test_r2_the_shadow_agrees_with_the_fold_of_the_whole_text() -> None:
    from pinq_service.brief import _shadow, bfold

    for raw in ["Area 10² and 1.6×10⁻¹⁹ C, H₂O, ½ cup, ﬁne  text", "Plain text.", "x² y³"]:
        assert _shadow(raw)[0] == bfold(raw)


def test_r2_the_prompt_rendering_uses_the_mapped_form_for_brief_only() -> None:
    from pinq.types import EvidenceUnit
    from pinq_service.answerer import render_items

    u = EvidenceUnit.make(corpus_id="s/x", doc_id="d", span="0:1", title="H₂O", text="area 10² m")
    plain = render_items(["E1"], [u], "N", 100)
    mapped = render_items(["E1"], [u], "N", 100, compat=True)
    assert "10^2 m" in mapped and "H_2O" in mapped
    assert "10² m" not in mapped.replace("10^2", "")  # the superscript is gone
    assert "10 m" not in plain and "102 m" in plain  # the citing form is unchanged (golden)


@pytest.mark.parametrize(
    ("raw", "quote", "inside", "cut"),
    [
        (
            "The town's population was 1,200 in 2010.",
            "the town's population was 1,200",
            "200",
            "the town's population was 1",
        ),
        (
            "The bridge cost 12.5 million dollars to build.",
            "the bridge cost 12.5 million dollars",
            "12",
            "the bridge cost 12",
        ),
        (
            "The film was directed by John Smith-Jones in 1950.",
            "the film was directed by John Smith-Jones",
            "John Smith",
            "the film was directed by John Smith",
        ),
    ],
)
def test_r3_a_token_continued_by_a_separator_is_not_a_match(
    raw: str, quote: str, inside: str, cut: str
) -> None:
    assert isinstance(locate_in_source(quote, raw, "T"), Located)
    assert locate_in_source(cut, raw, "T") == brief.R_ABSENT
    assert brief._find(inside.lower(), raw.lower()) == -1
    # the same token at a real boundary, or before a sentence end, is found
    assert brief._find(inside.lower(), f"x {inside.lower()} y") >= 0
    assert brief._find(inside.lower(), f"x {inside.lower()}. y") >= 0
    assert brief._find(inside.lower(), f"x {inside.lower()}, y") >= 0


def test_r3_a_hyphen_between_alphanumerics_continues_the_token() -> None:
    assert brief._find("1945", "from 1932-1945 in office") == -1
    assert brief._find("1932", "from 1932-1945 in office") == -1
    assert brief._find("1932", "in 1932, he") >= 0


def test_r13_a_quote_in_the_composed_form_verifies_against_a_decomposed_source() -> None:
    raw = "It was directed by Jose\u0301 Ferrer in 1950."
    got = _ok("directed by Jos\u00e9 Ferrer in 1950", raw)
    assert raw[got.start : got.end] == "directed by Jose\u0301 Ferrer in 1950"
    assert got.shown == raw


# ----------------------------------------------------------------------------- revision 4


def test_r17_an_em_dash_ends_the_token() -> None:
    raw = "He was born in Lyon—then a small town—in 1932."
    got = _ok("He was born in Lyon", raw)
    assert raw[got.start : got.end] == "He was born in Lyon"
    assert brief._find("lyon", "born in lyon-then") == -1  # a hyphen still continues


def test_r19_caret_slash_colon_between_digits_continue_a_token() -> None:
    for hay, needle in (
        ("10^2", "10"),
        ("12/05/1990", "12"),
        ("3:45", "3"),
        ("1/2", "2"),
        ("1,200", "200"),
    ):
        assert brief._find(needle, f"x {hay} y") == -1, hay
    assert brief._find("10", "x 10 y") >= 0 and brief._find("3", "at 3: he left") >= 0


def test_r20_a_long_sentence_keeps_its_start_a_gap_and_the_match_window() -> None:
    pad = "the committee, which met in Geneva and in Rome over several sessions in the spring and the autumn of that year, and which heard testimony from many witnesses, "
    raw = "It is not true, as " + pad * 3 + "that the drug cures cancer."
    assert len(raw) > 400
    got = _ok("that the drug cures cancer", raw)
    assert len(got.shown) <= 400
    assert got.shown.startswith("It is not true, as the committee")
    assert " … " in got.shown
    head, window = got.shown.split(" … ", 1)
    assert len(head) <= 160 and raw.startswith(head)
    assert "that the drug cures cancer" in window
    assert raw[got.start : got.end] == "that the drug cures cancer"


def test_r20_a_far_left_negation_is_always_shown_even_for_longer_sentences() -> None:
    pad = "the committee, which met in Geneva and in Rome over several sessions, "
    for n in (3, 6, 12):
        raw = "It is not true, as " + pad * n + "that the drug cures cancer."
        got = _ok("that the drug cures cancer", raw)
        assert got.shown.startswith("It is not true") and len(got.shown) <= 400


def test_r20_widening_fuzz_start_span_and_cap() -> None:
    import random

    rng = random.Random(7)
    words = ["alpha", "beta,", "not", "Paris", "no", "—", "x", "the", "committee", "of", "1932"]
    for _ in range(3000):
        raw = " ".join(rng.choice(words) for _ in range(rng.randint(5, 400))) + "."
        raw = "It is not true, as " + raw
        idx = [i for i, c in enumerate(raw) if not c.isspace()]
        a = rng.choice(idx)
        b = rng.choice([i for i in idx if a <= i < a + 200]) + 1
        shown = brief._widen(raw, a, b)
        assert shown is not None and len(shown) <= 400
        assert raw[a:b] in shown
        assert shown.startswith("It is not true, as"), shown[:40]


# --- the fold with its offsets, and what it costs


def _shadow_by_character(raw: str) -> tuple[str, list[int], list[int]]:
    """The definition: every combining sequence by itself."""
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    kind, last = "", ""
    for a, b in brief._clusters(raw):
        mapped = []
        for c in raw[a:b]:
            piece, kind = compat_char(c, kind, last)
            mapped.append(piece)
            last = piece or last
        piece = unicodedata.normalize("NFKC", "".join(mapped))
        piece = "".join(ch for ch in piece if unicodedata.category(ch) != "Cf")
        for ch in piece.translate(brief._DASH_KEEP).casefold().translate(brief._ASCII):
            if ch.isspace():
                if out and out[-1] != " ":
                    out.append(" ")
                    starts.append(a)
                    ends.append(b)
            else:
                out.append(ch)
                starts.append(a)
                ends.append(b)
    return "".join(out), starts, ends


def _same_shadow(raw: str) -> bool:
    text, starts, ends = brief._shadow(raw)
    return (text, list(starts), list(ends)) == _shadow_by_character(raw)


def test_a_passage_is_folded_without_a_call_for_each_ordinary_character(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It was half of the service's processor time: a quote was looked for with one Python call for
    each character of its passage, for every part of the quote again."""
    seen: list[str] = []

    def counted(c: str, kind: str, last: str) -> tuple[str, str]:
        seen.append(c)
        return compat_char(c, kind, last)

    monkeypatch.setattr(brief, "compat_char", counted)
    raw = "The fee is “£45” – it’s due by 1 May.\n\nBring 10² copies. " * 60
    brief._shadow(raw)
    assert len(seen) < len(raw) / 10


@pytest.mark.parametrize("around", ["{}", "a{}b", "1{}2", " {} ", "{}\u0301", "²{}½", "–{}\n"])
def test_the_fold_with_offsets_of_every_character_is_the_definitions(around: str) -> None:
    many = (*range(0x4E10, 0x9FF0), *range(0xAC10, 0xD7A3), *range(0x20000, 0x32000))  # all alike
    every = set(range(sys.maxunicode + 1)) - set(many)
    known = [c for c in map(chr, sorted(every)) if unicodedata.category(c) not in ("Cn", "Co")]
    several = "\n".join(around.replace("{}", c) for c in known)
    for at in range(
        0, len(several), 40_000
    ):  # together: the state must not leak from one to the next
        assert _same_shadow(several[at : at + 40_000])


def test_the_fold_with_offsets_of_mixed_text_is_the_definitions() -> None:
    kinds = [
        "abc XYZ 019", "  \t\n\r\u00a0\u2003", "’“”‘′″`", "–—―−-‐‑", "²³⁻¹₂½⅓", "\u0301\u0327\u20dd",
        "éüßİıſﬁ", "אבהַּ", "中文字", "각ㅏㅂ", "\u200b\u200d\ufeff\u00ad", "\ud800", "\U0001f600\U0001d7d8", "()[]{}<>.,;:/",
    ]  # fmt: skip
    pick = random.Random(7)
    for _ in range(4000):
        some = pick.sample(kinds, pick.randint(1, 5))
        assert _same_shadow("".join(pick.choice(pick.choice(some)) for _ in range(pick.randint(0, 60))))  # fmt: skip
