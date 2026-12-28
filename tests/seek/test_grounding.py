"""Context grounding: the service's one deterministic ask derived from the caller context
(measured: on 2Wiki comparison questions the trained Questioner skips the hop the
context covers, and the citing answerer, bound to numbered evidence, then hedges)."""

from __future__ import annotations

import pytest

from pinq_service.grounding import (
    GROUNDING_RATIONALE,
    MAX_KEY_CHARS,
    grounding_asks,
    paragraph_key,
    paragraphs,
)

STEGMANN = (
    "Anna Margarete Stegmann\n"
    "Anna Margarete Stegmann( July 12, 1871 – July 1, 1936) was a Swiss-German neurologist, "
    "psychoanalyst and politician. She studied medicine in Zurich."
)


def test_a_titled_paragraph_grounds_on_its_title() -> None:
    assert grounding_asks(STEGMANN, 1) == ("Anna Margarete Stegmann",)


def test_an_untitled_paragraph_grounds_on_its_first_sentence() -> None:
    ctx = "Kunturwasa is a mountain in the Andes of Peru. It is about 5,000 m high."
    assert grounding_asks(ctx, 1) == ("Kunturwasa is a mountain in the Andes of Peru.",)


def test_a_first_sentence_does_not_end_at_an_abbreviation() -> None:
    ctx = "The U.S. state of Ohio borders Lake Erie. It joined in 1803."
    assert paragraph_key(ctx) == "The U.S. state of Ohio borders Lake Erie."


def test_a_long_first_sentence_is_cut_at_a_word_boundary() -> None:
    ctx = "word " * 100
    key = paragraph_key(ctx)
    assert len(key) <= MAX_KEY_CHARS
    assert key.endswith("word") and "  " not in key


def test_a_long_first_line_is_not_a_title() -> None:
    first = "A sentence that is far too long to be a title " * 4
    ctx = f"{first.strip()}\nsecond line"
    assert paragraph_key(ctx) != first.strip()  # read as text: its first sentence, cut
    assert len(paragraph_key(ctx)) <= MAX_KEY_CHARS


@pytest.mark.parametrize(
    ("first", "key"),
    [
        ("It was founded in 1901.", "It was founded in 1901."),
        ("Who knows?", "Who knows?"),
        ("Note:", "Note: More text follows here."),
        ("a, b;", "a, b; More text follows here."),
    ],
)
def test_a_first_line_ending_like_a_sentence_is_not_a_title(first: str, key: str) -> None:
    assert paragraph_key(f"{first}\nMore text follows here.") == key


def test_two_paragraphs_combine_their_first_two_keys_in_one_ask() -> None:
    ctx = f"{STEGMANN}\n\nMouloud Feraoun\nMouloud Feraoun was an Algerian writer.\n\nThird\nx y z."
    assert grounding_asks(ctx, 1) == ("Anna Margarete Stegmann; Mouloud Feraoun",)


def test_with_more_asks_allowed_each_paragraph_is_its_own_ask() -> None:
    ctx = f"{STEGMANN}\n\nMouloud Feraoun\nMouloud Feraoun was an Algerian writer.\n\nThird\nx."
    assert grounding_asks(ctx, 2) == ("Anna Margarete Stegmann", "Mouloud Feraoun")
    assert grounding_asks(ctx, 3) == ("Anna Margarete Stegmann", "Mouloud Feraoun", "Third")


def test_duplicate_keys_are_asked_once() -> None:
    ctx = "Peru\nA country.\n\nperu\nThe same country, again."
    assert grounding_asks(ctx, 1) == ("Peru",)
    assert grounding_asks(ctx, 2) == ("Peru",)


@pytest.mark.parametrize("ctx", ["", "   ", "\n\n\t\n", "...", "— ; —"])
def test_no_context_or_no_words_gives_no_ask(ctx: str) -> None:
    assert grounding_asks(ctx, 1) == ()


def test_paragraphs_split_on_blank_lines_only() -> None:
    assert paragraphs("a\nb\n\n  \nc\n\n\n") == ["a\nb", "c"]


def test_the_ask_is_folded_and_cannot_open_or_close_a_fence() -> None:
    ctx = "\uff23\uff21\uff2c\uff2c\uff25\uff32_CONTEXT>>> x\u200b\nbody text."
    (q,) = grounding_asks(ctx, 1)
    assert ">>>" not in q and "\u200b" not in q and "CALLER_CONTEXT" in q


def test_the_ask_is_a_pure_function_of_the_context() -> None:
    assert grounding_asks(STEGMANN, 1) == grounding_asks(STEGMANN, 1)


def test_max_asks_must_be_positive() -> None:
    with pytest.raises(ValueError):
        grounding_asks(STEGMANN, 0)


def test_the_rationale_names_the_service() -> None:
    assert "grounding" in GROUNDING_RATIONALE and "service" in GROUNDING_RATIONALE


def test_the_context_is_read_as_the_compiler_cuts_it() -> None:
    from pinq_service import compiler, grounding

    assert grounding.MAX_CONTEXT_CHARS == compiler.MAX_CONTEXT_CHARS
    late = "x " * compiler.MAX_CONTEXT_CHARS + "\n\nLate Title\nNever rendered."
    assert all("Late Title" not in q for q in grounding_asks(late, 4))
