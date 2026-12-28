"""What goes below a reply that stays as it is (`pinq_seek_client.addition`)."""

from __future__ import annotations

from pinq_seek_client.addition import addition_text, most_decisive
from pinq_seek_client.models import Sentence
from pinq_seek_client.review import Point
from tests.seek_client._dossier import FLOOR, FLOOR_QUOTE, TENANT, TENANT_QUOTE

FEE = "Pay the fee of 45 EUR."
RIVER = "Fluvial Inundation Areas"


def test_a_correction_comes_first_and_then_what_holds() -> None:
    points = [
        Point(TENANT, "Tenants", TENANT_QUOTE, "if"),
        Point(FEE, "Fees", "", "holds"),
        Point(FLOOR, RIVER, FLOOR_QUOTE, "wrong"),
    ]
    assert [p.verdict for p in most_decisive(points)] == ["wrong", "holds", "if"]
    assert addition_text(most_decisive(points)) == (
        "A correction to what I wrote:\n"
        f"- {FLOOR} ({RIVER})\n"
        "\n"
        "What the documents also say for your case:\n"
        f"- {FEE} (Fees)\n"
        f"- {TENANT} (Tenants)"
    )


def test_at_most_three_and_one_rule_once_with_its_quote() -> None:
    said = Point("The floor must be 60 cm above the flood level in your case.", RIVER, "", "holds")
    check = Point(FLOOR, RIVER, FLOOR_QUOTE, "holds")
    others = [Point(f"Send copy {n}-A to office {n}.", "Copies", "", "holds") for n in range(4)]
    chosen = most_decisive([said, check, *others])
    assert [p.text for p in chosen] == [said.text, others[0].text, others[1].text]
    assert chosen[0].quote == FLOOR_QUOTE


def test_a_quote_is_not_taken_from_another_source() -> None:
    said = Point("The floor must be 60 cm above the flood level in your case.", "Fees", "", "holds")
    (only,) = most_decisive([said, Point(FLOOR, RIVER, FLOOR_QUOTE, "holds")])
    assert (only.source, only.quote) == ("Fees", "")


def test_a_reply_from_memory_is_never_called_corrected() -> None:
    """The service judged nothing, so nobody knows whether the reply was wrong."""
    text = addition_text((Point(FLOOR, RIVER, FLOOR_QUOTE, "applies"),), searched=False)
    assert text.startswith("I wrote that without the documents. They say:\n- ")
    assert "correction" not in text


def test_the_pages_words_are_for_the_program_and_not_in_the_text() -> None:
    """A quote behind each point made the addition half as long again, with lists cut in the middle."""
    (p,) = most_decisive([Point(FEE, "Fees", "word " * 200)])
    assert addition_text((p,)).splitlines()[1:] == [f"- {FEE} (Fees)"]
    assert p.quote == "word " * 200


def test_a_source_cannot_open_a_line_of_its_own() -> None:
    text = addition_text((Point("Pay.\n\n# Heading", "Fees\n- x", "a\nb"),))
    assert text.splitlines()[1:] == ["- Pay. # Heading (Fees - x)"]


def test_the_drafters_sentences_stand_with_their_source_and_a_point_without_one_stays_as_it_is() -> (
    None
):
    points = (
        Point(FLOOR, RIVER, FLOOR_QUOTE, "wrong"),
        Point(FEE, "Fees", "", "holds"),
        Point(TENANT, "Tenants", TENANT_QUOTE, "if"),
    )
    german = "Was die Unterlagen auch sagen:"
    sentences = (
        Sentence(1, "Eine Berichtigung:", "Legen Sie den Boden 60 cm über den Hochwasserstand."),
        Sentence(3, german, "Als Mieter brauchen Sie die Zustimmung\nder Eigentümerin."),
    )
    assert addition_text(points, sentences=sentences) == (
        "Eine Berichtigung:\n"
        f"- Legen Sie den Boden 60 cm über den Hochwasserstand. ({RIVER})\n"
        "\n"
        f"{german}\n"
        f"- {FEE} (Fees)\n"
        "- Als Mieter brauchen Sie die Zustimmung der Eigentümerin. (Tenants)"
    )
