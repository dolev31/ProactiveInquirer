"""A point of mode "ask" in the page's own words, and in the person's (pinq_service/page_words.py): code copies, no model
writes. The sentence and its quote stay beside them as they are."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.seek.test_dossier_ask import CREW, FEE, HAVE, PAY, left_out, run, says
from tests.seek.test_dossier_check import run as checked
from tests.seek.test_dossier_check import verdict
from tests.seek.test_dossier_run import CONTEXT, NEED

from pinq_service.models import LeftOutPointOut
from pinq_service.page_words import GAP, WHOLE, copied, shown, wrote

TITLE = "war-pension.html: Overview › Appeals"
RULE = "You can appeal if you disagree with the decision."


def test_a_piece_is_shown_whole_without_the_headings_that_it_opens_with() -> None:
    body = f"{RULE} You must do this within one year. - a letter - form WPA-1"
    for heads in ("Overview Appeals ", "Overview › Appeals ", "Appeals ", ""):
        assert shown(TITLE, heads + body, [RULE]) == body
    assert shown("Appeals", f"Appeals {body}", [RULE]) == body


@pytest.mark.parametrize(
    "text", ["Overview Appeals", "Overview Appeals See WPA-1.", "Appealsofficers decide on them."]
)
def test_a_heading_stays_when_little_or_nothing_stands_below_it(text: str) -> None:
    assert shown(TITLE, text, []) == text


def sentences(n: int, *, chars: int = 100) -> list[str]:
    return [f"Rule {i} " + "x" * (chars - len(f"Rule {i} ") - 1) + "." for i in range(n)]


def test_a_piece_up_to_1500_characters_has_no_gap() -> None:
    text = " ".join(sentences(14))
    assert len(text) < WHOLE == 1500 and shown("T", text, [sentences(14)[3]]) == text


@pytest.mark.parametrize("at", [0, 7, 20, 39])
def test_a_longer_one_is_one_stretch_of_whole_sentences_around_the_quote(at: int) -> None:
    rules = sentences(40)
    words = shown("T", " ".join(rules), [rules[at]])
    inside = words.removeprefix(f"{GAP} ").removesuffix(f" {GAP}")
    kept = [r for r in rules if r in inside]
    first = rules.index(kept[0])
    assert inside == " ".join(kept) and kept == rules[first : first + len(kept)]
    assert rules[at] in kept and WHOLE - 101 < len(inside) <= WHOLE  # as much as fits
    assert words.startswith(GAP) == (first > 0)
    assert words.endswith(GAP) == (rules[-1] not in kept)
    if at == 20:  # what stands before a rule bears on it as much as what follows
        assert 5 <= at - first <= 9


def test_two_quotes_of_one_piece_are_both_in_the_stretch_when_they_fit() -> None:
    rules = sentences(40)
    words = shown("T", " ".join(rules), [rules[12], rules[5]])
    assert rules[5] in words and rules[12] in words and words.count(GAP) == 2
    far = shown("T", " ".join(rules), [rules[30], rules[2]])  # they do not: the first one's
    assert rules[30] in far and rules[2] not in far


def test_a_list_without_full_stops_is_cut_between_its_items() -> None:
    items = [f"- item {i} " + "y" * 80 for i in range(40)]
    words = shown("T", "You need: " + " ".join(items), [items[20]])
    inside = words.removeprefix(f"{GAP} ").removesuffix(f" {GAP}")
    assert items[20] in inside and len(inside) <= WHOLE and inside.startswith("- item ")
    assert inside.split(" ")[-1] == "y" * 80


def test_a_quote_with_a_cut_in_it_is_found_by_its_parts() -> None:
    rules = sentences(40)
    assert rules[25] in shown("T", " ".join(rules), [f"{rules[25][:40]} … {rules[25][-20:]}"])


WORDS = st.text(st.sampled_from("ab. -›:…[]\"'\n") | st.characters(), max_size=60)


@given(WORDS, st.lists(WORDS, max_size=60).map(" ".join), st.lists(WORDS, max_size=3))
def test_whatever_is_quoted_what_is_shown_is_a_copy(title: str, text: str, quotes: list) -> None:
    text = " ".join(text.split())  # as an EvidenceUnit has it
    words = shown(title, text, quotes)
    assert copied(words, text)
    if len(text) <= WHOLE:
        assert words in text and (not text or words)


def test_what_is_no_copy_is_seen() -> None:
    page = "Pay 40 EUR. Do it by May. Bring the form."
    assert copied(page, page) and copied(f"{GAP} Do it by May. {GAP}", page)
    assert not copied("Pay 50 EUR.", page)
    assert not copied(f"Bring the form. {GAP} Pay 40 EUR.", page)  # in another order


# ----------------------------------------------------------------- the person's words

SAID = "Hello. My van is LEASED - for £400 a month (since May)!\nWhat do I pay?"


@pytest.mark.parametrize(
    ("told_by", "found"),
    [
        ("My van is leased", "My van is LEASED"),
        ("“my van is leased, for £400 a month”", "My van is LEASED - for £400 a month"),
        ("400 a month since May", "£400 a month (since May)!"),
        ("since May! What do I pay", "(since May)! What do I pay?"),
        ("my van is hired", ""),
        ("van is lea", ""),
        ("", ""),
        ("...", ""),
    ],
)
def test_the_persons_words_are_copied_from_the_conversation(told_by: str, found: str) -> None:
    assert wrote(told_by, SAID) == found


@given(st.text(max_size=40), st.text(max_size=200))
def test_whatever_the_model_says_they_wrote_only_their_own_words_come_back(
    told_by: str, conversation: str
) -> None:
    assert wrote(told_by, conversation) in " ".join(conversation.split())


# ----------------------------------------------------------------- the points of a request


def told(told_by: str, *rows: tuple[str, str, str], **more: Any) -> Any:
    """A Drafter whose sentences name `told_by` as the person's words."""

    def reply(prompt: str) -> str:
        body = json.loads(says(*rows, **more)(prompt))
        for s in body["sentences"]:
            s["told_by"] = told_by
        return json.dumps(body)

    return reply


def test_a_point_carries_the_pages_words_and_the_persons() -> None:
    mine = NEED.split(".")[0].rstrip("?")
    pay, have = left_out(run(told(mine.upper(), PAY, HAVE))).points
    assert (pay.page_words, have.page_words) == (FEE, CREW)
    assert mine in pay.told_by and pay.told_by in f"{CONTEXT}\n{NEED}"
    assert (pay.text, pay.quote, have.text, have.quote) == (PAY[2], FEE, HAVE[2], CREW)


def test_words_that_the_person_never_wrote_are_not_told_as_theirs() -> None:
    (p,) = left_out(run(told("I am a member of the crew of a ship", HAVE))).points
    assert p.told_by == "" and p.page_words == CREW


def test_two_sentences_on_one_passage_carry_the_same_words() -> None:
    page = "The fee is £85.20. You must pay it before you dig."

    def reply(prompt: str) -> str:
        at = prompt.split("<<<E")[-1].split(" ", 1)[0]
        rows = [
            {"passage": f"E{at}", "kind": "holds", "sentence": s, "quote": s}
            for s in ("The fee is £85.20.", "You must pay it before you dig.")
        ]
        return json.dumps({"language": "English", "sentences": rows})

    from pinq_service.sources.base import ResultItem, ToolResult

    def one(call: Any, t: float) -> ToolResult:
        return ToolResult(call=call, items=(ResultItem(text=page, doc_id="fees", title="Fees"),))

    points = left_out(run(reply, behaviour=one)).points
    assert [p.page_words for p in points] == [page, page]


def test_the_check_takes_a_sentence_and_the_pages_words_stay_the_pages() -> None:
    better = "If the excavator is over 8 t, a banksman must be there."
    r = checked(says(PAY, HAVE), json.dumps({"sentences": [verdict(1, "right"), verdict(2, "correct", better)]}))  # fmt: skip
    points = left_out(r).points
    assert [p.page_words for p in points] == [FEE, CREW]


def test_no_other_mode_has_these_fields() -> None:
    body = {
        "reason": "holds",
        "text": "t",
        "quote": "q",
        "evidence_id": "e",
        "label": "E1",
        "doc_id": "d",
        "title": "T",
    }
    assert LeftOutPointOut(**body).model_dump() == body
    schema = LeftOutPointOut.model_json_schema()
    assert set(schema["properties"]) == set(body)  # a caller of the tool is not charged for them
