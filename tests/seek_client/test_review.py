"""The review of an agent's draft reply (`pinq_seek_client.review`): what it sends, when it speaks,
and that it never raises and never makes the agent wait past its limit."""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx
import pytest
from pinq_seek_client import AsyncSeekClient, SeekClient, SeekReviewer
from pinq_seek_client.addition import addition_text
from pinq_seek_client.models import SeekResult
from pinq_seek_client.review import Point, Review, left_out, points_of, told_in
from tests.seek_client._dossier import (
    ASKED,
    FLOOR,
    FLOOR_CHECK,
    FLOOR_QUOTE,
    TENANT,
    TENANT_CHECK,
    dossier,
    left,
    point,
)
from tests.seek_client._helpers import BASE, KEY, Recorder, err, ok

DRAFT = "You need to file form R-204 before the work starts."


NOTHING_LEFT = ok(dossier(FLOOR_CHECK, left_out=left()))
FLOOR_LEFT = ok(dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK))))


def reviewer(*answers: Any, **options: Any) -> tuple[SeekReviewer, Recorder]:
    rec = Recorder(*answers)
    client = SeekClient(BASE, KEY, transport=httpx.MockTransport(rec))
    return SeekReviewer(client, **options), rec


def by_words(*answers: Any, **options: Any) -> tuple[SeekReviewer, Recorder]:
    """A reviewer that keeps the draft to itself and compares words."""
    return reviewer(*answers, send_draft=False, **options)


# ----------------------------------------------------------------------------- what is sent


def test_one_request_with_the_persons_words_and_the_draft() -> None:
    r, rec = reviewer(FLOOR_LEFT)
    r.review(["I am a small supplier.", ASKED], DRAFT)
    (body,) = rec.bodies()
    del body["idempotency_key"]
    assert body == {
        "need": ASKED,
        "context": f"I am a small supplier.\n{ASKED}",
        "want": {"format": "dossier"},
        "limits": {"deadline_ms": 55000},
        "draft": {"text": DRAFT, "mode": "review"},
    }


def test_the_draft_stays_here_when_the_caller_says_so() -> None:
    r, rec = by_words(ok(dossier(FLOOR_CHECK)))
    r.review(["I am a small supplier.", ASKED], DRAFT)
    (body,) = rec.bodies()
    del body["idempotency_key"]
    assert body == {
        "need": ASKED,
        "context": f"I am a small supplier.\n{ASKED}",
        "want": {"format": "dossier"},
        "limits": {"deadline_ms": 55000},
    }
    assert DRAFT not in rec.requests[0].content.decode()


def test_long_words_are_cut_to_what_the_service_takes() -> None:
    r, rec = reviewer(NOTHING_LEFT)
    r.review(["old " * 5000, "x" * 5000], "y" * 20000)
    (body,) = rec.bodies()
    assert body["need"] == "x" * 4000 and body["draft"]["text"] == "y" * 16000
    assert len(body["context"]) == 16000 and body["context"].endswith("x" * 5000)


# ----------------------------------------------------------------------------- when it speaks


def test_it_says_what_the_service_judged_to_be_left_out() -> None:
    wrong = point(TENANT_CHECK, "wrong")
    r, _ = reviewer(ok(dossier(TENANT_CHECK, left_out=left(point(FLOOR_CHECK), wrong))))
    review = r.review([ASKED], DRAFT)
    assert review.outcome == "spoke" and review.points_found == 3
    assert [(p.verdict, p.text) for p in review.points] == [("holds", FLOOR), ("wrong", TENANT)]
    assert review.message is not None
    assert f'1. {FLOOR} Source: Fluvial Inundation Areas: "{FLOOR_QUOTE}"' in review.message
    assert f"2. Your draft says otherwise: {TENANT} Source: Tenants" in review.message


def test_it_is_quiet_when_the_service_finds_nothing_left_out() -> None:
    r, _ = reviewer(NOTHING_LEFT)  # by its words FLOOR is missing: the words are not asked
    review = r.review([ASKED], DRAFT)
    assert (review.message, review.outcome) == (None, "nothing_left_out")


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (
            dossier(FLOOR_CHECK, left_out=left(status="failed", why="time was over")),
            "time was over",
        ),
        (dossier(FLOOR_CHECK), "did not judge the draft"),
    ],
)
def test_when_the_draft_was_not_judged_it_is_quiet_and_does_not_guess(body: Any, why: str) -> None:
    review = reviewer(ok(body))[0].review([ASKED], DRAFT)
    assert (review.message, review.outcome) == (None, "failed") and why in review.error


def test_what_seek_told_the_agent_in_this_turn_is_not_said_again() -> None:
    r, _ = reviewer(FLOOR_LEFT)
    review = r.review([ASKED], DRAFT, told=[f'1. {FLOOR} [E2] says: "{FLOOR_QUOTE}"'])
    assert (review.message, review.outcome) == (None, "told_already")


# ----------------------------------------------------------------------------- "questions"


def test_questions_are_asked_about_the_draft_and_counted() -> None:
    found = left(point(FLOOR_CHECK), questions=["floor height in a flood area"])
    r, rec = reviewer(ok(dossier(FLOOR_CHECK, left_out=found)), mode="questions")
    review = r.review([ASKED], DRAFT)
    assert review.outcome == "spoke" and review.record()["asked"] == 1
    assert rec.bodies()[0]["draft"] == {"text": DRAFT, "mode": "questions"}


def test_a_questioner_with_nothing_to_ask_is_a_quiet_review() -> None:
    body = dossier(answer="", status="no_evidence", settled=False, left_out=left())
    review = reviewer(ok(body), mode="questions")[0].review([ASKED], DRAFT)
    assert (review.message, review.outcome) == (None, "nothing_to_ask")


def test_questions_need_the_draft() -> None:
    with pytest.raises(ValueError, match="draft"):
        by_words(mode="questions")


# ----------------------------------------------------------------------------- "again", the control


def test_again_asks_seek_nothing_and_says_one_fixed_sentence_once() -> None:
    r, rec = reviewer(mode="again")
    turn = r.begin([ASKED])
    review = turn.review(DRAFT)
    assert review.outcome == "spoke" and review.message == (
        "Check your reply against the documents once more, and give the whole reply again."
    )
    assert turn.review(DRAFT).outcome == "reviewed_already" and not rec.requests


# ----------------------------------------------------------------------------- after a lookup only


@pytest.mark.parametrize(
    "how",
    [
        {"check_unsearched": False},
        {"check_unsearched": False, "mode": "questions"},
        {"mode": "again"},  # it asks Seek nothing, so nobody can say whether the reply needs a look
        {"send_draft": False},
    ],
)
def test_named_tools_a_turn_without_a_lookup_is_not_reviewed(how: dict[str, Any]) -> None:
    r, rec = reviewer(FLOOR_LEFT, after=("search_documents",), **how)
    turn = r.begin(["What is 2 + 2?"])
    turn.called("calculator", "4")
    review = turn.review("4")
    assert (review.message, review.outcome) == (None, "nothing_looked_up") and not rec.requests


@pytest.mark.parametrize("tool", ["search_documents", "docs_search_documents", "seek_information"])
def test_a_named_tool_or_seeks_own_starts_it(tool: str) -> None:
    r, _ = reviewer(FLOOR_LEFT, after=("search_documents",))
    turn = r.begin([ASKED])
    turn.called(tool, "a page")
    assert turn.review(DRAFT).outcome == "spoke"


def test_without_the_draft_the_request_goes_out_at_the_first_lookup() -> None:
    asked = threading.Event()

    def answer(request: httpx.Request) -> httpx.Response:
        asked.set()
        return ok(dossier(FLOOR_CHECK))

    r, rec = by_words(answer, after=("search",))
    turn = r.begin([ASKED])
    assert not asked.wait(0.1)
    turn.called("search", "a page")
    assert asked.wait(5)
    turn.called("search", "another page")
    assert turn.review(DRAFT).outcome == "spoke" and len(rec.requests) == 1


# ----------------------------------------------------------------------------- a reply from memory

FROM_MEMORY = left(questions=["Which form is needed?"], judged=0)  # nothing is judged


@pytest.mark.parametrize("mode", ["review", "questions"])
def test_a_reply_from_memory_that_needs_the_sources_gets_what_they_say(mode: str) -> None:
    body = dossier(FLOOR_CHECK, TENANT_CHECK, left_out=FROM_MEMORY)
    r, rec = reviewer(ok(body), mode=mode, after=("search",))
    review = r.begin([ASKED]).review(DRAFT)
    assert rec.bodies()[0]["draft"] == {"text": DRAFT, "mode": mode, "searched": False}
    assert review.outcome == "spoke" and not review.searched
    assert [p.text for p in review.points] == [
        "File form R-204 before the work starts.",
        FLOOR,
        TENANT,
    ]
    assert review.message is not None
    assert f'2. {FLOOR} Source: Fluvial Inundation Areas: "{FLOOR_QUOTE}"' in review.message
    # the agent is told that it looked nothing up, not that its reply left something out
    assert "without looking anything up" in review.message
    assert "does not seem to mention" not in review.message
    record = review.record()
    assert (record["searched"], record["asked"], record["points_found"]) == (False, 1, 3)


def test_a_greeting_costs_one_question_and_no_more() -> None:
    body = dossier(answer="", status="no_evidence", settled=False, left_out=left(judged=0))
    r, _ = reviewer(ok(body), after=("search",))
    review = r.begin(["Hello!"]).review("Hello, how can I help?")
    assert (review.message, review.outcome) == (None, "nothing_to_ask")


def test_a_reply_from_memory_hears_nothing_when_seek_failed_or_found_nothing() -> None:
    failed = left(status="failed", why="the questioner failed")
    empty = dossier(answer="", status="no_evidence", settled=False, left_out=FROM_MEMORY)
    for body, outcome in (
        (dossier(FLOOR_CHECK, left_out=failed), "failed"),
        (empty, "no_source"),
    ):
        review = reviewer(ok(body), after=("search",))[0].begin([ASKED]).review(DRAFT)
        assert (review.message, review.outcome) == (None, outcome)


def test_a_turn_that_looked_something_up_is_asked_about_as_before() -> None:
    r, rec = reviewer(FLOOR_LEFT, after=("search",))
    turn = r.begin([ASKED])
    turn.called("search", "a page")
    assert turn.review(DRAFT).searched
    assert rec.bodies()[0]["draft"] == {"text": DRAFT, "mode": "review"}


# ----------------------------------------------------------------------------- by words


def test_it_says_what_the_draft_leaves_out_each_point_with_its_source() -> None:
    r, _ = by_words(ok(dossier(FLOOR_CHECK, TENANT_CHECK)))
    review = r.review([ASKED], DRAFT)
    assert review.outcome == "spoke"
    assert [p.text for p in review.points] == [FLOOR, TENANT]
    assert review.message is not None
    assert f'1. {FLOOR} Source: Fluvial Inundation Areas: "{FLOOR_QUOTE}"' in review.message
    assert "R-204" not in review.message  # the draft has it


def test_a_draft_that_gives_another_form_than_the_sources_hears_of_it() -> None:
    r, _ = by_words(ok(dossier()))
    review = r.review([ASKED], "You need form B-17.")
    assert [p.text for p in review.points] == ["File form R-204 before the work starts."]


@pytest.mark.parametrize(
    "draft",
    [
        "File form R-204 before the work starts. Next to the river the floor has to be raised: "
        "60 cm over the flood level.",
        f"{DRAFT} {FLOOR}",
    ],
)
def test_it_is_quiet_when_the_draft_says_it_all(draft: str) -> None:
    r, _ = by_words(ok(dossier(FLOOR_CHECK)))
    review = r.review([ASKED], draft)
    assert (review.message, review.outcome) == (None, "nothing_left_out")


def test_it_is_quiet_when_seek_told_the_agent_the_same_points_already() -> None:
    r, _ = by_words(ok(dossier(FLOOR_CHECK)))
    told = f'1. {FLOOR} [E2] says: "{FLOOR_QUOTE}"'
    review = r.review([ASKED], DRAFT, told=[told])
    assert (review.message, review.outcome) == (None, "told_already")


@pytest.mark.parametrize(
    ("body", "outcome"),
    [
        (dossier(answer="", status="no_evidence", settled=False), "no_source"),
        (dossier(answer="", status="fallback", settled=False), "failed"),
        (dossier(answer="", settled=False), "nothing_left_out"),
        ({k: v for k, v in dossier().items() if k != "dossier"}, "failed"),
    ],
)
def test_it_is_quiet_when_seek_has_nothing_or_judged_nothing(body: Any, outcome: str) -> None:
    r, _ = by_words(ok(body))
    review = r.review([ASKED], "You need form B-17.")
    assert (review.message, review.outcome) == (None, outcome)


def test_an_answer_that_seek_itself_hedges_is_not_told() -> None:
    r, _ = by_words(ok(dossier(hedged=True, settled=False)))
    assert r.review([ASKED], "You need form B-17.").outcome == "nothing_left_out"


@pytest.mark.parametrize(
    ("messages", "draft"), [([], DRAFT), (["  "], DRAFT), ([ASKED], ""), ([ASKED], " \n")]
)
def test_without_words_or_without_a_draft_nothing_is_asked(messages: Any, draft: str) -> None:
    r, rec = by_words(ok(dossier(FLOOR_CHECK)))
    assert r.review(messages, draft).outcome == "nothing_to_review"
    assert not rec.requests


# ----------------------------------------------------------------------------- one turn


def test_the_request_goes_out_while_the_agent_works() -> None:
    asked = threading.Event()

    def answer(request: httpx.Request) -> httpx.Response:
        asked.set()
        return ok(dossier(FLOOR_CHECK))

    r, _ = by_words(answer)
    turn = r.begin([ASKED])
    assert asked.wait(5)  # before there is a draft
    assert turn.review(DRAFT).outcome == "spoke"


def test_a_turn_speaks_once() -> None:
    r, rec = by_words(ok(dossier(FLOOR_CHECK)))
    turn = r.begin([ASKED])
    assert turn.review(DRAFT).message
    again = turn.review(DRAFT)
    assert (again.message, again.outcome) == (None, "reviewed_already")
    assert len(rec.requests) == 1


def test_what_seek_tells_during_the_turn_is_known_to_its_review() -> None:
    r, _ = by_words(ok(dossier(FLOOR_CHECK)))
    turn = r.begin([ASKED])
    turn.told(FLOOR_QUOTE)
    assert turn.review(DRAFT).outcome == "told_already"


# ----------------------------------------------------------------------------- failures


@pytest.mark.parametrize(
    "answer",
    [err(500, "internal"), err(401, "unauthorized"), httpx.Response(200, text="no JSON")],
)
def test_a_failed_request_is_quiet_and_says_why(answer: Any) -> None:
    r, _ = by_words(answer)
    review = r.review([ASKED], DRAFT)
    assert (review.message, review.outcome) == (None, "failed")
    assert review.error and KEY not in review.error


def test_an_unforeseen_exception_is_quiet_too() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("boom")

    r, _ = reviewer(broken)
    review = r.review([ASKED], DRAFT)
    assert (review.outcome, review.error) == ("failed", "RuntimeError: boom")


def test_the_agent_never_waits_past_the_limit() -> None:
    free = threading.Event()

    def slow(request: httpx.Request) -> httpx.Response:
        free.wait(20)
        return ok(dossier(FLOOR_CHECK))

    r, _ = by_words(slow)
    r.timeout_s = 0.2  # below what the constructor takes: the test does not wait for 20 s
    began = time.monotonic()
    review = r.review([ASKED], DRAFT)
    free.set()
    assert (review.message, review.outcome) == (None, "timeout")
    assert 0.15 < review.waited_s < 5 and time.monotonic() - began < 5


def test_it_refuses_what_cannot_work_when_it_is_built() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        reviewer(timeout_s=10)
    with pytest.raises(ValueError, match="mode must be one of review, questions, ask, again"):
        reviewer(mode="other")
    with pytest.raises(TypeError, match="SeekClient"):
        SeekReviewer(AsyncSeekClient(BASE, KEY))  # type: ignore[arg-type]


def test_the_record_says_what_it_did_and_cost_and_quotes_nobody() -> None:
    r, _ = by_words(ok(dossier(FLOOR_CHECK)))
    record = r.review([ASKED], DRAFT).record()
    assert record["outcome"] == "spoke" and record["mode"] == "review"
    assert record["points_found"] == 2 and record["points_told"] == 1
    assert record["run_id"] == dossier()["run_id"]
    assert record["tokens"] == sum(dossier()["usage"]["tokens_by_role"].values())
    assert record["seconds"] >= 0 and record["waited_s"] >= 0 and record["error"] == ""
    assert not any(w in str(record) for w in ("garage", "river", "R-204", "flood"))


# ----------------------------------------------------------------------------- is it missing?


@pytest.mark.parametrize(
    ("draft", "missing"),
    [
        ("Raise the floor by 60 cm over flood level.", False),
        ("The floor is raised 60 cm above the flood level there.", False),
        ("Raise the floor 30 cm above the flood level.", True),  # another number
        ("Raise the floor above the flood level.", True),  # no number
        ("60 cm of insulation is enough.", True),  # the number alone
        ("", True),
    ],
)
def test_left_out(draft: str, missing: bool) -> None:
    assert left_out(FLOOR, draft, asked=ASKED) is missing


def test_a_number_that_the_person_gave_need_not_be_said_back() -> None:
    point = "With 3 employees you register at the municipal office."
    assert not left_out(point, "Register at the municipal office.", asked="I have 3 employees.")
    assert left_out(point, "Register at the municipal office.", asked="I have employees.")


def test_a_code_with_another_hyphen_is_the_same_code() -> None:
    """Models write "R\u2011204"."""
    assert not left_out("File form R-204.", "File form R\u2011204.")


def test_a_draft_with_every_value_of_a_point_need_not_share_half_of_its_words() -> None:
    point = "The settlement charge comes to 741.43 EUR for each cross-border batch."
    assert not left_out(point, "You pay 741.43 EUR per batch.")
    assert left_out(point, "Someone was charged 741.43 once.")


def test_the_known_weakness_words_in_common_hide_an_opposite() -> None:
    """Pinned so that nobody believes otherwise: the comparison counts words, it does not read."""
    assert not left_out(FLOOR, "Do not raise the floor 60 cm above the flood level.", asked=ASKED)


def test_told_in_compares_words_not_punctuation() -> None:
    assert told_in(FLOOR_QUOTE, ["... in a fluvial inundation area, HABITABLE floors shall be "
                                 "60 cm above the flood level ..."])  # fmt: skip
    assert not told_in(FLOOR_QUOTE, ["habitable floors"])


# ----------------------------------------------------------------------------- the Drafter's sentences


def spoken(*points: Any) -> Any:
    return Review("spoke", message="...", points=points, tokens=100, seconds=1.0)


WROTE = {
    "point": 1,
    "heading": "Auch:",
    "text": "Der Boden liegt 60 cm höher.",
    "quote": FLOOR_QUOTE,
}


def test_the_drafter_gets_the_points_and_what_they_rest_on() -> None:
    r, rec = reviewer(ok(dossier(left_out=left(addition=[WROTE | {"point": 2}], why=""))))
    points = (
        Point("No page.", "x"),
        Point("File form R-204.", "Change of use", passage="Change of use: file form R-204."),
        Point(FLOOR, "Rivers", FLOOR_QUOTE, "wrong", "The whole page."),
    )
    done = r.write(["I am a small supplier.", ASKED], DRAFT, spoken(*points))
    (body,) = rec.bodies()
    assert body["need"] == ASKED and body["context"] == f"I am a small supplier.\n{ASKED}"
    assert body["limits"] == {"deadline_ms": 20000}
    assert body["draft"] == {
        "text": DRAFT,
        "mode": "addition",
        "searched": True,
        "points": [
            {
                "text": "File form R-204.",
                "title": "Change of use",
                "reason": "holds",
                "passage": "Change of use: file form R-204.",
            },
            {"text": FLOOR, "title": "Rivers", "reason": "wrong", "quote": FLOOR_QUOTE},
        ],
    }
    assert [(s.point, s.text) for s in done.sentences] == [(3, WROTE["text"])]  # as in the review
    assert done.points == points and done.writer == "ok" and done.outcome == "spoke"
    assert done.tokens > 100 and done.seconds >= 1.0
    assert done.record()["sentences"] == 1 and done.record()["writer"] == "ok"
    assert "sentences" not in spoken(*points).record()


@pytest.mark.parametrize(
    "answer",
    [
        err(400, "invalid_request"),
        ok(dossier(FLOOR_CHECK)),
        ok(dossier(left_out=left(status="failed", why="its reply was empty"))),
    ],
    ids=["an error", "a service that does not know it", "the step failed"],
)
def test_without_the_drafter_the_points_are_there(answer: Any) -> None:
    r, _ = reviewer(answer)
    done = r.write([ASKED], DRAFT, spoken(Point(FLOOR, "Rivers", FLOOR_QUOTE)))
    assert done.sentences == () and done.writer not in ("", "ok") and len(done.points) == 1


def test_a_point_that_cites_a_page_carries_its_words() -> None:
    r, _ = reviewer(ok(dossier(left_out=left(point(FLOOR_CHECK | {"quote": ""})))))
    (p,) = r.review([ASKED], DRAFT).points
    assert p.quote == "" and p.passage == FLOOR_QUOTE
    first, *_ = points_of(SeekResult.from_dict(dossier(FLOOR_CHECK)))
    assert first.text.startswith("File form R-204") and "R-204" in first.passage


# ----------------------------------------------------------------------------- mode "ask"


def test_in_mode_ask_the_points_are_the_drafters_with_their_heading() -> None:
    """The service writes them for the person, in their language; `addition_text` puts its heading above them."""
    told = point(FLOOR_CHECK) | {"text": "Der Boden: 60 cm.", "heading": "Was auch gilt:"}
    r, rec = reviewer(ok(dossier(answer="", left_out=left(told, questions=["floods"]))), mode="ask")
    review = r.review([ASKED], DRAFT)
    assert rec.bodies()[0]["draft"] == {"text": DRAFT, "mode": "ask"}
    assert (review.outcome, review.asked) == ("spoke", 1)
    assert (
        addition_text(review.points)
        == "Was auch gilt:\n- Der Boden: 60 cm. (Fluvial Inundation Areas)"
    )


def test_in_mode_ask_a_reply_from_memory_is_read_by_the_drafter_too() -> None:
    told = left(point(FLOOR_CHECK, "wrong"), questions=["floods"])
    r, rec = reviewer(ok(dossier(answer="", left_out=told)), mode="ask", after=["search"])
    review = r.begin([ASKED]).review(DRAFT)
    assert rec.bodies()[0]["draft"] == {"text": DRAFT, "mode": "ask", "searched": False}
    assert [(p.text, p.verdict) for p in review.points] == [(FLOOR, "wrong")]
    assert not review.searched


def test_in_mode_ask_a_greeting_is_no_failure() -> None:
    r, _ = reviewer(
        ok(dossier(answer="", status="no_evidence", left_out=left(judged=0))), mode="ask"
    )
    assert r.review([ASKED], DRAFT).outcome == "nothing_to_ask"
    with pytest.raises(ValueError, match="send_draft"):
        reviewer(mode="ask", send_draft=False)
