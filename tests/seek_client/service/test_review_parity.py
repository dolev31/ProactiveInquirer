"""The review's client half and the service's half agree: the sample replies of the client's tests are replies of this
service, a request with a draft is one it takes, and both cut an answer into the same points."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pinq_seek_client import SeekClient, SeekResult, SeekReviewer
from pinq_seek_client import addition as client_addition
from pinq_seek_client.review import Point, Review, points_of
from tests.seek import test_dossier_addition as written
from tests.seek.test_dossier_draft import DRAFT, asks, run, says
from tests.seek.test_dossier_run import CONTEXT, NEED, Run
from tests.seek_client._dossier import FLOOR_CHECK, TENANT_CHECK, dossier, left, point
from tests.seek_client._helpers import BASE, KEY

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import addition, draft
from pinq_service.models import SeekRequest, SeekResponse


@pytest.mark.parametrize(
    "body",
    [
        dossier(FLOOR_CHECK, TENANT_CHECK),
        dossier(FLOOR_CHECK, left_out=left(point(FLOOR_CHECK), point(TENANT_CHECK, "wrong"))),
        dossier(FLOOR_CHECK, left_out=left(status="failed", why="x", questions=["q"])),
    ],
)
def test_the_sample_replies_are_the_service_s_own(body: Any) -> None:
    assert SeekResponse.model_validate(body).model_dump(mode="json")["dossier"].items() >= (
        body["dossier"].items()
    )


@pytest.mark.parametrize("mode", ["review", "questions"])
def test_a_review_through_the_service_s_own_driver(mode: str) -> None:
    """The client's request, byte for byte, as the service reads it; its run; and what the client makes of the reply."""
    requests: list[SeekRequest] = []

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(SeekRequest.model_validate_json(request.content))
        r = run(says("told", "holds", "told", "told"), mode=mode, script=asks("excavator"))
        return httpx.Response(200, json=json.loads(r.r.model_dump_json()))

    client = SeekClient(BASE, KEY, transport=httpx.MockTransport(serve))
    review = SeekReviewer(client, mode=mode).review([CONTEXT, NEED], DRAFT)
    (sent,) = requests
    assert sent.draft is not None and (sent.draft.text, sent.draft.mode) == (DRAFT, mode)
    assert review.outcome == "spoke" and len(review.points) == 1 and review.tokens > 0
    assert review.asked == (mode == "questions")


def test_both_sides_cut_a_result_into_the_same_points() -> None:
    r = Run().r
    assert r.dossier is not None
    ours = points_of(SeekResult.from_dict(json.loads(r.model_dump_json())))
    theirs = [p.text for p in draft.sentences(r.answer.text, r.dossier.unverified_values)]
    assert [p.text for p in ours] == theirs + [c.instruction or c.quote for c in r.dossier.checks]


def test_the_drafter_through_the_service_s_own_driver() -> None:
    """The client's request as the service reads it, and the sentence that comes back for the right point."""
    points = (
        Point(written.FEE["text"], written.FEE["title"], written.FEE["quote"], "holds"),
        Point(written.CREW["text"], "Plant", "", "answer", written.CREW["passage"]),
    )

    def serve(request: httpx.Request) -> httpx.Response:
        sent = SeekRequest.model_validate_json(request.content)
        assert sent.draft is not None and sent.draft.points is not None
        r = written.run(written.said(written.GOOD), *(p.model_dump() for p in sent.draft.points))
        return httpx.Response(200, json=json.loads(r.r.model_dump_json()))

    client = SeekClient(BASE, KEY, transport=httpx.MockTransport(serve))
    review = Review("spoke", points=points)
    done = SeekReviewer(client).write([CONTEXT, NEED], DRAFT, review)
    assert done.writer == "ok" and [s.point for s in done.sentences] == [1, 2]
    assert client_addition.addition_text(points, sentences=done.sentences).count("\n- ") == 2


def test_both_sides_have_the_same_openings() -> None:
    assert (addition.WRONG, addition.ALSO, addition.FROM_MEMORY) == (
        client_addition.CORRECTION,
        client_addition.ALSO,
        client_addition.FROM_MEMORY,
    )
    assert addition.MOST == client_addition.MOST
