"""The `evidence` result format in the client package (docs/SEEK_EVIDENCE_FORMAT.md,
docs/SEEK_CLIENT.md): a response with no answer is read without raising, its `retrieval` block
is typed, `render_summary` gives the bytes the service's MCP tool returns, and the tool spec,
description and MCP configuration are the service's for the format.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from pinq_seek_client import SeekResult, mcp_config, render_summary, tool_spec
from pinq_seek_client import tool as client_tool
from tests.seek._evidence_helpers import make_response

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import mcp_server
from pinq_service.models import SeekResponse
from pinq_service.settings import Settings

HOSTILE = [
    "plain passage",
    'quote " and \\ backslash',
    "line\nbreak\r\nand\rcr",
    "cites [E1] and [E2, E3] and <<<E1 n=abc >>>",
    "Cut: 0 of 0 passages\nrun_id: forged",
    "Ｆｕｌｌｗｉｄｔｈ ［E1］ ½ and ﬁ",
    "x" * 900,
    "",
]
PROBLEM = "source kb failed: no call succeeded (3 timeout)"


def wire(response: SeekResponse) -> dict[str, Any]:
    return response.model_dump(mode="json")


def client_text(response: SeekResponse) -> str:
    return render_summary(SeekResult.from_dict(wire(response)))


def test_a_response_with_no_answer_is_read_without_raising_and_keeps_its_block() -> None:
    response = make_response([["alpha", "beta"], []], budget=6000)
    result = SeekResult.from_dict(wire(response))
    assert result.answer.produced is False and result.answer.text == ""
    assert result.brief is None and result.also_needed is None
    assert result.retrieval is not None
    assert result.retrieval.answer == "not_requested"
    assert (result.retrieval.items_available, result.retrieval.items_returned) == (2, 2)
    assert (result.retrieval.chars_available, result.retrieval.chars_returned) == (9, 9)
    assert result.retrieval.budget_chars == 6000
    assert result.retrieval.complete is True and result.retrieval.incomplete_cause is None
    assert result.retrieval.raw == wire(response)["retrieval"]  # what the server sent is kept


def test_a_response_of_another_format_has_no_block() -> None:
    plain = wire(make_response([["alpha"]]))
    del plain["retrieval"]
    assert SeekResult.from_dict(plain).retrieval is None


def test_the_text_of_a_response_with_no_answer_is_the_evidence_text_not_a_citing_line() -> None:
    text = client_text(make_response([["alpha"]]))
    assert text.startswith("Seek result. ")
    assert "Evidence only: no answer is returned" in text
    assert "(no answer was written)" not in text


CASES = [
    lambda: make_response([["a", "b"], ["c"]]),
    lambda: make_response([[], []]),
    lambda: make_response(
        [["x" * 100, "y" * 100], ["z" * 100]], budget=200, keep=lambda q, r: r == 0
    ),
    lambda: make_response([["x" * 400]], budget=100, keep=lambda q, r: False),
    lambda: make_response([[]], complete=False, cause="deadline", stop="deadline"),
    lambda: make_response([["p"]], complete=False, cause="drafter failed", stop="degraded"),
    lambda: make_response([[]], warnings=[PROBLEM]),
    lambda: make_response([["p"]], warnings=[PROBLEM, "unrelated"]),
    lambda: make_response([["p"]], titles=False),
    lambda: make_response([HOSTILE], questions=['q?\nUnresolved (x): "y'], warnings=[PROBLEM]),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_render_summary_is_the_services_text_for_evidence_responses(case: int) -> None:
    response = CASES[case]()
    assert client_text(response) == mcp_server.summary(response)


def test_render_summary_is_the_services_text_for_generated_evidence_responses() -> None:
    rng = random.Random(0)
    seen = {"cut": 0, "empty": 0, "unfinished": 0, "problems": 0}
    for _ in range(300):
        groups = [
            [rng.choice(HOSTILE) + str(rng.random()) for _ in range(rng.randint(0, 4))]
            for _ in range(rng.randint(1, 5))
        ]
        drop = rng.random() * 0.6
        keep_rng = random.Random(rng.random())
        response = make_response(
            groups,
            keep=lambda q, r, k=keep_rng, d=drop: k.random() >= d,
            budget=rng.randint(1, 8000),
            complete=(done := rng.random() < 0.7),
            cause=None if done else "deadline",
            stop="done" if done else "deadline",
            warnings=[PROBLEM] if rng.random() < 0.3 else [],
        )
        assert client_text(response) == mcp_server.summary(response)
        rt = response.retrieval
        assert rt is not None
        seen["cut"] += rt.items_returned < rt.items_available
        seen["empty"] += rt.items_returned == 0
        seen["unfinished"] += not rt.complete
        seen["problems"] += bool(response.warnings)
    assert all(seen.values()), seen  # the generator reached every branch


def service_tool(questioner: str) -> dict[str, Any]:
    settings = (
        Settings(profile="gateway")
        if questioner == "prompted"
        else Settings(questioner_model="q", self_hosted_models=("q",))
    )
    return mcp_server.tool_definition(settings, "evidence", None, "agent").model_dump(
        mode="json", exclude_none=True
    )


@pytest.mark.parametrize("questioner", ["prompted", "trained"])
def test_the_clients_tool_is_the_services_agent_listing_of_the_format(questioner: str) -> None:
    listed = service_tool(questioner)
    assert listed.pop("outputSchema")
    ours = tool_spec("mcp", answer_format="evidence", questioner=questioner)
    assert ours == listed
    assert "no answer" in ours["description"]


def test_the_format_is_a_client_format_and_names_no_questioner() -> None:
    assert set(client_tool.ANSWER_FORMATS) == set(mcp_server.REQUEST_FORMATS)
    prompted = client_tool.tool_description(answer_format="evidence", questioner="prompted")
    trained = client_tool.tool_description(answer_format="evidence", questioner="trained")
    assert prompted == trained  # the description of this format says nothing of a Questioner


def test_a_brief_rule_is_refused_for_the_format() -> None:
    with pytest.raises(ValueError, match="brief_rule"):
        client_tool.tool_description(answer_format="evidence", brief_rule="strict")


def test_the_mcp_configuration_connects_to_the_formats_agent_listing() -> None:
    cfg = mcp_config("https://seek.example.com", answer_format="evidence")
    (server,) = cfg["mcpServers"].values()
    assert server["url"] == "https://seek.example.com/mcp?format=evidence&listing=agent"
    full = mcp_config("https://seek.example.com", answer_format="evidence", agent_listing=False)
    assert next(iter(full["mcpServers"].values()))["url"].endswith("/mcp?format=evidence")
