"""The `evidence` format over the service's surfaces: HTTP (`want.format`), MCP (the
connection: `/mcp?format=evidence`, the full and the agent listing), the stream, `GET
/v1/runs/{id}`, the idempotency key, the metrics, and the stored run
(docs/SEEK_EVIDENCE_FORMAT.md, "Choosing it" and "Surfaces checked").

The real app and the real SeekDriver, with fake sources and a fake model that has no script for
the answerer in these runs where it matters.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from tests.seek._anticipate_base import sha
from tests.seek._evidence_helpers import NO_ANSWERER, ranked_hits, served_with
from tests.seek.test_answer_format import session_at
from tests.seek.test_api import AUTH, body
from tests.seek.test_driver import HAPPY
from tests.seek.test_mcp_server import HDRS, INIT, asgi_client_factory, rpc

from pinq_service.mcp_server import TOOL_NAME, summary, tool_definition
from pinq_service.models import SeekResponse
from pinq_service.runstore import FileRunStore
from pinq_service.settings import Settings

EVID = {"format": "evidence"}


def stored(s: Settings, run_id: str) -> dict[str, Any]:
    record = FileRunStore(s.runstore_dir).get("acme", run_id)
    assert record is not None
    return record


# -------------------------------------------------------------------------------- HTTP


def test_http_returns_the_evidence_format_and_the_default_stays_the_default(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want=EVID))
            plain = await http.post("/v1/seek", json=body())
        assert r.status_code == 200, r.text
        resp = SeekResponse.model_validate(r.json())
        assert resp.retrieval is not None and resp.answer.produced is False
        assert resp.answer.text == "" and resp.brief is None
        assert r.json()["retrieval"]["answer"] == "not_requested"
        assert len(resp.evidence) == resp.retrieval.items_returned > 0
        assert "retrieval" not in plain.json() and plain.json()["answer"]["produced"] is True

    served_with(tmp_path, scenario, script=HAPPY)


@pytest.mark.parametrize(
    "want",
    [
        {"format": "evidence", "include_evidence": False},
        {"format": "evidence", "anticipate": "on"},
        {"format": "evidence", "anticipate": "control"},
        {"format": "evidence", "brief_rule": "best"},
    ],
)
def test_http_refuses_what_the_format_cannot_serve_before_any_work(
    tmp_path: Path, want: dict[str, Any]
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want=want))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format", r.text
        assert drv.calls == 0

    served_with(tmp_path, scenario)


def test_http_refuses_the_format_on_a_research_server_before_any_work(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want=EVID))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert drv.calls == 0

    served_with(tmp_path, scenario, answerer_mode="frozen")


def test_http_idempotency_tells_the_formats_apart_and_replays_the_stored_run(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            first = await http.post("/v1/seek", json=body(idempotency_key="k-e", want=EVID))
            retry = await http.post("/v1/seek", json=body(idempotency_key="k-e", want=EVID))
            other = await http.post("/v1/seek", json=body(idempotency_key="k-e"))
            cross = await http.post("/v1/seek", json=body(idempotency_key="k-c"))
            back = await http.post("/v1/seek", json=body(idempotency_key="k-c", want=EVID))
        assert first.status_code == 200 and retry.status_code == 200
        assert retry.json() == first.json()  # the first call's bytes, run id included
        assert retry.json()["retrieval"]["answer"] == "not_requested"
        assert other.status_code == 409 and other.json()["error"]["code"] == "idempotency_conflict"
        assert cross.status_code == 200
        assert back.status_code == 409 and back.json()["error"]["code"] == "idempotency_conflict"
        assert drv.calls == 2  # the retry and the two conflicts ran nothing

    served_with(tmp_path, scenario, script=HAPPY)


def test_get_run_returns_what_the_caller_was_shown_and_the_record_holds_the_whole_pack(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body(want=EVID))
            got = await http.get(f"/v1/runs/{r.json()['run_id']}")
        assert got.status_code == 200 and got.json() == r.json()
        resp = SeekResponse.model_validate(got.json())
        assert resp.retrieval is not None
        assert (resp.retrieval.items_available, resp.retrieval.items_returned) == (10, 2)
        record = stored(s, resp.run_id)
        assert record["seek_answer_format"] == "evidence"
        assert record["seek_answer_template"] == "n/a"
        assert record["response"]["retrieval"]["answer"] == "not_requested"
        # what the digest left out is in the stored run: nothing is lost to the bound
        assert len(record["trajectory"]["evidence"]["units"]) == 10
        assert "answerer" not in record["response"]["usage"]["tokens_by_role"]

    served_with(
        tmp_path,
        scenario,
        behaviour=ranked_hits(5, 100),
        script=NO_ANSWERER,
        evidence_digest_chars=250,
    )


def test_the_stream_ends_with_the_evidence_response(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek/stream", json=body(want=EVID))
        assert r.status_code == 200
        finals = [
            json.loads(line[5:])
            for line in r.text.splitlines()
            if line.startswith("data:") and '"run_id"' in line and '"answer"' in line
        ]
        resp = SeekResponse.model_validate(finals[-1])
        assert resp.retrieval is not None and resp.answer.produced is False
        assert "event: evidence" in r.text  # the run's own events are unchanged

    served_with(tmp_path, scenario, script=NO_ANSWERER)


# -------------------------------------------------------------------------------- metrics


def families(text: str) -> str:
    return sha("\n".join(sorted(ln for ln in text.splitlines() if ln[:1] == "#")))


def sample(text: str, name: str) -> float:
    (line,) = [ln for ln in text.splitlines() if ln.startswith(name + " ")]
    return float(line.split()[-1])


def test_an_evidence_run_adds_no_metric_family_and_is_not_counted_as_hedged(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            await http.post("/v1/seek", json=body())  # a citing run creates its labelled children
            after_citing = (await http.get("/metrics")).text
            r = await http.post("/v1/seek", json=body(want=EVID))
            after = (await http.get("/metrics")).text
        assert r.status_code == 200
        assert families(after) == families(after_citing)  # no new family
        assert sample(after_citing, "seek_hedged_total") == 0.0
        assert sample(after, "seek_hedged_total") == 0.0  # no answer to hedge: not counted
        counted = re.findall(r"^seek_requests_total\{[^}]*\} (\S+)$", after, re.M)
        assert sum(float(c) for c in counted) == 2.0  # but the run is a request

    served_with(tmp_path, scenario, script=HAPPY)


# ----------------------------------------------------------------------------------- MCP


def test_an_evidence_connection_lists_and_returns_the_format(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with session_at(app, "/mcp?format=evidence") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            result = await mcp.call_tool(TOOL_NAME, body())
        assert tool == tool_definition(Settings(), "evidence")
        assert result.isError is False, result.content  # valid against the listed output schema
        resp = SeekResponse.model_validate(result.structuredContent)
        assert resp.retrieval is not None and resp.answer.produced is False
        (text,) = result.content
        assert text.type == "text" and text.text == summary(resp)  # type: ignore[union-attr]
        assert "Evidence only: no answer is returned" in text.text  # type: ignore[union-attr]
        assert "retrieval" in (tool.outputSchema or {})["properties"]
        async with session_at(app, "/mcp") as mcp:
            (plain_tool,) = (await mcp.list_tools()).tools
            plain = await mcp.call_tool(TOOL_NAME, body())
        assert plain_tool == tool_definition(Settings())
        assert "retrieval" not in (plain.structuredContent or {})

    served_with(tmp_path, scenario, script=HAPPY)


def test_the_agent_listing_of_the_format_is_listed_and_offers_no_sources(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with session_at(app, "/mcp?format=evidence&listing=agent") as mcp:
            (tool,) = (await mcp.list_tools()).tools
            refused = await mcp.call_tool(TOOL_NAME, {"need": "x", "sources": []})
        assert tool == tool_definition(Settings(), "evidence", listing="agent")
        assert set(tool.inputSchema["properties"]) == {"need", "context"}
        assert refused.isError is True and drv.calls == 0
        assert json.loads(refused.content[0].text)["error"]["code"] == "validation"  # type: ignore[union-attr]

    served_with(tmp_path, scenario)


def test_the_agent_cannot_choose_the_evidence_format_in_the_tool_arguments(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        for path in ("/mcp", "/mcp?format=evidence"):
            async with session_at(app, path) as mcp:
                result = await mcp.call_tool(TOOL_NAME, body(want=EVID))
            assert result.isError is True
            error = json.loads(result.content[0].text)["error"]  # type: ignore[union-attr]
            assert error["code"] == "format" and "connection" in error["message"]
        assert drv.calls == 0

    served_with(tmp_path, scenario)


def test_mcp_idempotency_tells_the_connection_formats_apart(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        args = body(idempotency_key="mcp-e")
        async with session_at(app, "/mcp?format=evidence") as mcp:
            a = await mcp.call_tool(TOOL_NAME, args)
            again = await mcp.call_tool(TOOL_NAME, args)
        async with session_at(app, "/mcp") as mcp:
            b = await mcp.call_tool(TOOL_NAME, args)
        async with session_at(app, "/mcp?format=citing") as mcp:
            c = await mcp.call_tool(TOOL_NAME, args)
        assert a.isError is False and again.isError is False
        assert again.structuredContent == a.structuredContent  # the stored run, replayed
        assert drv.calls == 1
        for refused in (b, c):
            assert refused.isError is True
            assert json.loads(refused.content[0].text)["error"]["code"] == "idempotency_conflict"  # type: ignore[union-attr]

    served_with(tmp_path, scenario, script=NO_ANSWERER)


@pytest.mark.parametrize(
    ("query", "why"),
    [("format=evidence&anticipate=on", "anticipate"), ("format=evidence&rule=strict", "rule")],
)
def test_a_connection_that_combines_the_format_with_what_it_cannot_have_is_refused(
    tmp_path: Path, query: str, why: str
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post(f"/mcp?{query}", json=rpc(1, "initialize", INIT))
            ok = await http.post("/mcp?format=evidence", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert why in r.json()["error"]["message"]
        assert ok.status_code == 200  # the format alone is a connection

    served_with(tmp_path, scenario)


def test_a_research_server_refuses_the_evidence_connection(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post("/mcp?format=evidence", json=rpc(1, "initialize", INIT))
            plain = await http.post("/mcp", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert "attributed" in r.json()["error"]["message"]  # refused as a research mode
        assert plain.status_code == 200

    served_with(tmp_path, scenario, answerer_mode="attributed")


def test_a_cut_digest_over_mcp_says_so_in_the_text_and_the_structured_sizes(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: Any) -> None:
        async with session_at(app, "/mcp?format=evidence") as mcp:
            result = await mcp.call_tool(TOOL_NAME, body())
        assert result.isError is False
        resp = SeekResponse.model_validate(result.structuredContent)
        assert resp.retrieval is not None
        assert resp.retrieval.items_returned < resp.retrieval.items_available
        assert resp.retrieval.chars_returned <= resp.retrieval.budget_chars == 250
        text = result.content[0].text  # type: ignore[union-attr]
        assert (
            f"Evidence: {resp.retrieval.items_returned} of {resp.retrieval.items_available}" in text
        )
        assert "\nCut: " in text

    served_with(
        tmp_path,
        scenario,
        behaviour=ranked_hits(5, 100),
        script=NO_ANSWERER,
        evidence_digest_chars=250,
    )
