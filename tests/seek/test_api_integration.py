"""The real app under uvicorn on a free loopback port (PINQ_IT=1): /v1/seek, the stream
(including a client that leaves mid-run), GET /v1/runs and the MCP tool, end to end over real
sockets. Below the app: the REAL SeekDriver with fake LLMs and fake sources, and the REAL
Questioner probe (through the fake LLM)."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from tests.seek.test_api import AUTH, OTHER, body, cfg, sse, write_tenants
from tests.seek.test_driver import HAPPY, FakeFactory, LLMs

from pinq_service.api import create_app
from pinq_service.mcp_server import TOOL_NAME
from pinq_service.models import SeekResponse

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("PINQ_IT") != "1", reason="set PINQ_IT=1"),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class SlowFactory(FakeFactory):
    """Fake sources whose every call takes `delay_s` (to leave mid-run)."""

    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self.delay_s = delay_s

    def build(self, spec: Any, *, name: str, tenant: Any, open_timeout_s: float) -> Any:
        built = super().build(spec, name=name, tenant=tenant, open_timeout_s=open_timeout_s)
        inner = built.source.behaviour

        def slow(call: Any, t: float) -> Any:
            time.sleep(self.delay_s)
            return inner(call, t)

        built.source.behaviour = slow
        return built


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, Any]]:
    import uvicorn

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    # The real probe also sends one tiny completion per configured gateway role, the router
    # included (router_calls defaults to 1): the script answers it.
    script = dict(HAPPY, router=lambda prompt: '{"calls": []}')
    app = create_app(s, llm_factory=LLMs(script), source_factory=SlowFactory(0.3))

    async def tasks(request: Any) -> Any:  # the server loop's live task count
        from starlette.responses import JSONResponse

        return JSONResponse({"tasks": len(asyncio.all_tasks())})

    app.router.add_route("/_tasks", tasks)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(500):
        try:
            if httpx.get(f"{base}/readyz", timeout=1).status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(0.02)
    else:
        raise AssertionError("the server never became ready")
    try:
        yield base, app
    finally:
        srv.should_exit = True
        t.join(15)


def test_http_seek_end_to_end(server: tuple[str, Any]) -> None:
    base, _ = server
    with httpx.Client(base_url=base, timeout=30) as http:
        assert http.get("/healthz").json() == {"status": "ok"}
        assert http.post("/v1/seek", json=body()).status_code == 401
        r = http.post("/v1/seek", json=body(), headers=AUTH)
        assert r.status_code == 200, r.text
        resp = SeekResponse.model_validate(r.json())
        assert resp.stop_reason == "done" and resp.answer.citations and len(resp.trail) == 2
        assert http.get(f"/v1/runs/{resp.run_id}", headers=AUTH).json() == r.json()
        assert http.get(f"/v1/runs/{resp.run_id}", headers=OTHER).status_code == 404
        again = http.post("/v1/seek", json=body(idempotency_key="it-1"), headers=AUTH)
        assert (
            http.post("/v1/seek", json=body(idempotency_key="it-1"), headers=AUTH).json()
            == again.json()
        )
        metrics = http.get("/metrics").text
        assert 'seek_requests_total{stop_reason="done",tenant="acme"} 2.0' in metrics


def test_stream_end_to_end_and_a_client_that_leaves(server: tuple[str, Any]) -> None:
    base, _ = server
    with httpx.Client(base_url=base, timeout=30) as http:
        streamed = http.post("/v1/seek/stream", json=body(), headers=AUTH)
        assert streamed.headers["content-type"].startswith("text/event-stream")
        events, _ = sse(streamed.text)
        kinds = [k for k, _ in events]
        assert kinds[0] == "started" and kinds[-2:] == ["stopped", "answer"]
        assert kinds.count("question") == kinds.count("draft") == 2
        answer = events[-1][1]
        assert http.get(f"/v1/runs/{answer['run_id']}", headers=AUTH).json() == answer

        # A client that leaves after `started`: the run completes and is stored.
        with http.stream("POST", "/v1/seek/stream", json=body(), headers=AUTH) as live:
            run_id = None
            for line in live.iter_lines():
                if line.startswith("data:") and '"run_id"' in line:
                    run_id = line.split('"run_id": "', 1)[1].split('"', 1)[0]
                    break
        assert run_id is not None
        for _ in range(200):
            got = http.get(f"/v1/runs/{run_id}", headers=AUTH)
            if got.status_code == 200:
                break
            time.sleep(0.05)
        assert got.status_code == 200 and got.json()["stop_reason"] == "done"


def test_mcp_tools_call_end_to_end(server: tuple[str, Any]) -> None:
    base, _ = server

    async def mcp_call() -> Any:
        async with streamablehttp_client(f"{base}/mcp", headers=AUTH) as (read, write, _):
            async with ClientSession(read, write) as s:
                await s.initialize()
                tools = (await s.list_tools()).tools
                assert [t.name for t in tools] == [TOOL_NAME]
                return await s.call_tool(TOOL_NAME, body())

    result = asyncio.run(mcp_call())
    assert result.isError is False
    resp = SeekResponse.model_validate(result.structuredContent)
    assert resp.stop_reason == "done"
    with httpx.Client(base_url=base, timeout=30) as http:
        assert http.get(f"/v1/runs/{resp.run_id}", headers=AUTH).status_code == 200
        assert http.post("/mcp", json={}, headers={"Accept": "application/json"}).status_code == 401
        assert http.get("/mcp", headers=AUTH).status_code == 405


def test_mcp_requests_leave_no_task_behind_over_real_sockets(server: tuple[str, Any]) -> None:
    base, _ = server
    hdrs = {**AUTH, "Accept": "application/json, text/event-stream"}
    with httpx.Client(base_url=base, timeout=30) as http:
        http.post("/mcp", json={"jsonrpc": "2.0", "id": 0, "method": "ping"}, headers=hdrs)
        baseline = http.get("/_tasks").json()["tasks"]
        for i in range(60):
            r = http.post(
                "/mcp", json={"jsonrpc": "2.0", "id": i, "method": "tools/list"}, headers=hdrs
            )
            assert r.status_code == 200
        time.sleep(0.5)
        assert http.get("/_tasks").json()["tasks"] <= baseline
