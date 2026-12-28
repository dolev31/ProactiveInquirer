"""A stop in the middle of requests: what their callers get.

The server ran its options as `pinq-seek serve` gives them: it cancelled every request still open 5
seconds after SIGTERM, so each deployment cut nearly every call in flight (most runs take longer): an
HTTP caller read a plain-text 500, which the client does not repeat, and an agent's tool call broke.
The runs were finished and stored for nobody."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import signal
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from sse_starlette.sse import AppStatus
from tests.seek.test_api import AUTH, ScriptedDriver, body, cfg, write_tenants
from tests.seek.test_cli import production, seek_env  # noqa: F401 - a fixture

import pinq_service.api
from pinq_service import cli
from pinq_service.api import create_app
from pinq_service.api.service import SeekService
from pinq_service.metrics import SeekMetrics
from pinq_service.probe import ProbeResult
from pinq_service.runstore import FileRunStore
from pinq_service.tenants import TenantRegistry


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[int, ScriptedDriver, threading.Event, uvicorn.Server, threading.Thread]]:
    """Served with the options of `pinq-seek serve`, by a thread that ends when `serve` does; every
    run waits for the gate."""
    production(monkeypatch)
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    app = create_app(s, driver=drv, probe=lambda: ProbeResult(True, "ok"))
    monkeypatch.setattr(pinq_service.api, "create_app", lambda settings: app)
    monkeypatch.setattr(cli.logging.config, "dictConfig", lambda config: None)
    monkeypatch.setattr(cli, "plan_connections", lambda settings: 1024)
    monkeypatch.setattr(AppStatus, "should_exit", False)  # put back at the end
    servers: list[uvicorn.Server] = []

    def run(app: Any, **kw: Any) -> None:
        servers.append(uvicorn.Server(uvicorn.Config(app, **kw | {"log_config": None})))
        servers[0].run()

    monkeypatch.setattr(cli.uvicorn, "run", run)
    port = _port()
    serving = threading.Thread(target=lambda: cli.main(["serve", "--port", str(port)]))
    serving.start()
    try:
        for _ in range(300):
            with contextlib.suppress(httpx.TransportError):
                if httpx.get(f"http://127.0.0.1:{port}/readyz").status_code == 200:
                    break
            time.sleep(0.05)
        yield port, drv, gate, servers[0], serving
    finally:
        gate.set()
        servers[0].should_exit = True
        serving.join(20)
    assert not serving.is_alive()


def _stop(server: uvicorn.Server) -> None:
    """What a SIGTERM calls."""
    server.handle_exit(signal.SIGTERM, None)


def _until(true: Callable[[], bool]) -> None:
    t0 = time.monotonic()
    while not true() and time.monotonic() - t0 < 5:
        time.sleep(0.02)
    assert true()


CALL = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "seek_information", "arguments": body()},
}
ACCEPT = {"Accept": "application/json, text/event-stream"}
WAYS = [("/v1/seek", body()), ("/v1/seek/stream", body()), ("/mcp", CALL)]


def test_a_request_in_flight_at_a_stop_gets_its_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run ends 6 s after the stop."""
    got: dict[str, httpx.Response] = {}
    with served(tmp_path, monkeypatch) as (port, drv, gate, server, _):
        url = f"http://127.0.0.1:{port}"

        def call(path: str, sent: Any) -> None:
            got[path] = httpx.post(url + path, json=sent, headers=AUTH | ACCEPT, timeout=30)

        callers = [threading.Thread(target=call, args=way) for way in WAYS]
        for t in callers:
            t.start()
        _until(lambda: drv.calls == len(WAYS))
        _stop(server)
        time.sleep(6)
        assert not got
        with pytest.raises(httpx.TransportError):  # nobody new gets in
            httpx.get(f"{url}/healthz", timeout=5)
        gate.set()
        for t in callers:
            t.join(20)
    assert [got[path].status_code for path, _ in WAYS] == [200, 200, 200]
    run_id = got["/v1/seek"].json()["run_id"]
    assert FileRunStore(tmp_path / "runs").get("acme", run_id) is not None
    assert "event: answer" in got["/v1/seek/stream"].text
    assert '"structuredContent"' in got["/mcp"].text


@pytest.mark.parametrize(("path", "sent"), WAYS)
def test_a_request_that_is_arriving_at_a_stop_gets_its_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, sent: Any
) -> None:
    """The stream library puts a handler of its own over the server's, and ends each stream that
    begins after the signal: the agent's call broke, and its run went on for nobody."""
    with served(tmp_path, monkeypatch) as (port, drv, gate, server, _):
        raw = json.dumps(sent).encode()
        headers = AUTH | ACCEPT | {"Content-Type": "application/json", "Host": "localhost"}
        head = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        with socket.create_connection(("127.0.0.1", port), timeout=20) as s:
            s.sendall(f"POST {path} HTTP/1.1\r\n{head}Content-Length: {len(raw)}\r\n\r\n".encode())
            s.sendall(raw[:10])
            time.sleep(0.5)
            _stop(server)
            time.sleep(0.5)
            s.sendall(raw[10:])
            _until(lambda: drv.calls == 1)
            gate.set()
            said = b""
            while more := s.recv(65536):
                said += more
    assert said.startswith(b"HTTP/1.1 200")
    assert b'"answer"' in said or b"event: answer" in said


def test_an_agent_that_is_done_and_stays_connected_holds_no_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop waits `shutdown_grace_s`, 330 s, for open requests. An agent has none between its
    calls: the endpoint takes only POST, so the stream that a client may ask for beside them is
    refused and there is nothing to wait for. The SDK's client in its session, and one that asks for
    that stream and keeps its connection for the next call."""
    with served(tmp_path, monkeypatch) as (port, _, gate, server, serving):
        gate.set()
        url = f"http://127.0.0.1:{port}/mcp"

        async def agents() -> float:
            async with (
                streamablehttp_client(url, headers=AUTH) as (read, write, _),
                ClientSession(read, write) as session,
                httpx.AsyncClient(headers=AUTH | ACCEPT, timeout=30) as keeps,
            ):
                await session.initialize()
                said = await session.call_tool("seek_information", body())
                assert not said.isError and said.structuredContent
                stream = asyncio.create_task(keeps.get(url))
                assert '"structuredContent"' in (await keeps.post(url, json=CALL)).text
                await asyncio.sleep(0.5)
                assert server.server_state.connections
                t0 = time.monotonic()
                _stop(server)
                await asyncio.to_thread(serving.join, 15)
                took = time.monotonic() - t0
                stream.cancel()
                return took

        assert asyncio.run(agents()) < 5


def test_the_drain_waits_for_no_run_that_has_had_its_time(tmp_path: Path) -> None:
    """The server's wait for open requests comes first and may take the whole budget: what is
    then still running has been going for longer than `shutdown_grace_s`, and is not given it again."""
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    now = [1000.0]
    gate = threading.Event()
    drv = ScriptedDriver(s, gate=gate)
    svc = SeekService(
        s,
        driver=drv,
        store=FileRunStore(tmp_path / "runs"),
        tenants=TenantRegistry(s.tenants_file),
        metrics=SeekMetrics(),
        pool=concurrent.futures.ThreadPoolExecutor(2),
        clock=lambda: now[0],
    )

    async def scenario() -> tuple[bool, float]:
        tenant = svc.authenticate(AUTH["Authorization"])
        req = svc.parse(json.dumps(body()).encode())
        await svc.start(tenant, req, fp="f", run_id="run_" + "a" * 32)
        await asyncio.to_thread(drv.entered.wait, 5)
        now[0] += 60
        drain = asyncio.create_task(svc.drain(330.0))
        await asyncio.sleep(0.3)
        waited = not drain.done()  # a run of one minute gets the rest
        now[0] += 271
        t0 = time.monotonic()
        await asyncio.wait_for(drain, 5)
        return waited, time.monotonic() - t0

    try:
        waited, took = asyncio.run(scenario())
        assert waited and took < 1
    finally:
        gate.set()
        assert drv.done.wait(10)
