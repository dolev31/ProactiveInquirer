"""Pinned, redirect-free, capped HTTP transports (DNS-rebinding and SSRF defence).

The fake network backends below stand in for sockets: they record which address was dialled,
which name TLS was started for, and the request bytes, then serve a canned HTTP/1.1 response.
That proves end to end through httpx + httpcore that the connection goes to the CHECKED
address while SNI and the Host header keep the original name, with no network at all.
"""

from __future__ import annotations

import asyncio
import http.server
import os
import threading
from typing import Any

import httpcore
import httpx
import pytest

from pinq_service.egress import ResolvedTarget
from pinq_service.sources import net

OK = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Type: text/plain\r\n\r\nok"
TARGET = ResolvedTarget("https", "search.test", 443, ("203.0.113.7",))


class _Log:
    def __init__(self) -> None:
        self.dialled: list[tuple[str, int]] = []
        self.sni: list[str | None] = []
        self.sent = b""


class FakeStream(httpcore.NetworkStream):
    def __init__(self, log: _Log) -> None:
        self.log, self._reply = log, OK

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        out, self._reply = self._reply, b""
        return out

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.log.sent += buffer

    def close(self) -> None:
        pass

    def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: Any = None):
        self.log.sni.append(server_hostname)
        return self

    def get_extra_info(self, info: str) -> Any:
        return None


class FakeBackend(httpcore.NetworkBackend):
    def __init__(self, fail: frozenset[str] = frozenset()) -> None:
        self.log, self.fail = _Log(), fail

    def connect_tcp(self, host: str, port: int, timeout: Any = None, **kw: Any):
        self.log.dialled.append((host, port))
        if host in self.fail:
            raise httpcore.ConnectError("refused")
        return FakeStream(self.log)

    def connect_unix_socket(self, *a: Any, **kw: Any):
        raise AssertionError("unexpected")


class AsyncFakeStream(httpcore.AsyncNetworkStream):
    def __init__(self, log: _Log) -> None:
        self.log, self._reply = log, OK

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        out, self._reply = self._reply, b""
        return out

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.log.sent += buffer

    async def aclose(self) -> None:
        pass

    async def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout=None):
        self.log.sni.append(server_hostname)
        return self

    def get_extra_info(self, info: str) -> Any:
        return None


class AsyncFakeBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, fail: frozenset[str] = frozenset()) -> None:
        self.log, self.fail = _Log(), fail

    async def connect_tcp(self, host: str, port: int, timeout: Any = None, **kw: Any):
        self.log.dialled.append((host, port))
        if host in self.fail:
            raise httpcore.ConnectError("refused")
        return AsyncFakeStream(self.log)

    async def connect_unix_socket(self, *a: Any, **kw: Any):
        raise AssertionError("unexpected")


def _sync_client(target: ResolvedTarget, backend: FakeBackend) -> httpx.Client:
    return net.pinned_client(target, net.pinned_transport(target, backend=backend))


# --------------------------------------------------------------------------- sync pinning


def test_connects_to_the_checked_address_with_the_original_sni_and_host() -> None:
    backend = FakeBackend()
    with _sync_client(TARGET, backend) as client:
        r = client.get("https://search.test/x")
    assert r.status_code == 200 and r.text == "ok"
    assert backend.log.dialled == [("203.0.113.7", 443)]
    assert backend.log.sni == ["search.test"]
    assert b"\r\nHost: search.test\r\n" in backend.log.sent


def test_falls_back_through_the_checked_addresses_in_order() -> None:
    target = ResolvedTarget("https", "search.test", 443, ("198.51.100.1", "203.0.113.7"))
    backend = FakeBackend(fail=frozenset({"198.51.100.1"}))
    with _sync_client(target, backend) as client:
        assert client.get("https://search.test/").status_code == 200
    assert backend.log.dialled == [("198.51.100.1", 443), ("203.0.113.7", 443)]


def test_all_addresses_failing_is_a_connect_error() -> None:
    backend = FakeBackend(fail=frozenset({"203.0.113.7"}))
    with _sync_client(TARGET, backend) as client, pytest.raises(httpx.ConnectError):
        client.get("https://search.test/")


@pytest.mark.parametrize(
    "url", ["https://other.test/", "https://search.test:8443/", "https://203.0.113.7/"]
)
def test_any_other_origin_is_refused_without_dialling(url: str) -> None:
    backend = FakeBackend()
    with _sync_client(TARGET, backend) as client, pytest.raises(httpx.ConnectError):
        client.get(url)
    assert backend.log.dialled == []


def test_host_comparison_uses_the_idna_spelling() -> None:
    target = ResolvedTarget("https", "bücher.de", 443, ("203.0.113.7",))
    backend = FakeBackend()
    with _sync_client(target, backend) as client:
        assert client.get("https://BÜCHER.de/").status_code == 200
    assert backend.log.sni == ["xn--bcher-kva.de"]


def test_redirects_are_not_followed() -> None:
    hits: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hits.append(str(req.url))
        return httpx.Response(302, headers={"Location": "https://169.254.169.254/"})

    with net.pinned_client(TARGET, httpx.MockTransport(handler)) as client:
        assert client.get("https://search.test/").status_code == 302
    assert hits == ["https://search.test/"]


def test_proxy_environment_never_redirects_the_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    backend = FakeBackend()
    with _sync_client(TARGET, backend) as client:
        assert client.trust_env is False and client.follow_redirects is False
        assert client.get("https://search.test/").status_code == 200
    assert backend.log.dialled == [("203.0.113.7", 443)]


def test_a_target_without_addresses_is_refused() -> None:
    with pytest.raises(ValueError):
        net.pinned_transport(ResolvedTarget("https", "search.test", 443, ()))


def test_the_default_transport_is_pinned() -> None:
    # The production path (no injected backend) must carry the pin, not a default pool.
    t = net.pinned_transport(TARGET)
    assert isinstance(t._pool._network_backend, net.PinnedBackend)
    t2 = net.pinned_async_transport(TARGET)
    assert isinstance(t2._pool._network_backend, net.AsyncPinnedBackend)


# --------------------------------------------------------------------------- async


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_async_client_factory_pins_and_disables_redirects() -> None:
    backend = AsyncFakeBackend()

    async def go() -> httpx.Response:
        factory = net.async_client_factory(
            TARGET, transport_factory=lambda t: net.pinned_async_transport(t, backend=backend)
        )
        async with factory(headers={"X-A": "1"}) as client:
            assert client.follow_redirects is False and client.trust_env is False
            return await client.get("https://search.test/mcp")

    r = _run(go())
    assert r.status_code == 200
    assert backend.log.dialled == [("203.0.113.7", 443)]
    assert backend.log.sni == ["search.test"]
    assert b"\r\nHost: search.test\r\n" in backend.log.sent
    assert b"\r\nX-A: 1\r\n" in backend.log.sent


def test_async_pin_refuses_another_origin() -> None:
    backend = AsyncFakeBackend()

    async def go() -> None:
        factory = net.async_client_factory(
            TARGET, transport_factory=lambda t: net.pinned_async_transport(t, backend=backend)
        )
        async with factory() as client:
            await client.get("https://evil.test/")

    with pytest.raises(httpx.ConnectError):
        _run(go())
    assert backend.log.dialled == []


def test_async_client_factory_default_is_pinned() -> None:
    async def go() -> Any:
        async with net.async_client_factory(TARGET)() as client:
            return client._transport

    capped = _run(go())
    assert isinstance(capped, net.CappedAsyncTransport)
    assert isinstance(capped._inner._pool._network_backend, net.AsyncPinnedBackend)


# --------------------------------------------------------------------------- capping


def _capped(handler: Any, cap: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=net.CappedAsyncTransport(httpx.MockTransport(handler), cap))


def test_a_declared_oversize_body_is_refused_before_reading() -> None:
    async def go() -> None:
        async with _capped(lambda r: httpx.Response(200, content=b"x" * 101), 100) as c:
            await c.get("https://search.test/")

    with pytest.raises(net.ResponseTooLarge):
        _run(go())


def test_a_streamed_oversize_body_stops_at_the_cap() -> None:
    produced: list[int] = []

    async def body() -> Any:
        for i in range(1000):
            produced.append(i)
            yield b"y" * 50

    async def go() -> None:
        async with _capped(lambda r: httpx.Response(200, content=body()), 100) as c:
            await c.get("https://search.test/")

    with pytest.raises(net.ResponseTooLarge):
        _run(go())
    assert len(produced) <= 3  # stopped reading right after the cap, not at the end


def test_a_body_at_the_cap_passes() -> None:
    async def go() -> bytes:
        async with _capped(lambda r: httpx.Response(200, content=b"z" * 100), 100) as c:
            return (await c.get("https://search.test/")).content

    assert _run(go()) == b"z" * 100


# --------------------------------------------------------------------------- integration


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("PINQ_IT") != "1", reason="set PINQ_IT=1")
def test_loopback_socket_is_pinned_and_keeps_the_host_header() -> None:
    """Real sockets: a name that does not resolve anywhere reaches the pinned loopback server."""
    seen: list[str | None] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.headers.get("Host"))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        target = ResolvedTarget("http", "pinned.invalid", port, ("127.0.0.1",))
        with net.pinned_client(target) as client:
            r = client.get(f"http://pinned.invalid:{port}/")
        assert r.status_code == 200 and seen == [f"pinned.invalid:{port}"]
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- encodings


def test_identity_is_forced_and_a_gzip_bomb_is_refused_unread() -> None:
    import gzip

    bomb = gzip.compress(b"0" * (50 * 2**20), 9)  # 50 MiB of zeros in ~50 KB
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["ae"] = req.headers.get("accept-encoding")
        return httpx.Response(200, headers={"content-encoding": "gzip"}, content=bomb)

    async def go() -> int:
        async with httpx.AsyncClient(
            headers={"Accept-Encoding": "gzip, br"},
            transport=net.CappedAsyncTransport(httpx.MockTransport(handler), 2**20),
        ) as c:
            async with c.stream("GET", "https://search.test/") as r:
                got = 0
                async for chunk in r.aiter_bytes():
                    got += len(chunk)
                return got

    with pytest.raises(net.ResponseRefused, match="gzip"):
        _run(go())
    assert seen["ae"] == "identity"


@pytest.mark.parametrize("encoding", ["", "identity", "IDENTITY"])
def test_identity_responses_pass(encoding: str) -> None:
    async def go() -> bytes:
        handler = lambda r: httpx.Response(  # noqa: E731
            200, headers={"content-encoding": encoding}, content=b"ok"
        )
        async with _capped(handler, 100) as c:
            return (await c.get("https://search.test/")).content

    assert _run(go()) == b"ok"


def test_refusals_surface_on_the_first_read_not_in_the_transport() -> None:
    """Raising inside handle_async_request kills the MCP SDK's transport task group (and with
    it the whole session); a refusal must surface where the SDK reads the body."""

    async def go() -> httpx.Response:
        t = net.CappedAsyncTransport(
            httpx.MockTransport(
                lambda r: httpx.Response(200, headers={"content-length": "999"}, content=b"x" * 999)
            ),
            100,
        )
        return await t.handle_async_request(httpx.Request("GET", "https://search.test/"))

    response = _run(go())
    assert response.status_code == 200

    async def read() -> None:
        await response.aread()

    with pytest.raises(net.ResponseTooLarge):
        _run(read())
