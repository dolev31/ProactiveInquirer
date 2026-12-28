"""The caller's HTTP search endpoint: POST {query, k} -> {results: [{id, text, title?, uri?}]}.

Every failure of the endpoint is a ToolResult with is_error=True; only an unusable source
(egress denied) raises, and only from open().
"""

from __future__ import annotations

import json
import logging
import socket
import time as _time
from typing import Any

import httpcore
import httpx
import pytest
from pydantic import SecretStr

from pinq_service import egress
from pinq_service.egress import EgressPolicy, ResolvedTarget
from pinq_service.sources import net
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.http import HttpSearchSource

URL = "https://search.test/v1/search"
CANARY = "canary-cred-4242"
TARGET = ResolvedTarget("https", "search.test", 443, ("203.0.113.7",))


class Checker:
    def __init__(self) -> None:
        self.checked: list[str] = []

    def check(self, url: str, *, timeout_s: float | None = None) -> ResolvedTarget:
        self.checked.append(url)
        return TARGET


def _source(handler: Any, *, cap: int = 65536, seen: list | None = None) -> HttpSearchSource:
    def factory(target: ResolvedTarget) -> httpx.BaseTransport:
        if seen is not None:
            seen.append(target)
        return httpx.MockTransport(handler)

    src = HttpSearchSource(
        "http:kb",
        URL,
        {"Authorization": SecretStr(f"Bearer {CANARY}")},
        egress=Checker(),
        max_output_bytes=cap,
        transport_factory=factory,
    )
    src.open()
    return src


def _ok(results: list[dict], **kw: Any) -> Any:
    return lambda req: httpx.Response(200, json={"results": results}, **kw)


def _call(src: HttpSearchSource, query: str = "who?", k: int | None = 3) -> Any:
    args: dict[str, Any] = {"query": query}
    if k is not None:
        args["k"] = k
    return src.call(ToolCall(src.name, "search", args), timeout_s=2.0)


# --------------------------------------------------------------------------- open


def test_open_checks_egress_and_returns_one_read_only_search() -> None:
    seen: list = []
    src = _source(_ok([]), seen=seen)
    (spec,) = src.open()
    assert (spec.source, spec.name, spec.kind, spec.query_arg) == (
        "http:kb",
        "search",
        "search",
        "query",
    )
    assert spec.read_only and spec.usable
    assert seen == [TARGET]  # the transport is built for the CHECKED target


def test_egress_denial_is_a_source_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(host: str, port: Any, *a: Any, **kw: Any) -> list:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]

    monkeypatch.setattr(egress.socket, "getaddrinfo", fake)
    src = HttpSearchSource(
        "http:kb", URL, {}, egress=EgressPolicy(resolver="system"), max_output_bytes=100
    )
    with pytest.raises(SourceError, match="non-public"):
        src.open()


def test_plain_http_is_a_source_error() -> None:
    src = HttpSearchSource(
        "http:kb",
        "http://search.test/",
        {},
        egress=EgressPolicy(resolver="system"),
        max_output_bytes=100,
    )
    with pytest.raises(SourceError):
        src.open()


def test_a_call_before_open_is_an_error() -> None:
    src = HttpSearchSource("http:kb", URL, {}, egress=Checker(), max_output_bytes=100)
    res = src.call(ToolCall("http:kb", "search", {"query": "x"}), timeout_s=1.0)
    assert res.is_error and "not open" in res.error


def test_default_transport_is_pinned_to_the_checked_target() -> None:
    from pinq_service.sources import net

    src = HttpSearchSource("http:kb", URL, {}, egress=Checker(), max_output_bytes=100)
    src.open()
    client = src._client
    assert client is not None and client.follow_redirects is False
    assert isinstance(client._transport._pool._network_backend, net.PinnedBackend)
    src.close()


# --------------------------------------------------------------------------- happy path


def test_happy_path_posts_query_and_k_and_maps_results() -> None:
    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"id": "a1", "text": "Alpha text", "title": "Alpha", "uri": "https://k/a1"},
                    {"id": 7, "text": "Seven", "score": 0.3},  # integer id, extra key ignored
                ]
            },
        )

    res = _call(_source(handler), "capital of France", 3)
    assert not res.is_error, res.error
    assert json.loads(sent[0].content) == {"query": "capital of France", "k": 3}
    assert sent[0].method == "POST" and str(sent[0].url) == URL
    assert sent[0].headers["authorization"] == f"Bearer {CANARY}"
    assert [(i.doc_id, i.text, i.title, i.uri) for i in res.items] == [
        ("a1", "Alpha text", "Alpha", "https://k/a1"),
        ("7", "Seven", "", None),
    ]
    assert res.elapsed_ms >= 0


def test_k_defaults_to_five_and_extra_results_are_cut() -> None:
    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(
            200, json={"results": [{"id": str(i), "text": f"t{i}"} for i in range(9)]}
        )

    res = _call(_source(handler), k=None)
    assert json.loads(sent[0].content)["k"] == 5
    assert len(res.items) == 5


def test_empty_results_are_not_an_error() -> None:
    res = _call(_source(_ok([])))
    assert not res.is_error and res.items == ()


# --------------------------------------------------------------------------- failures


def test_server_error_is_an_error_result() -> None:
    res = _call(_source(lambda r: httpx.Response(500, text="boom")))
    assert res.is_error and "HTTP 500" in res.error and res.items == ()


def test_redirect_is_not_followed() -> None:
    hits: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hits.append(str(req.url))
        return httpx.Response(307, headers={"Location": "https://169.254.169.254/latest"})

    res = _call(_source(handler))
    assert res.is_error and "redirect" in res.error
    assert hits == [URL]


@pytest.mark.parametrize("exc", [httpx.ReadTimeout, httpx.ConnectTimeout, httpx.PoolTimeout])
def test_timeout_is_an_error_result(exc: type[Exception]) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise exc("slow", request=req)

    res = _call(_source(handler))
    assert res.is_error and res.error == "timeout"


def test_connection_failure_is_an_error_result() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    res = _call(_source(handler))
    assert res.is_error and "ConnectError" in res.error


def test_a_slow_drip_body_hits_the_total_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from pinq_service.sources import http as http_mod

    now = [100.0]
    monkeypatch.setattr(http_mod.time, "monotonic", lambda: now[0])

    def drip() -> Any:
        for _ in range(100):
            now[0] += 0.5  # every chunk arrives within the read timeout, the total does not
            yield b" "

    res = _call(_source(lambda r: httpx.Response(200, content=drip())))
    assert res.is_error and res.error == "timeout"


def test_declared_oversize_body_is_an_error() -> None:
    res = _call(_source(_ok([{"id": "a", "text": "x" * 500}]), cap=200))
    assert res.is_error and "exceeds 200 bytes" in res.error


def test_streamed_oversize_body_is_an_error_and_reading_stops() -> None:
    produced: list[int] = []

    def body() -> Any:
        for i in range(10_000):
            produced.append(i)
            yield b"x" * 100

    res = _call(_source(lambda r: httpx.Response(200, content=body()), cap=1000))
    assert res.is_error and "exceeds 1000 bytes" in res.error
    assert len(produced) < 20


def test_identity_is_requested_and_an_encoded_body_is_refused() -> None:
    import gzip

    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        raw = gzip.compress(json.dumps({"results": [{"id": "a", "text": "t"}]}).encode())
        return httpx.Response(200, content=raw, headers={"Content-Encoding": "gzip"})

    res = _call(_source(handler))
    assert sent[0].headers["accept-encoding"] == "identity"
    assert res.is_error and "gzip" in res.error


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"\xff\xfe\x00garbage",
        b"[" * 60000 + b"]" * 60000,  # nesting deep enough to exhaust the parser's recursion
    ],
)
def test_malformed_json_is_an_error(body: bytes) -> None:
    res = _call(_source(lambda r: httpx.Response(200, content=body), cap=200_000))
    assert res.is_error and "JSON" in res.error


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"items": []},
        {"results": {}},
        {"results": ["x"]},
        {"results": [{"id": "a"}]},
        {"results": [{"text": "t"}]},
        {"results": [{"id": "", "text": "t"}]},
        {"results": [{"id": True, "text": "t"}]},
        {"results": [{"id": 1.5, "text": "t"}]},
        {"results": [{"id": "a", "text": 3}]},
        {"results": [{"id": "a", "text": "t", "title": 3}]},
        {"results": [{"id": "a", "text": "t", "uri": ["x"]}]},
    ],
)
def test_schema_violations_are_errors(payload: Any) -> None:
    res = _call(_source(lambda r: httpx.Response(200, json=payload)))
    assert res.is_error and "schema" in res.error and res.items == ()


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("other", {"query": "x"}),
        ("search", {}),
        ("search", {"query": ""}),
        ("search", {"query": "x", "k": 0}),
        ("search", {"query": "x", "k": "5"}),
        ("search", {"query": "x", "k": False}),
        ("search", {"query": "x", "verbose": True}),
    ],
)
def test_bad_calls_are_errors_and_send_nothing(tool: str, args: dict) -> None:
    sent: list = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(200, json={"results": []})

    src = _source(handler)
    res = src.call(ToolCall(src.name, tool, args), timeout_s=1.0)
    assert res.is_error and sent == []


# --------------------------------------------------------------------------- secrets


def test_header_values_never_reach_logs_or_repr(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    src = _source(lambda r: httpx.Response(500))
    _call(src)
    src2 = _source(_ok([{"id": "a", "text": "t"}]))
    res = _call(src2)
    assert CANARY not in caplog.text
    assert CANARY not in repr(src) and CANARY not in repr(res)
    assert CANARY not in str(vars(src).get("_headers"))


def test_close_is_idempotent() -> None:
    src = _source(_ok([]))
    src.close()
    src.close()
    res = _call(src)
    assert res.is_error


def test_service_owned_headers_cannot_be_overridden() -> None:
    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(200, json={"results": []})

    src = HttpSearchSource(
        "http:kb",
        URL,
        {
            "accept": SecretStr("text/html"),
            "Content-Type": SecretStr("text/plain"),
            "ACCEPT-ENCODING": SecretStr("gzip"),
            "X-Tenant": SecretStr("t1"),
        },
        egress=Checker(),
        max_output_bytes=1000,
        transport_factory=lambda t: httpx.MockTransport(handler),
    )
    src.open()
    assert not _call(src).is_error
    h = sent[0].headers
    assert h.get_list("accept") == ["application/json"]
    assert h.get_list("content-type") == ["application/json"]
    assert h.get_list("accept-encoding") == ["identity"]
    assert h["x-tenant"] == "t1"


def test_dns_resolution_is_inside_the_open_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    def slow(*a: Any, **kw: Any) -> list:
        time.sleep(3.0)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.7", 443))]

    monkeypatch.setattr(egress.socket, "getaddrinfo", slow)
    src = HttpSearchSource(
        "http:kb",
        URL,
        {},
        egress=EgressPolicy(resolver="system"),
        max_output_bytes=100,
        open_timeout_s=0.3,
    )
    t0 = time.monotonic()
    with pytest.raises(SourceError, match="DNS"):
        src.open()
    assert time.monotonic() - t0 < 1.0


def test_http_connection_pool_is_small() -> None:
    src = HttpSearchSource("http:kb", URL, {}, egress=Checker(), max_output_bytes=100)
    src.open()
    assert src._client is not None and src._client._transport._pool._max_connections == 16
    assert src.max_concurrency == 16
    src.close()


def test_open_after_close_is_a_source_error() -> None:
    src = _source(_ok([]))
    src.close()
    with pytest.raises(SourceError, match="closed"):
        src.open()


# --------------------------------------------------------------------------- total deadline


class _DripStream(httpcore.NetworkStream):
    """A server that sends a status line, then one header every 0.3 s, forever."""

    def __init__(self) -> None:
        self.started = False

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if not self.started:
            self.started = True
            return b"HTTP/1.1 200 OK\r\n"
        if timeout is not None and timeout < 0.3:
            _time.sleep(max(timeout, 0))
            raise httpcore.ReadTimeout("timed out")
        _time.sleep(0.3)
        return b"X-Drip: 1\r\n"

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        pass

    def close(self) -> None:
        pass

    def start_tls(self, *a: Any, **kw: Any) -> httpcore.NetworkStream:
        return self

    def get_extra_info(self, info: str) -> Any:
        return None


class _Backend(httpcore.NetworkBackend):
    def __init__(self, *, blackhole: bool = False, refuse: bool = False) -> None:
        self.dialled: list[tuple[str, float | None]] = []
        self.blackhole, self.refuse = blackhole, refuse

    def connect_tcp(self, host: str, port: int, timeout: float | None = None, **kw: Any):
        self.dialled.append((host, timeout))
        if self.refuse:
            raise httpcore.ConnectError("refused")
        if self.blackhole:
            _time.sleep(timeout if timeout is not None else 30)
            raise httpcore.ConnectTimeout("timed out")
        return _DripStream()

    def connect_unix_socket(self, *a: Any, **kw: Any):
        raise AssertionError


def _pinned_source(backend: _Backend, addresses: tuple[str, ...]) -> HttpSearchSource:
    target = ResolvedTarget("https", "search.test", 443, addresses)

    class Fixed:
        def check(self, url: str, *, timeout_s: float | None = None) -> ResolvedTarget:
            return target

    src = HttpSearchSource(
        "http:kb",
        URL,
        {},
        egress=Fixed(),
        max_output_bytes=10_000,
        transport_factory=lambda t: net.pinned_transport(t, backend=backend),
    )
    src.open()
    return src


def test_a_header_drip_is_bounded_by_the_call_timeout() -> None:
    src = _pinned_source(_Backend(), ("203.0.113.7",))
    t0 = _time.monotonic()
    res = src.call(ToolCall(src.name, "search", {"query": "x"}), timeout_s=1.0)
    assert _time.monotonic() - t0 < 2.0
    assert res.is_error and res.error == "timeout"


def test_blackholed_addresses_share_one_deadline() -> None:
    backend = _Backend(blackhole=True)
    src = _pinned_source(backend, tuple(f"198.51.100.{i}" for i in range(1, 5)))
    t0 = _time.monotonic()
    res = src.call(ToolCall(src.name, "search", {"query": "x"}), timeout_s=1.0)
    elapsed = _time.monotonic() - t0
    assert res.is_error and res.error == "timeout"
    assert 0.9 < elapsed < 1.6, elapsed  # ~1 s, not 4 x 1 s
    assert len(backend.dialled) <= 3


def test_at_most_three_addresses_are_tried() -> None:
    backend = _Backend(refuse=True)
    src = _pinned_source(backend, tuple(f"198.51.100.{i}" for i in range(1, 7)))
    assert _call(src).is_error
    assert [h for h, _ in backend.dialled] == ["198.51.100.1", "198.51.100.2", "198.51.100.3"]
