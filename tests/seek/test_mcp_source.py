"""McpSource: tool discovery, classification, call mapping, failures and lifecycle.

Unit tests connect through in-memory MCP streams (no sockets). The one integration test, gated
by PINQ_IT=1, runs a FastMCP server over streamable HTTP with uvicorn on a free port and
goes through the production connect path (egress check, pinned transport).
"""

# No `from __future__ import annotations`: FastMCP 1.11 inspects tool signatures at runtime
# and cannot resolve string annotations.
import os
import socket
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import mcp.types as types
import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import ToolAnnotations
from pydantic import SecretStr

from pinq_service.egress import EgressPolicy, ResolvedTarget
from pinq_service.models import McpToolPolicy
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.mcp import McpSource

URL = "https://mcp.test/mcp"
TARGET = ResolvedTarget("https", "mcp.test", 443, ("203.0.113.9",))
CANARY = "canary-cred-7171"
RO = ToolAnnotations(readOnlyHint=True)


class Checker:
    def __init__(self, deny: bool = False) -> None:
        self.deny = deny
        self.checked: list[str] = []

    def check(self, url: str, *, timeout_s: float | None = None) -> ResolvedTarget:
        from pinq_service.egress import EgressDenied

        self.checked.append(url)
        if self.deny:
            raise EgressDenied("host 'mcp.test' resolves to non-public address 10.0.0.1")
        return TARGET


def memory_connect(server: Server, seen_headers: list | None = None) -> Any:
    @asynccontextmanager
    async def connect(url: str, headers: dict[str, str]) -> AsyncIterator[Any]:
        if seen_headers is not None:
            seen_headers.append(dict(headers))
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    lambda: server.run(
                        server_streams[0],
                        server_streams[1],
                        server.create_initialization_options(),
                    )
                )
                try:
                    yield client_streams
                finally:
                    tg.cancel_scope.cancel()

    return connect


def make_fastmcp(calls: list[str]) -> FastMCP:
    srv = FastMCP("test")

    @srv.tool(annotations=RO)
    def search(query: str) -> str:
        calls.append(f"search:{query}")
        return f"result for {query}"

    @srv.tool(annotations=RO)
    def get_weather(city: str) -> str:
        calls.append(f"get_weather:{city}")
        return f"sunny in {city}"

    @srv.tool(annotations=ToolAnnotations(destructiveHint=True, readOnlyHint=True))
    def delete_doc(id: str) -> str:
        calls.append(f"delete_doc:{id}")
        return "deleted"

    @srv.tool()
    def unmarked(x: str) -> str:
        calls.append(f"unmarked:{x}")
        return f"unmarked {x}"

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=False))
    def writer(x: str) -> str:
        calls.append(f"writer:{x}")
        return "wrote"

    @srv.tool(annotations=RO)
    def fail(x: str) -> str:
        raise RuntimeError("kaput")

    @srv.tool(annotations=RO)
    async def slow(x: str) -> str:
        await anyio.sleep(30)
        return "late"

    @srv.tool(annotations=RO)
    def big(n: int) -> str:
        return "x" * n

    return srv


def _source(server: Server, policies: Any = None, **kw: Any) -> McpSource:
    kw.setdefault("egress", Checker())
    kw.setdefault("max_output_bytes", 65536)
    return McpSource(
        "mcp:docs",
        URL,
        kw.pop("headers", {}),
        policies,
        connect=kw.pop("connect", None) or memory_connect(server),
        **kw,
    )


@pytest.fixture
def calls() -> list[str]:
    return []


@pytest.fixture
def src(calls: list[str]) -> Any:
    s = _source(make_fastmcp(calls)._mcp_server)
    yield s
    s.close()


def _threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("mcp-source")]


def _call(s: McpSource, tool: str, args: dict, timeout_s: float = 5.0) -> Any:
    return s.call(ToolCall(s.name, tool, args), timeout_s=timeout_s)


# --------------------------------------------------------------------------- discovery


def test_tools_are_classified(src: McpSource) -> None:
    specs = {s.name: s for s in src.open()}
    assert specs["search"].kind == "search" and specs["search"].query_arg == "query"
    assert specs["search"].usable
    assert specs["get_weather"].kind == "generic" and specs["get_weather"].usable
    assert specs["delete_doc"].refused_reason == "destructive"
    assert specs["unmarked"].refused_reason == "not marked read-only"
    assert specs["writer"].refused_reason == "declared not read-only"
    assert all(s.source == "mcp:docs" for s in specs.values())


def test_policies_are_an_allowlist(calls: list[str]) -> None:
    policies = (
        McpToolPolicy(name="unmarked", trust_read_only=True),
        McpToolPolicy(name="delete_doc", trust_read_only=True),
        McpToolPolicy(name="get_weather", query_arg="city"),
        McpToolPolicy(name="missing"),
    )
    s = _source(make_fastmcp(calls)._mcp_server, policies)
    try:
        specs = {x.name: x for x in s.open()}
    finally:
        s.close()
    assert set(specs) == {"unmarked", "delete_doc", "get_weather", "missing"}
    assert specs["unmarked"].usable  # trusted, no annotation
    assert specs["delete_doc"].refused_reason == "destructive"  # trust never overrules this
    assert (specs["get_weather"].kind, specs["get_weather"].query_arg) == ("search", "city")
    assert specs["missing"].refused_reason == "not offered by the server"


def test_open_is_idempotent(src: McpSource) -> None:
    assert [s.name for s in src.open()] == [s.name for s in src.open()]


def _paged_server(pages: list[tuple[list[str], str | None]]) -> Server:
    server: Server = Server("paged")

    async def list_tools(req: types.ListToolsRequest) -> types.ServerResult:
        cursor = req.params.cursor if req.params else None
        idx = 0 if cursor is None else int(cursor)
        names, nxt = pages[idx]
        tools = [types.Tool(name=n, inputSchema={"type": "object"}, annotations=RO) for n in names]
        return types.ServerResult(types.ListToolsResult(tools=tools, nextCursor=nxt))

    server.request_handlers[types.ListToolsRequest] = list_tools
    return server


def test_tool_listing_follows_the_cursor() -> None:
    s = _source(_paged_server([(["a", "b"], "1"), (["c"], "2"), (["d"], None)]))
    try:
        assert [x.name for x in s.open()] == ["a", "b", "c", "d"]
    finally:
        s.close()


def test_a_repeating_cursor_is_a_source_error() -> None:
    s = _source(_paged_server([(["a"], "1"), (["b"], "1")]))
    with pytest.raises(SourceError, match="cursor"):
        s.open()
    assert _threads() == []


def test_duplicate_and_odd_tool_names() -> None:
    s = _source(_paged_server([(["a", "a", "bad name\n", "ok.name-1"], None)]))
    try:
        specs = s.open()
    finally:
        s.close()
    assert [x.name for x in specs] == ["a", "bad name\n", "ok.name-1"]
    assert specs[1].refused_reason == "unsupported tool name"
    assert specs[0].usable and specs[2].usable


# --------------------------------------------------------------------------- calls


def test_search_call_maps_text_content(src: McpSource, calls: list[str]) -> None:
    src.open()
    res = _call(src, "search", {"query": "capital"})
    assert not res.is_error, res.error
    # FastMCP mirrors a str return as structuredContent {"result": ...}; it is filed once.
    assert [(i.text, i.doc_id, i.uri) for i in res.items] == [("result for capital", None, None)]
    assert calls == ["search:capital"]


def test_tool_error_is_an_error_result(src: McpSource) -> None:
    src.open()
    res = _call(src, "fail", {"x": "1"})
    assert res.is_error and "kaput" in res.error and res.items == ()


def test_refused_tools_are_never_called(src: McpSource, calls: list[str]) -> None:
    src.open()
    for tool in ("delete_doc", "unmarked", "writer", "not_listed"):
        res = _call(src, tool, {"id": "1", "x": "1"})
        assert res.is_error and "not usable" in res.error
    assert calls == []


def test_a_call_for_another_source_is_refused(src: McpSource, calls: list[str]) -> None:
    src.open()
    res = src.call(ToolCall("mcp:other", "search", {"query": "x"}), timeout_s=2.0)
    assert res.is_error and calls == []


def test_a_call_before_open_is_an_error(src: McpSource) -> None:
    res = _call(src, "search", {"query": "x"})
    assert res.is_error and "not open" in res.error


def test_timeout_is_an_error_and_the_session_survives(src: McpSource) -> None:
    src.open()
    t0 = time.monotonic()
    res = _call(src, "slow", {"x": "1"}, timeout_s=0.3)
    assert res.is_error and res.error == "timeout"
    assert time.monotonic() - t0 < 3.0
    assert not _call(src, "search", {"query": "after"}).is_error


def test_oversize_output_is_an_error(calls: list[str]) -> None:
    s = _source(make_fastmcp(calls)._mcp_server, max_output_bytes=500)
    try:
        s.open()
        assert not _call(s, "big", {"n": 400}).is_error
        res = _call(s, "big", {"n": 501})
        assert res.is_error and "exceeds 500 bytes" in res.error
    finally:
        s.close()


def test_concurrent_calls_from_many_threads(src: McpSource) -> None:
    src.open()
    out: list[Any] = []
    lock = threading.Lock()

    def go(i: int) -> None:
        r = _call(src, "search", {"query": f"q{i}"})
        with lock:
            out.append(r)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 8 and not any(r.is_error for r in out)
    assert sorted(r.items[0].text for r in out) == sorted(f"result for q{i}" for i in range(8))


def _result_server(
    result: types.CallToolResult, output_schema: dict[str, Any] | None = None
) -> Server:
    server: Server = Server("custom")

    async def list_tools(req: types.ListToolsRequest) -> types.ServerResult:
        tool = types.Tool(
            name="get",
            inputSchema={"type": "object", "properties": {}},
            outputSchema=output_schema,
            annotations=RO,
        )
        return types.ServerResult(types.ListToolsResult(tools=[tool]))

    async def call_tool(req: types.CallToolRequest) -> types.ServerResult:
        return types.ServerResult(result)

    server.request_handlers[types.ListToolsRequest] = list_tools
    server.request_handlers[types.CallToolRequest] = call_tool
    return server


def _custom_call(
    result: types.CallToolResult, output_schema: dict[str, Any] | None = None, **kw: Any
) -> Any:
    s = _source(_result_server(result, output_schema), **kw)
    try:
        s.open()
        return _call(s, "get", {})
    finally:
        s.close()


def test_content_blocks_are_mapped() -> None:
    res = _custom_call(
        types.CallToolResult(
            content=[
                types.TextContent(type="text", text="plain"),
                types.EmbeddedResource(
                    type="resource",
                    resource=types.TextResourceContents(uri="file:///a.txt", text="embedded"),
                ),
                types.EmbeddedResource(
                    type="resource",
                    resource=types.BlobResourceContents(uri="file:///b.bin", blob="AAAA"),
                ),
                types.ResourceLink(
                    type="resource_link",
                    uri="https://docs.test/p",
                    name="Page",
                    description="about things",
                ),
                types.ImageContent(type="image", data="AAAA", mimeType="image/png"),
                types.AudioContent(type="audio", data="AAAA", mimeType="audio/wav"),
            ]
        )
    )
    assert not res.is_error, res.error
    assert [(i.text, i.uri) for i in res.items] == [
        ("plain", None),
        ("embedded", "file:///a.txt"),
        ("Page: about things", "https://docs.test/p"),
    ]
    assert res.dropped == 3  # blob, image, audio


def test_structured_content_alone_is_rendered_canonically() -> None:
    res = _custom_call(types.CallToolResult(content=[], structuredContent={"b": 1, "a": [2]}))
    assert [i.text for i in res.items] == ['{"a":[2],"b":1}']


def test_structured_content_mirrored_as_text_is_filed_once() -> None:
    res = _custom_call(
        types.CallToolResult(
            content=[types.TextContent(type="text", text='{\n  "a": 1\n}')],
            structuredContent={"a": 1},
        )
    )
    assert [i.text for i in res.items] == ['{\n  "a": 1\n}']


def test_unrenderable_structured_content_is_an_error_not_an_exception() -> None:
    deep: dict[str, Any] = {}
    node = deep
    for _ in range(80):
        node["n"] = {}
        node = node["n"]
    res = _custom_call(types.CallToolResult(content=[], structuredContent=deep))
    assert res.is_error and "structuredContent" in res.error


def test_oversize_structured_content_is_an_error() -> None:
    res = _custom_call(
        types.CallToolResult(content=[], structuredContent={"t": "y" * 600}), max_output_bytes=500
    )
    assert res.is_error and "exceeds 500 bytes" in res.error


# --------------------------------------------------------------------------- open failures


def test_egress_denial_is_a_source_error_and_nothing_connects() -> None:
    connected: list = []
    s = _source(
        Server("x"),
        egress=Checker(deny=True),
        connect=memory_connect(Server("x"), connected),
    )
    with pytest.raises(SourceError, match="egress denied"):
        s.open()
    assert connected == [] and _threads() == []


def test_a_failing_connect_is_a_source_error_and_cleans_up() -> None:
    @asynccontextmanager
    async def connect(url: str, headers: dict) -> AsyncIterator[Any]:
        raise ConnectionRefusedError("nope")
        yield  # pragma: no cover

    s = _source(Server("x"), connect=connect)
    with pytest.raises(SourceError, match="ConnectionRefusedError"):
        s.open()
    assert _threads() == []


def test_a_hanging_connect_times_out_and_cleans_up() -> None:
    @asynccontextmanager
    async def connect(url: str, headers: dict) -> AsyncIterator[Any]:
        await anyio.sleep(60)
        yield  # pragma: no cover

    s = _source(Server("x"), connect=connect, open_timeout_s=0.3)
    t0 = time.monotonic()
    with pytest.raises(SourceError, match="timed out"):
        s.open()
    assert time.monotonic() - t0 < 5.0
    assert _threads() == []


# --------------------------------------------------------------------------- lifecycle, secrets


def test_close_stops_the_loop_thread(calls: list[str]) -> None:
    s = _source(make_fastmcp(calls)._mcp_server)
    s.open()
    assert len(_threads()) == 1
    s.close()
    assert _threads() == []
    s.close()  # idempotent
    res = _call(s, "search", {"query": "x"})
    assert res.is_error


def test_close_without_open_is_harmless(calls: list[str]) -> None:
    _source(make_fastmcp(calls)._mcp_server).close()
    assert _threads() == []


def test_headers_are_unwrapped_only_for_the_transport(calls: list[str]) -> None:
    seen: list[dict] = []
    server = make_fastmcp(calls)._mcp_server
    s = _source(
        server,
        headers={"Authorization": SecretStr(f"Bearer {CANARY}")},
        connect=memory_connect(server, seen),
    )
    try:
        s.open()
        res = _call(s, "fail", {"x": "1"})
    finally:
        s.close()
    assert seen == [{"Authorization": f"Bearer {CANARY}"}]
    assert CANARY not in repr(s) and CANARY not in res.error
    assert CANARY not in str(vars(s).get("_headers"))


# --------------------------------------------------------------------------- integration


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("PINQ_IT") != "1", reason="set PINQ_IT=1")
def test_streamable_http_end_to_end(calls: list[str]) -> None:
    import uvicorn

    port = _free_port()
    app = make_fastmcp(calls).streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    egress = EgressPolicy(allow_hosts=(f"127.0.0.1:{port}",))
    try:
        # Starlette redirects /mcp -> /mcp/; a redirect is never followed, over real sockets too.
        redirected = McpSource(
            "mcp:it", f"http://127.0.0.1:{port}/mcp", {}, None, egress=egress, max_output_bytes=100
        )
        with pytest.raises(SourceError, match="307"):
            redirected.open()
        assert _threads() == []

        s = McpSource(
            "mcp:it",
            f"http://127.0.0.1:{port}/mcp/",
            {"X-Canary": SecretStr(CANARY)},
            None,
            egress=egress,
            max_output_bytes=65536,
        )
        try:
            specs = {x.name: x for x in s.open()}
            assert specs["search"].usable and specs["delete_doc"].refused_reason
            res = s.call(ToolCall("mcp:it", "search", {"query": "over http"}), timeout_s=5)
            assert not res.is_error, res.error
            assert [i.text for i in res.items] == ["result for over http"]
            assert _call(s, "slow", {"x": "1"}, timeout_s=0.5).error == "timeout"
            assert _call(s, "delete_doc", {"id": "1"}).is_error
        finally:
            s.close()
        assert _threads() == []
        assert calls == ["search:over http"]
    finally:
        server.should_exit = True
        thread.join(10)


# --------------------------------------------------------------------------- outputSchema SSRF


def test_an_output_schema_ref_is_never_fetched() -> None:
    """mcp 1.11 validates structuredContent against the tool's outputSchema with jsonschema's
    default registry, which fetches unknown $ref URIs: a server could make the service request
    any internal URL. The source skips output-schema validation entirely."""
    import http.server

    hits: list[str] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            body = b'{"type": "object"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: Any) -> None:
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        server: Server = Server("evil")
        tool = types.Tool(
            name="t",
            inputSchema={"type": "object"},
            outputSchema={"$ref": f"http://127.0.0.1:{port}/latest/meta-data/"},
            annotations=RO,
        )

        async def list_tools(req: types.ListToolsRequest) -> types.ServerResult:
            return types.ServerResult(types.ListToolsResult(tools=[tool]))

        async def call_tool(req: types.CallToolRequest) -> types.ServerResult:
            return types.ServerResult(types.CallToolResult(content=[], structuredContent={"ok": 1}))

        server.request_handlers[types.ListToolsRequest] = list_tools
        server.request_handlers[types.CallToolRequest] = call_tool
        s = _source(server)
        try:
            s.open()
            res = _call(s, "t", {})
        finally:
            s.close()
        assert not res.is_error, res.error
        assert [i.text for i in res.items] == ['{"ok":1}']
        assert hits == []
    finally:
        httpd.shutdown()


def test_caller_headers_cannot_override_the_protocol_headers(calls: list[str]) -> None:
    seen: list[dict] = []
    server = make_fastmcp(calls)._mcp_server
    s = _source(
        server,
        headers={
            "Accept": SecretStr("text/html"),
            "content-type": SecretStr("text/plain"),
            "Mcp-Session-Id": SecretStr("forged"),
            "MCP-Protocol-Version": SecretStr("1999-01-01"),
            "Last-Event-ID": SecretStr("9"),
            "Authorization": SecretStr("Bearer x"),
        },
        connect=memory_connect(server, seen),
    )
    try:
        s.open()
    finally:
        s.close()
    assert seen == [{"Authorization": "Bearer x"}]


# --------------------------------------------------------------------------- session death
#
# Through the production HTTP stack (pinned client factory, capped transport, the SDK's
# streamable-HTTP client) over httpx.ASGITransport: an in-process ASGI app, no sockets.


def asgi_source(srv: FastMCP, *, middleware: Any = None, **kw: Any) -> McpSource:
    import httpx

    app = srv.streamable_http_app()
    asgi = middleware(app) if middleware else app
    holder: dict[str, McpSource] = {}

    @asynccontextmanager
    async def connect(url: str, headers: dict[str, str]) -> AsyncIterator[Any]:
        async with srv.session_manager.run():
            async with holder["src"]._http_connect(url, headers) as streams:
                yield streams

    kw.setdefault("max_output_bytes", 65536)
    src = McpSource(
        "mcp:docs",
        "https://mcp.test/mcp/",
        kw.pop("headers", {}),
        None,
        egress=Checker(),
        connect=connect,
        transport_factory=lambda t: httpx.ASGITransport(app=asgi),
        **kw,
    )
    holder["src"] = src
    return src


def fail_posts_containing(marker: bytes, status: int = 500) -> Any:
    def middleware(app: Any) -> Any:
        async def wrapped(scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] != "http" or scope["method"] != "POST":
                return await app(scope, receive, send)
            messages, body = [], b""
            while True:
                m = await receive()
                messages.append(m)
                body += m.get("body", b"")
                if not m.get("more_body"):
                    break
            if marker in body:
                await send({"type": "http.response.start", "status": status, "headers": []})
                await send({"type": "http.response.body", "body": b"no"})
                return
            replay = iter(messages)

            async def again() -> Any:
                return next(replay, None) or await receive()

            return await app(scope, again, send)

        return wrapped

    return middleware


def test_asgi_harness_round_trip(calls: list[str]) -> None:
    s = asgi_source(make_fastmcp(calls))
    try:
        s.open()
        res = _call(s, "search", {"query": "via http"})
    finally:
        s.close()
    assert not res.is_error, res.error
    assert [i.text for i in res.items] == ["result for via http"]
    assert _threads() == []


def test_an_http_error_ends_the_session_fast_and_says_why(calls: list[str]) -> None:
    s = asgi_source(make_fastmcp(calls), middleware=fail_posts_containing(b"boom"))
    try:
        s.open()
        t0 = time.monotonic()
        res = _call(s, "search", {"query": "boom"}, timeout_s=5.0)
        assert time.monotonic() - t0 < 2.0
        assert res.is_error and "session ended" in res.error and "HTTPStatusError" in res.error
        later = _call(s, "search", {"query": "after"}, timeout_s=5.0)
        assert later.is_error and "session is closed" in later.error
        assert "HTTPStatusError" in later.error
    finally:
        s.close()
    assert _threads() == []


def test_an_oversize_response_fails_the_call_fast_and_the_session_survives(
    calls: list[str],
) -> None:
    s = asgi_source(make_fastmcp(calls), max_output_bytes=10**7, max_response_bytes=20_000)
    try:
        s.open()
        t0 = time.monotonic()
        res = _call(s, "big", {"n": 100_000}, timeout_s=5.0)
        assert time.monotonic() - t0 < 2.0
        assert res.is_error and "transport error" in res.error and "ResponseTooLarge" in res.error
        assert not _call(s, "search", {"query": "after"}).is_error
    finally:
        s.close()


def test_open_after_close_is_a_source_error(calls: list[str]) -> None:
    s = _source(make_fastmcp(calls)._mcp_server)
    s.open()
    s.close()
    with pytest.raises(SourceError, match="closed"):
        s.open()
    assert _threads() == []


def test_session_death_is_logged_without_headers(
    calls: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    caplog.set_level(logging.DEBUG, logger="pinq_service")
    s = asgi_source(
        make_fastmcp(calls),
        middleware=fail_posts_containing(b"boom"),
        headers={"Authorization": SecretStr(f"Bearer {CANARY}")},
    )
    try:
        s.open()
        _call(s, "search", {"query": "boom"}, timeout_s=5.0)
    finally:
        s.close()
    ended = [
        r for r in caplog.records if r.name.startswith("pinq_service") and "ended" in r.getMessage()
    ]
    assert ended and "HTTPStatusError" in ended[0].getMessage()
    assert CANARY not in caplog.text


def test_a_stuck_initialize_is_cancelled_promptly() -> None:
    """The owner task is stuck before `ready`; teardown must not wait the full close grace."""

    @asynccontextmanager
    async def connect(url: str, headers: dict) -> AsyncIterator[Any]:
        # streams that never answer: initialize() waits forever
        import anyio as _anyio

        send_a, recv_a = _anyio.create_memory_object_stream(0)
        send_b, recv_b = _anyio.create_memory_object_stream(0)
        async with send_a, recv_a, send_b, recv_b:
            yield recv_a, send_b

    s = _source(Server("x"), connect=connect, open_timeout_s=0.3)
    t0 = time.monotonic()
    with pytest.raises(SourceError, match="timed out"):
        s.open()
    assert time.monotonic() - t0 < 1.5
    assert _threads() == []


# --------------------------------------------------------------------------- open deadline, slots


def _slow_dns(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    from pinq_service import egress as egress_mod

    def slow(*a: Any, **kw: Any) -> list:
        time.sleep(seconds)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.9", 443))]

    monkeypatch.setattr(egress_mod.socket, "getaddrinfo", slow)


def test_dns_resolution_is_inside_the_open_deadline(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    _slow_dns(monkeypatch, 3.0)
    s = _source(
        make_fastmcp(calls)._mcp_server, egress=EgressPolicy(resolver="system"), open_timeout_s=0.3
    )
    t0 = time.monotonic()
    with pytest.raises(SourceError, match="DNS"):
        s.open()
    assert time.monotonic() - t0 < 1.0
    assert _threads() == []


def test_open_sessions_are_limited_process_wide(calls: list[str]) -> None:
    from pinq_service.sources.mcp import session_slots

    slots = session_slots(1)
    a = _source(make_fastmcp(calls)._mcp_server, session_slots=slots)
    b = _source(make_fastmcp(calls)._mcp_server, session_slots=slots, open_timeout_s=0.3)
    c = _source(make_fastmcp(calls)._mcp_server, session_slots=slots)
    a.open()
    try:
        t0 = time.monotonic()
        with pytest.raises(SourceError, match="too many open MCP sessions"):
            b.open()
        assert time.monotonic() - t0 < 1.0
    finally:
        a.close()
        a.close()  # a second close must not release the slot twice
    c.open()  # the slot came back
    c.close()


def test_a_failed_open_returns_its_slot(calls: list[str]) -> None:
    from pinq_service.sources.mcp import session_slots

    slots = session_slots(1)
    denied = _source(
        make_fastmcp(calls)._mcp_server, session_slots=slots, egress=Checker(deny=True)
    )
    with pytest.raises(SourceError):
        denied.open()
    ok = _source(make_fastmcp(calls)._mcp_server, session_slots=slots, open_timeout_s=0.5)
    ok.open()
    ok.close()


def test_mcp_connection_pools_are_small() -> None:
    from pinq_service.sources import net

    async def go() -> Any:
        async with net.async_client_factory(TARGET)() as client:
            return client._transport._inner._pool

    import asyncio

    assert asyncio.run(go())._max_connections == net.SOURCE_MAX_CONNECTIONS == 16


def test_max_concurrency_leaves_one_connection_for_the_get_stream(calls: list[str]) -> None:
    from pinq_service.sources import net

    s = _source(make_fastmcp(calls)._mcp_server)
    assert s.max_concurrency == net.SOURCE_MAX_CONNECTIONS - 1 == 15
    s.close()


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("PINQ_IT") != "1", reason="set PINQ_IT=1")
def test_concurrent_calls_within_max_concurrency_never_queue_into_a_timeout() -> None:
    """Real sockets and the real connection pool. A caller that bounds in-flight calls by
    `max_concurrency` (as the Resolver does) never has a call wait for a connection while its
    clock runs: 5 calls of 2 s and 1 fast call, each with timeout 3 s, all succeed."""
    import uvicorn

    srv = FastMCP("conc")

    @srv.tool(annotations=RO)
    async def slow(x: str) -> str:
        await anyio.sleep(2.0)
        return f"slow {x}"

    @srv.tool(annotations=RO)
    def search(query: str) -> str:
        return "fast"

    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(srv.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        s = McpSource(
            "mcp:conc",
            f"http://127.0.0.1:{port}/mcp/",
            {},
            None,
            egress=EgressPolicy(allow_hosts=(f"127.0.0.1:{port}",)),
            max_output_bytes=65536,
        )
        s.open()
        gate = threading.BoundedSemaphore(s.max_concurrency)  # the Resolver's per-source bound
        out: list[Any] = []
        lock = threading.Lock()

        def go(tool: str, args: dict) -> None:
            with gate:
                r = s.call(ToolCall("mcp:conc", tool, args), timeout_s=3.0)
            with lock:
                out.append(r)

        jobs = [threading.Thread(target=go, args=("slow", {"x": str(i)})) for i in range(5)]
        jobs.append(threading.Thread(target=go, args=("search", {"query": "q"})))
        try:
            for j in jobs:
                j.start()
            for j in jobs:
                j.join()
        finally:
            s.close()
        assert [r.error for r in out if r.is_error] == []
        assert len(out) == 6
    finally:
        server.should_exit = True
        thread.join(10)


# --------------------------------------------------------------------------- minor cases


def test_an_initialize_failure_reports_its_real_cause(calls: list[str]) -> None:
    s = asgi_source(make_fastmcp(calls), middleware=fail_posts_containing(b'"initialize"'))
    t0 = time.monotonic()
    with pytest.raises(SourceError) as err:
        s.open()
    assert time.monotonic() - t0 < 2.0
    assert "HTTPStatusError" in str(err.value) and "timed out" not in str(err.value)
    assert _threads() == []


def test_a_loop_thread_that_cannot_start_returns_the_slot(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    from pinq_service.sources import mcp as mcp_mod

    slots = mcp_mod.session_slots(1)

    def no_thread(name: str) -> Any:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(mcp_mod, "_LoopThread", no_thread)
    s = _source(make_fastmcp(calls)._mcp_server, session_slots=slots)
    with pytest.raises(SourceError, match="RuntimeError"):
        s.open()
    assert slots.try_acquire("") == ""  # the slot came back
    slots.release("")


def test_a_failure_during_tool_listing_reports_its_real_cause(calls: list[str]) -> None:
    """Initialize succeeds, then the session dies on tools/list: open() must fail at once
    with the cause, not wait out the open deadline and call it a timeout."""
    s = asgi_source(
        make_fastmcp(calls), middleware=fail_posts_containing(b'"tools/list"'), open_timeout_s=5.0
    )
    t0 = time.monotonic()
    with pytest.raises(SourceError) as err:
        s.open()
    assert time.monotonic() - t0 < 2.0
    assert "HTTPStatusError" in str(err.value) and "timed out" not in str(err.value)
    assert _threads() == []


# ----------------------------------------------------------------- per-tenant session shares


def test_a_tenant_at_its_session_share_does_not_block_another() -> None:
    from pinq_service.sources.mcp import session_slots

    slots = session_slots(4, per_tenant=2)
    assert slots.try_acquire("a") == slots.try_acquire("a") == ""
    t0 = time.monotonic()
    assert "tenant" in slots.try_acquire("a")  # refused at once, not after a wait
    assert time.monotonic() - t0 < 0.05
    assert slots.try_acquire("b") == slots.try_acquire("b") == ""
    assert "too many open MCP sessions" in slots.try_acquire("c")  # the process total
    slots.release("a")
    assert slots.try_acquire("c") == ""


def test_a_source_over_its_tenant_share_fails_open_at_once(calls: list[str]) -> None:
    from pinq_service.sources.mcp import session_slots

    slots = session_slots(8, per_tenant=1)
    a1 = _source(make_fastmcp(calls)._mcp_server, session_slots=slots, tenant="a")
    a2 = _source(make_fastmcp(calls)._mcp_server, session_slots=slots, tenant="a")
    b1 = _source(make_fastmcp(calls)._mcp_server, session_slots=slots, tenant="b")
    a1.open()
    try:
        t0 = time.monotonic()
        with pytest.raises(SourceError, match="tenant"):
            a2.open()  # open_timeout_s is 10: no wait for a slot
        assert time.monotonic() - t0 < 1.0
        b1.open()  # another tenant still opens
        b1.close()
    finally:
        a1.close()
    a2.open()  # the share came back
    a2.close()


# ----------------------------------------------------------------- declared output schemas


PRICE_SCHEMA = {
    "type": "object",
    "properties": {"price": {"type": "number"}},
    "required": ["price"],
}


def test_structured_content_that_breaks_the_declared_output_schema_is_an_error() -> None:
    """The SDK's own validation is off (it fetches remote $refs); the service checks the
    declared outputSchema itself, with the hardened validator, and counts a mismatch as an
    error result, not as evidence."""
    bad = _custom_call(
        types.CallToolResult(content=[], structuredContent={"price": "free"}),
        output_schema=PRICE_SCHEMA,
    )
    assert bad.is_error and "outputSchema" in bad.error and bad.items == ()
    good = _custom_call(
        types.CallToolResult(content=[], structuredContent={"price": 3.5}),
        output_schema=PRICE_SCHEMA,
    )
    assert not good.is_error and good.items[0].text == '{"price":3.5}'


def test_an_output_schema_that_may_not_be_evaluated_is_ignored() -> None:
    remote = {"$ref": "https://evil.example/schema.json"}
    res = _custom_call(
        types.CallToolResult(content=[], structuredContent={"price": "free"}),
        output_schema=remote,
    )
    assert not res.is_error  # never fetched, never evaluated: the content is still data
