"""An MCP server's read-only tools as a source.

**Threads and loops.** The service runs each request's loop synchronously in a worker thread;
the MCP client is async. Each `McpSource` therefore owns a private event loop on a daemon
thread (`_LoopThread`, named `mcp-source:<name>`), started by `open()` and stopped by
`close()`. One long-lived *owner task* on that loop enters the transport and `ClientSession`
context managers and keeps them open until `close()` (anyio requires a context to be exited by
the task that entered it, so no other task may own them). Tool calls are separate tasks
submitted with `asyncio.run_coroutine_threadsafe`; `call()` is safe to use from many threads
at once, which the resolver does.

- `open()` blocks for at most `open_timeout_s` in total: waiting for a session slot, the
  egress check (DNS, run on `net`'s resolver pool), connect, initialize and tools/list. On any
  failure it tears the thread down, returns the slot and raises `SourceError`. Idempotent;
  after `close()` it raises.
- **Session slots.** Each open session holds one slot (a thread, an event loop and a small
  connection pool each): at most `max_mcp_sessions` per process and
  `max_mcp_sessions_per_tenant` per tenant (`SessionSlots`). The driver creates one and
  passes it, with the request's tenant, to every McpSource (the default is a module-level
  limit of `DEFAULT_MAX_SESSIONS`). No slot: `SourceError("too many open MCP sessions:
  ...")` at once, never after a wait, so the source fails open with a warning.
- `call()` blocks for at most `timeout_s` (+ a short grace for the loop hop); on timeout the
  call task is cancelled, the session stays usable, and the result is `is_error`, "timeout".
- `close()` signals the owner task, waits briefly, cancels it if needed, stops the loop and
  joins the thread. Idempotent; calls after it return an error result. The driver must call
  it (in a `finally`) for every source it opened.

**Failures mid-session.** mcp 1.11 does not fail pending requests when the transport fails,
so the source does:
- when the owner task ends for any reason (an HTTP error status inside the SDK's transport
  task group ends the whole session), every in-flight call fails at once with
  "session ended: <ExceptionType>", the cause is logged (type only) and kept, and later calls
  fail fast with "session is closed (session ended: <ExceptionType>)";
- when the transport reports an error for one response (body refused or too large, a parse
  failure) the SDK cannot say which request it belonged to, so every call in flight at that
  moment fails with "transport error: <ExceptionType>"; the session itself survives.

**Connection.** The default `connect` is `streamablehttp_client` with an httpx client factory
from `sources.net`: connections are pinned to the addresses egress checked (DNS-rebinding
defence), redirects are never followed, environment proxies are ignored and every HTTP response
body is capped at `max_response_bytes` before the SDK parses it. Tests inject `connect`, an
async context-manager factory `(url, headers) -> (read_stream, write_stream)`; egress is
checked before `connect` is called either way.

**Headers.** Values are `SecretStr`s, unwrapped once, on the loop thread, into the dict handed
to `connect` (the SDK transport must send them on every request of the session). Caller
headers named like a protocol header (`PROTOCOL_HEADERS`) are dropped, so they cannot replace
the SDK's own values. They are
never logged, stored in plain form on this object, or put in an error message.

**Tools.** `policies`, when given, is an allowlist: unlisted tools are excluded; a listed tool
the server does not offer is reported as refused ("not offered by the server"). Each tool is
classified by `classify.spec_for` with its annotations as a plain mapping. `call()` refuses any
tool that is not usable, so a destructive or untrusted tool cannot be reached even by a caller
that ignores the specs.

**Results.** Text content, text resources (with their `uri`) and resource links
(`"<name>: <description>"`, with `uri`) become items; images, audio and binary resources are
counted in `ToolResult.dropped`. `structuredContent` is rendered as canonical JSON and filed
only when the result has no text-bearing block (servers SHOULD mirror it as text, and FastMCP
does, so filing both would file one result twice); it must always be renderable, or the call is
an error. The summed UTF-8 size of the items is capped at `max_output_bytes`. `isError`,
protocol errors, client-side output-schema failures and anything else raised become
`is_error` results. The SDK never evaluates output schemas (see `_NoOutputSchemaSession`);
the service checks `structuredContent` against a tool's declared `outputSchema` itself, with
the hardened validator (`schemas`; a schema it may not evaluate, e.g. a remote `$ref`, is
ignored), and a mismatch is an error result, never evidence.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import json
import logging
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from typing import Any

import mcp.types as types
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError
from pydantic import SecretStr

from pinq_service.canon import canonical, render_structured
from pinq_service.egress import EgressDenied, ResolvedTarget
from pinq_service.models import McpToolPolicy
from pinq_service.schemas import SchemaBudgetExceeded, validation_errors
from pinq_service.sources.base import (
    ResultItem,
    SourceError,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
)
from pinq_service.sources.classify import schema_problem, spec_for
from pinq_service.sources.net import (
    DEFAULT_MAX_RESPONSE_BYTES,
    SOURCE_MAX_CONNECTIONS,
    AsyncTransportFactory,
    CheckTimeout,
    UrlChecker,
    async_client_factory,
    check_within,
)

logger = logging.getLogger(__name__)

Connect = Callable[[str, dict[str, str]], AbstractAsyncContextManager[tuple[Any, Any]]]

DEFAULT_MAX_SESSIONS = 64
MAX_PAGES = 100
MAX_TOOLS = 1000
_GRACE_S = 1.0  # loop hop + cancellation, on top of a call's own timeout
_CLOSE_WAIT_S = 3.0
_ERROR_SNIPPET = 200
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
_REQUEST_TIMEOUT = 408  # McpError code the SDK uses for its own read timeout
# Set by the SDK transport (or, for Accept-Encoding, forced by sources.net); a caller value
# would replace the SDK's, so caller headers with these names are dropped.
PROTOCOL_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "content-type",
        "last-event-id",
        "mcp-protocol-version",
        "mcp-session-id",
    }
)


def _snippet(text: str) -> str:
    text = canonical(text)
    return text if len(text) <= _ERROR_SNIPPET else text[:_ERROR_SNIPPET] + "..."


def _leaf(e: BaseException) -> BaseException:
    """The first non-group exception (anyio task groups wrap failures in ExceptionGroups)."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e


class _Refused(Exception):
    pass


class SessionSlots:
    """Open MCP sessions: at most `total` per process and `per_tenant` per tenant.

    Non-blocking, like the resolver's CallLimiter: a source that finds no slot fails to open
    at once (a warning for that request) instead of waiting out its open timeout, and one
    tenant holding its whole share leaves the rest of the process to the others.
    """

    def __init__(self, total: int, per_tenant: int | None = None) -> None:
        if total < 1 or (per_tenant is not None and per_tenant < 1):
            raise ValueError("session limits must be positive")
        self.total = total
        self.per_tenant = per_tenant or total
        self._total = threading.BoundedSemaphore(total)
        self._tenants: dict[str, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()

    def _share(self, tenant: str) -> threading.BoundedSemaphore:
        with self._lock:
            share = self._tenants.get(tenant)
            if share is None:
                share = self._tenants[tenant] = threading.BoundedSemaphore(self.per_tenant)
            return share

    def try_acquire(self, tenant: str) -> str:
        """ "" when a slot was taken, else why not (for the source's error)."""
        share = self._share(tenant)
        if not share.acquire(blocking=False):
            return f"too many open MCP sessions: this tenant's {self.per_tenant} are all in use"
        if not self._total.acquire(blocking=False):
            share.release()
            return f"too many open MCP sessions: the service's {self.total} are all in use"
        return ""

    def release(self, tenant: str) -> None:
        self._total.release()
        self._share(tenant).release()


def session_slots(n: int, per_tenant: int | None = None) -> SessionSlots:
    """A limit of `n` open MCP sessions per process (`per_tenant` per tenant), shared by the
    sources given it."""
    return SessionSlots(n, per_tenant)


_DEFAULT_SLOTS = session_slots(DEFAULT_MAX_SESSIONS)


if not callable(getattr(ClientSession, "_validate_tool_result", None)):  # pragma: no cover
    raise RuntimeError(
        "mcp ClientSession no longer has _validate_tool_result: output-schema validation "
        "can no longer be disabled, and it fetches remote $refs; refusing to import"
    )


class _NoOutputSchemaSession(ClientSession):
    """A ClientSession that never validates structuredContent against a tool's outputSchema.

    mcp 1.11 does that with `jsonschema.validate`, whose default registry fetches any `$ref`
    URI with `urlopen`: a server could make the service request internal URLs, outside the
    egress policy. Nothing here relies on output schemas (structured content is rendered as
    text evidence), so the validation (and the extra tools/list it may trigger) is skipped.
    """

    async def _validate_tool_result(self, name: str, result: types.CallToolResult) -> None:
        return None


class _LoopThread:
    """An asyncio loop running forever on a daemon thread."""

    def __init__(self, name: str) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            pending = asyncio.all_tasks(self.loop)
            for task in pending:
                task.cancel()
            if pending:
                self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.close()

    def submit(self, coro: Coroutine[Any, Any, Any]) -> concurrent.futures.Future[Any]:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self, timeout_s: float) -> None:
        if not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self.loop.stop)
            except RuntimeError:  # closed between the check and the call
                pass
        self.thread.join(timeout_s)


class McpSource:
    # The streamable-HTTP client keeps one connection open for the server-to-client GET
    # stream; every in-flight call needs another.
    max_concurrency = SOURCE_MAX_CONNECTIONS - 1

    def __init__(
        self,
        name: str,
        url: str,
        headers: Mapping[str, SecretStr],
        policies: Sequence[McpToolPolicy] | None,
        *,
        egress: UrlChecker,
        max_output_bytes: int,
        connect: Connect | None = None,
        open_timeout_s: float = 10.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        transport_factory: AsyncTransportFactory | None = None,
        session_slots: SessionSlots | None = None,
        tenant: str = "",
    ) -> None:
        if max_output_bytes < 1 or open_timeout_s <= 0:
            raise ValueError("max_output_bytes and open_timeout_s must be positive")
        self.name = name
        self._url = str(url)
        self._headers = dict(headers)
        self._policies = tuple(policies) if policies is not None else None
        self._egress = egress
        self._cap = max_output_bytes
        self._connect = connect or self._http_connect
        self._open_timeout_s = open_timeout_s
        self._max_response_bytes = max_response_bytes
        self._transport_factory = transport_factory
        self._target: ResolvedTarget | None = None
        self._lock = threading.Lock()
        self._loop: _LoopThread | None = None
        self._session: ClientSession | None = None
        self._owner: asyncio.Task[None] | None = None
        self._closing: asyncio.Event | None = None
        self._inflight: set[asyncio.Task[Any]] = set()
        self._fail_reasons: dict[asyncio.Task[Any], str] = {}
        self._death = ""  # why the session ended, once it has
        self._specs: list[ToolSpec] | None = None
        self._output_schemas: dict[str, Any] = {}  # tool -> its declared outputSchema
        self._usable: frozenset[str] = frozenset()
        self._closed = False
        self._slots = session_slots if session_slots is not None else _DEFAULT_SLOTS
        self._tenant = tenant
        self._holding_slot = False

    def __repr__(self) -> str:
        return f"McpSource(name={self.name!r}, url={self._url!r})"

    # ----------------------------------------------------------------- connection

    @asynccontextmanager
    async def _http_connect(self, url: str, headers: dict[str, str]) -> AsyncIterator[Any]:
        assert self._target is not None
        factory = async_client_factory(
            self._target,
            max_response_bytes=self._max_response_bytes,
            transport_factory=self._transport_factory,
        )
        async with streamablehttp_client(
            url,
            headers=headers,
            timeout=self._open_timeout_s,
            httpx_client_factory=factory,
        ) as (read, write, _session_id):
            yield read, write

    def _fail_inflight(self, reason: str) -> None:
        for task in list(self._inflight):
            if not task.done():
                self._fail_reasons[task] = reason
                task.cancel()

    async def _on_message(self, message: Any) -> None:
        """ClientSession's message handler: the SDK delivers transport errors here."""
        if isinstance(message, Exception):
            reason = f"transport error: {type(_leaf(message)).__name__}"
            logger.warning("MCP source %s: %s", self.name, reason)
            self._fail_inflight(reason)

    async def _own(self, ready: asyncio.Future[None]) -> None:
        """Hold the transport and session open until `close()` sets `_closing`."""
        assert self._closing is not None
        cause = "the server closed the session"
        headers = {
            k: v.get_secret_value()
            for k, v in self._headers.items()
            if k.lower() not in PROTOCOL_HEADERS
        }
        try:
            async with self._connect(self._url, headers) as (read, write):
                async with _NoOutputSchemaSession(
                    read, write, message_handler=self._on_message
                ) as session:
                    await session.initialize()
                    self._session = session
                    if not ready.done():  # cancelled when open() timed out meanwhile
                        ready.set_result(None)
                    await self._closing.wait()
        except Exception as e:
            cause = type(_leaf(e)).__name__
            if not ready.done():
                ready.set_exception(_leaf(e))
        finally:
            self._session = None
            if not self._closing.is_set():
                self._death = f"session ended: {cause}"
                logger.warning("MCP source %s: %s", self.name, self._death)
                self._fail_inflight(self._death)
            if not ready.done():
                ready.set_exception(SourceError("session ended before it was ready"))

    async def _start(self) -> list[types.Tool]:
        loop = asyncio.get_running_loop()
        self._closing = asyncio.Event()
        ready: asyncio.Future[None] = loop.create_future()
        self._owner = loop.create_task(self._own(ready))
        await ready
        # Discovery is in flight like a call: if the session dies now (an HTTP error on
        # tools/list ends it), fail at once with the cause instead of waiting out the deadline.
        task = asyncio.current_task()
        assert task is not None
        self._inflight.add(task)
        try:
            return await self._list_tools()
        except asyncio.CancelledError:
            reason = self._fail_reasons.pop(task, None)
            if reason is None:
                raise
            task.uncancel()
            raise SourceError(reason) from None
        finally:
            self._inflight.discard(task)
            self._fail_reasons.pop(task, None)

    async def _list_tools(self) -> list[types.Tool]:
        session = self._session
        if session is None:
            raise SourceError("session closed during discovery")
        tools: list[types.Tool] = []
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            page = await session.list_tools(cursor)
            tools.extend(page.tools)
            if len(tools) > MAX_TOOLS:
                raise SourceError(f"server lists more than {MAX_TOOLS} tools")
            cursor = page.nextCursor
            if not cursor:
                return tools
            if cursor in seen:
                raise SourceError("tools/list cursor repeats")
            seen.add(cursor)
        raise SourceError(f"tools/list did not end within {MAX_PAGES} pages")

    async def _shutdown(self) -> None:
        if self._closing is not None:
            self._closing.set()
        owner = self._owner
        if owner is not None and not owner.done() and self._session is None:
            # Stuck before the session was established (connect or initialize): there is
            # nothing to close gracefully. (`ready` is no signal: open()'s timeout cancels it.)
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
        elif owner is not None and not owner.done():
            try:
                await asyncio.wait_for(asyncio.shield(owner), _CLOSE_WAIT_S)
            except (TimeoutError, Exception):
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    # ----------------------------------------------------------------- Source

    def open(self) -> list[ToolSpec]:
        with self._lock:
            if self._closed:
                raise SourceError(f"{self.name}: source is closed")
            if self._specs is not None:
                return list(self._specs)
            deadline = time.monotonic() + self._open_timeout_s

            def remaining() -> float:
                return max(deadline - time.monotonic(), 0.0)

            refused = self._slots.try_acquire(self._tenant)
            if refused:
                raise SourceError(f"{self.name}: {refused}")
            self._holding_slot = True
            try:
                self._target = check_within(self._egress, self._url, remaining())
            except CheckTimeout as e:
                self._teardown()
                raise SourceError(f"{self.name}: {e}") from None
            except EgressDenied as e:
                self._teardown()
                raise SourceError(f"{self.name}: egress denied: {e}") from None
            except Exception:
                self._teardown()
                raise
            budget = max(remaining(), 0.01)
            fut: concurrent.futures.Future[list[types.Tool]] | None = None
            try:
                # Inside the try: a thread that cannot start still returns the session slot.
                self._loop = _LoopThread(f"mcp-source:{self.name}")
                fut = self._loop.submit(asyncio.wait_for(self._start(), budget))
                tools = fut.result(budget + _GRACE_S)
            except Exception as e:
                if fut is not None:
                    fut.cancel()
                self._teardown()
                leaf = _leaf(e)
                if isinstance(leaf, TimeoutError):
                    msg = f"timed out after {self._open_timeout_s:g} s"
                elif isinstance(leaf, SourceError):
                    msg = str(leaf)
                else:
                    msg = f"{type(leaf).__name__}: {_snippet(str(leaf))}"
                raise SourceError(f"{self.name}: cannot open MCP session: {msg}") from None
            self._specs = self._classify(tools)
            self._usable = frozenset(s.name for s in self._specs if s.usable)
            return list(self._specs)

    def _classify(self, tools: list[types.Tool]) -> list[ToolSpec]:
        policies = {p.name: p for p in self._policies} if self._policies is not None else None
        specs: list[ToolSpec] = []
        seen: set[str] = set()
        for tool in tools:
            if tool.name in seen:  # same name, same call: the first listing wins
                continue
            seen.add(tool.name)
            if policies is not None and tool.name not in policies:
                continue
            annotations = tool.annotations.model_dump() if tool.annotations is not None else None
            spec = spec_for(
                self.name,
                tool.name,
                tool.description,
                tool.inputSchema,
                annotations,
                policies.get(tool.name) if policies is not None else None,
            )
            if not _TOOL_NAME.fullmatch(tool.name) and spec.usable:
                spec = dataclasses.replace(spec, refused_reason="unsupported tool name")
            out_schema = tool.outputSchema
            if spec.usable and out_schema is not None and not schema_problem(out_schema):
                # checked by the service itself (_map), with the hardened validator
                self._output_schemas[tool.name] = json.loads(render_structured(out_schema))
            specs.append(spec)
        for missing in (policies or {}).keys() - seen:
            specs.append(
                ToolSpec(
                    source=self.name,
                    name=missing,
                    description="",
                    input_schema={},
                    kind="generic",
                    query_arg=None,
                    read_only=False,
                    refused_reason="not offered by the server",
                )
            )
        return specs

    def _closed_reason(self) -> str:
        return f"session is closed ({self._death})" if self._death else "session is closed"

    async def _call_tool(self, name: str, args: dict[str, Any], timeout_s: float) -> Any:
        session = self._session
        task = asyncio.current_task()
        if session is None or task is None:
            raise _Refused(self._closed_reason())
        self._inflight.add(task)
        try:
            async with asyncio.timeout(timeout_s):
                return await session.call_tool(
                    name, args, read_timeout_seconds=timedelta(seconds=timeout_s)
                )
        except asyncio.CancelledError:
            reason = self._fail_reasons.pop(task, None)
            if reason is None:
                raise  # cancelled by the caller (its own timeout) or by close()
            task.uncancel()
            raise _Refused(reason) from None
        finally:
            self._inflight.discard(task)
            self._fail_reasons.pop(task, None)

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        start = time.monotonic()

        def elapsed() -> int:
            return int((time.monotonic() - start) * 1000)

        loop = self._loop
        if self._specs is None or loop is None or self._closed:
            return error_result(call, f"source {self.name} is not open")
        if call.source != self.name or call.tool not in self._usable:
            return error_result(call, f"tool {call.source}/{call.tool} is not usable")
        args = json.loads(render_structured(call.arguments))
        if self._session is None:
            return error_result(call, self._closed_reason(), elapsed())
        try:
            fut = loop.submit(self._call_tool(call.tool, args, timeout_s))
        except RuntimeError:  # loop closed concurrently
            return error_result(call, f"source {self.name} is not open")
        try:
            result = fut.result(timeout_s + _GRACE_S)
        except TimeoutError:
            fut.cancel()
            return error_result(call, "timeout", elapsed())
        except _Refused as e:
            return error_result(call, str(e), elapsed())
        except concurrent.futures.CancelledError:  # the loop went away under the call
            return error_result(call, self._closed_reason(), elapsed())
        except McpError as e:
            if e.error.code == _REQUEST_TIMEOUT:
                return error_result(call, "timeout", elapsed())
            return error_result(
                call, f"MCP error {e.error.code}: {_snippet(e.error.message)}", elapsed()
            )
        except Exception as e:  # a tool failure is data, never an exception
            leaf = _leaf(e)
            return error_result(
                call, f"call failed: {type(leaf).__name__}: {_snippet(str(leaf))}", elapsed()
            )
        return self._map(call, result, elapsed())

    def _map(self, call: ToolCall, result: types.CallToolResult, elapsed_ms: int) -> ToolResult:
        if result.isError:
            text = " ".join(c.text for c in result.content if isinstance(c, types.TextContent))
            return error_result(call, f"tool reported an error: {_snippet(text)}", elapsed_ms)
        items: list[ResultItem] = []
        dropped = 0
        for c in result.content:
            if isinstance(c, types.TextContent):
                items.append(ResultItem(text=c.text))
            elif isinstance(c, types.EmbeddedResource) and isinstance(
                c.resource, types.TextResourceContents
            ):
                items.append(ResultItem(text=c.resource.text, uri=str(c.resource.uri)))
            elif isinstance(c, types.ResourceLink):
                text = f"{c.name}: {c.description}" if c.description else c.name
                items.append(ResultItem(text=text, title=c.title or "", uri=str(c.uri)))
            else:
                dropped += 1
        if result.structuredContent is not None:
            try:
                rendered = render_structured(result.structuredContent)
            except (TypeError, ValueError) as e:
                return error_result(
                    call, f"structuredContent is not canonical JSON: {e}", elapsed_ms
                )
            if not items:
                items.append(ResultItem(text=rendered))
            schema = self._output_schemas.get(call.tool)
            if schema is not None:
                try:
                    bad = bool(validation_errors(schema, result.structuredContent, limit=1))
                except SchemaBudgetExceeded:
                    bad = True
                if bad:
                    return error_result(
                        call, "structuredContent does not match the tool's outputSchema", elapsed_ms
                    )
        size = sum(len(i.text.encode("utf-8", "replace")) for i in items)
        if size > self._cap:
            return error_result(call, f"tool output exceeds {self._cap} bytes", elapsed_ms)
        return ToolResult(call=call, items=tuple(items), elapsed_ms=elapsed_ms, dropped=dropped)

    def _teardown(self) -> None:
        loop, self._loop = self._loop, None
        if loop is not None:
            try:
                loop.submit(self._shutdown()).result(_CLOSE_WAIT_S + _GRACE_S + 1.0)
            except Exception:
                pass
            loop.stop(_CLOSE_WAIT_S)
        if self._holding_slot:
            self._holding_slot = False
            self._slots.release(self._tenant)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._teardown()
