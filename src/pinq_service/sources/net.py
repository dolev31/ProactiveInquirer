"""HTTP plumbing for caller-named endpoints: pinned connections, no redirects, capped bodies.

`egress.check_url` resolves a caller's host and checks every address. The HTTP client would
resolve the name AGAIN when it connects, so a hostile DNS server could answer the check with a
public address and the connect with `127.0.0.1` (DNS rebinding). The transports built here
close that gap:

- **Pinning.** The connection pool's network backend dials only `ResolvedTarget.addresses`,
  in order, for exactly the checked host and port, and refuses any other origin. httpcore still
  wraps the socket in TLS with `server_hostname` = the URL's host, so SNI and certificate
  verification use the original name, and httpx still sends the original `Host` header.
- **One deadline per call.** Inside `with call_deadline(seconds):` every socket operation of
  the sync pinned backend (connect, TLS, each read and write) waits at most until the
  deadline, so a server that drips its status line or headers one byte at a time cannot hold
  a call past it, and the address attempts share it (at most `MAX_ADDRESSES` are tried).
- **No redirects.** Clients are built with `follow_redirects=False`: a redirect is a new URL
  that was never checked. A 3xx is reported to the caller as a failed call. (Any redirect to
  another origin would also be refused by the pinned backend.)
- **No ambient configuration.** A proxy from `HTTPS_PROXY` would make the pin meaningless.
  httpx 0.28 already ignores environment proxies when a transport is passed explicitly, as
  here; clients are also built with `trust_env=False` so that stays true if that changes.
- **Capped, identity bodies.** `CappedAsyncTransport` forces `Accept-Encoding: identity` on
  every request (whatever the caller or SDK set) and refuses any response with another
  `Content-Encoding`: a compressed body expands ~1000x inside one chunk, so a byte cap is only
  meaningful on identity bodies. It stops reading a body after `max_bytes`, before anything
  parses it. Every refusal (encoding, declared or actual size) is raised on the FIRST BODY
  READ, never from `handle_async_request`: the MCP SDK reads bodies inside try/except but
  sends requests from a task-group child, where an exception ends the whole session. The
  sync HTTP source applies the same rules while streaming.

The pin replaces the private `_pool` of an `httpx.HTTPTransport` / `AsyncHTTPTransport` with a
pool on the pinned backend (httpx 0.28 has no public hook for a network backend); the
constructors check the attribute exists, and `tests/seek/test_net.py` checks the pin is
actually used, so an httpx upgrade that moves it fails loudly instead of silently unpinning.
"""

from __future__ import annotations

import time
import typing
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

import httpcore
import httpx

from pinq_service.egress import ResolvedTarget

DEFAULT_MAX_RESPONSE_BYTES = 8 * 2**20
MAX_ADDRESSES = 3  # checked addresses tried per connection
# Connections one source may hold to its origin (sockets and file descriptors are bounded
# per source; the process-wide bound on MCP sessions is mcp.session_slots). Callers bound
# in-flight calls per source by `Source.max_concurrency`, derived from this, so a call never
# waits for a connection while its own clock runs. httpcore's own default keeps idle
# connections forever, so the expiry is explicit.
SOURCE_MAX_CONNECTIONS = 16
_POOL_LIMITS = {
    "max_connections": SOURCE_MAX_CONNECTIONS,
    "max_keepalive_connections": SOURCE_MAX_CONNECTIONS,
    "keepalive_expiry": 5.0,
}


class UrlChecker(Protocol):
    """What a source needs from the egress policy (`egress.EgressPolicy` satisfies it).

    `check` must return or raise within `timeout_s` (EgressPolicy bounds its DNS lookup)."""

    def check(self, url: str, *, timeout_s: float | None = None) -> ResolvedTarget: ...


class CheckTimeout(TimeoutError):
    """The egress check (DNS resolution) did not finish in time."""


def check_within(checker: UrlChecker, url: str, timeout_s: float) -> ResolvedTarget:
    """`checker.check(url, timeout_s=...)`; any TimeoutError it raises becomes CheckTimeout.

    The bound is the checker's (EgressPolicy resolves in this thread with a dnspython
    lifetime), so no thread is held past the deadline. Sources map CheckTimeout to
    SourceError."""
    try:
        return checker.check(url, timeout_s=max(timeout_s, 0.0))
    except TimeoutError:
        raise CheckTimeout(
            f"DNS resolution of the source host timed out after {timeout_s:.3g} s"
        ) from None


class ResponseRefused(httpx.ReadError):
    """A response body the transport will not read (non-identity encoding, or too large)."""


class ResponseTooLarge(ResponseRefused):
    """A response body exceeded the transport's cap; nothing past the cap was read."""


def _ascii_host(host: str) -> str:
    """The host as httpcore will spell it (IDNA-encoded, lower case, no trailing dot)."""
    return httpx.URL(scheme="https", host=host).raw_host.decode("ascii").lower().rstrip(".")


_DEADLINE: ContextVar[float | None] = ContextVar("pinned_call_deadline", default=None)


@contextmanager
def call_deadline(seconds: float) -> Iterator[None]:
    """Bound every pinned (sync) socket operation in this block by one shared deadline."""
    token = _DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def _bounded(timeout: float | None, expired: type[Exception]) -> float | None:
    """`timeout` shortened to the time left before the call deadline; raise once it passed."""
    deadline = _DEADLINE.get()
    if deadline is None:
        return timeout
    left = deadline - time.monotonic()
    if left <= 0:
        raise expired("the call deadline passed")
    return left if timeout is None else min(timeout, left)


class _DeadlineStream(httpcore.NetworkStream):
    """A socket stream whose every operation honours the current call deadline."""

    def __init__(self, inner: httpcore.NetworkStream) -> None:
        self._inner = inner

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, _bounded(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._inner.write(buffer, _bounded(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self._inner.close()

    def start_tls(
        self, ssl_context: Any, server_hostname: str | None = None, timeout: float | None = None
    ) -> httpcore.NetworkStream:
        bounded = _bounded(timeout, httpcore.ConnectTimeout)
        return _DeadlineStream(self._inner.start_tls(ssl_context, server_hostname, bounded))

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _Pin:
    def __init__(self, target: ResolvedTarget) -> None:
        if not target.addresses:
            raise ValueError("a pinned target needs at least one checked address")
        self.host = _ascii_host(target.host)
        self.port = target.port
        self.addresses = target.addresses[:MAX_ADDRESSES]

    def check(self, host: str, port: int) -> None:
        if host.lower().rstrip(".") != self.host or port != self.port:
            raise httpcore.ConnectError(
                f"connection to {host}:{port} refused: only the checked target "
                f"{self.host}:{self.port} may be contacted"
            )


class PinnedBackend(httpcore.NetworkBackend):
    """Dial only the checked addresses of the checked origin (sync)."""

    def __init__(self, target: ResolvedTarget, inner: httpcore.NetworkBackend | None = None):
        self._pin = _Pin(target)
        self._inner = inner or httpcore.SyncBackend()

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        self._pin.check(host, port)
        last: Exception | None = None
        for addr in self._pin.addresses:
            try:
                stream = self._inner.connect_tcp(
                    addr,
                    port,
                    _bounded(timeout, httpcore.ConnectTimeout),
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                last = e
                continue
            return _DeadlineStream(stream)
        assert last is not None
        raise last

    def connect_unix_socket(self, *a: Any, **kw: Any) -> httpcore.NetworkStream:
        raise httpcore.ConnectError("unix sockets are not allowed")

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


class AsyncPinnedBackend(httpcore.AsyncNetworkBackend):
    """Dial only the checked addresses of the checked origin (async)."""

    def __init__(
        self, target: ResolvedTarget, inner: httpcore.AsyncNetworkBackend | None = None
    ) -> None:
        self._pin = _Pin(target)
        self._inner = inner or httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self._pin.check(host, port)
        last: Exception | None = None
        for addr in self._pin.addresses:
            try:
                return await self._inner.connect_tcp(
                    addr, port, timeout, local_address=local_address, socket_options=socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                last = e
        assert last is not None
        raise last

    async def connect_unix_socket(self, *a: Any, **kw: Any) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("unix sockets are not allowed")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def _check_pool(transport: Any, pool_type: type) -> None:
    if not isinstance(getattr(transport, "_pool", None), pool_type):
        raise RuntimeError(
            "httpx transport internals changed: cannot pin connections (pinning replaces "
            "HTTPTransport._pool); refusing to build an unpinned transport"
        )


def pinned_transport(
    target: ResolvedTarget, *, backend: httpcore.NetworkBackend | None = None
) -> httpx.HTTPTransport:
    """A sync transport that connects only to `target` (see module docstring)."""
    transport = httpx.HTTPTransport()
    _check_pool(transport, httpcore.ConnectionPool)
    transport._pool = httpcore.ConnectionPool(
        ssl_context=httpx.create_ssl_context(),
        network_backend=PinnedBackend(target, backend),
        **_POOL_LIMITS,
    )
    return transport


def pinned_async_transport(
    target: ResolvedTarget, *, backend: httpcore.AsyncNetworkBackend | None = None
) -> httpx.AsyncHTTPTransport:
    """An async transport that connects only to `target` (see module docstring)."""
    transport = httpx.AsyncHTTPTransport()
    _check_pool(transport, httpcore.AsyncConnectionPool)
    transport._pool = httpcore.AsyncConnectionPool(
        ssl_context=httpx.create_ssl_context(),
        network_backend=AsyncPinnedBackend(target, backend),
        **_POOL_LIMITS,
    )
    return transport


class _CappedStream(httpx.AsyncByteStream):
    def __init__(
        self, inner: httpx.AsyncByteStream, max_bytes: int, refusal: ResponseRefused | None
    ) -> None:
        self._inner = inner
        self._max = max_bytes
        self._refusal = refusal

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._refusal is not None:
            raise self._refusal
        seen = 0
        async for chunk in self._inner:
            seen += len(chunk)
            if seen > self._max:
                raise ResponseTooLarge(f"response body exceeds {self._max} bytes")
            yield chunk

    async def aclose(self) -> None:
        await self._inner.aclose()


class CappedAsyncTransport(httpx.AsyncBaseTransport):
    """Identity bodies only, at most `max_bytes` each; refusals raise on the first read."""

    def __init__(self, inner: httpx.AsyncBaseTransport, max_bytes: int) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self._inner = inner
        self._max = max_bytes

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.headers["Accept-Encoding"] = "identity"
        response = await self._inner.handle_async_request(request)
        refusal: ResponseRefused | None = None
        encoding = response.headers.get("content-encoding", "").strip().lower()
        declared = response.headers.get("content-length", "")
        if encoding not in ("", "identity"):
            refusal = ResponseRefused(
                f"content-encoding {encoding!r} refused (identity requested)", request=request
            )
        elif declared.isdigit() and int(declared) > self._max:
            refusal = ResponseTooLarge(f"response body exceeds {self._max} bytes", request=request)
        stream = typing.cast(httpx.AsyncByteStream, response.stream)
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_CappedStream(stream, self._max, refusal),
            extensions=response.extensions,
            request=request,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def pinned_client(
    target: ResolvedTarget, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    """A sync client for `target`: pinned transport, no redirects, no ambient env."""
    return httpx.Client(
        transport=transport or pinned_transport(target), follow_redirects=False, trust_env=False
    )


AsyncTransportFactory = Callable[[ResolvedTarget], httpx.AsyncBaseTransport]


def async_client_factory(
    target: ResolvedTarget,
    *,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    transport_factory: AsyncTransportFactory | None = None,
) -> Callable[..., httpx.AsyncClient]:
    """An `httpx_client_factory` for `mcp.client.streamable_http.streamablehttp_client`.

    The SDK's default factory follows redirects and trusts the environment; this one is pinned
    to `target`, never follows redirects, ignores proxies/.netrc and caps every body.
    """

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx.Timeout | None = None,
        auth: httpx.Auth | None = None,
    ) -> httpx.AsyncClient:
        inner = (transport_factory or pinned_async_transport)(target)
        return httpx.AsyncClient(
            headers=headers,
            timeout=timeout if timeout is not None else httpx.Timeout(30.0),
            auth=auth,
            transport=CappedAsyncTransport(inner, max_response_bytes),
            follow_redirects=False,
            trust_env=False,
        )

    return factory
