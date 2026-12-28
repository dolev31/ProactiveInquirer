"""A caller's HTTP search endpoint as a source.

Contract: `POST <url>` with JSON `{"query": str, "k": int}` returns
`{"results": [{"id": str|int, "text": str, "title"?: str, "uri"?: str}, ...]}`; keys other than
these are ignored, results past `k` are dropped.

`open()` runs the egress check and raises `SourceError` if the URL may not be contacted; the
client it builds is pinned to the checked addresses with redirects disabled (see
`sources.net`): a 3xx is a failed call, never followed. `call()` never raises: a non-2xx
status, a timeout, a body over `max_output_bytes` (enforced while streaming, before any parse),
a compressed body (identity is requested), undecodable or malformed JSON and a schema violation all yield `ToolResult(is_error=True)`.

Timeouts: `timeout_s` is one deadline for the whole call: every socket operation of the pinned
transport (connect, across at most `net.MAX_ADDRESSES` addresses; TLS; each read and write)
waits only until it (`net.call_deadline`), so neither a slow drip of headers nor a list of
blackholed addresses can stretch a call past `timeout_s`.

Header values are `SecretStr`s, unwrapped only while building the request; they are not
stored in plain form, logged, or put in any error message.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from pydantic import SecretStr

from pinq_service.egress import EgressDenied, ResolvedTarget
from pinq_service.sources.base import (
    ResultItem,
    SourceError,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
    search_arguments,
    search_spec,
)
from pinq_service.sources.net import (
    SOURCE_MAX_CONNECTIONS,
    CheckTimeout,
    UrlChecker,
    call_deadline,
    check_within,
    pinned_client,
    pinned_transport,
)

TransportFactory = Callable[[ResolvedTarget], httpx.BaseTransport]


class _SchemaError(ValueError):
    pass


def _parse_results(payload: Any, k: int) -> tuple[ResultItem, ...]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise _SchemaError("expected an object with a 'results' list")
    items: list[ResultItem] = []
    for i, r in enumerate(payload["results"][:k]):
        if not isinstance(r, dict):
            raise _SchemaError(f"results[{i}] is not an object")
        rid = r.get("id")
        if isinstance(rid, bool) or not isinstance(rid, (str, int)) or rid == "":
            raise _SchemaError(f"results[{i}].id must be a non-empty string or an integer")
        text = r.get("text")
        if not isinstance(text, str):
            raise _SchemaError(f"results[{i}].text must be a string")
        title, uri = r.get("title"), r.get("uri")
        if title is not None and not isinstance(title, str):
            raise _SchemaError(f"results[{i}].title must be a string")
        if uri is not None and not isinstance(uri, str):
            raise _SchemaError(f"results[{i}].uri must be a string")
        items.append(ResultItem(text=text, doc_id=str(rid), title=title or "", uri=uri or None))
    return tuple(items)


class HttpSearchSource:
    max_concurrency = SOURCE_MAX_CONNECTIONS  # one pooled connection per in-flight call

    def __init__(
        self,
        name: str,
        url: str,
        headers: Mapping[str, SecretStr],
        *,
        egress: UrlChecker,
        max_output_bytes: int,
        transport_factory: TransportFactory | None = None,
        open_timeout_s: float = 10.0,
    ) -> None:
        if max_output_bytes < 1 or open_timeout_s <= 0:
            raise ValueError("max_output_bytes and open_timeout_s must be positive")
        self._open_timeout_s = open_timeout_s
        self._closed = False
        self.name = name
        self._url = str(url)
        self._headers = dict(headers)
        self._egress = egress
        self._cap = max_output_bytes
        self._transport_factory = transport_factory or pinned_transport
        self._client: httpx.Client | None = None
        self._specs: list[ToolSpec] | None = None

    def __repr__(self) -> str:
        return f"HttpSearchSource(name={self.name!r}, url={self._url!r})"

    def open(self) -> list[ToolSpec]:
        """Egress check (DNS bounded by `open_timeout_s`), then the pinned client."""
        if self._closed:
            raise SourceError(f"{self.name}: source is closed")
        if self._specs is None:
            try:
                target = check_within(self._egress, self._url, self._open_timeout_s)
            except CheckTimeout as e:
                raise SourceError(f"{self.name}: {e}") from None
            except EgressDenied as e:
                raise SourceError(f"{self.name}: egress denied: {e}") from None
            self._client = pinned_client(target, self._transport_factory(target))
            self._specs = [search_spec(self.name, "Search the caller's document index.")]
        return list(self._specs)

    def _request_headers(self) -> httpx.Headers:
        out = httpx.Headers({k: v.get_secret_value() for k, v in self._headers.items()})
        # Service-owned, applied last (case-insensitively replacing any caller value).
        # identity: the cap must count the bytes that are parsed, and a compressed body could
        # expand ~1000x inside one chunk before any check ran.
        out["Accept"] = "application/json"
        out["Accept-Encoding"] = "identity"
        out["Content-Type"] = "application/json"
        return out

    def _read_capped(self, response: httpx.Response, deadline: float) -> bytes | str:
        """The body, or an error string ("timeout" / over the cap / encoded)."""
        encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            return f"content-encoding {encoding!r} not accepted (identity requested)"
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > self._cap:
            return f"response exceeds {self._cap} bytes"
        buf = bytearray()
        # Encoded bodies were refused above, so these are exactly the bytes on the wire.
        for chunk in response.iter_bytes():
            buf += chunk
            if len(buf) > self._cap:
                return f"response exceeds {self._cap} bytes"
            if time.monotonic() > deadline:
                return "timeout"
        return bytes(buf)

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        start = time.monotonic()

        def elapsed() -> int:
            return int((time.monotonic() - start) * 1000)

        client = self._client
        if client is None:
            return error_result(call, f"source {self.name} is not open")
        try:
            query, k = search_arguments(call, self.name)
        except ValueError as e:
            return error_result(call, str(e))
        try:
            with (
                call_deadline(timeout_s),
                client.stream(
                    "POST",
                    self._url,
                    json={"query": query, "k": k},
                    headers=self._request_headers(),
                    timeout=httpx.Timeout(timeout_s),
                ) as response,
            ):
                status = response.status_code
                if 300 <= status < 400:
                    return error_result(call, f"redirect not followed (HTTP {status})", elapsed())
                if not 200 <= status < 300:
                    return error_result(call, f"HTTP {status}", elapsed())
                body = self._read_capped(response, start + timeout_s)
        except httpx.TimeoutException:
            return error_result(call, "timeout", elapsed())
        except httpx.HTTPError as e:
            return error_result(call, f"request failed: {type(e).__name__}", elapsed())
        if isinstance(body, str):
            return error_result(call, body, elapsed())
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            return error_result(call, "malformed JSON in response", elapsed())
        try:
            items = _parse_results(payload, k)
        except _SchemaError as e:
            return error_result(call, f"response schema violation: {e}", elapsed())
        return ToolResult(call=call, items=items, elapsed_ms=elapsed())

    def close(self) -> None:
        self._closed = True
        client, self._client = self._client, None
        if client is not None:
            client.close()
