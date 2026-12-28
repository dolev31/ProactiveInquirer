"""Errors: one class per error code the service returns, and the client's own three.

Every error this package raises is a `SeekError`. Its attributes:

- `code`: the service's error code (`{"error": {"code": ...}}`), or the client's own code for an
  error that has no service response (`transport_error`, `client_timeout`,
  `invalid_response`); None for an HTTP error whose body is not a Seek error object (a proxy's
  HTML 502, for example).
- `status`: the HTTP status, or None when there was no response.
- `message`: the service's message (it never carries input values or upstream text), or the
  client's.
- `run_id`: the run the error belongs to, when the service assigned one.
- `retry_after`: seconds from the response's `Retry-After` header, when it had one.
- `body`: the service's error object (a dict) as received, or the response text (at most
  `BODY_CHARS` characters) when it was not JSON. The API key is removed from it.
- `idempotency_key`: the key `seek()` sent (retry with it to replay a stored run).

The API key never appears in a message, a `repr`, a `body` or a chained exception: errors of
the transport are raised `from None`, because httpx's exceptions hold the request, and the
request holds the key.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from typing import Any

BODY_CHARS = 2000
wall_clock = time.time  # an HTTP-date Retry-After is relative to it (replaced in tests)

# The client's own codes, for errors with no service response (never sent by the service).
TRANSPORT_ERROR = "transport_error"
CLIENT_TIMEOUT = "client_timeout"
INVALID_RESPONSE = "invalid_response"
# The code an HTTP error without a Seek error object reads as in `tool_text` (the service's
# own code for an HTTP-level refusal it did not classify).
HTTP_ERROR = "http_error"


class SeekError(Exception):
    """Base of every error this package raises (module docstring)."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        run_id: str | None = None,
        retry_after: float | None = None,
        body: Any = None,
        idempotency_key: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.run_id = run_id
        self.retry_after = retry_after
        self.body = body
        self.idempotency_key = idempotency_key

    def __str__(self) -> str:
        parts = [f"code={self.code}" if self.code else None]
        parts += [f"status={self.status}" if self.status is not None else None]
        parts += [f"run_id={self.run_id}" if self.run_id else None]
        details = ", ".join(p for p in parts if p)
        return f"{self.message} ({details})" if details else self.message

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(code={self.code!r}, status={self.status!r}, "
            f"message={self.message!r}, run_id={self.run_id!r})"
        )

    def tool_text(self) -> str:
        """The error as an agent reads it: the service's error object as JSON
        (`{"error": {...}}`, the same text the MCP tool's error result carries), or, without
        one, an object of the same shape with the client's code."""
        if isinstance(self.body, Mapping) and isinstance(self.body.get("code"), str):
            return json.dumps({"error": dict(self.body)})
        inner: dict[str, Any] = {"code": self.code or HTTP_ERROR, "message": self.message}
        if self.status is not None:
            inner["status"] = self.status
        if self.run_id:
            inner["run_id"] = self.run_id
        return json.dumps({"error": inner})


# ----------------------------------------------------------------------- the client's own


class TransportError(SeekError):
    """No response: the connection failed, broke, or the stream ended early."""


class ClientTimeout(TransportError):
    """The client's own timeout: no response within the attempt's timeout, or the call's
    total time budget ran out."""


class InvalidResponse(SeekError):
    """A success status whose body is not what the endpoint returns (a proxy page, a
    truncated body, a field missing)."""


# ----------------------------------------------------------------------- HTTP errors


class ApiError(SeekError):
    """An HTTP error status: from the service (with its error object) or from something in
    front of it (without one)."""


class BadRequest(ApiError):
    """400 `bad_request`: a malformed request (a non-JSON 400 from the HTTP parser too)."""


class AuthError(ApiError):
    """401 `unauthorized`: no API key, or one the service does not know."""


class Forbidden(ApiError):
    """403 `forbidden`: a hosted collection not enabled for this tenant."""


class RunNotFound(ApiError):
    """404 `not_found`: no such run, or another tenant's run. On another endpoint: no such
    route (check `base_url`)."""


class RunLost(RunNotFound):
    """404 `run_lost`: the run's process ended before the run was stored."""


class MethodNotAllowed(ApiError):
    """405 `method_not_allowed`."""


class RequestTimeout(ApiError):
    """408 `request_timeout`: the request body did not arrive in time (retried)."""


class IdempotencyConflict(ApiError):
    """409 `idempotency_conflict`: this idempotency key was used with another body. Never
    retried: use a new key for a new request."""


class IdempotencyInProgress(ApiError):
    """409 `idempotency_in_progress`: the run under this key is still running past its
    longest life (retried after `Retry-After`)."""


class PayloadTooLarge(ApiError):
    """413 `too_large`: the body exceeds the server's `max_body_bytes`."""


class Unprocessable(ApiError):
    """422: a request the service will not run as sent (the four subclasses)."""


class ValidationFailed(Unprocessable):
    """422 `validation`: not a valid SeekRequest. `errors`: the service's list of
    `{loc, msg, type}` (never an input value)."""

    @property
    def errors(self) -> tuple[Mapping[str, Any], ...]:
        found = self.body.get("errors") if isinstance(self.body, Mapping) else None
        return tuple(e for e in found or () if isinstance(e, Mapping))


class LimitsRefused(Unprocessable):
    """422 `limits`: a deadline at or under the server's floor."""


class FormatRefused(Unprocessable):
    """422 `format`: a format, brief rule or also_needed mode this server will not serve."""


class NoUsableSources(Unprocessable):
    """422 `no_usable_sources`: no source offered a usable tool. `warnings` says why."""

    @property
    def warnings(self) -> tuple[str, ...]:
        found = self.body.get("warnings") if isinstance(self.body, Mapping) else None
        return tuple(w for w in found or () if isinstance(w, str))


class RateLimited(ApiError):
    """429 `rate_limited`: the tenant's rate limit; `retry_after` says when (retried)."""


class ServerError(ApiError):
    """500 `internal`. Never retried: the run failed (its idempotency key was released)."""


class ServiceUnavailable(ApiError):
    """503: the service cannot take the request now (the subclasses; retried)."""


class NotReady(ServiceUnavailable):
    """503 `not_ready`: the readiness probe has not passed, or the run store is not
    writable."""


class Busy(ServiceUnavailable):
    """503 `busy`: every worker slot is taken, or this tenant's share of them."""


class StoreUnavailable(ServiceUnavailable):
    """503 `store_unavailable`: the run store could not record the run; nothing ran."""


class ShuttingDown(ServiceUnavailable):
    """503 `shutting_down`: the replica is draining."""


class UpstreamUnavailable(ServiceUnavailable):
    """503 `upstream_unavailable`: a model failed before the first question. `stage` names
    which."""

    @property
    def stage(self) -> str | None:
        found = self.body.get("stage") if isinstance(self.body, Mapping) else None
        return found if isinstance(found, str) else None


class GatewayError(ApiError):
    """502 or 504 without a Seek error object: a proxy or load balancer in front of the
    service answered (retried)."""


class UnknownError(ApiError):
    """Any other HTTP error: `status` and `body` say what came back."""


CODE_CLASSES: Mapping[str, type[ApiError]] = {
    "bad_request": BadRequest,
    "unauthorized": AuthError,
    "forbidden": Forbidden,
    "not_found": RunNotFound,
    "run_lost": RunLost,
    "method_not_allowed": MethodNotAllowed,
    "request_timeout": RequestTimeout,
    "idempotency_conflict": IdempotencyConflict,
    "idempotency_in_progress": IdempotencyInProgress,
    "too_large": PayloadTooLarge,
    "validation": ValidationFailed,
    "limits": LimitsRefused,
    "format": FormatRefused,
    "no_usable_sources": NoUsableSources,
    "rate_limited": RateLimited,
    "internal": ServerError,
    "not_ready": NotReady,
    "busy": Busy,
    "store_unavailable": StoreUnavailable,
    "shutting_down": ShuttingDown,
    "upstream_unavailable": UpstreamUnavailable,
}
# A status whose body has no error object of a known code: what it reads as.
STATUS_CLASSES: Mapping[int, type[ApiError]] = {
    400: BadRequest,
    401: AuthError,
    403: Forbidden,
    408: RequestTimeout,
    413: PayloadTooLarge,
    422: Unprocessable,
    429: RateLimited,
    500: ServerError,
    502: GatewayError,
    503: ServiceUnavailable,
    504: GatewayError,
}


def parse_retry_after(value: str | None) -> float | None:
    """`Retry-After` as seconds (>= 0): delta-seconds, or an HTTP-date (RFC 9110). None when
    absent or unreadable."""
    if value is None:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        return float(int(value))
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None or when.tzinfo is None:
        return None
    return max(0.0, when.timestamp() - wall_clock())


def error_from_object(
    inner: Mapping[str, Any],
    *,
    status: int | None = None,
    retry_after: float | None = None,
    idempotency_key: str | None = None,
) -> ApiError:
    """The error a Seek error object (`{"code": str, "message": str, "run_id"?, ...}`) stands
    for: by its code, else by `status`, else `UnknownError`. `status` is None for the
    stream's `error` event."""
    code = inner.get("code")
    code = code if isinstance(code, str) else None
    cls = (
        (code and CODE_CLASSES.get(code)) or (status and STATUS_CLASSES.get(status)) or UnknownError
    )
    message = inner.get("message")
    run_id = inner.get("run_id")
    return cls(
        message if isinstance(message, str) else f"HTTP {status}",
        code=code,
        status=status,
        run_id=run_id if isinstance(run_id, str) else None,
        retry_after=retry_after,
        body=dict(inner),
        idempotency_key=idempotency_key,
    )


def error_from_response(
    status: int,
    headers: Mapping[str, str],
    text: str,
    *,
    idempotency_key: str | None = None,
) -> ApiError:
    """The error an HTTP error response stands for. `text` is the body, already decoded and
    with the API key removed. A body that is not a Seek error object (`{"error": {"code":
    str, ...}}`) still gives a typed error: by status, else `UnknownError`."""
    retry_after = parse_retry_after(headers.get("retry-after"))
    try:
        parsed = json.loads(text) if text else None
    except ValueError:
        parsed = None
    inner = parsed.get("error") if isinstance(parsed, Mapping) else None
    if isinstance(inner, Mapping) and isinstance(inner.get("code"), str):
        return error_from_object(
            inner, status=status, retry_after=retry_after, idempotency_key=idempotency_key
        )
    cls = STATUS_CLASSES.get(status, UnknownError)
    return cls(
        f"HTTP {status} without a Seek error object",
        status=status,
        retry_after=retry_after,
        body=text[:BODY_CHARS],
        idempotency_key=idempotency_key,
    )
