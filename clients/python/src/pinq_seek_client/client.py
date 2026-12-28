"""SeekClient and AsyncSeekClient: the HTTP API of Q&D Seek.

Both have the same methods (`seek`, `seek_stream`, `get_run`, `health`, `ready`) and the same
behaviour; AsyncSeekClient's are coroutines and an async iterator. Each owns one httpx client
(a connection pool) for its life: use it as a context manager, or call `close()` /
`aclose()`. One SeekClient may be shared by many threads; one AsyncSeekClient by many tasks
of one event loop.

**Timeouts.** A seek runs on the server for up to its deadline (`limits.deadline_ms`, or the
server's default, 60 s unless the deployment changed it: pass `default_deadline_ms` when it
did) plus a legal overrun, so its attempt timeout is `deadline_ms / 1000 + deadline_grace_s`
(35 s by default: request.DEADLINE_GRACE_S). `timeout` (30 s) is the attempt timeout of the
other calls. `connect_timeout` (10 s) bounds connecting. A stream's timeout applies between
two reads (the service sends a heartbeat every 10 s).

**Retries** (`RetryPolicy`, `_retry`): `seek`, `seek_stream` (until the stream opens) and
`get_run` retry what is safe; `health` and `ready` make one attempt. Every seek carries an
idempotency key (the caller's, or a new one), the same on every attempt with the same bytes,
so a retry after a lost response replays the stored run rather than running it again.

**The key.** Held in a `Secret` and added to each request by an httpx auth hook: it is not
among the client's headers, in a `repr`, in an error or in a log line. `health` and `ready`
do not send it (those endpoints need none).

What this client does not do: reconnect a stream that broke (it raises, with the run id, so
`get_run` can fetch the stored run), cache, or validate a request the way the service does
(the service's 422 says what is wrong).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any
from urllib.parse import quote

import httpx

from pinq_seek_client import _retry
from pinq_seek_client._retry import Budget, RetryPolicy, retryable_status, retryable_transport
from pinq_seek_client._secret import BearerAuth, Secret
from pinq_seek_client._sse import SSEParser
from pinq_seek_client._version import USER_AGENT
from pinq_seek_client.errors import (
    CLIENT_TIMEOUT,
    INVALID_RESPONSE,
    TRANSPORT_ERROR,
    ApiError,
    ClientTimeout,
    InvalidResponse,
    SeekError,
    TransportError,
    error_from_object,
    error_from_response,
)
from pinq_seek_client.events import AnswerEvent, ErrorEvent, StartedEvent, StreamEvent, parse_event
from pinq_seek_client.models import Readiness, RunInProgress, SeekResult
from pinq_seek_client.request import (
    DEADLINE_GRACE_S,
    DEFAULT_DEADLINE_MS,
    LimitsLike,
    SeekBody,
    WantLike,
    seek_body,
)

logger = logging.getLogger("pinq_seek_client")

JSON = {"Content-Type": "application/json", "Accept": "application/json"}
EVENT_STREAM = {"Content-Type": "application/json", "Accept": "text/event-stream"}


class _Base:
    """What both clients share: configuration, timeouts, and reading responses."""

    def __init__(
        self,
        base_url: str,
        api_key: str | Secret,
        *,
        timeout: float = 30.0,
        connect_timeout: float = 10.0,
        retry: RetryPolicy | None = None,
        default_deadline_ms: int = DEFAULT_DEADLINE_MS,
        deadline_grace_s: float = DEADLINE_GRACE_S,
    ) -> None:
        self._secret = api_key if isinstance(api_key, Secret) else Secret(api_key)
        self.base_url = base_url
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.retry = retry or RetryPolicy()
        self.default_deadline_ms = default_deadline_ms
        self.deadline_grace_s = deadline_grace_s

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base_url={self.base_url!r})"

    def _client_kwargs(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "auth": BearerAuth(self._secret),
            "headers": {"User-Agent": USER_AGENT},
            "follow_redirects": False,
        }

    def _timeout(self, read: float) -> httpx.Timeout:
        return httpx.Timeout(read, connect=min(self.connect_timeout, read))

    def _seek_timeout(self, body: SeekBody) -> float:
        return body.deadline_ms / 1000 + self.deadline_grace_s

    def _body(
        self,
        need: str,
        context: str,
        want: WantLike | None,
        sources: Sequence[Mapping[str, Any]] | None,
        limits: LimitsLike | None,
        idempotency_key: str | None,
        draft: Mapping[str, Any] | None = None,
    ) -> SeekBody:
        fields: dict[str, Any] = {"need": need}
        if context != "":
            fields["context"] = context
        if draft is not None:
            fields["draft"] = dict(draft)
        return seek_body(
            fields,
            want=want,
            sources=sources,
            limits=limits,
            idempotency_key=idempotency_key,
            default_deadline_ms=self.default_deadline_ms,
        )

    def _error(self, response: httpx.Response, key: str | None) -> ApiError:
        return error_from_response(
            response.status_code,
            response.headers,
            self._secret.scrub(response.text),
            idempotency_key=key,
        )

    @staticmethod
    def _transport_error(
        exc: httpx.TransportError, key: str | None, run_id: str | None = None
    ) -> TransportError:
        if isinstance(exc, httpx.TimeoutException):
            return ClientTimeout(
                f"no response within the timeout ({type(exc).__name__})",
                code=CLIENT_TIMEOUT,
                run_id=run_id,
                idempotency_key=key,
            )
        return TransportError(
            f"the connection failed ({type(exc).__name__})",
            code=TRANSPORT_ERROR,
            run_id=run_id,
            idempotency_key=key,
        )

    @staticmethod
    def _json(response: httpx.Response, what: str) -> Any:
        try:
            return response.json()
        except ValueError:
            raise InvalidResponse(
                f"{what}: HTTP {response.status_code} with a body that is not JSON",
                code=INVALID_RESPONSE,
                status=response.status_code,
            ) from None

    def _result(self, response: httpx.Response, key: str | None = None) -> SeekResult:
        try:
            return SeekResult.from_dict(self._json(response, "a seek result"))
        except InvalidResponse as e:
            e.status, e.idempotency_key = response.status_code, key
            raise

    def _run(self, response: httpx.Response, run_id: str) -> SeekResult | RunInProgress:
        if response.status_code == 202:
            body = self._json(response, "a running run")
            body = body if isinstance(body, Mapping) else {}
            found = body.get("run_id")
            return RunInProgress(
                run_id=found if isinstance(found, str) else run_id,
                status=str(body.get("status", "running")),
                raw=body,
            )
        return self._result(response)

    def _readiness(self, response: httpx.Response) -> Readiness:
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, Mapping) or not isinstance(body.get("ready"), bool):
            if response.status_code == 200:
                raise InvalidResponse(
                    "GET /readyz: not a readiness object", code=INVALID_RESPONSE, status=200
                )
            raise self._error(response, None)
        detail = body.get("detail") if body["ready"] else body.get("reason")
        profile = body.get("profile")
        return Readiness(
            ready=body["ready"],
            detail=detail if isinstance(detail, str) else "",
            profile=profile if isinstance(profile, str) else None,
            raw=body,
        )

    def _health(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code != 200:
            raise self._error(response, None)
        body = self._json(response, "GET /healthz")
        if not isinstance(body, Mapping):
            raise InvalidResponse("GET /healthz: not an object", code=INVALID_RESPONSE)
        return dict(body)

    @staticmethod
    def _log_retry(method: str, path: str, error: SeekError, budget: Budget, delay: float) -> None:
        logger.info(
            "%s %s: %s (status %s, code %s); retry %d of %d in %.2f s",
            method,
            path,
            type(error).__name__,
            error.status,
            error.code,
            budget.attempt,
            budget.policy.max_attempts - 1,
            delay,
        )

    @staticmethod
    def _stream_error(event: ErrorEvent, key: str, run_id: str | None) -> ApiError:
        error = error_from_object(event.error, idempotency_key=key)
        if error.run_id is None:
            error.run_id = run_id
        return error

    @staticmethod
    def _undecodable(exc: httpx.HTTPError, key: str | None) -> InvalidResponse:
        return InvalidResponse(
            f"the response could not be read ({type(exc).__name__})",
            code=INVALID_RESPONSE,
            idempotency_key=key,
        )

    @staticmethod
    def _incomplete(key: str, run_id: str | None) -> TransportError:
        return TransportError(
            "the stream ended before its answer event",
            code=TRANSPORT_ERROR,
            run_id=run_id,
            idempotency_key=key,
        )

    @staticmethod
    def _is_event_stream(response: httpx.Response) -> bool:
        kind = response.headers.get("content-type", "")
        return kind.split(";")[0].strip().lower() == "text/event-stream"


class SeekClient(_Base):
    """The synchronous client (module docstring). `transport` replaces httpx's network
    transport (tests run the service in-process with it)."""

    def __init__(
        self,
        base_url: str,
        api_key: str | Secret,
        *,
        timeout: float = 30.0,
        connect_timeout: float = 10.0,
        retry: RetryPolicy | None = None,
        default_deadline_ms: int = DEFAULT_DEADLINE_MS,
        deadline_grace_s: float = DEADLINE_GRACE_S,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            base_url,
            api_key,
            timeout=timeout,
            connect_timeout=connect_timeout,
            retry=retry,
            default_deadline_ms=default_deadline_ms,
            deadline_grace_s=deadline_grace_s,
        )
        self._http = httpx.Client(transport=transport, **self._client_kwargs())

    def __enter__(self) -> SeekClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------------ the calls

    def seek(
        self,
        need: str,
        *,
        context: str = "",
        want: WantLike | None = None,
        sources: Sequence[Mapping[str, Any]] | None = None,
        limits: LimitsLike | None = None,
        idempotency_key: str | None = None,
        draft: Mapping[str, Any] | None = None,
    ) -> SeekResult:
        """`POST /v1/seek`: run one request and return its result. `context` "" and the
        parts left None are not sent (the server's defaults apply); `sources` None reads the
        tenant's default sources. `draft` ({"text": ..., "mode": "review"}; the dossier format
        only): a reply about to go out; `dossier.left_out` says what it leaves out. With
        "searched": False, a reply written without looking anything up, nothing is judged."""
        body = self._body(need, context, want, sources, limits, idempotency_key, draft)
        response = self._call(
            "POST",
            "/v1/seek",
            content=body.content,
            headers=JSON,
            attempt_timeout=self._seek_timeout(body),
            key=body.idempotency_key,
        )
        return self._result(response, body.idempotency_key)

    def seek_stream(
        self,
        need: str,
        *,
        context: str = "",
        want: WantLike | None = None,
        sources: Sequence[Mapping[str, Any]] | None = None,
        limits: LimitsLike | None = None,
        idempotency_key: str | None = None,
    ) -> Iterator[StreamEvent]:
        """`POST /v1/seek/stream`: the run's events as they happen (`events`), ending with an
        `AnswerEvent`. An `error` event, or a stream that breaks or ends before the answer,
        raises (with the run id once `started` was seen). Close the iterator (or exhaust
        it) to release the connection; the run continues on the server either way."""
        body = self._body(need, context, want, sources, limits, idempotency_key)
        return self._events(body)

    def get_run(self, run_id: str) -> SeekResult | RunInProgress:
        """`GET /v1/runs/{run_id}`: the stored run (with its full evidence, even when the
        request omitted it), or `RunInProgress`; `RunNotFound` / `RunLost` otherwise."""
        response = self._call(
            "GET",
            f"/v1/runs/{quote(run_id, safe='')}",
            attempt_timeout=self.timeout,
            ok=(200, 202),
        )
        return self._run(response, run_id)

    def health(self) -> dict[str, Any]:
        """`GET /healthz` (liveness): the service's body, `{"status": "ok"}`. One attempt."""
        return self._health(self._once("GET", "/healthz"))

    def ready(self) -> Readiness:
        """`GET /readyz` (readiness): ready or not, and why. One attempt."""
        return self._readiness(self._once("GET", "/readyz"))

    # ------------------------------------------------------------------ the loop

    def _once(self, method: str, path: str) -> httpx.Response:
        try:
            return self._http.request(method, path, timeout=self._timeout(self.timeout), auth=None)
        except httpx.TransportError as e:
            error = self._transport_error(e, None)
        raise error from None

    def _call(
        self,
        method: str,
        path: str,
        *,
        attempt_timeout: float,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        key: str | None = None,
        ok: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        budget = Budget(self.retry, attempt_timeout)
        while True:
            error: SeekError
            try:
                response = self._http.request(
                    method,
                    path,
                    content=content,
                    headers=headers,
                    timeout=self._timeout(budget.timeout()),
                )
            except httpx.TransportError as e:
                error, retryable = self._transport_error(e, key), retryable_transport(e)
            except httpx.HTTPError as e:
                raise self._undecodable(e, key) from None
            else:
                logger.debug("%s %s -> %d", method, path, response.status_code)
                if response.status_code in ok:
                    return response
                error = self._error(response, key)
                retryable = retryable_status(error.status, error.code)
            delay = budget.wait(error, retryable)
            if delay is None:
                raise error from None
            self._log_retry(method, path, error, budget, delay)
            _retry.sleep(delay)

    def _open_stream(self, body: SeekBody) -> httpx.Response:
        key = body.idempotency_key
        attempt_timeout = self._seek_timeout(body)
        budget = Budget(self.retry, attempt_timeout)
        while True:
            error: SeekError
            request = self._http.build_request(
                "POST",
                "/v1/seek/stream",
                content=body.content,
                headers=EVENT_STREAM,
                timeout=self._timeout(attempt_timeout),
            )
            try:
                response = self._http.send(request, stream=True)
                if response.status_code == 200 and self._is_event_stream(response):
                    return response
                try:
                    response.read()
                finally:
                    response.close()
            except httpx.TransportError as e:
                error, retryable = self._transport_error(e, key), retryable_transport(e)
            else:
                if response.status_code == 200:
                    raise InvalidResponse(
                        "POST /v1/seek/stream: HTTP 200 that is not an event stream",
                        code=INVALID_RESPONSE,
                        status=200,
                        idempotency_key=key,
                    )
                error = self._error(response, key)
                retryable = retryable_status(error.status, error.code)
            delay = budget.wait(error, retryable)
            if delay is None:
                raise error from None
            self._log_retry("POST", "/v1/seek/stream", error, budget, delay)
            _retry.sleep(delay)

    def _events(self, body: SeekBody) -> Iterator[StreamEvent]:
        key = body.idempotency_key
        response = self._open_stream(body)
        run_id: str | None = None
        answered = False
        failure: SeekError | None = None
        try:
            parser = SSEParser()
            for chunk in response.iter_text():
                for name, data in parser.feed(chunk):
                    event = parse_event(name, data)
                    if isinstance(event, ErrorEvent):
                        failure = self._stream_error(event, key, run_id)
                        break
                    if isinstance(event, StartedEvent):
                        run_id = event.run_id
                    answered = answered or isinstance(event, AnswerEvent)
                    yield event
                if failure is not None:
                    break
        except httpx.TransportError as e:
            failure = self._transport_error(e, key, run_id)
        finally:
            response.close()
        if failure is not None:
            raise failure from None
        if not answered:
            raise self._incomplete(key, run_id)


class AsyncSeekClient(_Base):
    """The asynchronous client: SeekClient's methods as coroutines, `seek_stream` an async
    iterator (module docstring)."""

    def __init__(
        self,
        base_url: str,
        api_key: str | Secret,
        *,
        timeout: float = 30.0,
        connect_timeout: float = 10.0,
        retry: RetryPolicy | None = None,
        default_deadline_ms: int = DEFAULT_DEADLINE_MS,
        deadline_grace_s: float = DEADLINE_GRACE_S,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            base_url,
            api_key,
            timeout=timeout,
            connect_timeout=connect_timeout,
            retry=retry,
            default_deadline_ms=default_deadline_ms,
            deadline_grace_s=deadline_grace_s,
        )
        self._http = httpx.AsyncClient(transport=transport, **self._client_kwargs())

    async def __aenter__(self) -> AsyncSeekClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def seek(
        self,
        need: str,
        *,
        context: str = "",
        want: WantLike | None = None,
        sources: Sequence[Mapping[str, Any]] | None = None,
        limits: LimitsLike | None = None,
        idempotency_key: str | None = None,
        draft: Mapping[str, Any] | None = None,
    ) -> SeekResult:
        """`SeekClient.seek`, awaited."""
        body = self._body(need, context, want, sources, limits, idempotency_key, draft)
        response = await self._call(
            "POST",
            "/v1/seek",
            content=body.content,
            headers=JSON,
            attempt_timeout=self._seek_timeout(body),
            key=body.idempotency_key,
        )
        return self._result(response, body.idempotency_key)

    def seek_stream(
        self,
        need: str,
        *,
        context: str = "",
        want: WantLike | None = None,
        sources: Sequence[Mapping[str, Any]] | None = None,
        limits: LimitsLike | None = None,
        idempotency_key: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """`SeekClient.seek_stream`, as an async iterator (`async for event in ...`)."""
        body = self._body(need, context, want, sources, limits, idempotency_key)
        return self._events(body)

    async def get_run(self, run_id: str) -> SeekResult | RunInProgress:
        """`SeekClient.get_run`, awaited."""
        response = await self._call(
            "GET",
            f"/v1/runs/{quote(run_id, safe='')}",
            attempt_timeout=self.timeout,
            ok=(200, 202),
        )
        return self._run(response, run_id)

    async def health(self) -> dict[str, Any]:
        """`SeekClient.health`, awaited."""
        return self._health(await self._once("GET", "/healthz"))

    async def ready(self) -> Readiness:
        """`SeekClient.ready`, awaited."""
        return self._readiness(await self._once("GET", "/readyz"))

    async def _once(self, method: str, path: str) -> httpx.Response:
        try:
            return await self._http.request(
                method, path, timeout=self._timeout(self.timeout), auth=None
            )
        except httpx.TransportError as e:
            error = self._transport_error(e, None)
        raise error from None

    async def _call(
        self,
        method: str,
        path: str,
        *,
        attempt_timeout: float,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        key: str | None = None,
        ok: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        budget = Budget(self.retry, attempt_timeout)
        while True:
            error: SeekError
            try:
                response = await self._http.request(
                    method,
                    path,
                    content=content,
                    headers=headers,
                    timeout=self._timeout(budget.timeout()),
                )
            except httpx.TransportError as e:
                error, retryable = self._transport_error(e, key), retryable_transport(e)
            except httpx.HTTPError as e:
                raise self._undecodable(e, key) from None
            else:
                logger.debug("%s %s -> %d", method, path, response.status_code)
                if response.status_code in ok:
                    return response
                error = self._error(response, key)
                retryable = retryable_status(error.status, error.code)
            delay = budget.wait(error, retryable)
            if delay is None:
                raise error from None
            self._log_retry(method, path, error, budget, delay)
            await _retry.asleep(delay)

    async def _open_stream(self, body: SeekBody) -> httpx.Response:
        key = body.idempotency_key
        attempt_timeout = self._seek_timeout(body)
        budget = Budget(self.retry, attempt_timeout)
        while True:
            error: SeekError
            request = self._http.build_request(
                "POST",
                "/v1/seek/stream",
                content=body.content,
                headers=EVENT_STREAM,
                timeout=self._timeout(attempt_timeout),
            )
            try:
                response = await self._http.send(request, stream=True)
                if response.status_code == 200 and self._is_event_stream(response):
                    return response
                try:
                    await response.aread()
                finally:
                    await response.aclose()
            except httpx.TransportError as e:
                error, retryable = self._transport_error(e, key), retryable_transport(e)
            else:
                if response.status_code == 200:
                    raise InvalidResponse(
                        "POST /v1/seek/stream: HTTP 200 that is not an event stream",
                        code=INVALID_RESPONSE,
                        status=200,
                        idempotency_key=key,
                    )
                error = self._error(response, key)
                retryable = retryable_status(error.status, error.code)
            delay = budget.wait(error, retryable)
            if delay is None:
                raise error from None
            self._log_retry("POST", "/v1/seek/stream", error, budget, delay)
            await _retry.asleep(delay)

    async def _events(self, body: SeekBody) -> AsyncIterator[StreamEvent]:
        key = body.idempotency_key
        response = await self._open_stream(body)
        run_id: str | None = None
        answered = False
        failure: SeekError | None = None
        try:
            parser = SSEParser()
            async for chunk in response.aiter_text():
                for name, data in parser.feed(chunk):
                    event = parse_event(name, data)
                    if isinstance(event, ErrorEvent):
                        failure = self._stream_error(event, key, run_id)
                        break
                    if isinstance(event, StartedEvent):
                        run_id = event.run_id
                    answered = answered or isinstance(event, AnswerEvent)
                    yield event
                if failure is not None:
                    break
        except httpx.TransportError as e:
            failure = self._transport_error(e, key, run_id)
        finally:
            await response.aclose()
        if failure is not None:
            raise failure from None
        if not answered:
            raise self._incomplete(key, run_id)
