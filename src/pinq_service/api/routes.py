"""HTTP routes: /v1/seek, /v1/seek/stream, /v1/runs/{id}, health, metrics.

Bodies are read here, capped at `settings.max_body_bytes` BEFORE parsing (413), so the raw
bytes are available for the idempotency fingerprint and nothing unbounded is buffered.
Admission order: auth (401), rate limit (429), readiness (503), body (413), parse (422),
limits and collections (422/403).

The stream (`text/event-stream`) carries the driver's events in order: `started`, per
question `question`, `evidence`, `draft`, then `stopped`, and `answer` (sent once the run is
stored, so a client that reads it can GET the run at once). The stream opens once the
request is admitted, before its idempotency claim and worker slot, so a duplicate waiting
on its first request heartbeats; a refusal there (busy, idempotency conflict) or a run
that fails ends the stream with one `error` event ({code, message, run_id, ...}, as the JSON error
body would carry). A comment heartbeat is sent every `HEARTBEAT_S` seconds. A client that
disconnects does not cancel the run.
"""

from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from sse_starlette import EventSourceResponse
from starlette.responses import JSONResponse, Response

from pinq_service.api.errors import ApiError, error_object, error_response, unauthorized
from pinq_service.api.service import Done, SeekService, bearer_token
from pinq_service.events import Event
from pinq_service.models import SeekRequest
from pinq_service.runstore import new_run_id
from pinq_service.tenants import TenantRecord

HEARTBEAT_S: float = 10
RUN_READ_COST = 0.2  # tokens a GET /v1/runs/{id} takes from the tenant's bucket

router = APIRouter()


def service_of(request: Request) -> SeekService:
    return request.app.state.service


def body_timeout(timeout_s: float) -> ApiError:
    return ApiError(
        408, "request_timeout", f"the request body did not arrive within {timeout_s:g} s"
    )


async def read_body(request: Request, cap: int, timeout_s: float) -> bytes:
    """The body, at most `cap` bytes, all of it within `timeout_s` (408 otherwise)."""
    try:
        async with asyncio.timeout(timeout_s):
            return await _read_capped(request, cap)
    except TimeoutError:
        raise body_timeout(timeout_s) from None


def too_large(cap: int) -> ApiError:
    return ApiError(413, "too_large", f"the request body exceeds {cap} bytes")


def check_content_length(declared: str | None, cap: int) -> None:
    """The one Content-Length rule of both body readers (this module's and the MCP
    endpoint's): absent is fine; anything but ASCII digits is 400 bad_request; more than
    `cap` is 413 too_large, before a byte of the body is read."""
    if declared is None:
        return
    if not (declared.isascii() and declared.isdigit()):
        raise ApiError(400, "bad_request", "invalid Content-Length")
    if int(declared) > cap:
        raise too_large(cap)


async def _read_capped(request: Request, cap: int) -> bytes:
    check_content_length(request.headers.get("content-length"), cap)
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > cap:
            raise too_large(cap)
        chunks.append(chunk)
    return b"".join(chunks)


async def admit(request: Request) -> tuple[SeekService, TenantRecord, SeekRequest, bytes]:
    svc = service_of(request)
    tenant = await svc.io(svc.authenticate, request.headers.get("authorization"))
    svc.rate_limit(tenant)
    svc.require_ready()
    body = await read_body(request, svc.settings.max_body_bytes, svc.settings.body_read_timeout_s)
    req = svc.parse(body)
    svc.precheck(tenant, req)
    return svc, tenant, req, body


@router.post("/v1/seek")
async def seek(request: Request) -> Response:
    svc = service_of(request)
    try:
        svc, tenant, req, body = await admit(request)
        started = await svc.start(
            tenant,
            req,
            fp=svc.fingerprint(body),
            run_id=new_run_id(),
            authorization=request.headers.get("authorization"),
        )
    except Exception as e:
        svc.count_error(e)
        return error_response(e)
    done = await started.result
    if done.error is not None:  # counted where it happened
        return error_response(done.error, started.run_id)
    assert done.response is not None
    return JSONResponse(done.response.model_dump(mode="json"))


def _sse(kind: str, data: Any) -> dict[str, str]:
    return {"event": kind, "data": json.dumps(data, ensure_ascii=False)}


async def _events(queue: asyncio.Queue[Event | Done], run_id: str) -> AsyncIterator[dict[str, str]]:
    held: dict[str, str] | None = None
    while True:
        item = await queue.get()
        if isinstance(item, Done):
            if item.error is not None:
                _, inner, _ = error_object(item.error, run_id)
                yield _sse("error", inner)
            elif held is not None:
                yield held
            return
        if item.kind == "answer":
            held = _sse("answer", dict(item.data))  # sent once the run is stored
            continue
        yield _sse(item.kind, dict(item.data))


@router.post("/v1/seek/stream")
async def seek_stream(request: Request) -> Response:
    svc = service_of(request)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Event | Done] = asyncio.Queue()

    def emit(item: Event | Done) -> None:  # called on the run's worker thread
        loop.call_soon_threadsafe(queue.put_nowait, item)

    try:
        svc, tenant, req, body = await admit(request)
    except Exception as e:
        svc.count_error(e)
        return error_response(e)
    authorization = request.headers.get("authorization")

    async def events() -> AsyncIterator[dict[str, str]]:
        # The stream is open (and heartbeating) before the claim and the worker slot: a
        # duplicate waiting on its first request's run does not hold the client silent.
        try:
            started = await svc.start(
                tenant,
                req,
                fp=svc.fingerprint(body),
                run_id=new_run_id(),
                emit=emit,
                authorization=authorization,
            )
        except Exception as e:
            svc.count_error(e)
            yield _sse("error", error_object(e)[1])
            return
        async for item in _events(queue, started.run_id):
            yield item

    return EventSourceResponse(
        events(),
        ping=HEARTBEAT_S,
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.get("/v1/runs/{run_id}")
async def get_run(request: Request, run_id: str) -> Response:
    svc = service_of(request)
    try:
        tenant = await svc.io(svc.authenticate, request.headers.get("authorization"))
        svc.rate_limit(tenant, RUN_READ_COST)
        status, stored = await svc.io(svc.stored, tenant, run_id)
    except Exception as e:
        svc.count_error(e)
        return error_response(e)
    return JSONResponse(stored, status_code=status)


@router.get("/healthz")
async def healthz() -> Response:
    return JSONResponse({"status": "ok"})


@router.get("/readyz")
async def readyz(request: Request) -> Response:
    svc = service_of(request)
    # The probe (and the run store) only: saturation is each request's 503 "busy", so a
    # loaded replica is not pulled from the load balancer and flapped back.
    profile = svc.settings.profile  # which defaults the roles came from (settings)
    if not svc.ready:
        return JSONResponse(
            {"ready": False, "reason": svc.probe_detail, "profile": profile}, status_code=503
        )
    return JSONResponse({"ready": True, "detail": svc.probe_detail, "profile": profile})


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    svc = service_of(request)
    token = svc.settings.metrics_token
    if token is not None:
        given = bearer_token(request.headers.get("authorization")) or ""
        if not hmac.compare_digest(given.encode(), token.get_secret_value().encode()):
            e = unauthorized("the metrics token is required")
            return error_response(e)
    body, content_type = svc.metrics.render()
    return Response(body, media_type=content_type)
