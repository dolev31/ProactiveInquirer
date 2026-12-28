"""The FastAPI application: `create_app(settings, ...)`.

The lifespan builds the process-wide singletons ONCE: the SeekDriver (holding the shared
CallLimiter) and its DefaultSourceFactory (CollectionRegistry, EgressPolicy with its
boot-built DNS resolver, MCP session slots), the run store, the tenant registry, the
metrics registry and the bounded worker pool (`settings.pool_size`). Unless an LLM factory
is injected (tests), it calls `make_llm_factory(settings)`, which refuses a non-production
configuration (`require_production`) and an unpriced model: a misconfigured server fails at
boot, not on the first request.

A background task checks readiness (`probe_loop`): it calls the models at startup and then only when
something says that they may have changed, or rarely; /readyz and the seek routes report 503 until
they answer. On shutdown the pool finishes the runs in flight (they are stored) before the process
exits.

Everything is injectable for tests: `driver`, `llm_factory`, `source_factory`, `store`,
`tenants`, `metrics`, `probe`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
import traceback
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from sse_starlette.sse import AppStatus
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from pinq_service.api.errors import error_response
from pinq_service.api.routes import router
from pinq_service.api.service import SeekService
from pinq_service.driver import DefaultSourceFactory, SeekDriver, SourceFactory
from pinq_service.llm import LLMFactory, make_llm_factory
from pinq_service.mcp_server import McpEndpoint, SeekMCP
from pinq_service.metrics import SeekMetrics
from pinq_service.probe import ProbeResult, listing_state, run_probe
from pinq_service.promptset import check_prompt_set
from pinq_service.runstore import FileRunStore, RunStore, Sweeper
from pinq_service.settings import Settings
from pinq_service.sources.hosted import collect_superseded_docs
from pinq_service.tenants import TenantRegistry

logger = logging.getLogger(__name__)

Probe = Callable[[], ProbeResult]


async def probe_loop(svc: SeekService, probe: Probe, watch: Callable[[], str] | None) -> None:
    """Every `probe_interval_s`: `watch`, what the model hosts' free listings say
    (`probe.listing_state`), and the run store. `probe` calls the models, which is paid for: at the
    start; while it fails (`Readiness.wait_s`); when `watch` says something else than when the probe
    last passed; after a run whose model call failed or was cut; and when it last passed
    `probe_completion_interval_s` ago. Only `probe` decides whether the service is ready."""
    seen: str | None = None  # what `watch` said just before the probe last passed
    passed_at = 0.0
    while True:
        try:
            listed = await asyncio.to_thread(watch) if watch else ""
        except Exception as e:  # it is only a reason to probe: this loop must not end
            listed = f"the listings raised {type(e).__name__}"
        was, first_failure = svc.ready, False
        old = time.monotonic() - passed_at >= svc.settings.probe_completion_interval_s
        if listed != seen or svc.readiness.doubted or old:
            svc.readiness.doubted = False
            try:
                result = await asyncio.to_thread(probe)
            except Exception as e:
                result = ProbeResult(False, f"the probe raised {type(e).__name__}")
            first_failure = not result.ok and not svc.readiness.failed and not was
            svc.readiness.record(result)
            seen, passed_at = (listed if result.ok else None), time.monotonic()
        await svc.io(svc.check_store)
        if svc.ready != was or first_failure:  # a service that never became ready says so too
            log = logger.info if svc.ready else logger.warning
            state = "ready" if svc.ready else "not ready"
            log("service %s: %s%s", state, svc.probe_detail, svc.next_step)
        await asyncio.sleep(svc.readiness.wait_s(svc.settings.probe_interval_s))


def streams_outlast_a_stop() -> None:
    """Take back the server's signal handler. sse-starlette puts its own over uvicorn's
    when it is imported, and from the signal on it ends every stream as it begins: an MCP call or a
    `/v1/seek/stream` that was just arriving got no answer, and its run went on for nobody. Here
    the server waits for the streams, for `shutdown_grace_s`."""
    if uvicorn.Server.handle_exit is AppStatus.handle_exit:
        uvicorn.Server.handle_exit = AppStatus.original_handler  # type: ignore[method-assign,assignment]


def create_app(
    settings: Settings,
    *,
    driver: Any = None,
    llm_factory: LLMFactory | None = None,
    source_factory: SourceFactory | None = None,
    store: RunStore | None = None,
    tenants: TenantRegistry | None = None,
    metrics: SeekMetrics | None = None,
    probe: Probe | None = None,
) -> FastAPI:
    if driver is not None and probe is None and llm_factory is None:
        raise ValueError("an injected driver needs a probe or the llm_factory to probe with")
    streams_outlast_a_stop()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # refuse to start on a swapped template (promptset)
        prompts = check_prompt_set(answer_template=settings.answer_template)
        logger.info("prompt set: %s", " ".join(f"{n}={h[:12]}" for n, h in prompts.items()))
        llm = llm_factory
        drv = driver
        if drv is None:
            if llm is None:
                llm = make_llm_factory(settings)  # require_production + prices, fail fast
            factory = source_factory or DefaultSourceFactory.from_settings(settings)
            drv = SeekDriver(settings, source_factory=factory, llm_factory=llm)
            if isinstance(factory, DefaultSourceFactory):
                # Index the registered collections in the background, so first requests find
                # them loaded (a cold one is refused "loading" past the open timeout).
                threading.Thread(
                    target=_prewarm, args=(factory,), name="seek-prewarm", daemon=True
                ).start()
            app.state.source_factory = factory
        assert llm is not None or probe is not None
        probe_fn: Probe = probe or (lambda: run_probe(settings, llm))  # type: ignore[arg-type]
        # an injected probe says nothing of a model host: there is none to watch
        watch = None if probe else (lambda: listing_state(settings))
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=settings.pool_size, thread_name_prefix="seek-run"
        )
        run_store = store or FileRunStore(
            settings.runstore_dir,
            run_ttl_s=settings.run_ttl_s,
            idempotency_ttl_s=settings.idempotency_ttl_s,
        )
        sweeper = (
            Sweeper(
                run_store,
                interval_s=settings.sweep_interval_s,
                tasks=(
                    (
                        "superseded collection docs",
                        lambda: collect_superseded_docs(
                            settings.collections_dir, grace_s=settings.hosted_gc_grace_s
                        ),
                    ),
                ),
            )
            if isinstance(run_store, FileRunStore)
            else None
        )
        svc = SeekService(
            settings,
            driver=drv,
            store=run_store,
            tenants=tenants or TenantRegistry(settings.tenants_file),
            metrics=metrics or SeekMetrics(),
            pool=pool,
        )
        mcp = SeekMCP(svc)  # served per request by McpEndpoint (no session manager)
        svc.check_store()  # at boot: an unwritable store is not ready from the start
        if svc.store_problem:
            logger.error("%s", svc.store_problem)
        app.state.service = svc
        app.state.mcp = mcp
        app.state.sweeper = sweeper
        if sweeper is not None:
            sweeper.start()
        task = asyncio.create_task(probe_loop(svc, probe_fn, watch))
        try:
            yield
        finally:
            # One shutdown budget: uvicorn has waited up to shutdown_grace_s for the open
            # requests, whose callers got their answers. Left are runs whose client had gone:
            # each gets shutdown_grace_s from its own start, so the two waits together are about
            # shutdown_grace_s. Runs finish on the pool and are stored; past the grace their
            # claims are released, and such a run may still complete and store here while a retry
            # runs on another replica (a possible double execution, accepted to free the key).
            await svc.drain(settings.shutdown_grace_s)
            task.cancel()
            if sweeper is not None:
                sweeper.stop()
            # Not joined here, but the interpreter joins executor threads at exit: a run
            # still going holds the process until it ends (its deadline + answer_grace_s +
            # closing its sources bound that) or the orchestrator's SIGKILL. The workers stay
            # non-daemon so a run that can finish is stored rather than cut mid-write.
            pool.shutdown(wait=False)
            svc.io_pool.shutdown(wait=False)

    app = FastAPI(
        title="Q&D Seek",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.include_router(router)
    app.router.add_route("/mcp", McpEndpoint(), methods=["GET", "POST", "DELETE"])  # 405 but POST

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> Response:
        return error_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> Response:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(
            {"error": {"code": code, "message": str(exc.detail)}},
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    # No exception handler for Exception: Starlette's ServerErrorMiddleware re-raises after
    # calling one, and uvicorn then logs the exception's text. CatchAll answers instead.
    app.add_middleware(CatchAll)
    return app


def _prewarm(factory: DefaultSourceFactory) -> None:
    try:
        started = factory.registry.prewarm()
        logger.info("prewarming %d hosted collection(s)", len(started))
    except Exception as e:  # never fatal: requests build what they need
        logger.warning("hosted collection prewarm failed: %s", type(e).__name__)


class CatchAll:
    """ASGI middleware inside Starlette's ServerErrorMiddleware: an exception that escaped a
    route becomes a 500 `internal` envelope (when no response has started) and one log line
    naming its class (its frames, without the message, at DEBUG); nothing reaches uvicorn's
    own error logging."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as e:
            logger.error("unhandled %s on %s", type(e).__name__, scope.get("path", "?"))
            # The frames only: an exception's message can carry request data.
            logger.debug("where:\n%s", "".join(traceback.format_tb(e.__traceback__)))
            if not started:
                await JSONResponse(
                    {"error": {"code": "internal", "message": "internal error"}}, status_code=500
                )(scope, receive, send)
