"""SeekService: the admission and execution path the HTTP API and the MCP tool share.

1. **Admit** (`authenticate`, `rate_limit`, `parse`, `precheck`, `require_ready`): a bearer
   key -> its tenant (401 otherwise); the tenant's token bucket (429 + Retry-After); the
   body as a SeekRequest (422, never echoing input); `limits.clamp` (422 "limits") and the
   hosted collections the request names must be enabled for the tenant (403); the
   Questioner probe must have passed (503 "not_ready").
2. **Start** (`start`): with an idempotency key, claim it first (`RunStore.claim`): a stored
   run with the same body fingerprint is returned as it was (no second run); one still
   running is waited for (at most `join_wait_s`, the longest that run can take, then
   409 "idempotency_in_progress"); another body is 409 "idempotency_conflict". Then a
   worker slot: at most `settings.pool_size` runs execute at once, at most
   `max_runs_per_tenant` of them for one tenant, and a request that finds none is refused
   (503 "busy", counted) instead of queuing behind them. The run executes on the bounded
   ThreadPoolExecutor: a pending marker, `driver.execute`, the store
   (`outcome.persistence_record()`, with the request dumped redacted), then metrics, all
   on the worker thread, so a client that goes away does not stop the run: it completes,
   is stored, and `GET /v1/runs/{id}` returns it. A failed run releases its idempotency
   claim, so a retry can run.
3. The result reaches the caller as an awaitable `Started.result` and, for the stream, as
   events: the driver's events in order, then a `Done` sentinel once the run is stored.

The caller's view of a stored run (`caller_view`) drops the evidence when the request said
`include_evidence = false`; `GET /v1/runs/{id}` returns the stored run whole.

Idempotency notes: a degraded run is a completed run, so it replays under its key like any
other (retry with a new key to run again). The fingerprint key derives from
`answer_nonce_secret`: rotating it changes every fingerprint, so a retry in flight across the
rotation is a 409. Keys are scoped per transport.

Logs carry run ids, tenant ids, codes and exception classes: never the request, the
context, evidence or any header.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import hmac
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pinq_service.api.errors import ApiError, classify, unauthorized
from pinq_service.driver import SeekDriver, UpstreamUnavailable
from pinq_service.events import Event
from pinq_service.metrics import SeekMetrics
from pinq_service.models import HostedSourceSpec, SeekRequest, SeekResponse
from pinq_service.probe import ProbeResult, describe
from pinq_service.runstore import RunStore, fingerprint
from pinq_service.settings import Settings
from pinq_service.tenants import TenantRecord, TenantRegistry, retry_after_header

logger = logging.getLogger(__name__)

IDEMPOTENCY_POLL_S = 0.25
LOCKED_POLL_S = 1.0
PROBE_RETRY_S = 5.0
JOIN_SLACK_S = 30.0  # closing sources and storing, after deadline + answer_grace_s
_FINGERPRINT_LABEL = b"pinq-seek idempotency fingerprint v1"


def fingerprint_key(settings: Settings) -> bytes:
    """The server secret for body fingerprints, derived from the deployment's nonce secret
    under its own label (one secret to provision, separate keys)."""
    secret = settings.answer_nonce_secret.get_secret_value().encode("utf-8")
    return hmac.new(secret, _FINGERPRINT_LABEL, hashlib.sha256).digest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def caller_view(response: SeekResponse, req: SeekRequest) -> SeekResponse:
    """The response as the caller asked for it (a stored run keeps its full evidence)."""
    if req.want.include_evidence or response.evidence_omitted:
        return response
    return response.model_copy(update={"evidence": (), "evidence_omitted": True})


def shutting_down() -> ApiError:
    return ApiError(
        503, "shutting_down", "the service is shutting down; retry", headers={"Retry-After": "1"}
    )


def bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


@dataclass(frozen=True, slots=True)
class Done:
    """The stream's last item: the run's response, or the exception that ended it."""

    response: SeekResponse | None = None
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class Started:
    run_id: str
    result: asyncio.Future[Done]


Emit = Callable[[Event | Done], None]


def _retrieved(task: asyncio.Task[Any]) -> None:
    """Mark a detached task's exception as seen (its caller may have gone)."""
    if not task.cancelled() and task.exception() is not None:
        logger.debug("a start whose caller left ended with %s", type(task.exception()).__name__)


class Readiness:
    """The Questioner probe's verdict with hysteresis: strict until the first pass (not
    ready while it fails), then not ready only after `failures_to_unready` consecutive
    failures, so one slow probe does not pull a serving replica from the load balancer."""

    def __init__(self, failures_to_unready: int) -> None:
        self.failures_to_unready = failures_to_unready
        self.ready = False
        self.detail = "the questioner probe has not run yet"
        self.doubted = False  # since the last probe, a run's model call failed or was cut
        self._failures = 0

    @property
    def failed(self) -> bool:
        """The last probe ran and failed."""
        return self._failures > 0

    def wait_s(self, interval_s: float) -> float:
        """Until the next check: `interval_s`; after a failure `PROBE_RETRY_S`, and longer each
        time once the verdict is in (a check calls models that may still answer and cost)."""
        if not self.failed:
            return interval_s
        more = max(self._failures - self.failures_to_unready, 0)
        return min(interval_s, PROBE_RETRY_S * 2 ** min(more, 10))

    def record(self, result: ProbeResult) -> None:
        self.detail = result.detail
        if result.ok:
            self._failures, self.ready = 0, True
            return
        self._failures += 1  # before the first pass `ready` is still False: strict
        if self._failures >= self.failures_to_unready:
            self.ready = False


class SeekService:
    def __init__(
        self,
        settings: Settings,
        *,
        driver: SeekDriver | Any,
        store: RunStore,
        tenants: TenantRegistry,
        metrics: SeekMetrics,
        pool: concurrent.futures.ThreadPoolExecutor,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.driver = driver
        self.store = store
        self.tenants = tenants
        self.metrics = metrics
        self.pool = pool
        self._clock = clock
        self._fp_key = fingerprint_key(settings)
        # Store and tenants-file I/O (claims, reads, key re-checks, the writability check,
        # authentication's reload) on their own bounded pool: slow storage queues here, and
        # never stalls the event loop or asyncio's default executor (probe, validation).
        self.io_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=settings.io_threads, thread_name_prefix="seek-io"
        )
        self._running = 0
        self._running_by_tenant: dict[str, int] = {}  # ids from the tenants file only
        self._running_lock = threading.Lock()
        self.readiness = Readiness(settings.probe_failures_to_unready)
        self.store_problem = ""  # why the run store cannot be written, if it cannot
        self.draining = False  # shutting down: no new run starts
        self._claims: dict[str, tuple[str, str]] = {}  # run id -> (tenant, key) of live runs
        self._began: dict[str, float] = {}  # run id -> when it was submitted, of live runs

    @property
    def ready(self) -> bool:
        return self.readiness.ready and not self.store_problem and not self.draining

    @property
    def probe_detail(self) -> str:
        return self.store_problem or self.readiness.detail

    async def io(self, fn: Callable[..., Any], *args: Any) -> Any:
        """`fn(*args)` on the I/O pool."""
        return await asyncio.get_running_loop().run_in_executor(self.io_pool, fn, *args)

    def check_store(self) -> None:
        self.store_problem = self.store.check_writable()

    # ----------------------------------------------------------------- admission

    def authenticate(self, authorization: str | None) -> TenantRecord:
        tenant = self.tenants.authenticate(bearer_token(authorization))
        if tenant is None:
            raise unauthorized()
        return tenant

    def rate_limit(self, tenant: TenantRecord, cost: float = 1.0) -> None:
        wait = self.tenants.rate_limit(tenant, cost)
        if wait > 0:
            raise ApiError(
                429,
                "rate_limited",
                f"tenant rate limit ({tenant.rpm} requests per minute) reached",
                headers={"Retry-After": retry_after_header(wait)},
            )

    @property
    def next_step(self) -> str:
        """For the operator, when the probe ran and failed (not while the first one runs)."""
        if self.readiness.ready or not self.readiness.failed or self.store_problem:
            return ""
        return " (operator: `pinq-seek doctor --probe` names the setting to change)"

    def require_ready(self) -> None:
        if self.draining:
            raise shutting_down()
        if not self.ready:
            raise ApiError(
                503,
                "not_ready",
                f"the service is not ready: {self.probe_detail}{self.next_step}",
                headers={"Retry-After": "5"},
            )

    @staticmethod
    def parse(body: bytes) -> SeekRequest:
        return SeekRequest.model_validate_json(body)  # ValidationError -> 422

    def precheck(self, tenant: TenantRecord, req: SeekRequest) -> None:
        req.limits.clamp(self.settings)  # LimitsError -> 422, before any work
        req.want.answer_format(self.settings)  # FormatError -> 422, before any work
        req.want.anticipate_mode(self.settings)  # likewise want.anticipate
        req.want.linked_mode(self.settings)  # and want.linked
        req.draft_of(self.settings)  # and a draft
        for spec in req.sources or ():
            if isinstance(spec, HostedSourceSpec) and spec.collection not in tenant.collections:
                raise ApiError(
                    403,
                    "forbidden",
                    f"collection {spec.collection!r} is not enabled for this tenant",
                )

    def join_wait_s(self, req: SeekRequest) -> float:
        """How long a duplicate waits for the first request's run: that run's longest
        life (its deadline + answer_grace_s) plus slack for closing sources and storing."""
        deadline_ms = req.limits.deadline_ms or self.settings.default_deadline_ms
        return deadline_ms / 1000 + self.settings.answer_grace_s + JOIN_SLACK_S

    def fingerprint(self, body: bytes) -> str:
        return fingerprint(self._fp_key, body)

    def count_error(self, exc: BaseException) -> None:
        self.metrics.error(classify(exc)[1]["code"])

    # ----------------------------------------------------------------- execution

    def _take_slot(self, tenant: str) -> str:
        """ "" when a worker slot was taken for `tenant`, else why not: the pool is full, or
        the tenant has `max_runs_per_tenant` running (so one tenant cannot hold them all)."""
        with self._running_lock:
            if self._running >= self.settings.pool_size:
                return "the service is at capacity; retry shortly"
            mine = self._running_by_tenant.get(tenant, 0)
            if mine >= self.settings.max_runs_per_tenant:
                return (
                    f"this tenant has {mine} runs in progress (the limit is "
                    f"{self.settings.max_runs_per_tenant}); retry shortly"
                )
            self._running += 1
            self._running_by_tenant[tenant] = mine + 1
            return ""

    def _free_slot(self, tenant: str) -> None:
        with self._running_lock:
            self._running -= 1
            left = self._running_by_tenant[tenant] - 1
            if left:
                self._running_by_tenant[tenant] = left
            else:
                del self._running_by_tenant[tenant]

    async def _replay(
        self, tenant: TenantRecord, req: SeekRequest, run_id: str, emit: Emit
    ) -> Started:
        record = await self.io(self.store.get, tenant.id, run_id)
        if record is None:  # pragma: no cover - claim said done; the store lost it
            raise RuntimeError("an idempotent run was claimed done but is not stored")
        response = caller_view(SeekResponse.model_validate(record["response"]), req)
        emit(Event("started", {"run_id": run_id}))
        emit(Event("stopped", {"reason": response.stop_reason}))
        emit(Event("answer", response.model_dump(mode="json")))
        done = Done(response=response)
        emit(done)
        fut: asyncio.Future[Done] = asyncio.get_running_loop().create_future()
        fut.set_result(done)
        return Started(run_id=run_id, result=fut)

    async def start(
        self,
        tenant: TenantRecord,
        req: SeekRequest,
        *,
        fp: str,
        run_id: str,
        emit: Emit = lambda item: None,
        transport: str = "http",
        authorization: str | None = None,
    ) -> Started:
        """Claim (idempotency), take a worker slot, submit the run. Raises ApiError (busy,
        shutting_down, unauthorized for a key revoked while waiting), IdempotencyConflict;
        never runs one request twice. A duplicate waiting on a claim re-checks, each poll,
        that `authorization` still authenticates as `tenant`."""
        if self.draining:
            raise shutting_down()
        # Claim -> slot -> submit runs as ONE task the caller does not own: a client that
        # leaves (the stream generator or the MCP request cancelled) mid-claim must never
        # leave an owner claim with no submitted run. The task completes on its own: the run
        # is submitted (and stored), or the claim released, whatever the caller does.
        task = asyncio.ensure_future(
            self._claim_and_submit(
                tenant,
                req,
                fp=fp,
                run_id=run_id,
                emit=emit,
                transport=transport,
                authorization=authorization,
            )
        )
        task.add_done_callback(_retrieved)
        return await asyncio.shield(task)

    async def _claim_and_submit(
        self,
        tenant: TenantRecord,
        req: SeekRequest,
        *,
        fp: str,
        run_id: str,
        emit: Emit,
        transport: str,
        authorization: str | None,
    ) -> Started:
        # Per transport: the fingerprint is of that transport's own bytes (an HTTP body,
        # MCP arguments), so one key over two transports would read as two bodies (409).
        key = None if req.idempotency_key is None else f"{transport}:{req.idempotency_key}"
        if key is not None:
            give_up = self._clock() + self.join_wait_s(req)
            while True:
                try:
                    claim = await self.io(self.store.claim, tenant.id, key, fp, run_id)
                except BlockingIOError:  # the process that holds the lock file may be frozen
                    claim = None
                if claim is not None and claim.owner:
                    break
                if claim is not None and claim.done:
                    return await self._replay(tenant, req, claim.run_id, emit)
                if self.draining:
                    raise shutting_down()
                if not await self.io(self.still_authorized, authorization, tenant.id):
                    raise unauthorized("the API key is no longer valid")
                if self._clock() >= give_up and claim is None:
                    raise ApiError(
                        503,
                        "store_unavailable",
                        "the record of this idempotency_key is locked by another process; "
                        "nothing was run",
                        headers={"Retry-After": "5"},
                    )
                if self._clock() >= give_up:  # its run should have ended by now
                    raise ApiError(
                        409,
                        "idempotency_in_progress",
                        "a request with this idempotency_key is still running; retry later",
                        headers={"Retry-After": "5"},
                    )
                # The first request is still running, or a lock file is held: then more rarely,
                # for each try takes one of the I/O threads for `CLAIM_WAIT_S`.
                await asyncio.sleep(LOCKED_POLL_S if claim is None else IDEMPOTENCY_POLL_S)
        refused = self._take_slot(tenant.id)
        if refused:
            if key is not None:
                await self.io(self.store.release, tenant.id, key, run_id)
            self.metrics.admission_refused()
            raise ApiError(503, "busy", refused, headers={"Retry-After": "1"})
        loop = asyncio.get_running_loop()
        try:
            if self.draining:
                raise shutting_down()
            with self._running_lock:
                self._began[run_id] = self._clock()
            cf = self.pool.submit(self._work, tenant, req, run_id, emit, key)
        except BaseException as e:
            with self._running_lock:
                self._began.pop(run_id, None)
            self._free_slot(tenant.id)
            if key is not None:
                await self.io(self.store.release, tenant.id, key, run_id)
            if isinstance(e, RuntimeError):  # the pool was shut down under us
                raise shutting_down() from None
            raise
        if key is not None:
            with self._running_lock:
                self._claims[run_id] = (tenant.id, key)
        # Not asyncio.wrap_future: cancelling the awaiting request would cancel a job still
        # queued in the pool, which would then never run, store or free its slot.
        result: asyncio.Future[Done] = loop.create_future()

        def deliver(f: concurrent.futures.Future[Done]) -> None:
            done = (
                Done(error=RuntimeError("the run was cancelled")) if f.cancelled() else f.result()
            )

            def settle() -> None:
                if not result.done():
                    result.set_result(done)

            try:
                loop.call_soon_threadsafe(settle)
            except RuntimeError:  # the loop is closed: nobody is waiting
                pass

        cf.add_done_callback(deliver)
        return Started(run_id=run_id, result=result)

    def _work(
        self, tenant: TenantRecord, req: SeekRequest, run_id: str, emit: Emit, key: str | None
    ) -> Done:
        """On a worker thread: run, store, count. Never raises (the result says)."""
        done: Done
        try:
            with self.metrics.inflight():
                t0 = self._clock()
                try:
                    try:  # before any LLM spend: a store that cannot write fails here
                        self.store.mark_pending(tenant.id, run_id)
                    except OSError:
                        self.store_problem = "the run store is not writable"
                        raise ApiError(
                            503,
                            "store_unavailable",
                            "the run store cannot be written; nothing was run",
                            headers={"Retry-After": "5"},
                        ) from None
                    outcome = self.driver.execute(req, tenant=tenant, run_id=run_id, sink=emit)
                    self.store.put(
                        tenant.id,
                        run_id,
                        outcome.persistence_record(),
                        req.model_dump(mode="json"),  # header values dump as "***"
                    )
                except BaseException as e:
                    try:
                        self.store.clear_pending(tenant.id, run_id)
                    except Exception as ce:
                        logger.error(
                            "run %s: clearing its marker failed: %s", run_id, type(ce).__name__
                        )
                    if key is not None:
                        try:
                            self.store.release(tenant.id, key, run_id)
                        except Exception as re:
                            logger.error(
                                "run %s: releasing its claim failed: %s", run_id, type(re).__name__
                            )
                    self.count_error(e)
                    why = type(e).__name__
                    if isinstance(e, UpstreamUnavailable):
                        self.readiness.doubted = True
                        # the error it hides from the caller, by class and HTTP status only
                        cause = describe(e.__context__) if e.__context__ else e.exc_class
                        why = f"the {e.stage}: {cause}"
                    logger.warning(
                        "run %s tenant=%s failed: %s (%s)",
                        run_id,
                        tenant.id,
                        classify(e)[1]["code"],
                        why,
                    )
                    done = Done(error=e)
                else:
                    elapsed = self._clock() - t0
                    self.metrics.observe(tenant.id, outcome, latency_s=elapsed)
                    if outcome.error or outcome.cut:
                        self.readiness.doubted = True
                    logger.info(
                        "run %s tenant=%s stop=%s questions=%d ms=%d",
                        run_id,
                        tenant.id,
                        outcome.response.stop_reason,
                        outcome.response.usage.questions,
                        int(elapsed * 1000),
                    )
                    done = Done(response=outcome.response)
        finally:
            with self._running_lock:
                self._claims.pop(run_id, None)
                self._began.pop(run_id, None)
            self._free_slot(tenant.id)
        try:
            emit(done)
        except Exception as e:  # the stream's loop is gone: the run is stored regardless
            logger.debug("run %s: the result could not be delivered (%s)", run_id, type(e).__name__)
        return done

    def still_authorized(self, authorization: str | None, tenant_id: str) -> bool:
        """True when no key was given (an internal caller) or it still names `tenant_id`."""
        if authorization is None:
            return True
        tenant = self.tenants.authenticate(bearer_token(authorization))
        return tenant is not None and tenant.id == tenant_id

    async def drain(self, grace_s: float) -> None:
        """Stop admitting runs; wait for those running to finish (they are stored), for each up
        to `grace_s` from its own start; then release the idempotency claims of any still running,
        so a retry elsewhere need not wait for this process to end."""
        self.draining = True
        while True:
            with self._running_lock:
                if not self._began:
                    return
                if self._clock() - max(self._began.values()) >= grace_s:
                    break
            await asyncio.sleep(0.05)
        with self._running_lock:
            unfinished = dict(self._claims)
            n = len(self._began)
        logger.warning("shutdown grace (%g s) over with %d run(s) still running", grace_s, n)
        for run_id, (tenant_id, key) in unfinished.items():
            try:
                await self.io(self.store.release, tenant_id, key, run_id)
            except Exception as e:
                logger.error("run %s: releasing its claim failed: %s", run_id, type(e).__name__)

    # ----------------------------------------------------------------- reading

    def stored(self, tenant: TenantRecord, run_id: str) -> tuple[int, dict[str, Any]]:
        """(200, the stored response) or (202, {run_id, status: running}); 404 otherwise
        (`run_lost` for a run whose process died before storing it).
        Another tenant's run is "not found", never "forbidden"."""
        record = self.store.get(tenant.id, run_id)
        if record is not None:
            return 200, record["response"]
        status = self.store.status(tenant.id, run_id)
        if status == "running":
            return 202, {"run_id": run_id, "status": "running"}
        if status == "lost":
            raise ApiError(404, "run_lost", "the run's process ended before it was stored")
        raise ApiError(404, "not_found", "no such run")
