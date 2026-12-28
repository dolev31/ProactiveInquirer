"""When to retry, and how long to wait.

Retried: no response at all (a connection that failed or broke, a timeout), and the statuses
that say "not now": 408, 429, 502, 503, 504, and 409 `idempotency_in_progress`. Never retried:
400, 401, 403, 404, 413, 422, 500, 409 `idempotency_conflict`, and anything else. A seek is safe
to retry after a lost response because every attempt carries the same idempotency key and
the same bytes: the service replays the stored run (or waits for the one still running)
instead of running it again.

The wait before retry n (1-based) is full jitter, uniform(0, min(max_backoff, initial_backoff *
2^(n-1))), and at least the response's `Retry-After`. A `Retry-After` longer than
`max_retry_after` is not waited for: the error is raised at once, carrying `retry_after`.
Retries stop at `max_attempts` attempts or when the next wait would end past the call's
total time budget, and an attempt's timeout never runs past that budget.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx

from pinq_seek_client.errors import SeekError

# Replaced in tests.
sleep = time.sleep
asleep = asyncio.sleep
monotonic = time.monotonic
uniform = random.uniform

RETRY_STATUSES = frozenset({408, 429, 502, 503, 504})
RETRY_409_CODE = "idempotency_in_progress"
# Transport errors raised before any byte left, or that say nothing was received; the
# client's own mistakes (a bad URL scheme, an invalid header) are not among them.
_NOT_RETRIED_TRANSPORT = (httpx.UnsupportedProtocol, httpx.LocalProtocolError)


@dataclass(frozen=True)
class RetryPolicy:
    """`max_attempts` counts the first attempt (1: no retry). `total_timeout` bounds the whole
    call, waits included; None: twice the attempt timeout (a lost response's retry needs at
    most one more run life)."""

    max_attempts: int = 4
    initial_backoff: float = 0.5
    max_backoff: float = 8.0
    max_retry_after: float = 60.0
    total_timeout: float | None = None

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if min(self.initial_backoff, self.max_backoff, self.max_retry_after) < 0:
            raise ValueError("backoff and Retry-After bounds must be >= 0")
        if self.total_timeout is not None and self.total_timeout <= 0:
            raise ValueError("total_timeout must be > 0")


NO_RETRY = RetryPolicy(max_attempts=1)


def retryable_status(status: int | None, code: str | None) -> bool:
    if status == 409:
        return code == RETRY_409_CODE
    return status in RETRY_STATUSES


def retryable_transport(exc: httpx.TransportError) -> bool:
    return not isinstance(exc, _NOT_RETRIED_TRANSPORT)


class Budget:
    """One call's attempts and time: the timeout of the next attempt, and the wait before
    it (None: stop and raise)."""

    def __init__(self, policy: RetryPolicy, attempt_timeout: float) -> None:
        self.policy = policy
        self.attempt_timeout = attempt_timeout
        total = policy.total_timeout
        self.total = 2 * attempt_timeout if total is None else total
        self.start = monotonic()
        self.attempt = 0

    def timeout(self) -> float:
        """The next attempt's timeout: the attempt timeout, cut to the budget left."""
        left = self.total - (monotonic() - self.start)
        return max(min(self.attempt_timeout, left), 0.001)

    def wait(self, error: SeekError, retryable: bool) -> float | None:
        """Seconds to wait before retrying after `error`, or None to raise it."""
        self.attempt += 1
        p = self.policy
        if not retryable or self.attempt >= p.max_attempts:
            return None
        delay = uniform(0.0, min(p.max_backoff, p.initial_backoff * 2 ** (self.attempt - 1)))
        if error.retry_after is not None:
            if error.retry_after > p.max_retry_after:
                return None
            delay = max(delay, error.retry_after)
        if monotonic() - self.start + delay >= self.total:
            return None
        return delay
