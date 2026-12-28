"""The client tests' fake clock: `_retry`'s sleep, async sleep and monotonic clock are
replaced, so a retry's wait is recorded and advances the clock instead of passing."""

from __future__ import annotations

import pytest
from pinq_seek_client import _retry


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    async def asleep(self, seconds: float) -> None:
        self.sleep(seconds)


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(_retry, "sleep", c.sleep)
    monkeypatch.setattr(_retry, "asleep", c.asleep)
    monkeypatch.setattr(_retry, "monotonic", c.monotonic)
    return c
