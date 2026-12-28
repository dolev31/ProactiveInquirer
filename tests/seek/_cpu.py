"""CPU-time measurement for the ReDoS guards.

A ReDoS guard asks "did the matcher do linear work?", and that is a question about CPU time.
Wall time also counts the seconds the scheduler gave to other processes, so a guard bounded in
wall time fails under load without anything being wrong. `time.thread_time()` counts only this
thread's own CPU.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


class Cpu:
    seconds = 0.0


@contextmanager
def cpu_time() -> Iterator[Cpu]:
    out = Cpu()
    t0 = time.thread_time()
    try:
        yield out
    finally:
        out.seconds = time.thread_time() - t0
