"""How many cores this process may use, where that is fewer than the machine has.

A container's CPU limit is a share of time, not a smaller machine: with a limit of 4 on a node of
128 cores `os.cpu_count()` is still 128. A native library that starts one thread for each core then
has 128 of them wait for each other in the time of 4, and a call takes many times as long as with 4
threads. Neither onnxruntime nor OpenBLAS looks at that limit.

Two limits are read: the scheduler affinity (Linux: a CPU set, `taskset`), and the CPU quota of the
process's control group and of every group above it (version 2: `cpu.max`; version 1:
`cpu.cfs_quota_us` and `cpu.cfs_period_us`). A batch system that hands out cores without enforcing
them sets neither, and nothing here can see it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

PROC_CGROUP = Path("/proc/self/cgroup")
CGROUP_MOUNT = Path("/sys/fs/cgroup")


def allowed_cores() -> tuple[int | None, str]:
    """The cores this process may use and what limits it to them; (None, "") when nothing limits it
    to fewer than the machine has. A quota is rounded up. A file that cannot be read limits
    nothing."""
    machine = os.cpu_count() or 1
    limits = [
        (max(math.ceil(share), 1), f"the CPU limit in {file}") for share, file in _cgroup_shares()
    ]
    try:
        # not on macOS or Windows
        limits.append((len(os.sched_getaffinity(0)), "the scheduler affinity of this process"))
    except (AttributeError, OSError):
        pass
    n, why = min(limits, default=(machine, ""))
    return (n, f"{why}; the machine has {machine} cores") if n < machine else (None, "")


def _cgroup_shares() -> Iterator[tuple[float, Path]]:
    """(cores, the file that says so) for each quota that holds for this process."""
    try:
        lines = PROC_CGROUP.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        lines = []
    groups = [parts for line in lines if len(parts := line.split(":", 2)) == 3]
    for _, controllers, path in groups or [("0", "", "/"), ("1", "cpu", "/")]:
        if not controllers:
            roots, names = [CGROUP_MOUNT], ["cpu.max"]
        elif "cpu" in controllers.split(","):
            # the folder can have the two names in the other order, with "cpu" as a link to it
            roots = [CGROUP_MOUNT / controllers, CGROUP_MOUNT / "cpu"]
            names = ["cpu.cfs_quota_us", "cpu.cfs_period_us"]
        else:
            continue
        # Without a namespace of its own a container is told its path on the host, which is not
        # there: its own files are at the root of the mount.
        group = PurePosixPath("/" + path.lstrip("/"))  # "//a" is not below "/"
        for root, g in ((r, g) for r in roots for g in (group, *group.parents)):
            try:
                at = root / g.relative_to("/")
                quota, period = map(int, " ".join((at / f).read_text() for f in names).split())
                if quota <= 0 or period <= 0:  # -1: no limit
                    continue
                share = quota / period
            except (OSError, ValueError, OverflowError):  # not there, "max", or no number of cores
                continue
            yield share, at / names[0]
