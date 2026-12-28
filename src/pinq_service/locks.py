"""The exclusive file lock of the service, of the kind that reaches other nodes.

Replicas on several nodes share one volume, and the claims of `runstore` rest on its locks.
Shared storage does not carry every kind: on some cluster filesystems a file held under `flock(2)`
is free for every other node, while a POSIX record lock is seen by all of them. Linux has record
locks that belong to the open file, as `flock`'s do ("open file description locks", 3.15): two
opens conflict in one process too, and closing the file or the end of the process, SIGKILL
included, gives the lock back. This module takes those over the whole file, and `flock` where the
system has none (macOS, some sandboxes).

`python -m pinq_service.locks FILE [SECONDS]` tries a volume: hold the file for some seconds on
one node, and ask on another, which must answer "held elsewhere" (exit code 1).
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import struct
import sys
import time

__all__ = ["lock"]

# Linux's numbers: this Python may have been built without the names.
_SETLK, _SETLKW = 37, 38
_POLL_S = 0.01
# struct flock of 64-bit Linux: type, whence, start, length (0: to the end), pid (must be 0).
_WHOLE_FILE = struct.pack("hhqqi4x", fcntl.F_WRLCK, os.SEEK_SET, 0, 0, 0)


def lock(fd: int, *, within_s: float | None = None) -> None:
    """Hold the file open for writing at `fd` until it is closed. With `within_s` (0: one try)
    raises BlockingIOError when another open holds it for longer than that: its process may be
    frozen, on any node. Any other OSError: the volume cannot lock."""
    if within_s is None:
        return _take(fd, wait=True)
    until = time.monotonic() + within_s
    while True:
        try:
            return _take(fd, wait=False)
        except BlockingIOError:
            if time.monotonic() >= until:
                raise
            time.sleep(_POLL_S)


def _take(fd: int, *, wait: bool) -> None:
    if sys.platform.startswith("linux"):
        try:
            fcntl.fcntl(fd, _SETLKW if wait else _SETLK, _WHOLE_FILE)
            return
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES):  # POSIX allows either for "held"
                raise BlockingIOError(errno.EAGAIN, "the file is locked") from None
            if e.errno != errno.EINVAL:  # EINVAL: this kernel has no such lock
                raise
    fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))


def _main(argv: list[str]) -> int:
    fd = os.open(argv[0], os.O_RDWR | os.O_CREAT, 0o600)
    try:
        lock(fd, within_s=0)
    except BlockingIOError:
        print(json.dumps({"lock": "held elsewhere"}))
        return 1
    print(json.dumps({"lock": "free"}), flush=True)
    time.sleep(float(argv[1]) if len(argv) > 1 else 0)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
