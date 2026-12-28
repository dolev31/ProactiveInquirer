"""The service's file locks are of the kind that shared storage carries to other nodes.

On some cluster filesystems a file held under `flock(2)` is free for every other node, and a file
held under an open-file-description lock (`F_OFD_SETLK`) is refused there. One machine cannot show the other node, but it can show the
kind of lock: on a local Linux filesystem the two kinds do not see each other, so another
process that asks for an `F_OFD_SETLK` lock is refused only by a holder of the same kind.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

import pinq_service
from pinq_service import locks, tenants
from pinq_service.applicability import Journal
from pinq_service.runstore import FileRunStore, new_run_id
from pinq_service.sources import hosted

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="open-file-description locks are Linux's"
)

# Its own numbers and layout, not the service's: what another node's kernel would be asked.
_PROBE = """
import fcntl, os, struct, sys
fd = os.open(sys.argv[1], os.O_RDWR)
try:
    fcntl.fcntl(fd, 37, struct.pack("hhqqi4x", fcntl.F_WRLCK, os.SEEK_SET, 0, 0, 0))
    print("free")
except (BlockingIOError, PermissionError):
    print("held")
"""


def _seen_by_another_process(path: Path) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, str(path)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@linux_only
def test_the_lock_of_a_living_process_reaches_other_nodes(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    store.mark_pending("acme", new_run_id())
    (alive,) = (tmp_path / ".locks").glob("alive-*.lock")
    assert _seen_by_another_process(alive) == "held"
    store.close()
    assert _seen_by_another_process(alive) == "free"


def _stripe(d: Path) -> tuple[Path, AbstractContextManager[object]]:
    store = FileRunStore(d)
    index = store._index("acme", "k")
    stripe = int(index.stem[:8], 16) % 64
    return d / ".locks" / f"stripe-{stripe:02d}.lock", store._locked(index)


def _tenants_file(d: Path) -> tuple[Path, AbstractContextManager[object]]:
    return d / "tenants.json.lock", tenants._edit(d / "tenants.json")


def _collection(d: Path) -> tuple[Path, AbstractContextManager[object]]:
    return d / ".lock", hosted._exclusive(d / ".lock")


def _journal(d: Path) -> tuple[Path, AbstractContextManager[object]]:
    return d / "journal", Journal(d / "journal", "identity")


@linux_only
@pytest.mark.parametrize("site", [_stripe, _tenants_file, _collection, _journal])
def test_every_other_lock_reaches_other_nodes(
    tmp_path: Path, site: Callable[[Path], tuple[Path, AbstractContextManager[object]]]
) -> None:
    path, held = site(tmp_path)
    with held:
        assert _seen_by_another_process(path) == "held"
    if path.exists():
        assert _seen_by_another_process(path) == "free"


def test_no_module_takes_a_lock_of_its_own() -> None:
    """A new site that calls `flock` or `lockf` would keep its lock to one node."""
    root = Path(pinq_service.__file__).parent
    own = [
        str(f.relative_to(root))
        for f in sorted(root.rglob("*.py"))
        if re.search(r"\bfcntl\.|\bimport fcntl\b|\bfrom fcntl\b", f.read_text(encoding="utf-8"))
    ]
    assert own == ["locks.py"]


def test_a_held_lock_refuses_and_a_closed_one_is_free(tmp_path: Path) -> None:
    """Separate opens conflict, in one process too; closing the file gives the lock back."""
    path = tmp_path / "f"
    with path.open("w+b") as first, path.open("r+b") as second:
        locks.lock(first.fileno())
        with pytest.raises(BlockingIOError):
            locks.lock(second.fileno(), within_s=0)
        first.close()
        locks.lock(second.fileno(), within_s=0)


def test_one_that_waits_gets_the_lock_when_it_is_free(tmp_path: Path) -> None:
    path, got = tmp_path / "f", threading.Event()
    first = path.open("w+b")
    locks.lock(first.fileno())

    def wait() -> None:
        with path.open("r+b") as second:
            locks.lock(second.fileno())
            got.set()

    t = threading.Thread(target=wait)
    t.start()
    assert not got.wait(0.3)
    first.close()
    assert got.wait(30)
    t.join(30)


def test_one_that_waits_so_long_only_gives_up_and_leaves_nothing_held(tmp_path: Path) -> None:
    store, other = FileRunStore(tmp_path), FileRunStore(tmp_path)
    index = store._index("acme", "k")
    with other._locked(index):
        for _ in range(2):  # the second meets no thread lock that the first left behind
            t0 = time.monotonic()
            with pytest.raises(BlockingIOError):
                store.claim("acme", "k", "fp", new_run_id())
            assert 0.2 < time.monotonic() - t0 < 5
    assert store.claim("acme", "k", "fp", new_run_id()).owner


def test_a_kernel_without_these_locks_falls_back_to_flock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(locks.sys, "platform", "linux")
    monkeypatch.setattr(locks.fcntl, "fcntl", refuse)
    path = tmp_path / "f"
    with path.open("w+b") as first, path.open("r+b") as second:
        locks.lock(first.fileno())
        with pytest.raises(BlockingIOError):
            locks.lock(second.fileno(), within_s=0)


def test_any_other_refusal_of_the_filesystem_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No lock service on the volume (ENOLCK): an error, never a lock that nobody holds."""

    def refuse(*_: object) -> None:
        raise OSError(37, "No locks available")

    monkeypatch.setattr(locks.sys, "platform", "linux")
    monkeypatch.setattr(locks.fcntl, "fcntl", refuse)
    with (tmp_path / "f").open("w+b") as f, pytest.raises(OSError, match="No locks available"):
        locks.lock(f.fileno())


def test_the_probe_of_the_docs_says_what_it_finds(tmp_path: Path) -> None:
    """`python -m pinq_service.locks FILE [SECONDS]`: how an operator tries a storage class."""
    path = tmp_path / "f"

    def probe(*args: str) -> dict[str, object]:
        done = subprocess.run(
            [sys.executable, "-m", "pinq_service.locks", str(path), *args],
            capture_output=True, text=True, timeout=60,
        )  # fmt: skip
        assert done.stderr == ""
        return {"exit": done.returncode, **json.loads(done.stdout)}

    assert probe() == {"exit": 0, "lock": "free"}
    with path.open("r+b") as f:
        locks.lock(f.fileno())
        assert probe() == {"exit": 1, "lock": "held elsewhere"}
