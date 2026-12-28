"""The run store: every run's record, per tenant, plus idempotency claims.

`FileRunStore(root)` (v1; `RunStore` is the interface for other backends):

  root/<tenant>/runs/<run_id>/run.json     {"request": <redacted request>, **persistence record}
  root/<tenant>/runs/<run_id>/pending.json {"started_at", "by"}: written before the run starts
                                           (a store that cannot write fails the request
                                           before any LLM spend), removed once stored
  root/<tenant>/idem/<sha256(key)>.json    {"run_id", "fingerprint", "claimed_at", "by"}
  root/.locks/stripe-00.lock .. stripe-63.lock
  root/.locks/alive-<32 hex>.lock          one per process that claims or runs ("by"), locked
                                           (`locks`) for as long as that process lives

- A record holds the caller's context and the evidence text: files are 0600, every
  directory the store creates is 0700 (intermediate ones too), all under the tenant's own
  directory, and the store never logs their content. Requests are stored as
  `SeekRequest.model_dump(mode="json")`, which renders every header value as "***".
- Writes are atomic and durable: a temp file in the same directory, fsync, `os.replace`,
  then an fsync of the directory, so a reader sees the previous version or the new one,
  never a torn file, and a crash after the replace keeps it.
- Tenants are `models.COLLECTION_PATTERN` names and run ids `run_<32 hex>`; anything else is
  refused before a path is built, so no id can address a file outside its tenant.

**Idempotency.** `claim(tenant, key, fingerprint, run_id)` decides under the key's stripe
lock: one of `N_STRIPES` thread locks plus the lock of that stripe's file (`locks`, so two
processes agree too, on two nodes where the storage carries it). The stripes are fixed: memory and lock files stay
bounded however many keys are seen, and no lock file is ever unlinked (another process may
hold it). The decision:
- no claim yet -> the caller owns the key (`Claim(owner=True)`) and runs `run_id`;
- a claim with the same fingerprint -> `Claim(owner=False, run_id=<the first run>)`,
  `done` once that run is stored (else it is still running: wait and ask again);
- a claim with another fingerprint -> `IdempotencyConflict`;
- a claim whose run was never stored and whose process has ended (its `alive` lock is free: the
  system releases it however the process ends, SIGKILL too) is taken over by the new caller at
  once; one that names no process (an earlier version's) when it is older than `stale_after_s`.
A claim whose lock file is held for more than `CLAIM_WAIT_S` raises BlockingIOError, so that no
thread waits for a process that is frozen while it decides one: ask again.
The owner calls `release` if its run fails, so a retry can run. The key is stored only as
its sha256; the fingerprint is `fingerprint(secret, body)`, an HMAC-SHA256 of the raw
request bytes (never of a model dump, where every header reads "***": two requests that
differ only in a credential would collide).

**Retention.** `sweep()` deletes run directories whose record is older than `run_ttl_s`
(default 30 days), directories holding only a pending marker older than `stale_after_s`
(their process died: `status` reports them "lost", from the moment it ended), the locks of ended
processes and claims older than `idempotency_ttl_s` (default 24 h; after that the
same key runs again), each claim under its stripe lock, so a sweep racing a claim can never
leave two owners. `Sweeper` runs it on a daemon thread.

Claims are as durable as the directory: a deployment with several replicas needs `root` on
storage that carries the locks of `locks` across hosts, or another `RunStore`.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pinq_service import locks
from pinq_service.models import COLLECTION_PATTERN

__all__ = [
    "Claim",
    "FileRunStore",
    "IdempotencyConflict",
    "RunStore",
    "fingerprint",
    "new_run_id",
    "Sweeper",
    "valid_run_id",
]

_RUN_ID = re.compile(r"^run_[0-9a-f]{32}$")
_TENANT = re.compile(COLLECTION_PATTERN)
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_PROCESS = re.compile(r"^[0-9a-f]{32}$")
RUN_FILE = "run.json"
PENDING_FILE = "pending.json"
DEFAULT_STALE_AFTER_S = 900.0  # > the longest run: 300 s deadline + grace + closing sources
DEFAULT_RUN_TTL_S = 30 * 86400.0
DEFAULT_IDEMPOTENCY_TTL_S = 86400.0
N_STRIPES = 64
LOCKS_DIR = ".locks"
CLAIM_WAIT_S = (
    0.25  # for the lock file, which is held for milliseconds unless its process is frozen
)

logger = logging.getLogger(__name__)


def _sweep_pause() -> None:
    """Between a sweep's read of a claim and its unlink (a test widens the window)."""


class IdempotencyConflict(Exception):
    """The idempotency key was used before with a different request body."""


@dataclass(frozen=True, slots=True)
class Claim:
    run_id: str
    owner: bool  # the caller runs `run_id`
    done: bool = False  # not the owner, and the claimed run is stored


@runtime_checkable
class RunStore(Protocol):
    def put(
        self, tenant: str, run_id: str, record: Mapping[str, Any], request: Mapping[str, Any]
    ) -> None: ...

    def get(self, tenant: str, run_id: str) -> dict[str, Any] | None: ...

    def claim(self, tenant: str, key: str, fingerprint: str, run_id: str) -> Claim:
        """Decide who runs `key`. BlockingIOError: it cannot be decided now; ask again."""
        ...

    def release(self, tenant: str, key: str, run_id: str) -> None: ...

    def mark_pending(self, tenant: str, run_id: str) -> None: ...

    def clear_pending(self, tenant: str, run_id: str) -> None: ...

    def status(self, tenant: str, run_id: str) -> str | None: ...

    def check_writable(self) -> str: ...


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex}"


def valid_run_id(run_id: str) -> bool:
    return isinstance(run_id, str) and _RUN_ID.fullmatch(run_id) is not None


def fingerprint(secret: bytes, body: bytes) -> str:
    """HMAC-SHA256 of the raw request bytes under the server's secret."""
    return hmac.new(secret, body, hashlib.sha256).hexdigest()


def _check_tenant(tenant: str) -> str:
    if not isinstance(tenant, str) or _TENANT.fullmatch(tenant) is None:
        raise ValueError("invalid tenant id")
    return tenant


def _mkdir(path: Path) -> None:
    """Create `path` and any missing parent, each 0700 (mkdir's mode applies to the leaf
    only, and is masked by the umask)."""
    missing = []
    p = path
    while not p.exists():
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            continue
        os.chmod(d, 0o700)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


class FileRunStore:
    def __init__(
        self,
        root: Path,
        *,
        clock: Callable[[], float] = time.time,
        stale_after_s: float = DEFAULT_STALE_AFTER_S,
        run_ttl_s: float = DEFAULT_RUN_TTL_S,
        idempotency_ttl_s: float = DEFAULT_IDEMPOTENCY_TTL_S,
    ) -> None:
        self._root = Path(root).resolve()
        self._clock = clock
        self._stale_after_s = stale_after_s
        self._run_ttl_s = run_ttl_s
        self._idempotency_ttl_s = idempotency_ttl_s
        self._thread_locks = tuple(threading.Lock() for _ in range(N_STRIPES))
        self._me = ""  # this process's name in claims and markers, once it writes one
        self._me_lock = threading.Lock()
        self._alive: weakref.finalize[..., Any] | None = None

    # ----------------------------------------------------------------- which process

    def _by(self) -> str:
        """This process's name, its lock taken. Raises OSError when the store cannot be written."""
        with self._me_lock:
            if not self._me:
                me = uuid.uuid4().hex
                path = self._alive_file(me)
                _mkdir(path.parent)
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                self._alive = weakref.finalize(self, os.close, fd)
                locks.lock(fd)
                self._me = me
            return self._me

    def _alive_file(self, by: str) -> Path:
        return self._root / LOCKS_DIR / f"alive-{by}.lock"

    def _ended(self, by: object) -> bool:
        """True when the process that wrote `by` has ended; False when it lives, or when nobody
        can tell. It may have stored its run just before: look again after a True."""
        if not isinstance(by, str) or not _PROCESS.fullmatch(by) or by == self._me:
            return False
        try:
            fd = os.open(self._alive_file(by), os.O_RDWR)
        except FileNotFoundError:
            return True  # swept: only the lock of an ended process is
        except OSError:
            return False
        try:
            locks.lock(fd, within_s=0)
            return True
        except OSError:
            return False
        finally:
            os.close(fd)

    def close(self) -> None:
        """Give up this process's name: its claims and markers count as an ended process's."""
        if self._alive is not None:
            self._alive()

    # ----------------------------------------------------------------- runs

    def _run_file(self, tenant: str, run_id: str) -> Path:
        return self._root / _check_tenant(tenant) / "runs" / run_id / RUN_FILE

    def put(
        self, tenant: str, run_id: str, record: Mapping[str, Any], request: Mapping[str, Any]
    ) -> None:
        if not valid_run_id(run_id):
            raise ValueError("invalid run id")
        path = self._run_file(tenant, run_id)
        _mkdir(path.parent)
        _atomic_write_json(path, {**record, "request": dict(request)})
        (path.parent / PENDING_FILE).unlink(missing_ok=True)

    def mark_pending(self, tenant: str, run_id: str) -> None:
        if not valid_run_id(run_id):
            raise ValueError("invalid run id")
        path = self._run_file(tenant, run_id).parent / PENDING_FILE
        _mkdir(path.parent)
        _atomic_write_json(path, {"started_at": self._clock(), "by": self._by()})

    def clear_pending(self, tenant: str, run_id: str) -> None:
        """A run that ended without a record: remove its marker (and its empty directory)."""
        if not valid_run_id(run_id):
            return
        d = self._run_file(tenant, run_id).parent
        (d / PENDING_FILE).unlink(missing_ok=True)
        try:
            d.rmdir()
        except OSError:
            pass  # absent, or it holds a record

    def status(self, tenant: str, run_id: str) -> str | None:
        """ "stored", "running" (marked pending, not stored yet), "lost" (its process ended before
        storing it) or None (unknown)."""
        if not valid_run_id(run_id):
            return None
        try:
            path = self._run_file(tenant, run_id)
        except ValueError:
            return None
        if path.is_file():
            return "stored"
        marker = path.parent / PENDING_FILE
        try:
            started = marker.stat().st_mtime
            by = json.loads(marker.read_bytes()).get("by")
        except FileNotFoundError:
            return "stored" if path.is_file() else None  # `put` removes the marker last
        # Its process has ended, or it is older than any run can live.
        if self._ended(by) or self._clock() - started > self._stale_after_s:
            return "stored" if path.is_file() else "lost"
        return "running"

    def check_writable(self) -> str:
        """ "" when a file can be created, synced and removed under the root, else why not."""
        probe = self._root / f".probe-{uuid.uuid4().hex}"
        try:
            _mkdir(self._root)
            fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, b"probe")
                os.fsync(fd)
            finally:
                os.close(fd)
            probe.unlink()
        except OSError as e:
            return f"the run store is not writable ({type(e).__name__}: errno {e.errno})"
        return ""

    def get(self, tenant: str, run_id: str) -> dict[str, Any] | None:
        if not valid_run_id(run_id):
            return None
        try:
            path = self._run_file(tenant, run_id)
        except ValueError:
            return None
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return None

    def _stored(self, tenant: str, run_id: str) -> bool:
        return valid_run_id(run_id) and self._run_file(tenant, run_id).is_file()

    # ----------------------------------------------------------------- idempotency

    def _index(self, tenant: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._root / _check_tenant(tenant) / "idem" / f"{digest}.json"

    @contextmanager
    def _locked(self, index: Path, within_s: float | None = None) -> Iterator[None]:
        """The stripe of `index` (named by its key's sha256): a thread lock, then the file's.
        With `within_s`, BlockingIOError when either is held for longer than that."""
        stripe = int(index.stem[:8], 16) % N_STRIPES
        thread_lock = self._thread_locks[stripe]
        if not thread_lock.acquire(timeout=-1 if within_s is None else within_s):
            raise BlockingIOError(errno.EAGAIN, "the lock file is waited for")
        try:
            folder = self._root / LOCKS_DIR
            _mkdir(folder)
            fd = os.open(folder / f"stripe-{stripe:02d}.lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                locks.lock(fd, within_s=within_s)
                yield
            finally:
                os.close(fd)  # releases the lock; the file is never unlinked
        finally:
            thread_lock.release()

    @staticmethod
    def _read_index(index: Path) -> dict[str, Any] | None:
        try:
            raw = index.read_bytes()
        except FileNotFoundError:
            return None
        try:
            entry = json.loads(raw)
            if not isinstance(entry.get("run_id"), str) or not isinstance(
                entry.get("fingerprint"), str
            ):
                raise ValueError("missing fields")
            return entry
        except ValueError:
            # Never treat it as "no claim": that would run a request twice.
            raise RuntimeError(f"idempotency index {index.name} is unreadable") from None

    def claim(self, tenant: str, key: str, fingerprint: str, run_id: str) -> Claim:
        index = self._index(tenant, key)
        with self._locked(index, within_s=CLAIM_WAIT_S):
            _mkdir(index.parent)
            entry = self._read_index(index)
            if entry is not None:
                if not hmac.compare_digest(entry["fingerprint"], fingerprint):
                    raise IdempotencyConflict(
                        "this idempotency_key was used with a different request body"
                    )
                first = entry["run_id"]
                if self._stored(tenant, first):
                    return Claim(run_id=first, owner=False, done=True)
                age = self._clock() - float(entry.get("claimed_at", 0.0))
                if not self._ended(entry.get("by")) and age <= self._stale_after_s:
                    return Claim(run_id=first, owner=False)
                if self._stored(tenant, first):  # stored meanwhile, before its process ended
                    return Claim(run_id=first, owner=False, done=True)
            _atomic_write_json(
                index,
                {
                    "run_id": run_id,
                    "fingerprint": fingerprint,
                    "claimed_at": self._clock(),
                    "by": self._by(),
                },
            )
            return Claim(run_id=run_id, owner=True)

    def release(self, tenant: str, key: str, run_id: str) -> None:
        index = self._index(tenant, key)
        with self._locked(index):
            entry = self._read_index(index)
            if entry is not None and entry["run_id"] == run_id:
                index.unlink(missing_ok=True)

    # ----------------------------------------------------------------- retention

    def _tenants(self) -> list[Path]:
        try:
            return [d for d in self._root.iterdir() if d.is_dir() and _TENANT.fullmatch(d.name)]
        except FileNotFoundError:
            return []

    def sweep(self) -> dict[str, int]:
        """Delete runs older than `run_ttl_s` and claims older than `idempotency_ttl_s`."""
        now = self._clock()
        removed = {"runs": 0, "claims": 0}
        for tenant in self._tenants():
            runs = tenant / "runs"
            for d in sorted(runs.iterdir()) if runs.is_dir() else []:
                if not valid_run_id(d.name):
                    continue
                try:
                    mtime = max(p.stat().st_mtime for p in d.iterdir())
                except (FileNotFoundError, ValueError):
                    continue  # being written, or emptied by another sweep
                orphan = not (d / RUN_FILE).exists() and now - mtime > self._stale_after_s
                if orphan or now - mtime > self._run_ttl_s:
                    shutil.rmtree(d, ignore_errors=True)
                    removed["runs"] += 1
            idem = tenant / "idem"
            for index in sorted(idem.glob("*.json")) if idem.is_dir() else []:
                if not _DIGEST.fullmatch(index.stem):
                    continue  # a temp file being written
                with self._locked(index):
                    try:
                        entry = self._read_index(index)
                    except RuntimeError:
                        logger.warning("sweep: unreadable idempotency index %s kept", index.name)
                        continue
                    if entry is None:
                        continue
                    _sweep_pause()
                    if now - float(entry.get("claimed_at", 0.0)) > self._idempotency_ttl_s:
                        index.unlink(missing_ok=True)
                        removed["claims"] += 1
        for lock in (self._root / LOCKS_DIR).glob("alive-*.lock"):
            try:  # not a young one: its process may be between making the file and locking it
                old = now - lock.stat().st_mtime > self._stale_after_s
            except FileNotFoundError:
                continue  # another sweep's
            if old and self._ended(lock.stem.removeprefix("alive-")):
                lock.unlink(missing_ok=True)
        return removed


class Sweeper(threading.Thread):
    """Runs `store.sweep()`, then each of `tasks` (name, callable returning a count), every
    `interval_s` until `stop()`. A failing task is logged and does not stop the others."""

    def __init__(
        self,
        store: FileRunStore,
        *,
        interval_s: float,
        tasks: Sequence[tuple[str, Callable[[], int]]] = (),
    ) -> None:
        super().__init__(name="seek-runstore-sweeper", daemon=True)
        self._store = store
        self._interval_s = interval_s
        self._tasks = tuple(tasks)
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                removed = self._store.sweep()
                if any(removed.values()):
                    logger.info(
                        "run store sweep removed %(runs)d run(s), %(claims)d claim(s)", removed
                    )
            except Exception as e:  # keep sweeping; a bad entry must not stop retention
                logger.error("run store sweep failed: %s", type(e).__name__)
            for name, task in self._tasks:
                try:
                    n = task()
                    if n:
                        logger.info("sweep removed %d %s", n, name)
                except Exception as e:
                    logger.error("sweep of %s failed: %s", name, type(e).__name__)
            self._halt.wait(self._interval_s)

    def stop(self, timeout_s: float = 5.0) -> None:
        self._halt.set()
        self.join(timeout_s)
