"""Tenants: who may call the service, with which collections, sources and limits.

The tenants file (`settings.tenants_file`, a secret: default sources may carry headers):

    {"tenants": [{"id": "acme", "key_sha256": "<sha256 hex of the API key>",
                  "collections": ["wiki"], "default_sources": [<SourceSpec>, ...],
                  "rpm": 60, "max_cost_usd": 1.0}]}

- `id` is a `models.COLLECTION_PATTERN` name: hosted collections and stored runs live under
  it. Ids and key hashes are unique; unknown fields, bad specs and bad hashes refuse the
  whole file (`TenantsError`, whose message never echoes an input value).
- Only the key's sha256 is stored. `authenticate(token)` hashes the bearer token and
  compares it with EVERY tenant's hash using `hmac.compare_digest`, with no early exit.
- `collections` lists the hosted collections the tenant's requests may name; the API refuses
  (403) a request naming another one. A tenant's `default_sources` are trusted as the
  operator wrote them.
- `rpm`: a token bucket per tenant (capacity rpm, refilled at rpm/60 per second);
  `rate_limit(tenant)` takes a token or returns the seconds until one is available.
- The file is re-read when it changes (checked at most once a second), so `pinq-seek tenants
  add` takes effect without a restart; an edit that does not validate is logged (no content)
  and the last good file keeps serving.

`TenantRecord` satisfies the driver's `Tenant` protocol (`id`, `default_sources`,
`max_cost_usd`). Metric labels use tenant ids from this file only, so their cardinality is
bounded by it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pinq_service import locks
from pinq_service.models import COLLECTION_PATTERN, SourceSpec

__all__ = [
    "MIN_KEY_CHARS",
    "TenantRecord",
    "TenantRegistry",
    "TenantsError",
    "TokenBucket",
    "add_tenant",
    "allow_collection",
    "key_sha256",
    "read_tenants",
    "remove_tenant",
    "rotate_key",
    "set_default_source",
]

logger = logging.getLogger(__name__)

MIN_KEY_CHARS = 32
RELOAD_CHECK_S = 1.0
CollectionName = Annotated[str, Field(pattern=COLLECTION_PATTERN)]


class TenantsError(ValueError):
    """The tenants file is missing or invalid, or a write to it was refused."""


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, allow_inf_nan=False
    )


class TenantRecord(_Strict):
    id: str = Field(pattern=COLLECTION_PATTERN)
    key_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)
    collections: tuple[CollectionName, ...] = ()
    default_sources: tuple[SourceSpec, ...] = ()
    rpm: int = Field(60, ge=1, strict=True)
    max_cost_usd: float | None = Field(1.0, gt=0)


class _TenantsFile(_Strict):
    tenants: tuple[TenantRecord, ...]

    @model_validator(mode="after")
    def _unique(self) -> _TenantsFile:
        ids = [t.id for t in self.tenants]
        if len(set(ids)) != len(ids):
            raise ValueError("tenant ids must be unique")
        hashes = [t.key_sha256 for t in self.tenants]
        if len(set(hashes)) != len(hashes):
            raise ValueError("two tenants share one API key")
        return self


def key_sha256(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _describe(e: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or 'file'}: {err['msg']}"
        for err in e.errors(include_input=False, include_url=False)
    )


def _parse(raw: Any) -> _TenantsFile:
    try:
        return _TenantsFile.model_validate(raw)
    except ValidationError as e:
        raise TenantsError(f"invalid tenants file: {_describe(e)}") from None


def _read_raw(path: Path) -> dict[str, Any]:
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        raise TenantsError(f"tenants file not found: {path}") from None
    try:
        raw = json.loads(text)
    except ValueError:
        raise TenantsError(f"tenants file is not JSON: {path}") from None
    if not isinstance(raw, dict):
        raise TenantsError("tenants file must be a JSON object")
    return raw


def read_tenants(path: Path) -> tuple[TenantRecord, ...]:
    """The tenants file's records; TenantsError (no value echoed) when missing or invalid."""
    return _parse(_read_raw(Path(path))).tenants


class TokenBucket:
    """`rpm` requests per minute, bursting to `rpm`. Thread-safe."""

    def __init__(self, rpm: int, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.rpm = rpm
        self._rate = rpm / 60.0
        self._tokens = float(rpm)
        self._clock = clock
        self._at = clock()
        self._lock = threading.Lock()

    def take(self, cost: float = 1.0) -> float:
        """0.0 when `cost` tokens were taken, else the seconds until they are available."""
        with self._lock:
            now = self._clock()
            self._tokens = min(float(self.rpm), self._tokens + (now - self._at) * self._rate)
            self._at = now
            if self._tokens >= cost - 1e-9:
                self._tokens = max(0.0, self._tokens - cost)
                return 0.0
            return (cost - self._tokens) / self._rate


class TenantRegistry:
    def __init__(self, path: Path, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, TokenBucket] = {}
        self._stat = self._stat_key()
        self._tenants = _parse(_read_raw(self._path)).tenants
        self._checked = clock()

    def _stat_key(self) -> tuple[int, int, int] | None:
        try:
            st = self._path.stat()
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    def _maybe_reload(self) -> None:
        with self._lock:
            now = self._clock()
            if now - self._checked < RELOAD_CHECK_S:
                return
            self._checked = now
            key = self._stat_key()
            if key == self._stat:
                return
            self._stat = key
            try:
                self._tenants = _parse(_read_raw(self._path)).tenants
            except TenantsError as e:
                logger.error("tenants file changed but is invalid; keeping the last good: %s", e)

    def ids(self) -> tuple[str, ...]:
        self._maybe_reload()
        return tuple(t.id for t in self._tenants)

    def authenticate(self, token: str | None) -> TenantRecord | None:
        self._maybe_reload()
        if not isinstance(token, str) or not token:
            return None
        digest = key_sha256(token)
        found: TenantRecord | None = None
        for t in self._tenants:  # every tenant, no early exit
            if hmac.compare_digest(digest, t.key_sha256):
                found = t
        return found

    def rate_limit(self, tenant: TenantRecord, cost: float = 1.0) -> float:
        """0.0 when the request may proceed, else the seconds to wait (Retry-After)."""
        with self._lock:
            bucket = self._buckets.get(tenant.id)
            if bucket is None or bucket.rpm != tenant.rpm:
                bucket = self._buckets[tenant.id] = TokenBucket(tenant.rpm, clock=self._clock)
        return bucket.take(cost)


# --------------------------------------------------------------------------- writers (CLI)
#
# Each writer edits the RAW file (other tenants' default-source headers are kept as written)
# under a lock on `<file>.lock` (fixed, never unlinked), so concurrent CLI runs lose no
# update; it validates the result before writing (never a file the server would refuse),
# replaces atomically with the existing file's mode and owner, and fsyncs the directory.


@contextmanager
def _edit(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the raw file (or an empty one) to edit in place; written back on success."""
    path = Path(path).resolve()  # behind a link the file itself is replaced, not the link
    parent = path.parent
    try:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path.with_name(path.name + ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
    except PermissionError:
        raise TenantsError(f"the tenants file's directory is not writable: {parent}") from None
    try:
        locks.lock(fd)
        raw = _read_raw(path) if path.exists() else {"tenants": []}
        _parse(raw)
        yield raw
        _write_raw(path, raw)
    finally:
        os.close(fd)


def _write_raw(path: Path, raw: dict[str, Any]) -> None:
    _parse(raw)  # never write a file the server would refuse
    data = json.dumps(raw, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    try:
        st = path.stat()
        mode, owner = stat.S_IMODE(st.st_mode), (st.st_uid, st.st_gid)
    except FileNotFoundError:
        mode, owner = 0o600, None
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-tenants-")
    except PermissionError:
        raise TenantsError(f"the tenants file's directory is not writable: {path.parent}") from None
    try:
        os.fchmod(fd, mode)
        if owner is not None:
            try:
                os.fchown(fd, *owner)  # the server's user must still be able to read it
            except PermissionError:
                raise TenantsError(
                    f"cannot keep the tenants file's owner (uid {owner[0]}); run this as that user"
                ) from None
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _check_key(key: str) -> str:
    if len(key) < MIN_KEY_CHARS:
        raise TenantsError(f"an API key must have at least {MIN_KEY_CHARS} characters")
    return key_sha256(key)


def _entry(raw: dict[str, Any], tenant_id: str) -> dict[str, Any]:
    for t in raw.get("tenants", []):
        if t.get("id") == tenant_id:
            return t
    raise TenantsError(f"unknown tenant {tenant_id!r}")


def _key_taken(raw: dict[str, Any], digest: str, *, other_than: str = "") -> bool:
    return any(
        hmac.compare_digest(str(t.get("key_sha256", "")), digest)
        for t in raw.get("tenants", [])
        if t.get("id") != other_than
    )


def add_tenant(
    path: Path,
    tenant_id: str,
    key: str,
    *,
    rpm: int = 60,
    max_cost_usd: float | None = 1.0,
    collections: Sequence[str] = (),
) -> None:
    """Append a tenant; only the key's sha256 is written."""
    digest = _check_key(key)
    with _edit(path) as raw:
        if any(t.get("id") == tenant_id for t in raw.get("tenants", [])):
            raise TenantsError(f"tenant {tenant_id!r} exists")
        if _key_taken(raw, digest):
            raise TenantsError("this key already belongs to another tenant")
        raw["tenants"] = [
            *raw.get("tenants", []),
            {
                "id": tenant_id,
                "key_sha256": digest,
                "collections": list(collections),
                "default_sources": [],
                "rpm": rpm,
                "max_cost_usd": max_cost_usd,
            },
        ]


def remove_tenant(path: Path, tenant_id: str) -> None:
    """Remove a tenant (its key stops working at the server's next reload, within ~1 s).
    Its stored runs and collections are left on disk."""
    with _edit(path) as raw:
        _entry(raw, tenant_id)
        raw["tenants"] = [t for t in raw["tenants"] if t.get("id") != tenant_id]


def rotate_key(path: Path, tenant_id: str, key: str) -> None:
    """Replace a tenant's key; the old one stops working at the server's next reload."""
    digest = _check_key(key)
    with _edit(path) as raw:
        entry = _entry(raw, tenant_id)
        if _key_taken(raw, digest, other_than=tenant_id):
            raise TenantsError("this key already belongs to another tenant")
        entry["key_sha256"] = digest


def allow_collection(path: Path, tenant_id: str, collection: str) -> None:
    """Add `collection` to the tenant's `collections` (no-op when listed)."""
    with _edit(path) as raw:
        entry = _entry(raw, tenant_id)
        listed = list(entry.get("collections", []))
        if collection not in listed:
            entry["collections"] = [*listed, collection]


def disallow_collection(path: Path, tenant_id: str, collection: str) -> None:
    """Remove `collection` from the tenant's `collections` (no-op when not listed)."""
    with _edit(path) as raw:
        entry = _entry(raw, tenant_id)
        entry["collections"] = [c for c in entry.get("collections", []) if c != collection]


def _hosted_default(spec: Any, collection: str) -> bool:
    """`spec` is the plain default source `set_default_source` writes for `collection`."""
    return spec == {"type": "hosted", "collection": collection}


def set_default_source(path: Path, tenant_id: str, collection: str, *, on: bool = True) -> bool:
    """Add the hosted `collection` to the tenant's `default_sources` (what a request that names
    no sources reads, so all an agent's tool can read), or remove it. Every other default source
    is kept as written. Returns whether the file's list changed."""
    with _edit(path) as raw:
        entry = _entry(raw, tenant_id)
        listed = list(entry.get("default_sources", []))
        kept = [s for s in listed if not _hosted_default(s, collection)]
        if on and len(kept) == len(listed):
            entry["default_sources"] = [*listed, {"type": "hosted", "collection": collection}]
        elif not on:
            entry["default_sources"] = kept
        return entry.get("default_sources", []) != listed


def retry_after_header(seconds: float) -> str:
    """Retry-After is whole seconds, at least 1."""
    return str(max(1, math.ceil(seconds)))
