"""Hosted collections: tenant-owned document sets searched with the paper's BM25.

On disk a collection is `root/<tenant>/<collection>/` holding

- `docs-<sha256>.jsonl`: one canonical-JSON row per document, `{"id", "text", "title"?,
  "uri"?}`, named by the sha256 of its exact bytes (content-addressed, so a new version never
  overwrites the file a reader may be reading). Rows end at "\n" and nowhere else: a document
  may hold U+0085, U+2028 or U+2029, which JSON leaves raw inside a string;
- `manifest.json`: `{"name", "n_docs", "sha256", "created_at", "docs"}`, where `docs` names the
  docs file, plus `sources` when `register` is given them (`pinq-seek index` always does): one
  record per file the collection was built from (`pinq_service.ingest.manifest`), sorted by
  path. Sources describe the docs and never enter them or their sha256. Replacing the
  manifest (atomically, last) is what publishes a version;
- for a HYBRID collection only (`register(..., embedder=)`, `pinq-seek index --embed`): the
  dense index `emb-<docs sha256>-<embedder digest>.f32` (`retrieval.dense`: self-describing,
  with the units' digest and the embedder identity in its header), and a `retrieval` key in
  the manifest: `{"mode": "hybrid", "embedder": <identity>, "artifact": <file name>,
  "artifact_bytes", "artifact_sha256", "rrf_k": 60, "depth": 100}`. A collection registered
  without an embedder has neither: its manifest, files, cache key, cost, identity and search
  are exactly what they were before hybrid existed;
- for a collection with an APPLICABILITY INDEX only (`register(..., applies=)`, `pinq-seek
  index --applies-to`; it combines with hybrid): `applies-<docs sha256>-<identity
  digest>.jsonl` (`pinq_service.applicability`: self-describing and checksummed, one line per
  window), and an `applies` key in the manifest: `{"identity": <model, prompt sha256, effort>,
  "artifact": <file name>, "artifact_bytes", "artifact_sha256", "passages"}`. While one is
  being built, `applies-<identity digest>.partial` holds the replies already paid for. A
  collection registered without it has none of these and is what it was before;
- for a collection with BOTH: a second dense file, `emb-<digest of what was embedded>-<embedder
  digest>.f32`, the vectors of the expansions (each passage's title and phrases) by the same
  embedder, and a `dense` key inside `applies`: `{"embedder", "artifact", "artifact_bytes",
  "artifact_sha256"}`. The applicability search is then hybrid like the text's. A manifest
  without that key ranks it with BM25 alone.

**Writing.** `register` holds an exclusive lock on the collection's `.lock` file, writes the
docs file, then the manifest (temp file + `os.replace`). The docs file it supersedes is NOT
deleted (a reader may have read the manifest naming it a moment ago); its mtime is set to the
moment it was superseded, and `collect_superseded_docs` (run by the run-store Sweeper)
deletes it after `hosted_gc_grace_s`; a superseded dense index or applicability file is stamped
and collected the same way. Concurrent registers serialize; a reader sees either the old or the
new version, never a mix. Collections larger than `max_collection_bytes` are refused.

**Hybrid.** The documents are embedded before the lock is taken (it can take minutes) unless the
collection directory already holds a valid dense file for these units and this embedder: that
file is reused, never rewritten (a reader may be loading it), and nothing is embedded. Loading
reads the file the manifest names, checks its size and sha256 against the manifest, and then
its header against the units and the embedder (`DenseIndex.from_bytes`): the stored vectors are
the index, never rebuilt and compared (re-embedding does not reproduce their bytes).
The query embedder comes from `embedders(identity)` (an `EmbedderPool` by default),
which refuses an embedder whose identity differs from the recorded one; any failure there is a
SourceError naming the embedder, never a silent BM25. The search is `HybridRetriever` (RRF of
BM25's and the dense index's top `depth`); an embedder failing on a query fails that search.

**Applicability.** `register(..., applies=)` reuses the published file when it was made for
these windows under this identity. Otherwise it builds one before the lock is taken and
before anything is embedded, asking the model only about passages that neither the published
file nor the journal knows; if any passage fails, nothing is published and the journal stays,
so the next attempt pays only for the rest. Publishing removes it; an abandoned one is
collected after `JOURNAL_KEEP_S`. Loading checks the file against the manifest and the
windows as it checks the dense file. Its search (`HostedSource`, `applies_to`) returns the
windows' own text: nothing of the file leaves this process.

**Reading.** `get` verifies the docs bytes against the manifest's sha256 on a cold read (a
reader whose docs file was just collected re-reads the manifest). A warm `get` only `stat`s
the manifest: while `(st_ino, st_size, st_mtime_ns, st_ctime_ns)` is unchanged (every publish
replaces the file, so its inode changes; an in-place rewrite moves ctime even when mtime is
restored) the cached index is served without reading the docs. The LRU is keyed by
`(tenant, collection, version)`, the version being the docs sha256 (and, for a hybrid
collection only, `+<dense file>@<its sha256>`; likewise for an applicability file), and bounded
in entries and in ESTIMATED INDEX BYTES (`cache_bytes`, accounted as `INDEX_BYTES_PER_DOC_BYTE`
x the bytes of the docs and of an applicability file, plus the dense file's bytes for a hybrid
collection; a collection larger than that is served uncached). A cold collection is indexed on a
background builder (two threads; concurrent requests for one version share its single build), and `get(...,
timeout_s)` waits at most that long: past it the request's source fails with "loading" while
the build goes on, so an index build never holds a request beyond its open timeout.
`prewarm()` starts the builds of every registered collection (the app calls it at start).
`HostedSource` honours a call's timeout by refusing a search when the collection's last
measured search took longer (a BM25 search cannot be interrupted). The index is
`pinq_service.bm25`: the paper's BM25 ranking, bit for bit, computed from postings. A search
takes a few ms where the paper's full scan took seconds on a large collection.

**Managing.** `docs_sha256(rows)` is the sha `register` would publish (nothing written);
`manifest` reads one collection's manifest, `listing` summarises every collection. `delete`
removes, under the collection's lock, the manifest first (from then on the collection is
unknown to every reader) and then every other entry of its directory except the `.lock`
file, which stays so that a `register` racing the delete still serialises on the same lock;
it evicts the collection from this registry's cache. Another process's registry never serves
a deleted collection either: every `get` checks the manifest exists before its warm path.
An index a request already holds is an object in memory and finishes its call.

**Tenant isolation.** Tenant ids and collection names must match `models.COLLECTION_PATTERN`
(no separators, no dots, no traversal), the path is built only from those two components,
and the resolved collection directory must lie inside `root/<tenant>`, for reading and for
writing: a symlinked tenant or collection directory is refused, so `register` can never write
through one. A tenant asking for a collection it does not own gets the same `SourceError` as
for one that does not exist, so names of other tenants' collections are not revealed.

Documents are windowed with `evidence.split_windows` over their canonical text, exactly as
tool results are, so a long document yields several units of at most `unit_chars`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pinq.types import EvidenceUnit
from pinq_service import applicability, locks
from pinq_service.applicability import (
    ApplicabilityBuilder,
    ApplicabilityError,
    ApplicabilityIndex,
    Expansion,
    Journal,
)
from pinq_service.bm25 import BM25PostingsRetriever
from pinq_service.canon import canonical, render_structured
from pinq_service.evidence import split_windows
from pinq_service.ingest.manifest import check_sources
from pinq_service.models import COLLECTION_PATTERN
from pinq_service.redaction import redact
from pinq_service.retrieval.dense import DenseIndex, DenseIndexError, units_digest
from pinq_service.retrieval.embedder import Embedder, EmbedderPool, EmbeddingError
from pinq_service.retrieval.hybrid import (
    DEFAULT_DEPTH,
    DEFAULT_RRF_K,
    HybridRetriever,
    document_text,
)
from pinq_service.sources.base import (
    APPLIES_ARG,
    ResultItem,
    SourceError,
    ToolCall,
    ToolResult,
    ToolSpec,
    error_result,
    search_arguments,
    search_spec,
)

logger = logging.getLogger(__name__)

_NAME = re.compile(COLLECTION_PATTERN)
_ROW_KEYS = frozenset({"id", "text", "title", "uri"})
MANIFEST = "manifest.json"
LOCK = ".lock"
_DOCS_NAME = re.compile(r"^docs-[0-9a-f]{64}\.jsonl$")
_EMB_NAME = re.compile(r"^emb-([0-9a-f]{64})-([0-9a-f]{16})\.f32$")
_APPLIES_NAME = re.compile(r"^applies-[0-9a-f]{64}-[0-9a-f]{16}\.jsonl$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
JOURNAL_KEEP_S = 7 * 86400.0  # an applicability build not resumed for this long is abandoned
# A loaded collection's BM25 index costs up to this many bytes of memory per byte of docs.
# The full-scan index (units, token lists, term counts) measured ~5x retained, 11.8x to 14.9x
# at the build's peak (tracemalloc; smaller vocabularies cost more), and
# the process RSS was measured growing ~13x. The postings index that replaced it (pinq_service.bm25)
# measured 2.3x to 2.7x retained and 6.9x to 7.3x at the peak (tracemalloc, English-like text,
# 600 and 3,000 docs, 2026-12-05). 16 stays as the margin. The cache is accounted with it, so
# `cache_bytes` bounds memory rather than file sizes.
INDEX_BYTES_PER_DOC_BYTE = 16
DEFAULT_CACHE_BYTES = int(1.5 * 2**30)  # estimated index bytes: fits a 4 GiB pod with headroom
DEFAULT_MAX_COLLECTION_BYTES = 64 * 2**20  # docs bytes: one index (~0.8 GiB) fits the cache
_BUILD_WORKERS = 2
_READ_ATTEMPTS = 3  # a reader racing a writer re-reads; a persistent mismatch is tampering


def _check_name(kind: str, value: Any) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(f"{kind} name must match {COLLECTION_PATTERN}")
    return value


def _clean_row(i: int, row: Any) -> dict[str, str]:
    """A validated copy of one row. Messages carry the row index, never document text."""
    if not isinstance(row, Mapping):
        raise ValueError(f"row {i}: not an object")
    extra = set(row) - _ROW_KEYS
    if extra:
        raise ValueError(f"row {i}: unknown field(s) {sorted(map(str, extra))}")
    out: dict[str, str] = {}
    for key in ("id", "text", "title", "uri"):
        v = row.get(key)
        if v is None and key in ("title", "uri"):
            continue
        if not isinstance(v, str):
            raise ValueError(f"row {i}: {key!r} must be a string")
        try:
            v.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"row {i}: {key!r} is not valid UTF-8 text") from None
        out[key] = v
    if not out["id"]:
        raise ValueError(f"row {i}: 'id' is empty")
    if not out["text"].strip():
        raise ValueError(f"row {i}: 'text' is empty")
    return out


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _docs_name(sha: str) -> str:
    return f"docs-{sha}.jsonl"


def embedder_digest(identity: str) -> str:
    """The 16-hex digest of an identity (an embedder's, or an applicability index's) that names
    its files."""
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def dense_file_name(docs_sha: str, identity: str) -> str:
    return f"emb-{docs_sha}-{embedder_digest(identity)}.f32"


def applies_file_name(docs_sha: str, identity: str) -> str:
    return f"applies-{docs_sha}-{embedder_digest(identity)}.jsonl"


def _journal_name(identity: str) -> str:
    return f"applies-{embedder_digest(identity)}.partial"


def _retrieval(manifest: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """The manifest's hybrid option, checked; None when it has none (a BM25 collection)."""
    r = manifest.get("retrieval")
    if r is None:
        return None
    ok = (
        isinstance(r, dict)
        and set(r) == _RETRIEVAL_KEYS
        and r["mode"] == "hybrid"
        and isinstance(r["embedder"], str)
        and isinstance(r["artifact"], str)
        and r["artifact"] == dense_file_name(str(manifest.get("sha256")), r["embedder"])
        and type(r["artifact_bytes"]) is int
        and r["artifact_bytes"] > 0
        and isinstance(r["artifact_sha256"], str)
        and _SHA256.fullmatch(r["artifact_sha256"]) is not None
        and type(r["rrf_k"]) is int
        and r["rrf_k"] >= 0
        and type(r["depth"]) is int
        and r["depth"] >= 1
    )
    if not ok:
        raise SourceError(f"collection {name!r} has a malformed retrieval option")
    return r


_RETRIEVAL_KEYS = frozenset(
    {"mode", "embedder", "artifact", "artifact_bytes", "artifact_sha256", "rrf_k", "depth"}
)


_APPLIES_KEYS = frozenset({"identity", "artifact", "artifact_bytes", "artifact_sha256", "passages"})
_APPLIES_DENSE_KEYS = frozenset({"embedder", "artifact", "artifact_bytes", "artifact_sha256"})


def _applies(manifest: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """The manifest's applicability option, checked; None when it has none."""
    a = manifest.get("applies")
    if a is None:
        return None
    ok = (
        isinstance(a, dict)
        and set(a) - {"dense"} == _APPLIES_KEYS
        and isinstance(a["identity"], str)
        and a["artifact"] == applies_file_name(str(manifest.get("sha256")), a["identity"])
        and type(a["artifact_bytes"]) is int
        and a["artifact_bytes"] > 0
        and isinstance(a["artifact_sha256"], str)
        and _SHA256.fullmatch(a["artifact_sha256"]) is not None
        and type(a["passages"]) is int
        and ("dense" not in a or _applies_dense_ok(a["dense"], manifest.get("retrieval")))
    )
    if not ok:
        raise SourceError(f"collection {name!r} has a malformed applies option")
    return a


def _applies_dense_ok(o: Any, retrieval: Any) -> bool:
    """Whether `o` describes the vectors of an applicability index: made by the embedder of the
    collection's own dense index, since one embedder answers both searches' queries."""
    return (
        isinstance(o, dict)
        and set(o) == _APPLIES_DENSE_KEYS
        and isinstance(retrieval, dict)
        and isinstance(o["embedder"], str)
        and o["embedder"] == retrieval.get("embedder")
        and isinstance(o["artifact"], str)
        and _EMB_NAME.fullmatch(o["artifact"]) is not None
        and o["artifact"].endswith(f"-{embedder_digest(o['embedder'])}.f32")
        and type(o["artifact_bytes"]) is int
        and o["artifact_bytes"] > 0
        and isinstance(o["artifact_sha256"], str)
        and _SHA256.fullmatch(o["artifact_sha256"]) is not None
    )


def _applies_dense(manifest: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return (manifest.get("applies") or {}).get("dense")


def _version(manifest: Mapping[str, Any]) -> str:
    """The cache key's version: the docs sha256, plus the dense file of a hybrid collection and
    the applicability file, and its vectors, of a collection that has them."""
    options = (manifest.get("retrieval"), manifest.get("applies"), _applies_dense(manifest))
    files = [f"+{o['artifact']}@{o['artifact_sha256']}" for o in options if o is not None]
    return manifest["sha256"] + "".join(files)


def _cost(manifest: Mapping[str, Any], data: bytes) -> int:
    """Estimated index bytes: the BM25 index (and a second one over an applicability file),
    plus the dense vectors of a hybrid collection (and of its applicability index)."""
    a = manifest.get("applies")
    text = len(data) + (a["artifact_bytes"] if a is not None else 0)
    vectors = (manifest.get("retrieval"), _applies_dense(manifest))
    return INDEX_BYTES_PER_DOC_BYTE * text + sum(o["artifact_bytes"] for o in vectors if o)


def _rows_of(data: bytes) -> list[str]:
    """The docs file's rows: its text split on "\\n" and on nothing else.

    `str.splitlines()` also splits on U+0085, U+2028, U+2029 (which `render_structured` leaves
    raw inside a JSON string), on "\\r", U+000B, U+000C and U+001C..U+001E; a document holding
    one of those would be cut in two and the whole collection would fail to load. The one
    empty piece after the final "\\n" is the terminator, not a row; any other empty piece
    is an empty row and the caller refuses it.
    """
    rows = data.decode("utf-8").split("\n")
    if rows[-1] == "":
        rows.pop()
    return rows


@contextlib.contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """An exclusive lock on `path` (separate opens conflict, across threads and processes)."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        locks.lock(fd)
        yield
    finally:
        os.close(fd)  # releases the lock


def _live_files(d: Path) -> tuple[str | None, str | None, str | None, str | None]:
    """The docs, dense index and applicability files, and the applicability index's vectors,
    the collection's manifest names now (None: it names none, or it cannot be read)."""
    try:
        m = json.loads((d / MANIFEST).read_bytes())
    except (OSError, ValueError):
        m = None
    m = m if isinstance(m, dict) else {}

    def named(o: Any, pattern: re.Pattern[str]) -> str | None:
        name = o.get("artifact") if isinstance(o, dict) else o
        return name if isinstance(name, str) and pattern.fullmatch(name) else None

    a = m.get("applies")
    return (
        named(m.get("docs"), _DOCS_NAME),
        named(m.get("retrieval"), _EMB_NAME),
        named(a, _APPLIES_NAME),
        named(a.get("dense") if isinstance(a, dict) else None, _EMB_NAME),
    )


def collect_superseded_docs(root: Path, *, grace_s: float, now: float | None = None) -> int:
    """Delete docs, dense index and applicability files no manifest names any more, once
    superseded for `grace_s`, and the journals of abandoned applicability builds.

    `register` never deletes a superseded file (a reader may have just read the manifest that
    names it) and stamps its mtime with the moment it was superseded; this collects it after
    the grace, under the collection's lock, and never a file the manifest names. Returns how
    many files were deleted. The run-store Sweeper calls it every pass.
    """
    root = Path(root)
    now = time.time() if now is None else now
    removed = 0
    if not root.is_dir():
        return 0

    def collect(paths: Iterable[Path], cutoff: float) -> int:
        n = 0
        for f in sorted(paths):
            try:
                if f.stat().st_mtime <= cutoff:
                    f.unlink()
                    n += 1
            except FileNotFoundError:
                continue
        return n

    for d in sorted(root.glob("*/*")):
        if d.is_symlink() or not d.is_dir():
            continue
        removed += collect(d.glob("applies-*.partial"), now - JOURNAL_KEEP_S)
        if not (d / MANIFEST).is_file():
            continue
        with _exclusive(d / LOCK):
            keep = _live_files(d)
            if keep[0] is None:
                continue  # unreadable: leave it to an operator, delete nothing
            old = [*d.glob("docs-*.jsonl"), *d.glob("emb-*.f32"), *d.glob("applies-*.jsonl")]
            removed += collect((f for f in old if f.name not in keep), now - grace_s)
    return removed


def _valid_dense(path: Path, units: list[EvidenceUnit], identity: str) -> bytes | None:
    """The bytes of `path` if it is a dense index of exactly these units by this embedder."""
    try:
        blob = path.read_bytes()
        DenseIndex.from_bytes(blob, expect_units=units, expect_embedder_id=identity)
    except (OSError, DenseIndexError):
        return None
    return blob


def _valid_applies(path: Path, units: list[EvidenceUnit], identity: str) -> bytes | None:
    """The bytes of `path` if it is the applicability file of exactly these units."""
    try:
        blob = path.read_bytes()
        applicability.from_bytes(blob, units=units, identity=identity)
    except (OSError, ApplicabilityError):
        return None
    return blob


def _known(d: Path, identity: str) -> dict[str, Expansion]:
    """The expansions of the published version, by passage, when made under `identity`."""
    name = _live_files(d)[2]
    try:
        return applicability.known_of((d / name).read_bytes(), identity) if name else {}
    except OSError:
        return {}


def _embed(units: list[EvidenceUnit], embedder: Embedder) -> bytes:
    vectors = embedder.embed_documents([document_text(u) for u in units])
    return DenseIndex(units, vectors, embedder.identity()).to_bytes()


def embedder_pool(settings: Any) -> EmbedderPool:
    """The query embedders of a process's hybrid collections, configured by `settings`
    (`embed_cache_dir`, `embed_threads`, `embed_api_base`, `embed_api_key_env`)."""
    cache = settings.embed_cache_dir
    return EmbedderPool(
        cache_dir=str(cache) if cache is not None else None,
        threads=settings.embed_threads,
        api_base=settings.embed_api_base,
        api_key_env=settings.embed_api_key_env,
    )


REMEASURE_AFTER_S = 30.0
"""How long a measured search time that exceeds a call's timeout refuses calls before one call
runs to measure it again (HostedSource.call)."""


@dataclass(slots=True)
class QueryStats:
    """The last measured search time of a loaded collection (HostedSource.call).

    `measured_at` is when `last_s` was measured, or when a call claimed the re-measure of a
    slow collection; `lock` guards both."""

    last_s: float | None = None
    measured_at: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass(frozen=True, slots=True, eq=False)
class HostedCollection:
    """One loaded collection: what `CollectionRegistry.get` returns and `HostedSource` serves."""

    tenant: str
    name: str
    manifest: Mapping[str, Any]
    retriever: BM25PostingsRetriever | HybridRetriever
    uris: Mapping[str, str]  # doc id -> uri, for rows that have one
    stats: QueryStats = field(default_factory=QueryStats)
    applies: ApplicabilityIndex | None = None  # whom each passage applies to, when indexed
    applies_stats: QueryStats = field(default_factory=QueryStats)

    @property
    def hybrid(self) -> bool:
        return self.manifest.get("retrieval") is not None

    @property
    def identity(self) -> str:
        """What the collection serves, for a run's corpus_hash: `hosted:<tenant>/<name>@<docs
        sha256>`, and for a hybrid collection only `+hybrid:<embedder digest>:<dense file sha256
        prefix>:rrf_k=<k>:depth=<d>`, so two rankings of one docs version never share it; then,
        with an applicability index only, `+applies:<identity digest>:<its file's sha256
        prefix>`, and `:dense:<its vectors' sha256 prefix>` when it has them."""
        out = f"hosted:{self.tenant}/{self.name}@{self.manifest['sha256']}"
        r, a = self.manifest.get("retrieval"), self.manifest.get("applies")
        if r is not None:
            out += (
                f"+hybrid:{embedder_digest(r['embedder'])}:{r['artifact_sha256'][:16]}"
                f":rrf_k={r['rrf_k']}:depth={r['depth']}"
            )
        if a is not None:
            out += f"+applies:{embedder_digest(a['identity'])}:{a['artifact_sha256'][:16]}"
            if "dense" in a:
                out += f":dense:{a['dense']['artifact_sha256'][:16]}"
        return out


class CollectionRegistry:
    """Registered collections under `root`, per tenant, with an LRU of loaded indexes."""

    def __init__(
        self,
        root: Path,
        *,
        unit_chars: int = 1200,
        cache_size: int = 16,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
        max_collection_bytes: int = DEFAULT_MAX_COLLECTION_BYTES,
        embedders: Callable[[str], Embedder] | None = None,
    ) -> None:
        """`embedders(identity)` gives the query embedder of a hybrid collection (default: an
        `EmbedderPool` with fastembed's default cache and no provider settings)."""
        if min(unit_chars, cache_size, cache_bytes, max_collection_bytes) < 1:
            raise ValueError("unit_chars, cache sizes and the collection limit must be positive")
        self._root = Path(root).resolve()
        self._unit_chars = unit_chars
        self._cache_size = cache_size
        self._cache_bytes = cache_bytes
        self._max_collection_bytes = max_collection_bytes
        self._embedders = embedders if embedders is not None else EmbedderPool()
        Key = tuple[str, str, str]
        self._cache: OrderedDict[Key, tuple[HostedCollection, int]] = OrderedDict()
        self._cached_bytes = 0
        self._fast: dict[tuple[str, str], tuple[tuple[int, int, int, int], Key]] = {}
        self._building: dict[Key, Future[HostedCollection]] = {}
        self._lock = threading.Lock()
        self._builder: concurrent.futures.ThreadPoolExecutor | None = None

    # ----------------------------------------------------------------- writing

    def _dir_for_write(self, tenant: str, name: str) -> Path:
        base = self._root / tenant
        base.mkdir(parents=True, exist_ok=True)
        d = base / name
        if base.is_symlink() or base.resolve() != base:
            raise ValueError(f"tenant directory of {tenant!r} is a symlink or outside the root")
        if d.is_symlink():
            raise ValueError(f"collection directory {name!r} is a symlink")
        d.mkdir(exist_ok=True)
        if d.resolve() != d:
            raise ValueError(f"collection directory {name!r} resolves outside its tenant")
        return d

    def _render(self, rows: Iterable[Mapping[str, Any]]) -> tuple[int, bytes]:
        """(number of rows, docs bytes) of validated rows; ValueError as `register`."""
        clean = [_clean_row(i, r) for i, r in enumerate(rows)]
        if not clean:
            raise ValueError("a collection needs at least one row")
        ids = [r["id"] for r in clean]
        if len(set(ids)) != len(ids):
            raise ValueError("row ids must be unique within a collection")
        data = "".join(render_structured(r) + "\n" for r in clean).encode("utf-8")
        if len(data) > self._max_collection_bytes:
            raise ValueError(
                f"collection exceeds {self._max_collection_bytes} bytes ({len(data)} given)"
            )
        return len(clean), data

    def docs_sha256(self, rows: Iterable[Mapping[str, Any]]) -> str:
        """The sha256 `register(rows)` would publish; nothing is written. ValueError as
        `register`."""
        return hashlib.sha256(self._render(rows)[1]).hexdigest()

    def register(
        self,
        tenant: str,
        name: str,
        rows: Iterable[Mapping[str, Any]],
        *,
        sources: Iterable[Mapping[str, Any]] | None = None,
        embedder: Embedder | None = None,
        applies: ApplicabilityBuilder | None = None,
    ) -> dict:
        """Validate `rows`, publish them as the collection's new version, return its manifest.

        `sources` (source records, `pinq_service.ingest.manifest`) are validated, must add up
        to the rows, and are recorded sorted by path; without them the manifest is exactly
        the five fields. With `embedder` the collection is hybrid: its windows are embedded (or
        a valid dense file for them is reused), the dense file is written next to the docs and
        the manifest records it (module doc). With `applies` it has an applicability index,
        built or reused the same way. Raises ValueError for bad names, rows or sources,
        an oversize collection, or a symlinked path, the embedder's own error when it
        fails, and ApplicabilityError when a passage has no expansion; nothing is published
        then.
        """
        _check_name("tenant", tenant)
        _check_name("collection", name)
        n_docs, data = self._render(rows)
        sha = hashlib.sha256(data).hexdigest()
        manifest: dict[str, Any] = {
            "name": name,
            "n_docs": n_docs,
            "sha256": sha,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "docs": _docs_name(sha),
        }
        if sources is not None:
            manifest["sources"] = check_sources(sources, n_docs=n_docs)
        d = self._dir_for_write(tenant, name)
        units: list[EvidenceUnit] = []
        if embedder is not None or applies is not None:
            units, _ = self._units(tenant, name, data)
        with contextlib.ExitStack() as building:
            journal: Journal | None = None
            written = b""
            if applies is not None:  # first: an embedder failing after it costs no reply
                applies_file = applies_file_name(sha, applies.identity)
                found = _valid_applies(d / applies_file, units, applies.identity)
                if found is None:
                    path = d / _journal_name(applies.identity)
                    journal = building.enter_context(Journal(path, applies.identity))
                    known = {**_known(d, applies.identity), **journal.known}
                    built = applies.expand(units, known=known, keep=journal.add)
                    found = applicability.to_bytes(units, built.expansions, applies.identity)
                written = found
            blob: bytes | None = None
            said: list[EvidenceUnit] = []  # what the applicability index's vectors are of
            said_blob: bytes | None = None

            def embedded(artifact: str, of: list[EvidenceUnit], by: Embedder) -> bytes:
                """The dense file of `of`: the one there when it is valid, else a new one."""
                with _exclusive(d / LOCK):
                    reusable = _valid_dense(d / artifact, of, by.identity())
                # embedding can take minutes: never under the lock
                return reusable if reusable is not None else _embed(of, by)

            def put(artifact: str, of: list[EvidenceUnit], by: str, blob: bytes) -> dict[str, Any]:
                """Under the lock: write the file unless a valid one is there (that one is never
                rewritten: a reader may be loading it); what the manifest says about it."""
                kept = _valid_dense(d / artifact, of, by)
                if kept is None:
                    _atomic_write(d / artifact, blob)
                    kept = blob
                return {
                    "embedder": by,
                    "artifact": artifact,
                    "artifact_bytes": len(kept),
                    "artifact_sha256": hashlib.sha256(kept).hexdigest(),
                }

            if embedder is not None:
                identity = embedder.identity()
                artifact = dense_file_name(sha, identity)
                blob = embedded(artifact, units, embedder)
                if applies is not None:
                    phrases = applicability.from_bytes(
                        written, units=units, identity=applies.identity
                    )
                    said = applicability.expanded(units, phrases)
                if said:
                    # named by what was embedded: other phrases for these documents are another
                    # file, and a reader of the first keeps it
                    said_artifact = dense_file_name(units_digest(said), identity)
                    said_blob = embedded(said_artifact, said, embedder)
            with _exclusive(d / LOCK):
                docs = d / manifest["docs"]
                if not docs.is_file():
                    _atomic_write(docs, data)
                if blob is not None:
                    manifest["retrieval"] = {
                        "mode": "hybrid",
                        **put(artifact, units, identity, blob),
                        "rrf_k": DEFAULT_RRF_K,
                        "depth": DEFAULT_DEPTH,
                    }
                if applies is not None:
                    kept = _valid_applies(d / applies_file, units, applies.identity)
                    if kept is not None:
                        written = kept
                    else:
                        _atomic_write(d / applies_file, written)
                    manifest["applies"] = {
                        "identity": applies.identity,
                        "artifact": applies_file,
                        "artifact_bytes": len(written),
                        "artifact_sha256": hashlib.sha256(written).hexdigest(),
                        "passages": len(units),
                    }
                    if said_blob is not None:
                        manifest["applies"]["dense"] = put(said_artifact, said, identity, said_blob)
                superseded = _live_files(d)
                _atomic_write(d / MANIFEST, json.dumps(manifest, sort_keys=True).encode("utf-8"))
                now_named = _live_files(d)
                for old in superseded:
                    if old and old not in now_named:
                        # Not deleted: a reader may hold the old manifest. Stamped with the moment
                        # it was superseded; collect_superseded_docs deletes it after the grace.
                        try:
                            os.utime(d / old)
                        except FileNotFoundError:
                            pass
            if journal is not None:
                journal.remove()  # everything it holds is published
        return manifest

    def applies_plan(
        self, tenant: str, name: str, rows: Iterable[Mapping[str, Any]], identity: str
    ) -> tuple[int, int]:
        """(passages, those a build under `identity` would ask the model about) of `rows`:
        different contents, counted once each. Nothing is written or asked."""
        units, _ = self._units(tenant, name, self._render(rows)[1])
        d = self._existing(tenant, name)
        known = _known(d, identity)
        try:
            blob = (d / _journal_name(identity)).read_bytes()
        except OSError:
            blob = b""
        known |= applicability.read_journal(blob, identity)
        keys = {applicability.passage_key(u) for u in units}
        return len(keys), len(keys - known.keys())

    # ----------------------------------------------------------------- managing

    def _existing(self, tenant: str, name: str) -> Path:
        """The collection's directory path (it may not exist); ValueError for a bad name or a
        symlinked tenant or collection directory."""
        _check_name("tenant", tenant)
        _check_name("collection", name)
        base = self._root / tenant
        d = base / name
        if base.is_symlink() or (base.exists() and base.resolve() != base):
            raise ValueError(f"tenant directory of {tenant!r} is a symlink or outside the root")
        if d.is_symlink():
            raise ValueError(f"collection directory {name!r} is a symlink")
        return d

    def manifest(self, tenant: str, name: str) -> dict | None:
        """The collection's manifest as published, or None when it has none (never
        registered, or deleted). ValueError for a bad name or an unreadable manifest."""
        d = self._existing(tenant, name)
        try:
            m = json.loads((d / MANIFEST).read_bytes())
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (OSError, ValueError):
            raise ValueError(f"collection {name!r} has an unreadable manifest") from None
        if not isinstance(m, dict):
            raise ValueError(f"collection {name!r} has an unreadable manifest")
        return m

    def listing(self, tenant: str | None = None) -> list[dict[str, Any]]:
        """One summary per collection (of `tenant`, or of all), in tenant then name order:
        `{tenant, name, n_docs, sha256, created_at, n_sources}` (`n_sources` None when the
        manifest has no sources), or `{tenant, name, error}` when its manifest is unreadable.
        Directories without a manifest (deleted collections) are not listed."""
        if tenant is not None:
            _check_name("tenant", tenant)
        bases = [self._root / tenant] if tenant is not None else sorted(self._root.glob("*"))
        out: list[dict[str, Any]] = []
        for base in bases:
            if base.is_symlink() or not base.is_dir() or not _NAME.fullmatch(base.name):
                continue
            for d in sorted(base.iterdir()):
                if d.is_symlink() or not d.is_dir() or not _NAME.fullmatch(d.name):
                    continue
                if not (d / MANIFEST).is_file():
                    continue
                entry: dict[str, Any] = {"tenant": base.name, "name": d.name}
                try:
                    m = json.loads((d / MANIFEST).read_bytes())
                    sources = m.get("sources")
                    entry.update(
                        n_docs=m["n_docs"],
                        sha256=m["sha256"],
                        created_at=m["created_at"],
                        n_sources=len(sources) if isinstance(sources, list) else None,
                    )
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    entry = {"tenant": base.name, "name": d.name, "error": "unreadable manifest"}
                out.append(entry)
        return out

    def delete_plan(self, tenant: str, name: str) -> list[str]:
        """The entries `delete` would remove now (names in the collection's directory);
        ValueError when the collection does not exist."""
        d = self._existing(tenant, name)
        if not (d / MANIFEST).is_file():
            raise ValueError(f"unknown collection {name!r} of tenant {tenant!r}")
        return sorted(p.name for p in d.iterdir() if p.name != LOCK)

    def delete(self, tenant: str, name: str) -> list[str]:
        """Remove the collection (see "Managing" above); return the entries removed.
        ValueError when it does not exist."""
        d = self._existing(tenant, name)
        if not (d / MANIFEST).is_file():
            raise ValueError(f"unknown collection {name!r} of tenant {tenant!r}")
        removed: list[str] = []
        with _exclusive(d / LOCK):
            try:
                (d / MANIFEST).unlink()  # first: from here on no reader finds the collection
            except FileNotFoundError:
                raise ValueError(f"unknown collection {name!r} of tenant {tenant!r}") from None
            removed.append(MANIFEST)
            for p in sorted(d.iterdir()):
                if p.name == LOCK:
                    continue
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink(missing_ok=True)
                removed.append(p.name)
        with self._lock:
            for key in [k for k in self._cache if k[:2] == (tenant, name)]:
                self._cached_bytes -= self._cache.pop(key)[1]
            self._fast.pop((tenant, name), None)
        return sorted(removed)

    # ----------------------------------------------------------------- reading

    def _dir(self, tenant: str, name: str) -> Path:
        try:
            _check_name("tenant", tenant)
            _check_name("collection", name)
        except ValueError as e:
            raise SourceError(str(e)) from None
        base = self._root / tenant
        d = base / name
        try:
            inside = base.resolve() == base and d.resolve().is_relative_to(base)
        except OSError:
            inside = False
        if not inside or not (d / MANIFEST).is_file():
            raise SourceError(f"unknown collection {name!r}")
        return d

    def _read(self, d: Path) -> tuple[dict, bytes, dict[str, bytes | None]]:
        """(manifest, verified docs bytes, the verified bytes of the files its options name:
        "dense" (None for a BM25 collection), "applies" (None without the index) and
        "applies_dense" (None when that index has no vectors)). Retries when a writer collected
        a file the manifest named."""
        for _ in range(_READ_ATTEMPTS):
            try:
                manifest = json.loads((d / MANIFEST).read_bytes())
            except (OSError, ValueError) as e:
                raise SourceError(
                    f"collection {d.name!r} is unreadable: {type(e).__name__}"
                ) from None
            sha = manifest.get("sha256") if isinstance(manifest, dict) else None
            docs = manifest.get("docs") if isinstance(manifest, dict) else None
            if (
                not isinstance(sha, str)
                or not isinstance(docs, str)
                or not _DOCS_NAME.fullmatch(docs)
                or docs != _docs_name(sha)
            ):
                raise SourceError(f"collection {d.name!r} has a malformed manifest")
            try:
                data = (d / docs).read_bytes()
            except FileNotFoundError:
                continue  # superseded and collected between the two reads: re-read
            except OSError as e:
                raise SourceError(
                    f"collection {d.name!r} is unreadable: {type(e).__name__}"
                ) from None
            if hashlib.sha256(data).hexdigest() != sha:
                raise SourceError(f"collection {d.name!r}: docs do not match the manifest sha256")
            r, a = _retrieval(manifest, d.name), _applies(manifest, d.name)
            try:
                files = {
                    "dense": self._artifact(d, r, "dense index file"),
                    "applies": self._artifact(d, a, "applicability file"),
                    "applies_dense": self._artifact(
                        d, _applies_dense(manifest), "applicability index's dense file"
                    ),
                }
            except FileNotFoundError:
                continue  # superseded and collected between the two reads: re-read
            return manifest, data, files
        raise SourceError(f"collection {d.name!r} changed too often to be read")

    @staticmethod
    def _artifact(d: Path, option: Mapping[str, Any] | None, what: str) -> bytes | None:
        """The bytes of the file a manifest option names, checked against its size and sha256."""
        if option is None:
            return None
        try:
            blob = (d / option["artifact"]).read_bytes()
        except FileNotFoundError:
            raise
        except OSError as e:
            raise SourceError(f"collection {d.name!r} is unreadable: {type(e).__name__}") from None
        if len(blob) != option["artifact_bytes"] or (
            hashlib.sha256(blob).hexdigest() != option["artifact_sha256"]
        ):
            raise SourceError(f"collection {d.name!r}: its {what} does not match the manifest")
        return blob

    def _units(
        self, tenant: str, name: str, data: bytes
    ) -> tuple[list[EvidenceUnit], dict[str, str]]:
        """The docs' windows as units (in docs order) and the doc id -> uri map."""
        corpus_id = f"hosted/{tenant}/{name}"
        units: list[EvidenceUnit] = []
        uris: dict[str, str] = {}
        try:
            for line in _rows_of(data):
                row = json.loads(line)
                text = canonical(row["text"])
                title = canonical(row.get("title") or "")
                if row.get("uri"):
                    uris[row["id"]] = row["uri"]
                for start, end in split_windows(text, self._unit_chars):
                    units.append(
                        EvidenceUnit.make(
                            corpus_id=corpus_id,
                            doc_id=row["id"],
                            span=f"{start}:{end}",
                            title=title,
                            text=text[start:end],
                        )
                    )
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise SourceError(
                f"collection {name!r} has a malformed row: {type(e).__name__}"
            ) from None
        return units, uris

    def _build(
        self,
        tenant: str,
        name: str,
        manifest: dict,
        data: bytes,
        files: Mapping[str, bytes | None],
    ) -> HostedCollection:
        units, uris = self._units(tenant, name, data)
        bm25 = BM25PostingsRetriever(
            units, corpus_id=f"hosted/{tenant}/{name}", corpus_hash=manifest["sha256"]
        )
        retriever: BM25PostingsRetriever | HybridRetriever = bm25
        r, a = _retrieval(manifest, name), _applies(manifest, name)
        embedder: Embedder | None = None

        def vectors(what: str, of: list[EvidenceUnit], by: str) -> DenseIndex:
            blob = files.get(what)
            if blob is None:
                raise SourceError(f"collection {name!r}: its dense index file was not read")
            try:
                return DenseIndex.from_bytes(blob, expect_units=of, expect_embedder_id=by)
            except DenseIndexError as e:
                raise SourceError(f"collection {name!r}: its dense index file: {e}") from None

        if r is not None:
            dense = vectors("dense", units, r["embedder"])
            try:
                embedder = self._embedders(r["embedder"])
                retriever = HybridRetriever(
                    bm25, dense, embedder, depth=r["depth"], rrf_k=r["rrf_k"]
                )
            except (EmbeddingError, ImportError, ValueError, OSError) as e:
                # the class only: the text can name a path or a host of the server
                why = f"collection {name!r} is hybrid and its embedder cannot be constructed"
                logger.warning("%s: %s", why, redact(str(e)))
                raise SourceError(f"{why} ({type(e).__name__})") from None
        index: ApplicabilityIndex | None = None
        if a is not None:
            applies = files.get("applies")
            if applies is None:
                raise SourceError(f"collection {name!r}: its applicability file was not read")
            try:
                expansions = applicability.from_bytes(applies, units=units, identity=a["identity"])
            except ApplicabilityError as e:
                raise SourceError(f"collection {name!r}: its applicability file: {e}") from None
            ranking: dict[str, Any] = {}
            if r is not None and "dense" in a:
                said = applicability.expanded(units, expansions)
                ranking = {
                    "dense": vectors("applies_dense", said, r["embedder"]),
                    "embedder": embedder,
                    "depth": r["depth"],
                    "rrf_k": r["rrf_k"],
                }
            index = ApplicabilityIndex(
                units, expansions, corpus_id=bm25.corpus_id, corpus_hash=bm25.corpus_hash, **ranking
            )
        return HostedCollection(
            tenant,
            name,
            MappingProxyType(dict(manifest)),
            retriever,
            MappingProxyType(uris),
            applies=index,
        )

    def _stat_key(self, d: Path) -> tuple[int, int, int, int] | None:
        try:
            st = (d / MANIFEST).stat()
        except OSError:
            return None
        return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    def _cached(self, key: tuple[str, str, str]) -> HostedCollection | None:
        hit = self._cache.get(key)
        if hit is None:
            return None
        self._cache.move_to_end(key)
        return hit[0]

    def _insert(self, key: tuple[str, str, str], built: HostedCollection, nbytes: int) -> None:
        if nbytes > self._cache_bytes:
            return  # served, never cached: it would evict everything else
        self._cache[key] = (built, nbytes)
        self._cached_bytes += nbytes
        while len(self._cache) > self._cache_size or self._cached_bytes > self._cache_bytes:
            _, (_, freed) = self._cache.popitem(last=False)
            self._cached_bytes -= freed

    def _executor(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._lock:
            if self._builder is None:
                self._builder = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_BUILD_WORKERS, thread_name_prefix="hosted-build"
                )
            return self._builder

    def _build_and_insert(
        self,
        key: tuple[str, str, str],
        manifest: dict,
        data: bytes,
        files: Mapping[str, bytes | None],
        stat_key: tuple[int, int, int, int] | None,
    ) -> HostedCollection:
        tenant, name, _ = key
        try:
            built = self._build(tenant, name, manifest, data, files)
        except BaseException:
            with self._lock:
                self._building.pop(key, None)
            raise
        with self._lock:
            self._building.pop(key, None)
            self._insert(key, built, _cost(manifest, data))
            if stat_key is not None:
                self._fast[(tenant, name)] = (stat_key, key)
        return built

    def _ensure(self, tenant: str, name: str) -> tuple[Future[HostedCollection], int]:
        """A future of the loaded collection (done when cached; else its one background
        build) and its estimated index bytes."""
        d = self._dir(tenant, name)
        stat_key = self._stat_key(d)
        with self._lock:
            fast = self._fast.get((tenant, name))
            if stat_key is not None and fast is not None and fast[0] == stat_key:
                hit = self._cached(fast[1])
                if hit is not None:
                    return _done(hit), 0
        manifest, data, files = self._read(d)
        key = (tenant, name, _version(manifest))
        with self._lock:
            hit = self._cached(key)
            if hit is not None:
                if stat_key is not None:
                    self._fast[(tenant, name)] = (stat_key, key)
                return _done(hit), 0
            pending = self._building.get(key)
        if pending is None:
            executor = self._executor()
            with self._lock:
                pending = self._building.get(key)
                if pending is None:
                    pending = self._building[key] = executor.submit(
                        self._build_and_insert, key, manifest, data, files, stat_key
                    )
        return pending, _cost(manifest, data)

    def get(self, tenant: str, name: str, *, timeout_s: float | None = None) -> HostedCollection:
        """The collection `name` of `tenant`; SourceError if absent, foreign or corrupt.

        A cold collection is indexed on a background builder (once, however many callers
        wait for it). `timeout_s` bounds the wait: past it, SourceError "loading" and the
        build goes on, so a request's open timeout is never exceeded by a large index.
        """
        future, _ = self._ensure(tenant, name)
        try:
            return future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            raise SourceError(
                f"collection {name!r} is loading (its index is being built); retry shortly"
            ) from None

    def prewarm(self) -> list[Future[HostedCollection]]:
        """Start building every registered collection (in name order, while the estimated
        index bytes fit the cache), so first requests find them loaded. Returns the builds.
        A collection that cannot be read is skipped (its requests will say why)."""
        out: list[Future[HostedCollection]] = []
        budget = self._cache_bytes
        for d in sorted(self._root.glob("*/*")):
            tenant, name = d.parent.name, d.name
            if not (_NAME.fullmatch(tenant) and _NAME.fullmatch(name)):
                continue
            if not (d / MANIFEST).is_file():
                continue
            try:
                future, cost = self._ensure(tenant, name)
            except SourceError:
                continue
            out.append(future)
            budget -= cost
            if budget <= 0:
                break
        return out


def _done(value: HostedCollection) -> Future[HostedCollection]:
    f: Future[HostedCollection] = Future()
    f.set_result(value)
    return f


class HostedSource:
    """One `search` tool over one hosted collection.

    A BM25 search is CPU-bound and cannot be interrupted, so `timeout_s` is honoured by
    refusal: each search's time is recorded on the collection (`stats.last_s`), and a call
    whose timeout is shorter than the last measured search is refused unsent ("timeout").
    The refusal lasts `REMEASURE_AFTER_S` from that measurement; then exactly one call runs to
    measure again (any other call meanwhile is refused), so a single slow search under a load
    spike cannot refuse the collection for the life of the process.
    Over a collection with an applicability index the tool also takes `applies_to`
    (`sources.base.APPLIES_ARG`): true searches that index and returns the passages it leads
    to, as the plain search would return them; without the index it is an error, never a
    plain search. The two searches are timed apart.
    `max_concurrency` (8) only spreads CPU-bound searches; nothing queues inside.
    """

    max_concurrency = 8

    def __init__(self, name: str, collection: HostedCollection) -> None:
        self.name = name
        self._collection = collection

    def open(self) -> list[ToolSpec]:
        coll = self._collection
        what = "Hybrid (BM25 and dense, fused)" if coll.hybrid else "Keyword (BM25)"
        description = f"{what} search over the collection {coll.name!r}."
        return [search_spec(self.name, description, applies=coll.applies is not None)]

    def call(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        args = dict(call.arguments)
        applies_to = args.pop(APPLIES_ARG, False)
        try:
            query, k = search_arguments(ToolCall(call.source, call.tool, args), self.name)
        except ValueError as e:
            return error_result(call, str(e))
        if not isinstance(applies_to, bool):
            return error_result(call, f"{APPLIES_ARG!r} must be a boolean")
        index: BM25PostingsRetriever | HybridRetriever | ApplicabilityIndex
        index, stats = self._collection.retriever, self._collection.stats
        if applies_to:
            if self._collection.applies is None:
                name = self._collection.name
                return error_result(call, f"collection {name!r} has no applicability index")
            index, stats = self._collection.applies, self._collection.applies_stats
        with stats.lock:
            now = time.monotonic()
            if stats.last_s is not None and stats.last_s > timeout_s:
                fresh = (
                    stats.measured_at is not None and now - stats.measured_at < REMEASURE_AFTER_S
                )
                if fresh:
                    return error_result(call, "timeout")  # it would not finish in time: not run
                stats.measured_at = now  # this call re-measures; others stay refused meanwhile
        t0 = time.monotonic()
        try:
            units = index.search(query, k)
        except Exception as e:  # a tool failure is data, never an exception
            return error_result(call, f"search failed: {type(e).__name__}")
        finally:
            done = time.monotonic()
            with stats.lock:
                stats.last_s, stats.measured_at = done - t0, done
        uris = self._collection.uris
        items = tuple(
            ResultItem(text=u.text, doc_id=u.doc_id, title=u.title, uri=uris.get(u.doc_id))
            for u in units
        )
        return ToolResult(call=call, items=items)

    def close(self) -> None:
        pass
