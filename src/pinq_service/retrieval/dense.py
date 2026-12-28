"""Exact dense retrieval over a fixed set of units, and the file its vectors are stored in.

**Ranking.** A unit's score is the cosine of its vector and the query's (both L2-normalised,
so the dot product). Search is exact brute force: every unit is scored on every query. Only
units scoring > 0 are returned (a query orthogonal to everything, or the zero vector, returns
nothing, as a BM25 query matching nothing does), sorted by score descending and uid ascending,
the first k, each with its score rounded to 6 decimals as BM25 rounds.

**Determinism.** Each product is formed in float64, where the product of two float32 values is
exact, and each row is summed by numpy's pairwise reduction along the row. That makes a unit's
score a function of its own vector and the query alone, never of its position or of a BLAS
kernel's blocking or threading, so identical vectors tie bit for bit and the uid decides
between them. A BLAS matrix-vector product does not promise that. Top-k keeps every unit
scoring at least the k-th largest positive score (`np.partition`), then sorts only those by
(-score, uid), so a tie at the cut is resolved by uid exactly as a full sort would.

**Cost.** One float64 pass over the vectors per query, in blocks of `_BLOCK` rows. Measured on
an M-series Mac (2026-12-07, d = 384): 6 ms per query at 20,000 units, 17 ms at 55,000 (about
the units of the largest collection `max_collection_bytes` admits), about 9x a float32 BLAS
product, the price of the determinism above. Memory: the vectors, n x d x 4 bytes. Brute force
grows linearly with n; nothing here approximates.

**The file.** One self-describing little-endian file, never pickle:

    magic     8 bytes   b"PINQDENS"
    version   u32       1
    n         u64       number of vectors (units)
    d         u32       dimension
    id_len    u32       length of the embedder identity
    id        id_len    the embedder identity, UTF-8
    units     32 bytes  sha256 of the units (`units_digest`): uid, title and text, in order
    payload   n*d*4     the vectors, row-major float32, little-endian
    trailer   32 bytes  sha256 of every byte before it

`load` refuses a file whose magic, version, size or trailer is wrong, or that was made by
another embedder, for another number of units, or for other units; the message names which.
"""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pinq.types import EvidenceUnit

MAGIC = b"PINQDENS"
FORMAT_VERSION = 1
_FIXED = struct.Struct("<IQII")  # version, n, d, id_len (after the magic)
_HEADER = len(MAGIC) + _FIXED.size
_SHA = 32
_MAX_ID_BYTES = 1 << 16
_NORM_TOLERANCE = 1e-3
_BLOCK = 4096


class DenseIndexError(ValueError):
    """A dense index file that is not the one this collection and embedder need."""


def units_digest(units: Sequence[EvidenceUnit]) -> str:
    """sha256 over each unit's uid, title and text, in order: what a stored vector stands for."""
    h = hashlib.sha256()
    for u in units:
        h.update(f"{u.uid}\x00{u.title}\x00{u.text}\x1e".encode())
    return h.hexdigest()


class DenseIndex:
    """L2-normalised float32 vectors, one per unit, searched by exact cosine (module doc)."""

    def __init__(self, units: Sequence[EvidenceUnit], vectors: Any, embedder_id: str) -> None:
        self._units = tuple(units)
        a = np.asarray(vectors)
        if a.ndim != 2:
            raise ValueError(f"vectors must be a 2-D array, got shape {a.shape}")
        if a.shape[0] != len(self._units):
            raise ValueError(f"{a.shape[0]} vectors for {len(self._units)} units")
        if a.shape[1] < 1:
            raise ValueError("vectors must have a positive dimension")
        a = np.array(a, dtype="<f4", order="C", copy=True)
        if not np.all(np.isfinite(a)):
            raise ValueError("a vector is not finite")
        norms = np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64))
        if not np.all((norms == 0.0) | (np.abs(norms - 1.0) <= _NORM_TOLERANCE)):
            raise ValueError("vectors must be L2-normalised (or zero)")
        a.setflags(write=False)
        self._vectors = a
        self.embedder_id = str(embedder_id)
        self._uids = tuple(u.uid for u in self._units)

    @property
    def units(self) -> tuple[EvidenceUnit, ...]:
        return self._units

    @property
    def vectors(self) -> np.ndarray:
        """The stored vectors (read-only)."""
        return self._vectors

    @property
    def dim(self) -> int:
        return int(self._vectors.shape[1])

    def __len__(self) -> int:
        return len(self._units)

    def scores(self, query: Any) -> np.ndarray:
        """Every unit's cosine with `query`, float64, in unit order (module doc: determinism)."""
        q = np.asarray(query)
        if q.shape != (self.dim,):
            raise ValueError(f"query dimension {q.shape} where ({self.dim},) is due")
        q = q.astype(np.float64)
        if not np.all(np.isfinite(q)):
            raise ValueError("the query vector is not finite")
        n = len(self._units)
        out = np.empty(n, dtype=np.float64)
        for lo in range(0, n, _BLOCK):
            block = self._vectors[lo : lo + _BLOCK].astype(np.float64)
            block *= q
            out[lo : lo + _BLOCK] = block.sum(axis=1)
        return out

    def search_vector(self, query: Any, k: int) -> tuple[EvidenceUnit, ...]:
        """The top-k units by cosine > 0, ties by uid, scores rounded to 6 decimals."""
        s = self.scores(query)
        if k < 1:
            return ()
        hits = np.flatnonzero(s > 0.0)
        if k < hits.size:
            kth = np.partition(s[hits], hits.size - k)[hits.size - k]
            hits = hits[s[hits] >= kth]
        uids, units = self._uids, self._units
        ranked = sorted((-float(s[i]), uids[i], int(i)) for i in hits)
        return tuple(replace(units[i], score=round(-neg, 6)) for neg, _, i in ranked[:k])

    # ----------------------------------------------------------------- the file

    def to_bytes(self) -> bytes:
        ident = self.embedder_id.encode("utf-8")
        if len(ident) > _MAX_ID_BYTES:
            raise ValueError("the embedder identity is too long to store")
        n, d = self._vectors.shape
        body = b"".join(
            (
                MAGIC,
                _FIXED.pack(FORMAT_VERSION, n, d, len(ident)),
                ident,
                bytes.fromhex(units_digest(self._units)),
                self._vectors.astype("<f4", copy=False).tobytes(order="C"),
            )
        )
        return body + hashlib.sha256(body).digest()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the file atomically (a temp file in the same directory, then os.replace)."""
        path = Path(path)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.to_bytes())
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def from_bytes(
        cls, data: bytes, *, expect_units: Sequence[EvidenceUnit], expect_embedder_id: str
    ) -> DenseIndex:
        """The index `data` holds, if it was made for `expect_units` by `expect_embedder_id`."""
        if len(data) < _HEADER:
            raise DenseIndexError(
                f"truncated: {len(data)} bytes, shorter than the {_HEADER}-byte fixed header"
            )
        if data[: len(MAGIC)] != MAGIC:
            raise DenseIndexError("not a dense index file (bad magic)")
        version, n, d, id_len = _FIXED.unpack_from(data, len(MAGIC))
        if version != FORMAT_VERSION:
            raise DenseIndexError(
                f"format version {version}; this reader reads version {FORMAT_VERSION}"
            )
        if id_len > _MAX_ID_BYTES:
            raise DenseIndexError(f"embedder identity length {id_len} is implausible")
        start = _HEADER + id_len + _SHA
        want = start + n * d * 4 + _SHA
        if len(data) != want:
            raise DenseIndexError(
                f"size {len(data)} bytes where the header (n={n}, d={d}) implies {want}: "
                "truncated or padded"
            )
        if hashlib.sha256(data[:-_SHA]).digest() != data[-_SHA:]:
            raise DenseIndexError("the trailing sha256 does not match the contents: corrupt")
        try:
            ident = data[_HEADER : _HEADER + id_len].decode("utf-8")
        except UnicodeDecodeError:
            raise DenseIndexError("the embedder identity is not UTF-8") from None
        if ident != expect_embedder_id:
            raise DenseIndexError(
                f"made by embedder {ident!r}, but this collection uses {expect_embedder_id!r}"
            )
        units = tuple(expect_units)
        if n != len(units):
            raise DenseIndexError(f"the file holds {n} vectors but there are {len(units)} units")
        if data[_HEADER + id_len : start].hex() != units_digest(units):
            raise DenseIndexError("made for other units (the units sha256 differs)")
        vectors = np.frombuffer(data, dtype="<f4", count=n * d, offset=start).reshape(n, d)
        return cls(units, vectors, ident)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        expect_units: Sequence[EvidenceUnit],
        expect_embedder_id: str,
    ) -> DenseIndex:
        return cls.from_bytes(
            Path(path).read_bytes(),
            expect_units=expect_units,
            expect_embedder_id=expect_embedder_id,
        )
