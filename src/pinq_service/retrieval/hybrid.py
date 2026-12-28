"""Hybrid retrieval: BM25 and dense rankings of one collection, fused by reciprocal rank.

`HybridRetriever.search(query, k)` takes BM25's top `depth` units and the dense index's top
`depth` (cosine > 0) for the query, fuses the two uid rankings with `fusion.rrf` (equal
weights, `rrf_k`, ties by uid) and returns the first k units, each with its fused score rounded
to 6 decimals as BM25 rounds its own. It satisfies `pinq.protocols.Retriever` with the BM25
retriever's `corpus_id` and `corpus_hash`; a caller that needs the two rankings told apart
(the hosted source's identity string, a cache key) must add the mode and the embedder itself.

What it guarantees:
- The query is embedded on every search. An embedder that raises, or returns a vector that is
  not finite or not of the index's dimension, makes `search` raise (EmbeddingError for a bad
  vector, the embedder's own exception otherwise): a hybrid collection never silently answers
  with BM25 alone. The caller reports the failure as a source problem.
- When the dense side returns nothing (a zero query vector, or no cosine > 0), each BM25 hit at
  rank r scores 1/(rrf_k + r), strictly decreasing in r, so the result is BM25's top
  min(k, depth), in BM25's order.
- Both indexes must hold the same units in the same order, and the embedder must be the one
  that made the dense vectors (its identity equals the index's); both are checked when the
  retriever is built.

What it does not do: tune or weight the fusion, rerank, or return more than the union of the
two depth-limited lists (k beyond 2 x depth gets at most that union).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from pinq.types import EvidenceUnit
from pinq_service.retrieval.dense import DenseIndex
from pinq_service.retrieval.embedder import Embedder, EmbeddingError
from pinq_service.retrieval.fusion import rrf

DEFAULT_DEPTH = 100
DEFAULT_RRF_K = 60


def document_text(unit: EvidenceUnit) -> str:
    """What the dense side embeds for a unit: the text BM25 indexes, `title + " " + text`."""
    return f"{unit.title} {unit.text}"


class HybridRetriever:
    """Satisfies pinq.protocols.Retriever: corpus_id, corpus_hash, search() (module doc)."""

    def __init__(
        self,
        bm25: Any,
        dense: DenseIndex,
        embedder: Embedder,
        *,
        depth: int = DEFAULT_DEPTH,
        rrf_k: float = DEFAULT_RRF_K,
    ) -> None:
        if depth < 1:
            raise ValueError("depth must be positive")
        if rrf_k < 0:
            raise ValueError("rrf_k must be >= 0")
        if embedder.identity() != dense.embedder_id:
            raise ValueError(
                f"the embedder {embedder.identity()!r} did not make this dense index "
                f"({dense.embedder_id!r})"
            )
        lexical_units = tuple(getattr(bm25, "_units", ()))
        if tuple(u.uid for u in lexical_units) != tuple(u.uid for u in dense.units):
            raise ValueError("the BM25 and dense indexes do not hold the same units in one order")
        self._bm25 = bm25
        self._dense = dense
        self._embedder = embedder
        self._by_uid = {u.uid: u for u in dense.units}
        self.depth = depth
        self.rrf_k = rrf_k
        self.corpus_id = bm25.corpus_id
        self.corpus_hash = bm25.corpus_hash

    @property
    def bm25(self) -> Any:
        """The lexical retriever (its units are the dense index's, in one order)."""
        return self._bm25

    @property
    def dense(self) -> DenseIndex:
        return self._dense

    def _query_vector(self, query: str) -> np.ndarray:
        raw = self._embedder.embed_query(query)
        try:
            q = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError):
            raise EmbeddingError("the embedder returned no vector for the query") from None
        if q.shape != (self._dense.dim,):
            raise EmbeddingError(
                f"the query vector has shape {q.shape} where ({self._dense.dim},) is due"
            )
        if not np.all(np.isfinite(q)):
            raise EmbeddingError("the query vector is not finite")
        return q

    def rankings(self, query: str) -> tuple[list[str], list[str]]:
        """(BM25 uids, dense uids), each the top `depth` for `query`: what `search` fuses."""
        lexical = [u.uid for u in self._bm25.search(query, self.depth)]
        semantic = [u.uid for u in self._dense.search_vector(self._query_vector(query), self.depth)]
        return lexical, semantic

    def search(self, query: str, k: int) -> tuple[EvidenceUnit, ...]:
        """The top-k units of the fused ranking (module doc)."""
        if k < 1:
            return ()
        fused = rrf(self.rankings(query), k=self.rrf_k)
        by_uid = self._by_uid
        return tuple(replace(by_uid[uid], score=round(score, 6)) for uid, score in fused[:k])
