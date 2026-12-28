"""BM25 for hosted collections: the measuring instrument's ranking, computed from postings.

`pinq_adapters.retrieval.bm25.BM25Retriever` is the reference. It scores every unit for every
query token, a full scan in pure Python that holds the GIL. Over a 260,923-unit collection one
search took 1.4 s on a laptop and 4.5 s on a server, so one process served about one large
search per second however many threads asked.

`BM25PostingsRetriever` returns the reference's results exactly: the same units, in the same
order, with bit-identical scores.
- **Same inputs.** Tokens, K1, B and the idf variant are imported from the reference, never
  copied. The indexed text is the reference's `f"{title} {text}"`.
- **Same scores.** idf is fixed per collection, so each (term, unit) contribution
  `idf * f * (K1 + 1.0) / (f + K1 * (1.0 - B + B * len / avgdl))` is computed once, at build
  time, by the reference's expression in the reference's operation order. A search adds these
  contributions token by token in query order, so a repeated token counts twice. Every unit's
  score is therefore the same float sum, in the same order, as the reference's.
- **Same ranking.** The reference keeps units scoring > 0, sorts them by
  (-score, uid, position) and takes the first k. Every unit it can return scores at least the
  k-th largest positive score, so sorting only those candidates by the same key gives the same
  first k.

A search costs one vectorised add per query token over the units that hold that token, plus
a sort of about k candidates.
"""

from __future__ import annotations

import math
from array import array
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from pinq.types import EvidenceUnit
from pinq_adapters.retrieval.bm25 import K1, B, tokenize


class BM25PostingsRetriever:
    """Satisfies pinq.protocols.Retriever: corpus_id, corpus_hash, search()."""

    def __init__(self, units: Sequence[EvidenceUnit], *, corpus_id: str, corpus_hash: str) -> None:
        self._units = tuple(units)
        self.corpus_id = corpus_id
        self.corpus_hash = corpus_hash
        n = len(self._units)
        # Postings in unit order: each unit's distinct terms (as term ids) and their counts. The
        # token lists and per-unit counters are dropped as soon as they are read.
        vocab: dict[str, int] = {}
        tid = array("q")  # term id per posting
        tf = array("q")  # term count per posting
        width = array("q")  # distinct terms per unit
        lens: list[int] = []
        for u in self._units:
            tokens = tokenize(f"{u.title} {u.text}")
            c = Counter(tokens)
            tid.extend([vocab.setdefault(t, len(vocab)) for t in c])
            tf.extend(c.values())
            width.append(len(c))
            lens.append(len(tokens))
        avgdl = (sum(lens) / n) if n else 0.0
        self._vocab: dict[str, int] = {}
        self._ids = np.empty(0, dtype=np.int64)
        self._vals = np.empty(0, dtype=np.float64)
        self._bounds = np.zeros(1, dtype=np.int64)
        if not avgdl:  # the reference scores nothing when no unit has a token
            return
        t = np.frombuffer(tid, dtype=np.int64)
        f = np.frombuffer(tf, dtype=np.int64).astype(np.float64)  # counts are exact in float64
        doc = np.repeat(np.arange(n, dtype=np.int64), np.frombuffer(width, dtype=np.int64))
        del tid, tf, width
        df = np.bincount(t, minlength=len(vocab))
        # idf by math.log, as the reference: numpy's log may round differently.
        idf = np.array([math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for d in df.tolist()])
        # The reference's expressions, operation by operation (IEEE float64, element-wise):
        # denom = f + K1 * (1.0 - B + B * len / avgdl); contribution = idf * f * (K1 + 1.0) / denom
        norm = K1 * ((1.0 - B) + B * np.asarray(lens, dtype=np.float64) / avgdl)
        vals = idf[t] * f * (K1 + 1.0) / (f + norm[doc])
        del f, norm
        # Grouped by term. The order within a term is free: a unit holds a term once, so the
        # search's scatter-add updates each unit once per token whatever the order.
        order = np.argsort(t)
        self._ids = doc[order]
        self._vals = vals[order]
        del doc, vals, order
        self._bounds = np.concatenate(([0], np.cumsum(df)))
        self._vocab = vocab

    def scores(self, query: str) -> np.ndarray:
        """Every unit's score, unrounded: the reference's `BM25Index.scores`, bit for bit."""
        scores = np.zeros(len(self._units), dtype=np.float64)
        for term in tokenize(query):
            j = self._vocab.get(term)
            if j is not None:
                lo, hi = self._bounds[j], self._bounds[j + 1]
                # a unit appears once per term: an element-wise add
                scores[self._ids[lo:hi]] += self._vals[lo:hi]
        return scores

    def search(self, query: str, k: int) -> tuple[EvidenceUnit, ...]:
        """Top-k by score, ties broken by uid: the reference's `search`, see the module doc."""
        scores = self.scores(query)
        hits = np.flatnonzero(scores > 0.0)
        if 0 < k < hits.size:
            kth = np.partition(scores[hits], hits.size - k)[hits.size - k]
            hits = hits[scores[hits] >= kth]
        units = self._units
        ranked = sorted((-float(scores[i]), units[i].uid, int(i)) for i in hits)
        return tuple(replace(units[i], score=round(-neg, 6)) for neg, _, i in ranked[:k])
