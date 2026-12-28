"""HybridRetriever (pinq_service.retrieval.hybrid): BM25 and dense fused by RRF, a Retriever that
equals a hand-built fusion, reduces to BM25 when the dense side is blind, and raises, never
degrades, when the embedder fails."""

from __future__ import annotations

import threading
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pinq.protocols import Retriever
from pinq.types import EvidenceUnit
from pinq_service.bm25 import BM25PostingsRetriever
from pinq_service.retrieval.dense import DenseIndex
from pinq_service.retrieval.embedder import EmbeddingError, HashingEmbedder, canonical_identity
from pinq_service.retrieval.hybrid import HybridRetriever

CORPUS = "t/h"  # its uids order C < B and A < B: the ties below depend on it (asserted)
HAND = {
    "A": "alpha beta gamma delta epsilon zeta eta theta iota kappa alpha",
    "B": "beta beta beta lambda",
    "C": "alpha beta",
    "D": "alpha mu nu xi omicron pi rho sigma tau upsilon",
    "E": "omega psi chi phi",
}


def units_of(texts: dict[str, str] | list[tuple[str, str]]) -> list[EvidenceUnit]:
    items = list(texts.items()) if isinstance(texts, dict) else list(texts)
    return [
        EvidenceUnit.make(corpus_id=CORPUS, doc_id=d, span="0:1", title="", text=x)
        for d, x in items
    ]


def build(
    units: list[EvidenceUnit], embedder: Any, **kw: Any
) -> tuple[HybridRetriever, BM25PostingsRetriever, DenseIndex]:
    bm25 = BM25PostingsRetriever(units, corpus_id=CORPUS, corpus_hash="h")
    vectors = embedder.embed_documents([f"{u.title} {u.text}" for u in units])
    dense = DenseIndex(units, vectors, embedder.identity())
    return HybridRetriever(bm25, dense, embedder, **kw), bm25, dense


def labels(found: Any) -> list[str]:
    return [u.doc_id for u in found]


EMB = HashingEmbedder(dim=4096, seed="hand")


def test_hybrid_equals_the_hand_built_fusion() -> None:
    hybrid, bm25, dense = build(units_of(HAND), EMB)
    uid = {u.doc_id: u.uid for u in dense.units}
    q = "beta alpha lambda"
    # the two rankings being fused, as each component gives them (E shares no token: absent)
    assert labels(bm25.search(q, 100)) == ["B", "C", "A", "D"]
    assert labels(dense.search_vector(EMB.embed_query(q), 100)) == ["C", "B", "A", "D"]
    # RRF, k = 60: B = 1/61 + 1/62 = C, a tie broken by uid; A = 2/63; D = 2/64
    assert uid["C"] < uid["B"]
    want = [
        ("C", Fraction(1, 61) + Fraction(1, 62)),
        ("B", Fraction(1, 62) + Fraction(1, 61)),
        ("A", Fraction(2, 63)),
        ("D", Fraction(2, 64)),
    ]
    got = hybrid.search(q, 10)
    assert labels(got) == [d for d, _ in want]
    assert [u.score for u in got] == [round(float(f), 6) for _, f in want]
    # BM25 alone put B first: the fusion moved it
    assert labels(got) != labels(bm25.search(q, 10))


def test_a_tie_from_mirrored_ranks_is_broken_by_uid() -> None:
    hybrid, bm25, dense = build(units_of(HAND), EMB)
    uid = {u.doc_id: u.uid for u in dense.units}
    q = "alpha beta"
    assert labels(bm25.search(q, 100)) == ["C", "A", "B", "D"]
    assert labels(dense.search_vector(EMB.embed_query(q), 100)) == ["C", "B", "A", "D"]
    assert uid["A"] < uid["B"]  # A = 1/62 + 1/63 = B
    assert labels(hybrid.search(q, 10)) == ["C", "A", "B", "D"]


def test_depth_bounds_what_each_component_contributes() -> None:
    q = "beta alpha lambda"
    hybrid, _, _ = build(units_of(HAND), EMB, depth=3)
    assert labels(hybrid.search(q, 10)) == ["C", "B", "A"]  # D is 4th in both: cut
    hybrid1, _, dense = build(units_of(HAND), EMB, depth=1)
    # BM25 contributes B only, dense C only: 1/61 each, a tie, uid order
    uid = {u.doc_id: u.uid for u in dense.units}
    assert labels(hybrid1.search(q, 10)) == sorted(["B", "C"], key=lambda d: uid[d])


def test_k_cuts_the_fused_ranking() -> None:
    hybrid, _, _ = build(units_of(HAND), EMB)
    assert labels(hybrid.search("beta alpha lambda", 2)) == ["C", "B"]
    assert hybrid.search("beta alpha lambda", 0) == ()
    assert hybrid.search("nothing matches this", 5) == ()


def test_the_results_are_the_collections_units() -> None:
    units = units_of(HAND)
    hybrid, _, _ = build(units, EMB)
    by_uid = {u.uid: u for u in units}
    for u in hybrid.search("alpha beta lambda", 10):
        o = by_uid[u.uid]
        assert (u.corpus_id, u.doc_id, u.span, u.title, u.text) == (
            o.corpus_id,
            o.doc_id,
            o.span,
            o.title,
            o.text,
        )


def test_it_is_a_retriever_with_bm25s_corpus_identity() -> None:
    hybrid, bm25, _ = build(units_of(HAND), EMB)
    assert isinstance(hybrid, Retriever)
    assert (hybrid.corpus_id, hybrid.corpus_hash) == (bm25.corpus_id, bm25.corpus_hash)


# --------------------------------------------------------------------------- a blind dense side


class ZeroEmbedder:
    """Every text maps to the zero vector: the dense side can rank nothing."""

    dim = 8

    def identity(self) -> str:
        return canonical_identity({"backend": "zero", "dim": self.dim})

    def embed_documents(self, texts: Any) -> np.ndarray:
        return np.zeros((len(texts), self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float32)


VOCAB = ["alpha", "beta", "gamma", "delta", "lambda", "mu", "omega", "x1999", "the"]
POOL = [
    " ".join(t)
    for t in [
        ["alpha", "beta"],
        ["alpha", "beta"],  # a duplicate text: a BM25 tie broken by uid
        ["beta", "beta", "lambda", "the"],
        ["gamma", "delta", "the", "the"],
        ["mu", "x1999"],
        ["omega"],
        ["alpha", "gamma", "mu", "the", "lambda", "delta"],
        ["beta"],
    ]
]
ZERO_UNITS = units_of([(f"z{i}", t) for i, t in enumerate(POOL)])


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.sampled_from(VOCAB), min_size=0, max_size=5).map(" ".join),
    st.integers(min_value=1, max_value=12),
    st.sampled_from([1, 3, 100]),
)
def test_a_blind_dense_side_leaves_exactly_bm25s_ranking(query: str, k: int, depth: int) -> None:
    """With the zero embedder, dense returns nothing, so each BM25 hit at rank r gets the fused
    score 1/(60 + r), strictly decreasing in r: for every query and every k >= 1, the hybrid's
    uids are BM25's top min(k, depth), in BM25's order."""
    hybrid, bm25, _ = build(ZERO_UNITS, ZeroEmbedder(), depth=depth)
    got = hybrid.search(query, k)
    assert [u.uid for u in got] == [u.uid for u in bm25.search(query, min(k, depth))]


# --------------------------------------------------------------------------- failures


class FailingEmbedder(HashingEmbedder):
    def __init__(self, result: Any = None, exc: BaseException | None = None) -> None:
        super().__init__(dim=64)
        self.result, self.exc = result, exc
        self.armed = False

    def embed_query(self, text: str) -> np.ndarray:
        if not self.armed:
            return super().embed_query(text)
        if self.exc is not None:
            raise self.exc
        return self.result


def test_an_embedder_failure_raises_and_never_falls_back_to_bm25() -> None:
    e = FailingEmbedder(exc=RuntimeError("provider down"))
    hybrid, bm25, _ = build(units_of(HAND), e)
    assert hybrid.search("alpha beta", 5)  # works while the embedder does
    e.armed = True
    assert bm25.search("alpha beta", 5)  # BM25 alone would have answered
    with pytest.raises(RuntimeError, match="provider down"):
        hybrid.search("alpha beta", 5)


@pytest.mark.parametrize(
    "bad",
    [np.full(64, np.nan, dtype=np.float32), np.ones(3, dtype=np.float32), None, "vector"],
)
def test_a_malformed_query_vector_raises(bad: Any) -> None:
    e = FailingEmbedder(result=bad)
    hybrid, _, _ = build(units_of(HAND), e)
    e.armed = True
    with pytest.raises(EmbeddingError):
        hybrid.search("alpha beta", 5)


def test_an_embedder_other_than_the_one_that_made_the_vectors_is_refused() -> None:
    units = units_of(HAND)
    _, bm25, dense = build(units, EMB)
    with pytest.raises(ValueError, match="embedder"):
        HybridRetriever(bm25, dense, HashingEmbedder(dim=4096, seed="other"))


def test_indexes_over_different_units_are_refused() -> None:
    units = units_of(HAND)
    bm25 = BM25PostingsRetriever(units, corpus_id=CORPUS, corpus_hash="h")
    other = units[:-1]
    dense = DenseIndex(other, EMB.embed_documents([u.text for u in other]), EMB.identity())
    with pytest.raises(ValueError, match="units"):
        HybridRetriever(bm25, dense, EMB)
    swapped = [units[1], units[0], *units[2:]]
    dense2 = DenseIndex(swapped, EMB.embed_documents([u.text for u in swapped]), EMB.identity())
    with pytest.raises(ValueError, match="units"):
        HybridRetriever(bm25, dense2, EMB)


@pytest.mark.parametrize("kw", [{"depth": 0}, {"rrf_k": -1}])
def test_nonsense_settings_are_refused(kw: dict) -> None:
    with pytest.raises(ValueError):
        build(units_of(HAND), EMB, **kw)


# --------------------------------------------------------------------------- determinism


def test_same_inputs_same_results_in_any_thread() -> None:
    texts = [
        (f"d{i}", " ".join(VOCAB[j % len(VOCAB)] for j in range(i, i + 1 + i % 5)))
        for i in range(60)
    ]
    units = units_of(texts)
    h1, _, _ = build(units, EMB)
    h2, _, _ = build(units, HashingEmbedder(dim=4096, seed="hand"))
    queries = [" ".join(VOCAB[i : i + 1 + i % 3]) for i in range(len(VOCAB))] * 3
    serial = [[(u.uid, u.score) for u in h1.search(q, 10)] for q in queries]
    assert serial == [[(u.uid, u.score) for u in h2.search(q, 10)] for q in queries]
    out: list[list[list[tuple[str, float]]]] = []
    lock = threading.Lock()

    def work() -> None:
        mine = [[(u.uid, u.score) for u in h1.search(q, 10)] for q in queries]
        with lock:
            out.append(mine)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 8 and all(r == serial for r in out)
