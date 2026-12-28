"""The hosted collections' BM25 (pinq_service.bm25) returns exactly what the measuring instrument's
BM25Retriever returns: the same units, in the same order, with bit-identical scores. Only the cost
of a search differs (postings instead of a full scan)."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pinq.types import EvidenceUnit
from pinq_adapters.retrieval.bm25 import BM25Index, BM25Retriever, tokenize
from pinq_service.bm25 import BM25PostingsRetriever

CORPUS = "test/bm25"


def units_of(texts: list[tuple[str, str]], corpus: str = CORPUS) -> list[EvidenceUnit]:
    return [
        EvidenceUnit.make(corpus_id=corpus, doc_id=f"d{i}", span="0:1", title=t, text=x)
        for i, (t, x) in enumerate(texts)
    ]


def both(units: list[EvidenceUnit]) -> tuple[BM25Retriever, BM25PostingsRetriever]:
    return (
        BM25Retriever(units, corpus_id=CORPUS, corpus_hash="h"),
        BM25PostingsRetriever(units, corpus_id=CORPUS, corpus_hash="h"),
    )


def same(ref: BM25Retriever, new: BM25PostingsRetriever, query: str, k: int) -> None:
    want, got = ref.search(query, k), new.search(query, k)
    assert got == want  # whole units: uid, title, text, and the score
    # == on floats is the point: bit-identical, never approximately equal
    assert [u.score for u in got] == [u.score for u in want]


def same_scores(units: list[EvidenceUnit], new: BM25PostingsRetriever, queries: list[str]) -> None:
    """The unrounded per-unit scores equal the reference index's, bit for bit (search() rounds
    to 6 decimals, which would hide a reordered float operation)."""
    index = BM25Index([tokenize(f"{u.title} {u.text}") for u in units])
    for q in queries:
        assert new.scores(q).tolist() == index.scores(q)


HAND = [
    ("Paris", "Paris is the capital of France."),
    ("Berlin", "Berlin is the capital of Germany."),
    ("Rome", "Rome is the capital of Italy."),
    ("Paris", "Paris is the capital of France."),  # an exact duplicate: a tie broken by uid
    ("", "the the the the of of"),
    ("Empty", ""),
    ("", ""),
    ("1999", "In 1999 the Euro was introduced; 2002 notes followed."),
]


@pytest.mark.parametrize(
    "query",
    [
        "capital of France",
        "paris paris",  # a repeated query token counts twice
        "PARIS, capital!",
        "the",
        "the of",
        "unknownword",
        "unknownword paris",
        "",
        "   ",
        "1999 euro",
        "empty",
    ],
)
@pytest.mark.parametrize("k", [1, 2, 3, 5, 50])
def test_matches_the_reference_on_hand_cases(query: str, k: int) -> None:
    same(*both(units_of(HAND)), query, k)


@pytest.mark.parametrize("k", [0, -1, -3])
def test_a_nonpositive_k_slices_like_the_reference(k: int) -> None:
    same(*both(units_of(HAND)), "capital of france paris", k)


def test_an_empty_collection_returns_nothing() -> None:
    same(*both([]), "anything", 5)


def test_a_collection_of_empty_units_returns_nothing() -> None:
    same(*both(units_of([("", ""), ("", "")])), "anything", 5)


def test_it_carries_the_corpus_identity() -> None:
    r = BM25PostingsRetriever(units_of(HAND), corpus_id="c", corpus_hash="sha")
    assert (r.corpus_id, r.corpus_hash) == ("c", "sha")


WORDS = st.sampled_from("alpha beta gamma delta eps the of a 1999 x".split())


@settings(max_examples=300, deadline=None)
@given(
    docs=st.lists(
        st.tuples(
            st.lists(WORDS, max_size=3).map(" ".join), st.lists(WORDS, max_size=12).map(" ".join)
        ),
        max_size=25,
    ),
    query=st.lists(st.one_of(WORDS, st.just("zzz")), max_size=6).map(" ".join),
    k=st.integers(min_value=-2, max_value=30),
)
def test_matches_the_reference_on_any_small_collection(
    docs: list[tuple[str, str]], query: str, k: int
) -> None:
    # A ten-word vocabulary forces many equal scores, so the tie-break is exercised hard.
    units = units_of(docs)
    ref, new = both(units)
    same(ref, new, query, k)
    same_scores(units, new, [query])


def test_matches_the_reference_on_a_large_zipfian_collection() -> None:
    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(3000)] + ["the", "of", "and", "in", "a"]
    weights = [1.0 / (i + 1) for i in range(len(vocab))]
    docs = [
        (
            " ".join(rng.choices(vocab, weights, k=rng.randint(0, 4))),
            " ".join(rng.choices(vocab, weights, k=rng.randint(0, 120))),
        )
        for _ in range(3000)
    ]
    units = units_of(docs)
    ref, new = both(units)
    queries = [" ".join(rng.choices(vocab, weights, k=rng.randint(1, 15))) for _ in range(150)]
    for q in queries:
        same(ref, new, q, rng.choice([1, 3, 5, 10, 40]))
    same_scores(units, new, queries)


def test_unrounded_scores_match_the_reference_on_hand_cases() -> None:
    units = units_of(HAND)
    new = BM25PostingsRetriever(units, corpus_id=CORPUS, corpus_hash="h")
    same_scores(units, new, ["capital of France", "paris paris", "the of", "", "zzz", "1999 euro"])
