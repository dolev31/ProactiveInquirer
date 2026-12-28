"""Reciprocal-rank fusion (pinq_service.retrieval.fusion.rrf), pinned against hand-computed sums."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pinq_service.retrieval.fusion import rrf


def test_rrf_equals_the_hand_computed_example() -> None:
    # BM25 ranks a, b, c; dense ranks c, a, d. With k = 60 and ranks counted from 1:
    #   a: 1/61 + 1/62,  c: 1/63 + 1/61,  b: 1/62,  d: 1/63
    got = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert [uid for uid, _ in got] == ["a", "c", "b", "d"]
    exact = {
        "a": Fraction(1, 61) + Fraction(1, 62),
        "c": Fraction(1, 61) + Fraction(1, 63),
        "b": Fraction(1, 62),
        "d": Fraction(1, 63),
    }
    for uid, score in got:
        assert score == pytest.approx(float(exact[uid]), rel=1e-15, abs=0)
    # the literal values, so a changed constant (k, or ranks from 0) cannot hide
    assert dict(got)["a"] == pytest.approx(0.0325224748810153, rel=1e-14)
    assert dict(got)["d"] == pytest.approx(0.015873015873015872, rel=1e-14)


def test_k_is_the_rank_offset() -> None:
    assert rrf([["x"]], k=0) == [("x", 1.0)]
    assert rrf([["x", "y"]], k=1) == [("x", 0.5), ("y", 1 / 3)]


def test_ties_are_broken_by_uid_ascending() -> None:
    # a and b each hold ranks {1, 2}: equal fused scores, so uid order decides
    assert [u for u, _ in rrf([["b", "a"], ["a", "b"]])] == ["a", "b"]
    assert [u for u, _ in rrf([["a", "b"], ["b", "a"]])] == ["a", "b"]
    # equal weights: rank 1 in one list ties with rank 1 in the other
    got = rrf([["z"], ["y"]])
    assert got == [("y", 1 / 61), ("z", 1 / 61)]


def test_the_order_of_the_rankings_never_changes_the_result() -> None:
    lists = [["a", "b", "c", "d"], ["d", "c", "e"], ["b", "e", "a"]]
    first = rrf(lists)
    for perm in itertools.permutations(lists):
        assert rrf(list(perm)) == first  # == on floats: exact, not approximate


@given(
    st.lists(
        st.lists(st.sampled_from("abcdefghij"), unique=True, max_size=10), min_size=1, max_size=4
    ),
    st.randoms(use_true_random=False),
)
def test_fused_scores_are_exact_and_order_free(lists: list[list[str]], rnd) -> None:
    got = rrf(lists, k=60)
    shuffled = list(lists)
    rnd.shuffle(shuffled)
    assert rrf(shuffled, k=60) == got
    want: dict[str, float] = {}
    for uid in {u for r in lists for u in r}:
        want[uid] = math.fsum(1.0 / (60 + r.index(uid) + 1) for r in lists if uid in r)
    assert dict(got) == want
    assert got == sorted(got, key=lambda p: (-p[1], p[0]))


def test_empty_inputs_fuse_to_nothing() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_a_uid_twice_in_one_ranking_is_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        rrf([["a", "b", "a"]])


def test_a_negative_k_is_refused() -> None:
    with pytest.raises(ValueError, match="k"):
        rrf([["a"]], k=-1)


def test_inputs_are_not_mutated_and_any_iterable_is_read() -> None:
    lists = [["a", "b"], ("b", "c")]
    snapshot = [list(r) for r in lists]
    assert rrf(iter(lists)) == rrf(lists)
    assert [list(r) for r in lists] == snapshot
