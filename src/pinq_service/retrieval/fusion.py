"""Reciprocal-rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009) of uid rankings.

A uid's fused score is the sum, over the rankings that hold it, of `1 / (k + rank)`, ranks
counted from 1; every ranking has the same weight. The sum is `math.fsum`, which is correctly
rounded, so the score does not depend on the order the rankings are given in and two uids with
the same multiset of ranks tie exactly. Ties are broken by uid ascending.

Pure: no state, no clock, no randomness; the inputs are read once and never modified.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def rrf(rankings: Iterable[Iterable[str]], k: float = 60) -> list[tuple[str, float]]:
    """`(uid, fused score)` for every uid of `rankings`, by score descending then uid ascending.

    Raises ValueError for a negative `k` or a uid that occurs twice in one ranking (a ranking
    is a list of distinct units; a repeat would count one unit twice).
    """
    if k < 0:
        raise ValueError(f"rrf needs k >= 0, got {k}")
    parts: dict[str, list[float]] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, uid in enumerate(ranking, start=1):
            if uid in seen:
                raise ValueError(f"uid {uid!r} occurs twice in one ranking")
            seen.add(uid)
            parts.setdefault(uid, []).append(1.0 / (k + rank))
    fused = [(uid, math.fsum(terms)) for uid, terms in parts.items()]
    fused.sort(key=lambda p: (-p[1], p[0]))
    return fused
