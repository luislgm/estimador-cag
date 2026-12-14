"""Reciprocal Rank Fusion (RRF): merge several rankings into one.

Each ranking contributes 1 / (k + rank) for every item it contains (rank starts at 1), and an
item's fused score is the sum over the rankings. Only positions are used, never the raw
scores: a cosine distance and a ts_rank_cd value live on different scales and cannot be added,
but "3rd in one list, 1st in the other" can.

k smooths the curve. With a small k the top positions dominate; with k = 60 (the value of the
original paper, Cormack et al. 2009, and the default here) being 1st or 5th matters less than
appearing in both lists, which is what hybrid search wants: a chunk found by both the vector
and the keyword branch should rise above one found by only one of them.
"""

from collections.abc import Hashable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)  # Python 3.11 is supported: no PEP 695 generics


def reciprocal_rank_fusion(rankings: Sequence[Sequence[T]], k: int = 60) -> list[tuple[T, float]]:
    """Fused (item, score) pairs, best first.

    Ties keep the order in which items were first seen (first ranking first), so the result
    is deterministic. Duplicates inside one ranking count only at their best position.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[T, float] = {}
    for ranking in rankings:
        seen: set[T] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # sorted() is stable: equal scores keep the first-seen (dict insertion) order
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
