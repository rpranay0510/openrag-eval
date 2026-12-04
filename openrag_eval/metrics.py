"""Deterministic retrieval metrics for binary relevance judgments."""

from __future__ import annotations

from collections.abc import Sequence
from math import log2


def retrieval_metrics(
    expected_ids: Sequence[str], retrieved_ids: Sequence[str], k: int = 5
) -> dict[str, float | int]:
    """Calculate standard top-K retrieval metrics using binary relevance.

    Duplicate retrieved IDs are ignored after their first occurrence. Precision@K
    uses the number of unique results inspected as its denominator. Average
    Precision@K (also exposed as context_precision_at_k) averages precision at
    each relevant rank, divided by the total number of relevant expected items.
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    expected = set(expected_ids)
    unique_retrieved = list(dict.fromkeys(retrieved_ids))
    top_k = unique_retrieved[:k]
    relevant_ranks = [rank for rank, item in enumerate(top_k, start=1) if item in expected]
    relevant_count = len(relevant_ranks)
    precision = relevant_count / len(top_k) if top_k else 0.0
    recall = relevant_count / len(expected) if expected else 0.0
    reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0

    precision_sum = sum(
        sum(1 for rank in relevant_ranks if rank <= current_rank) / current_rank
        for current_rank in relevant_ranks
    )
    average_precision = precision_sum / len(expected) if expected else 0.0

    dcg = sum(1.0 / log2(rank + 1) for rank in relevant_ranks)
    ideal_relevant_count = min(len(expected), k)
    ideal_dcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_relevant_count + 1))
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "k": k,
        "expected_count": len(expected),
        "retrieved_count": len(unique_retrieved),
        "relevant_count": relevant_count,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "hit_rate_at_k": float(bool(relevant_ranks)),
        "reciprocal_rank": reciprocal_rank,
        "average_precision_at_k": average_precision,
        "context_precision_at_k": average_precision,
        "context_recall_at_k": recall,
        "ndcg_at_k": ndcg,
    }
