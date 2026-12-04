"""Deterministic retrieval metrics."""

from __future__ import annotations

from collections.abc import Sequence


def retrieval_metrics(
    expected_ids: Sequence[str], retrieved_ids: Sequence[str], k: int = 5
) -> dict[str, float | int]:
    """Calculate Precision@K, Recall@K, Hit Rate@K and reciprocal rank.

    Duplicate retrieved IDs are ignored after their first occurrence. Precision is
    normalized by the number of inspected results (up to K), avoiding a penalty
    when fewer than K results were returned.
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

    return {
        "k": k,
        "expected_count": len(expected),
        "retrieved_count": len(unique_retrieved),
        "relevant_count": relevant_count,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "hit_rate_at_k": float(bool(relevant_ranks)),
        "reciprocal_rank": reciprocal_rank,
    }
