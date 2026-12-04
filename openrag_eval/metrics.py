"""Deterministic retrieval metrics for binary relevance judgments."""

from __future__ import annotations

from collections.abc import Sequence
from math import log2


def _validate_ids(values: Sequence[str], name: str) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of strings")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain only non-empty strings")
    return list(values)


def retrieval_metrics(
    expected_ids: Sequence[str], retrieved_ids: Sequence[str], k: int = 5
) -> dict[str, float | int]:
    """Calculate top-K retrieval metrics using binary relevance judgments.

    Duplicate expected and retrieved IDs are collapsed. Precision@K divides by
    the number of unique results actually inspected (up to K). Average
    Precision@K is normalized by the number of unique expected relevant IDs.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")

    expected_values = _validate_ids(expected_ids, "expected_ids")
    retrieved_values = _validate_ids(retrieved_ids, "retrieved_ids")
    expected = set(expected_values)
    unique_retrieved = list(dict.fromkeys(retrieved_values))
    top_k = unique_retrieved[:k]
    relevant_ranks = [rank for rank, item in enumerate(top_k, start=1) if item in expected]
    relevant_count = len(relevant_ranks)

    precision = relevant_count / len(top_k) if top_k else 0.0
    recall = relevant_count / len(expected) if expected else 0.0
    reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0

    average_precision = (
        sum(
            sum(1 for rank in relevant_ranks if rank <= current_rank) / current_rank
            for current_rank in relevant_ranks
        ) / len(expected)
        if expected else 0.0
    )

    dcg = sum(1.0 / log2(rank + 1) for rank in relevant_ranks)
    ideal_count = min(len(expected), k)
    ideal_dcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_count + 1))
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
