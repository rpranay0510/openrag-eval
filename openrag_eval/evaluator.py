"""Dataset-level RAG evaluation."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from statistics import mean
from typing import Any

from .metrics import retrieval_metrics

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _lexical_diagnostics(answer: str, query: str, contexts: list[str]) -> dict[str, float | None]:
    """Return explainable token-overlap heuristics, not semantic judgments."""
    answer_tokens = _tokens(answer)
    query_tokens = _tokens(query)
    context_tokens = set().union(*(_tokens(item) for item in contexts)) if contexts else set()

    faithfulness = (
        len(answer_tokens & context_tokens) / len(answer_tokens) if answer_tokens else None
    )
    relevance = (
        len(query_tokens & answer_tokens) / len(query_tokens) if query_tokens else None
    )
    return {
        "lexical_faithfulness": faithfulness,
        "lexical_query_relevance": relevance,
    }


def evaluate_records(records: Iterable[Mapping[str, Any]], k: int = 5) -> dict[str, Any]:
    """Evaluate records and return a JSON-serializable report."""
    if k < 1:
        raise ValueError("k must be at least 1")

    results: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        for field in ("query", "expected_context_ids", "retrieved_context_ids"):
            if field not in record:
                raise ValueError(f"record {index}: missing required field '{field}'")

        retrieval = retrieval_metrics(
            record["expected_context_ids"], record["retrieved_context_ids"], k=k
        )
        answer = str(record.get("answer", ""))
        contexts = [str(item) for item in record.get("context_texts", [])]
        diagnostics = _lexical_diagnostics(answer, str(record["query"]), contexts)
        results.append({
            "index": index,
            "query": str(record["query"]),
            "retrieval": retrieval,
            "answer_diagnostics": diagnostics,
        })

    metric_keys = (
        "precision_at_k",
        "recall_at_k",
        "hit_rate_at_k",
        "reciprocal_rank",
        "average_precision_at_k",
        "context_precision_at_k",
        "context_recall_at_k",
        "ndcg_at_k",
    )
    summary: dict[str, Any] = {"record_count": len(results), "k": k}
    for key in metric_keys:
        values = [item["retrieval"][key] for item in results]
        summary[f"mean_{key}"] = mean(values) if values else 0.0

    for key in ("lexical_faithfulness", "lexical_query_relevance"):
        values = [
            item["answer_diagnostics"][key]
            for item in results
            if item["answer_diagnostics"][key] is not None
        ]
        summary[f"mean_{key}"] = mean(values) if values else None

    return {
        "tool": "OpenRAG-Eval",
        "version": "0.1.0",
        "summary": summary,
        "results": results,
        "metric_notes": {
            "lexical_faithfulness": "Token overlap only; not semantic entailment.",
            "lexical_query_relevance": "Token overlap only; not semantic relevance.",
            "precision_at_k": "Relevant unique results divided by unique results inspected, up to K.",
            "average_precision_at_k": "Mean precision at each relevant rank, divided by all expected relevant items.",
            "context_precision_at_k": "Alias for average_precision_at_k; ranking-sensitive binary relevance measure.",
            "context_recall_at_k": "Alias for recall_at_k; fraction of expected relevant contexts retrieved in top K.",
            "ndcg_at_k": "Normalized discounted cumulative gain with binary relevance; ideal ranking has score 1.",
        },
    }
