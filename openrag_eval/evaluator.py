"""Dataset-level RAG evaluation."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from ._version import __version__
from .metrics import retrieval_metrics

_TOKEN_RE = re.compile(r"[^\\W_]+", re.UNICODE)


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


def _validate_text_list(value: Any, field: str, index: int) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"record {index}: '{field}' must be a sequence of strings")
    if any(not isinstance(item, str) for item in value):
        raise TypeError(f"record {index}: '{field}' must contain only strings")
    return list(value)


def evaluate_records(records: Iterable[Mapping[str, Any]], k: int = 5) -> dict[str, Any]:
    """Evaluate records and return a JSON-serializable report.

    Each record requires a non-empty query and sequences of expected and
    retrieved context IDs. Optional answer/context text fields must be strings.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mapping objects")

    results: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index}: each record must be an object")
        for field in ("query", "expected_context_ids", "retrieved_context_ids"):
            if field not in record:
                raise ValueError(f"record {index}: missing required field '{field}'")

        query = record["query"]
        if not isinstance(query, str) or not query.strip():
            raise TypeError(f"record {index}: 'query' must be a non-empty string")

        expected_ids = _validate_text_list(record["expected_context_ids"], "expected_context_ids", index)
        retrieved_ids = _validate_text_list(
            record["retrieved_context_ids"], "retrieved_context_ids", index
        )
        answer = record.get("answer", "")
        if not isinstance(answer, str):
            raise TypeError(f"record {index}: 'answer' must be a string")
        contexts = _validate_text_list(record.get("context_texts", []), "context_texts", index)

        retrieval = retrieval_metrics(expected_ids, retrieved_ids, k=k)
        diagnostics = _lexical_diagnostics(answer, query, contexts)
        results.append({
            "index": index,
            "query": query,
            "retrieval": retrieval,
            "answer_diagnostics": diagnostics,
        })

    metric_keys = (
        "precision_at_k", "recall_at_k", "hit_rate_at_k", "reciprocal_rank",
        "average_precision_at_k", "context_precision_at_k", "context_recall_at_k",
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
        "version": __version__,
        "summary": summary,
        "results": results,
        "metric_notes": {
            "lexical_faithfulness": "Token overlap only; not semantic entailment.",
            "lexical_query_relevance": "Token overlap only; not semantic relevance.",
            "precision_at_k": "Relevant unique results in the returned top-K list divided by K; missing results count as non-relevant.",
            "average_precision_at_k": "Mean precision at each relevant rank, divided by all expected relevant items.",
            "context_precision_at_k": "This package's explicit alias for average_precision_at_k; not a claim of exact parity with other libraries.",
            "context_recall_at_k": "Alias for recall_at_k; fraction of expected relevant contexts retrieved in top K.",
            "ndcg_at_k": "Normalized discounted cumulative gain with binary relevance; ideal ranking has score 1.",
        },
    }
