import pytest

from openrag_eval.metrics import retrieval_metrics


def test_retrieval_metrics_expected_values():
    result = retrieval_metrics(["a", "b"], ["x", "a", "b"], k=2)
    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 0.5
    assert result["hit_rate_at_k"] == 1.0
    assert result["reciprocal_rank"] == 0.5


def test_duplicates_do_not_inflate_hits():
    result = retrieval_metrics(["a"], ["a", "a", "x"], k=3)
    assert result["relevant_count"] == 1
    assert result["retrieved_count"] == 2


def test_empty_retrieval():
    result = retrieval_metrics(["a"], [], k=3)
    assert result["precision_at_k"] == 0
    assert result["recall_at_k"] == 0
    assert result["hit_rate_at_k"] == 0


def test_empty_expected_set():
    result = retrieval_metrics([], ["a"], k=2)
    assert result["recall_at_k"] == 0


def test_invalid_k():
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], ["a"], k=0)
