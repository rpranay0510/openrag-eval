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
    assert result["ndcg_at_k"] == 0


def test_empty_expected_set():
    result = retrieval_metrics([], ["a"], k=2)
    assert result["recall_at_k"] == 0
    assert result["average_precision_at_k"] == 0
    assert result["ndcg_at_k"] == 0


def test_ndcg_rewards_relevant_items_at_top():
    ideal = retrieval_metrics(["a", "b"], ["a", "b", "x"], k=3)
    reversed_order = retrieval_metrics(["a", "b"], ["x", "a", "b"], k=3)
    assert ideal["ndcg_at_k"] == 1.0
    assert reversed_order["ndcg_at_k"] < ideal["ndcg_at_k"]


def test_average_precision_and_context_aliases():
    result = retrieval_metrics(["a", "b"], ["a", "x", "b"], k=3)
    assert result["average_precision_at_k"] == pytest.approx((1 + 2 / 3) / 2)
    assert result["context_precision_at_k"] == result["average_precision_at_k"]
    assert result["context_recall_at_k"] == result["recall_at_k"]


def test_precision_uses_k_as_denominator_when_fewer_results_returned():
    result = retrieval_metrics(["a", "b"], ["a"], k=5)
    assert result["precision_at_k"] == 0.2
    assert result["recall_at_k"] == 0.5


def test_metrics_bounded_between_zero_and_one():
    result = retrieval_metrics(["a", "b"], ["x", "a", "b"], k=3)
    for key in (
        "precision_at_k", "recall_at_k", "hit_rate_at_k", "reciprocal_rank",
        "average_precision_at_k", "ndcg_at_k",
    ):
        assert 0 <= result[key] <= 1


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "2"])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        retrieval_metrics(["a"], ["a"], k=k)


@pytest.mark.parametrize("values", ["doc-1", [1], [None], [""]])
def test_invalid_ids_are_rejected(values):
    with pytest.raises((TypeError, ValueError)):
        retrieval_metrics(values, [], k=2)
