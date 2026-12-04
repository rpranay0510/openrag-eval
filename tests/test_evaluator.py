import pytest

from openrag_eval import evaluate_records


def test_evaluate_records_and_lexical_diagnostics():
    report = evaluate_records([{
        "query": "What is retrieval augmented generation?",
        "expected_context_ids": ["doc-1"],
        "retrieved_context_ids": ["doc-1", "doc-2"],
        "answer": "Retrieval generation uses context.",
        "context_texts": ["Retrieval generation uses relevant context."],
    }], k=2)
    assert report["summary"]["record_count"] == 1
    assert report["results"][0]["retrieval"]["hit_rate_at_k"] == 1
    assert report["results"][0]["answer_diagnostics"]["lexical_faithfulness"] is not None


def test_missing_required_field():
    with pytest.raises(ValueError, match="missing required field"):
        evaluate_records([{"query": "hello"}])


def test_empty_dataset():
    report = evaluate_records([])
    assert report["summary"]["record_count"] == 0
    assert report["summary"]["mean_precision_at_k"] == 0
