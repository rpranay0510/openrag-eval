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


def test_report_includes_advanced_retrieval_metrics():
    report = evaluate_records([{
        "query": "Where is the policy?",
        "expected_context_ids": ["policy-a", "policy-b"],
        "retrieved_context_ids": ["policy-a", "other", "policy-b"],
    }], k=3)
    retrieval = report["results"][0]["retrieval"]
    assert retrieval["ndcg_at_k"] > 0
    assert retrieval["context_precision_at_k"] == retrieval["average_precision_at_k"]
    assert retrieval["context_recall_at_k"] == retrieval["recall_at_k"]
    assert "mean_ndcg_at_k" in report["summary"]


@pytest.mark.parametrize("record", [
    {"query": "", "expected_context_ids": [], "retrieved_context_ids": []},
    {"query": 123, "expected_context_ids": [], "retrieved_context_ids": []},
    {"query": "q", "expected_context_ids": "doc-1", "retrieved_context_ids": []},
    {"query": "q", "expected_context_ids": [None], "retrieved_context_ids": []},
    {"query": "q", "expected_context_ids": [], "retrieved_context_ids": [], "answer": 12},
    {"query": "q", "expected_context_ids": [], "retrieved_context_ids": [], "context_texts": "text"},
])
def test_invalid_records_are_rejected(record):
    with pytest.raises((TypeError, ValueError)):
        evaluate_records([record])


def test_non_mapping_record_is_rejected():
    with pytest.raises(TypeError, match="record 0"):
        evaluate_records(["not-an-object"])


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_records([{
            "query": "q", "expected_context_ids": [], "retrieved_context_ids": []
        }], k=1.2)


def test_lexical_diagnostics_support_unicode_words():
    report = evaluate_records([{
        "query": "¿Dónde está la información sobre München?",
        "expected_context_ids": ["doc-1"],
        "retrieved_context_ids": ["doc-1"],
        "answer": "Información útil sobre München 東京.",
        "context_texts": ["Información útil sobre München 東京"],
    }])
    diagnostics = report["results"][0]["answer_diagnostics"]
    assert diagnostics["lexical_faithfulness"] == 1.0
    assert diagnostics["lexical_query_relevance"] > 0.0


def test_report_version_matches_package_version():
    from openrag_eval import __version__

    assert evaluate_records([])["version"] == __version__
