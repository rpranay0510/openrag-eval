from openrag_eval.report import to_html, to_json


def test_reports_render():
    report = {
        "summary": {"record_count": 0},
        "results": [],
    }
    assert '"record_count": 0' in to_json(report)
    assert "OpenRAG-Eval report" in to_html(report)


def test_html_escapes_query_and_includes_advanced_metrics():
    report = {
        "summary": {"record_count": 1},
        "results": [{
            "index": 0,
            "query": "<script>alert(1)</script>",
            "retrieval": {
                "precision_at_k": 1.0,
                "recall_at_k": 1.0,
                "hit_rate_at_k": 1.0,
                "reciprocal_rank": 1.0,
                "average_precision_at_k": 1.0,
                "ndcg_at_k": 1.0,
            },
        }],
    }
    rendered = to_html(report)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "nDCG@K" in rendered


def test_json_rejects_non_finite_numbers():
    report = {"value": float("nan")}
    try:
        to_json(report)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN should not be emitted as JSON")
