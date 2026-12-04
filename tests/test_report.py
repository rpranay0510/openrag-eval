from openrag_eval.report import to_html, to_json


def test_reports_render():
    report = {"summary": {"record_count": 0}, "results": []}
    assert '"record_count": 0' in to_json(report)
    assert "OpenRAG-Eval report" in to_html(report)
