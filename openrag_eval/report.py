"""Report serialization and standalone HTML rendering."""

from __future__ import annotations

import html
import json
from typing import Any


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)


def to_html(report: dict[str, Any]) -> str:
    summary = report["summary"]
    rows = []
    for result in report["results"]:
        retrieval = result["retrieval"]
        rows.append(
            "<tr>"
            f"<td>{result['index']}</td>"
            f"<td>{html.escape(result['query'])}</td>"
            f"<td>{retrieval['precision_at_k']:.3f}</td>"
            f"<td>{retrieval['recall_at_k']:.3f}</td>"
            f"<td>{retrieval['hit_rate_at_k']:.0f}</td>"
            f"<td>{retrieval['reciprocal_rank']:.3f}</td>"
            "</tr>"
        )
    summary_items = "".join(
        f"<li><strong>{html.escape(str(key))}:</strong> {html.escape(str(value))}</li>"
        for key, value in summary.items()
    )
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>OpenRAG-Eval report</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:.65rem;border-bottom:1px solid #ddd;text-align:left}
th{background:#f3f4f6}code{background:#f3f4f6;padding:.15rem .3rem}
</style></head><body><h1>OpenRAG-Eval report</h1>
<h2>Summary</h2><ul>""" + summary_items + """</ul>
<p>Answer diagnostics are lexical heuristics, not semantic judgments.</p>
<h2>Per-query retrieval results</h2>
<table><thead><tr><th>#</th><th>Query</th><th>Precision@K</th><th>Recall@K</th>
<th>Hit Rate@K</th><th>Reciprocal Rank</th></tr></thead><tbody>""" + "".join(rows) + """</tbody></table>
</body></html>"""
