"""Report serialization and standalone HTML rendering."""

from __future__ import annotations

import html
import json
from typing import Any

_RETRIEVAL_COLUMNS = (
    ("precision_at_k", "Precision@K"),
    ("recall_at_k", "Recall@K"),
    ("hit_rate_at_k", "Hit Rate@K"),
    ("reciprocal_rank", "Reciprocal Rank"),
    ("average_precision_at_k", "Average Precision@K"),
    ("ndcg_at_k", "nDCG@K"),
)


def to_json(report: dict[str, Any]) -> str:
    """Serialize an evaluation report as readable JSON."""
    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)


def to_html(report: dict[str, Any]) -> str:
    """Render a self-contained HTML report with escaped user-supplied text."""
    summary = report["summary"]
    rows = []
    for result in report["results"]:
        retrieval = result["retrieval"]
        cells = [
            f"<td>{result['index']}</td>",
            f"<td>{html.escape(str(result['query']))}</td>",
        ]
        for key, _label in _RETRIEVAL_COLUMNS:
            cells.append(f"<td>{retrieval[key]:.3f}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")

    summary_items = "".join(
        f"<li><strong>{html.escape(str(key))}:</strong> {html.escape(str(value))}</li>"
        for key, value in summary.items()
    )
    headers = "".join(f"<th>{html.escape(label)}</th>" for _, label in _RETRIEVAL_COLUMNS)
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        "<title>OpenRAG-Eval report</title>"
        "<style>body{font:16px system-ui,sans-serif;max-width:1200px;margin:2rem auto;"
        "padding:0 1rem;color:#222}table{border-collapse:collapse;width:100%;"
        "font-size:.9rem}th,td{padding:.65rem;border-bottom:1px solid #ddd;text-align:left}"
        "th{background:#f3f4f6}</style></head><body>"
        "<h1>OpenRAG-Eval report</h1><h2>Summary</h2><ul>"
        + summary_items
        + "</ul><p>Answer diagnostics are lexical heuristics, not semantic judgments.</p>"
        "<h2>Per-query retrieval results</h2><table><thead><tr>"
        "<th>#</th><th>Query</th>"
        + headers
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></body></html>"
    )
