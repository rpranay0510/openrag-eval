# OpenRAG-Eval

A lightweight, provider-agnostic toolkit for evaluating Retrieval-Augmented Generation (RAG) pipelines with reproducible datasets and transparent metrics.

> **Status:** Early-stage project. The current release focuses on deterministic retrieval metrics and explainable lexical diagnostics. It does not claim to replace human evaluation or model-based semantic judges.

## Features

- Retrieval metrics: Precision@K, Recall@K, Hit Rate@K, MRR, Average Precision@K, and nDCG@K.
- Context precision and context recall aliases with explicit definitions.
- Answer diagnostics: token-overlap faithfulness and query relevance indicators, explicitly labelled as lexical heuristics.
- JSONL datasets and a simple Python API.
- JSON reports and a self-contained HTML report.
- No model-provider API keys or external runtime dependencies.
- CLI for repeatable local evaluation.

## Install

Requires Python 3.10+.

```bash
python -m pip install -e .
```

## Dataset format

Create a JSONL file with one JSON object per line:

```json
{"query":"What is RAG?","expected_context_ids":["doc-1"],"retrieved_context_ids":["doc-1","doc-2"],"answer":"RAG combines retrieval with generation.","context_texts":["RAG retrieves relevant information before generating an answer."],"reference_answer":"RAG retrieves information and uses it to ground generated answers."}
```

Required fields: `query`, `expected_context_ids`, and `retrieved_context_ids`. Answer and text fields are optional.

## CLI

```bash
openrag-eval evaluate examples/sample.jsonl --k 3 --format json --output report.json
openrag-eval evaluate examples/sample.jsonl --k 3 --format html --output report.html
```

## Python API

```python
from openrag_eval import evaluate_records

records = [{
    "query": "What is RAG?",
    "expected_context_ids": ["doc-1"],
    "retrieved_context_ids": ["doc-1", "doc-2"],
}]
report = evaluate_records(records, k=2)
print(report["summary"])
```

## Metrics and interpretation

| Metric | Meaning |
|---|---|
| Precision@K | Relevant unique retrieved items divided by unique items inspected (up to K) |
| Recall@K / Context Recall@K | Relevant retrieved items in the first K divided by all expected relevant items |
| Hit Rate@K | 1 if at least one relevant item appears in the first K, otherwise 0 |
| MRR | Reciprocal rank of the first relevant result; averaged across queries in the dataset |
| Average Precision@K | Mean precision at each relevant rank, divided by all expected relevant items |
| Context Precision@K | Alias for Average Precision@K in this package; a ranking-sensitive binary relevance measure |
| nDCG@K | Discounted cumulative gain normalized by the ideal ranking, using binary relevance |
| Lexical faithfulness | Fraction of answer tokens found in supplied context tokens; not semantic entailment |
| Lexical query relevance | Fraction of query tokens present in the answer; not semantic relevance |

All retrieval metrics use binary relevance judgments from `expected_context_ids`. Duplicate retrieved IDs are ignored after their first occurrence. Scores are in the range 0–1. Empty expected sets produce zero for recall, average precision, and nDCG; they remain visible in the per-query results.

**Important:** Context precision here is explicitly defined as Average Precision@K, not the proprietary or framework-specific implementation of another evaluator. Lexical answer diagnostics are heuristics and must not be interpreted as semantic correctness.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## Roadmap

- Optional semantic evaluators behind explicit interfaces.
- Adapters for common vector stores and RAG frameworks.
- Dataset versioning and comparison between runs.
- Calibration examples and evaluation guidance.

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
