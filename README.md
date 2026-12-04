# OpenRAG-Eval

A lightweight, provider-agnostic toolkit for evaluating Retrieval-Augmented Generation (RAG) pipelines with reproducible datasets and transparent metrics.

> **Status:** Early-stage project. The current release focuses on deterministic retrieval metrics and explainable lexical diagnostics. It does not claim to replace human evaluation or model-based semantic judges.

## Features

- Retrieval metrics: Precision@K, Recall@K, Hit Rate@K, and reciprocal rank (MRR).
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
| Precision@K | Relevant retrieved items in the first K, divided by K (or available results if fewer than K) |
| Recall@K | Relevant retrieved items in the first K divided by all expected relevant items |
| Hit Rate@K | 1 if at least one relevant item appears in the first K, otherwise 0 |
| Reciprocal Rank | 1 divided by the rank of the first relevant result; 0 if none is found |
| Lexical faithfulness | Fraction of answer tokens found in the supplied context tokens; a rough diagnostic, not semantic entailment |
| Lexical query relevance | Fraction of query tokens present in the answer; a rough diagnostic, not semantic relevance |

The report includes per-record values and aggregate means. Empty expected sets produce a recall value of 0 and are counted explicitly. Duplicate retrieved IDs do not inflate the number of relevant hits.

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
