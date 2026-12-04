# OpenRAG-Eval

A lightweight, provider-agnostic Python toolkit for evaluating RAG retrieval quality with reproducible datasets and transparent metrics.

> **Status: Alpha.** The core provides deterministic retrieval metrics and explicitly labelled lexical diagnostics. It does not yet provide model-based semantic judging and is not a replacement for human evaluation.

## Features

- Precision@K, Recall@K, Hit Rate@K, MRR, Average Precision@K, and nDCG@K.
- Context precision/recall aliases with explicit definitions.
- Optional Unicode-aware lexical answer diagnostics based on token overlap (not semantic judgments).
- JSONL datasets, Python API, CLI, JSON reports, and standalone HTML reports.
- No mandatory model-provider API keys or runtime dependencies.
- Python 3.10+.

## Installation

For local development:

```bash
python -m pip install -e ".[dev]"
```

## Dataset format

One JSON object per JSONL line. Required fields are `query`, `expected_context_ids`, and `retrieved_context_ids`. IDs must be non-empty strings. Optional `answer` and `context_texts` fields must be strings and a sequence of strings respectively.

```json
{"query":"What is RAG?","expected_context_ids":["doc-1"],"retrieved_context_ids":["doc-1","doc-2"],"answer":"RAG combines retrieval with generation.","context_texts":["RAG retrieves relevant information before generating an answer."]}
```

Blank lines are ignored. Malformed JSON, non-object rows, and invalid field types produce line- or record-specific errors.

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

## Metric definitions

All retrieval metrics use binary relevance judgments from `expected_context_ids`. Duplicate IDs are collapsed. Scores are in the range 0–1.

| Metric | Definition |
|---|---|
| Precision@K | Relevant unique results in the returned top-K list divided by K (missing results count as non-relevant) |
| Recall@K | Relevant results in the top K divided by all expected relevant IDs |
| Hit Rate@K | 1 when at least one relevant result appears in the top K, otherwise 0 |
| MRR | Reciprocal rank of the first relevant result; the summary is the mean across records |
| Average Precision@K | Sum of precision at each relevant rank, divided by the total number of expected relevant IDs |
| Context Precision@K | Explicit alias for this package's Average Precision@K |
| Context Recall@K | Alias for Recall@K |
| nDCG@K | Discounted cumulative gain normalized by the ideal ranking, using binary relevance |
| Lexical faithfulness | Fraction of answer tokens found in context tokens; not semantic entailment |
| Lexical query relevance | Fraction of query tokens present in the answer; not semantic relevance |

Empty expected-ID sets produce zero for recall, average precision, and nDCG. Empty answers produce `null` lexical diagnostics, which are excluded from the corresponding summary mean.

**Compatibility note:** The names Context Precision and Context Recall are convenient aliases here; the implementation does not claim exact parity with RAGAS or another framework's definitions. Lexical diagnostics are heuristics and must not be interpreted as semantic correctness.

## Development

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

CI tests Python 3.10, 3.11, and 3.12 on pushes and pull requests.

## Roadmap

- Optional semantic evaluators behind explicit interfaces.
- Adapters for common vector stores and RAG frameworks.
- Dataset versioning and comparison between runs.
- Calibration examples and evaluation guidance.

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
