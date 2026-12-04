# Changelog

## Unreleased

- Added Average Precision@K, nDCG@K, and documented context metric aliases.
- Added strict validation for metric and dataset inputs.
- Improved CLI errors for malformed JSONL rows.
- Expanded HTML reports to show advanced retrieval metrics.
- Added tests for validation, CLI behavior, report escaping, and advanced metrics.
- Hardened GitHub Actions permissions and matrix execution.

## 0.1.0

- Initial public release.
- Deterministic retrieval metrics: Precision@K, Recall@K, Hit Rate@K, and reciprocal rank.
- Lexical answer diagnostics with explicit limitations.
- JSONL dataset loader, JSON and HTML reports, and CLI.
- Unit tests and GitHub Actions CI.
