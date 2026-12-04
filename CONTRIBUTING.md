# Contributing

Thanks for considering a contribution to OpenRAG-Eval.

## Development setup

1. Fork the repository and create a feature branch.
2. Install Python 3.10+.
3. Run `python -m pip install -e ".[dev]"`.
4. Run `pytest` and `ruff check .` before opening a pull request.

## Pull requests

- Explain the problem and the proposed change.
- Add or update tests for behavior changes.
- Keep metric definitions explicit and reproducible.
- Do not describe lexical overlap as semantic correctness or entailment.
- Avoid adding mandatory provider-specific dependencies to the core package.

By submitting a contribution, you agree that your contribution is provided under the project's MIT license.
