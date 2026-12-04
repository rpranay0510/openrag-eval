"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .evaluator import evaluate_records
from .report import to_html, to_json


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: each JSONL row must be an object")
            records.append(value)
    return records


def _write_output(path: Path, content: str) -> None:
    """Atomically replace an output file after the complete report is rendered."""
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = handle.name
            handle.write(content + "\\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openrag-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate = subparsers.add_parser("evaluate", help="evaluate a JSONL dataset")
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--format", choices=("json", "html"), default="json")
    evaluate.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    try:
        report = evaluate_records(_load_jsonl(args.dataset), k=args.k)
        rendered = to_json(report) if args.format == "json" else to_html(report)
        if args.output:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        else:
            sys.stdout.write(rendered + "\n")
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
