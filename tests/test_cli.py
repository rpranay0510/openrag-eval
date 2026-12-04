import json

import pytest

from openrag_eval.cli import _load_jsonl, main


def test_load_jsonl_rejects_non_object_rows(tmp_path):
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text(json.dumps(["not", "an", "object"]) + "\n", encoding="utf-8")
    with pytest.raises(TypeError, match="must be an object"):
        _load_jsonl(dataset)


def test_cli_writes_json_report(tmp_path):
    dataset = tmp_path / "data.jsonl"
    output = tmp_path / "report.json"
    dataset.write_text(json.dumps({
        "query": "q",
        "expected_context_ids": ["a"],
        "retrieved_context_ids": ["a"],
    }) + "\n", encoding="utf-8")
    assert main(["evaluate", str(dataset), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["record_count"] == 1


def test_cli_returns_error_for_malformed_json(tmp_path):
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text("{bad json}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["evaluate", str(dataset)])
    assert error.value.code == 2


def test_cli_writes_html_report(tmp_path):
    dataset = tmp_path / "data.jsonl"
    output = tmp_path / "report.html"
    dataset.write_text(json.dumps({
        "query": "q",
        "expected_context_ids": ["a"],
        "retrieved_context_ids": ["a"],
    }) + "\n", encoding="utf-8")
    assert main(["evaluate", str(dataset), "--format", "html", "--output", str(output)]) == 0
    assert "OpenRAG-Eval report" in output.read_text(encoding="utf-8")


def test_cli_reports_missing_dataset(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["evaluate", str(tmp_path / "missing.jsonl")])
    assert error.value.code == 2


def test_cli_preserves_existing_output_when_dataset_is_invalid(tmp_path):
    dataset = tmp_path / "bad.jsonl"
    output = tmp_path / "report.json"
    dataset.write_text("{bad json}\\n", encoding="utf-8")
    output.write_text("previous report", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main(["evaluate", str(dataset), "--output", str(output)])

    assert error.value.code == 2
    assert output.read_text(encoding="utf-8") == "previous report"
    assert list(tmp_path.glob(".report.json.*.tmp")) == []


def test_write_output_preserves_existing_file_if_replace_fails(tmp_path, monkeypatch):
    from openrag_eval import cli

    output = tmp_path / "report.json"
    output.write_text("previous report", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(cli.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        cli._write_output(output, "new report")

    assert output.read_text(encoding="utf-8") == "previous report"
    assert list(tmp_path.glob(".report.json.*.tmp")) == []
