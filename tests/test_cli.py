"""``agentic-eval profile validate``: exit codes and output."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_eval_pylib.cli import main

EXAMPLES: Path = Path(__file__).resolve().parents[1] / "examples" / "profiles"


def test_a_valid_profile_prints_its_hashes_and_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profile", "validate", str(EXAMPLES / "hr-full.yaml")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("profile OK: hr-full  collect_hash=") and "judge_hash=" in out


def test_sources_shows_the_layer_of_each_value(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profile", "validate", str(EXAMPLES / "smoke-llm-only.yaml"), "--sources"]) == 0
    out = capsys.readouterr().out
    assert "target.url: file" in out


def test_an_invalid_profile_exits_one_and_lists_every_issue(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = (EXAMPLES / "hr-full.yaml").read_text(encoding="utf-8")
    text = text.replace("judge: ours\n  source: s3", "judge: langfuse\n  source: s3").replace(
        "sinks: [s3, langfuse]", "sinks: [s3]"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    assert main(["profile", "validate", str(path)]) == 1
    err = capsys.readouterr().err
    assert "invalid: judging.sinks:" in err


def test_a_schema_error_exits_one_and_names_the_field(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("profile: x\nsuite: not-a-suite\n", encoding="utf-8")
    assert main(["profile", "validate", str(path)]) == 1
    assert "suite" in capsys.readouterr().err


def test_a_missing_file_exits_one_with_a_clear_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profile", "validate", str(tmp_path / "nope.yaml")]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_a_calibration_run_does_not_require_calibration_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = (EXAMPLES / "hr-full.yaml").read_text(encoding="utf-8").replace("calibration: cal-coverage-12b-r1, ", "")
    path = tmp_path / "uncalibrated.yaml"
    path.write_text(text, encoding="utf-8")
    assert main(["profile", "validate", str(path)]) == 1
    assert main(["profile", "validate", str(path), "--run-type", "calibration"]) == 0
