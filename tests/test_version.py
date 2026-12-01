"""The version string comes from the installed distribution and equals pyproject.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path

import agentic_eval_pylib


def test_version_equals_pyproject() -> None:
    pyproject: dict[str, object] = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    project: dict[str, object] = pyproject["project"]  # type: ignore[assignment]
    assert agentic_eval_pylib.__version__ == project["version"]
