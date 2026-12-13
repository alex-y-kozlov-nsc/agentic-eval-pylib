"""Build the wheel and sdist once, check their contents, and import the installed wheel in a clean virtualenv."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from collections.abc import Iterator
from email.parser import Parser
from pathlib import Path

import pytest

ROOT: Path = Path(__file__).resolve().parents[1]
UV: str | None = shutil.which("uv")

pytestmark = pytest.mark.skipif(UV is None, reason="needs uv to build and to create the virtualenv")

EXTRAS: list[str] = ["excel", "langfuse", "otel", "profile", "redis", "s3", "strands"]


def run(*args: str | Path, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=cwd, timeout=300)


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    out: Path = tmp_path_factory.mktemp("dist")
    built: subprocess.CompletedProcess[str] = run("uv", "build", "--out-dir", out, cwd=ROOT)
    assert built.returncode == 0, built.stderr
    yield out


def wheel_path(dist: Path) -> Path:
    (wheel,) = dist.glob("agentic_eval_pylib-*.whl")
    return wheel


def test_artifacts_are_the_wheel_and_the_sdist_only(dist: Path) -> None:
    assert sorted(p.suffix for p in dist.iterdir() if not p.name.startswith(".")) == [".gz", ".whl"]


def test_wheel_contains_the_typed_package_and_no_tests(dist: Path) -> None:
    with zipfile.ZipFile(wheel_path(dist)) as zf:
        names: set[str] = set(zf.namelist())
    assert "agentic_eval_pylib/__init__.py" in names
    assert "agentic_eval_pylib/py.typed" in names
    assert not any(n.startswith(("tests/", "scripts/")) for n in names)


def test_metadata_requires_only_pydantic_and_declares_the_extras(dist: Path) -> None:
    with zipfile.ZipFile(wheel_path(dist)) as zf:
        meta_name: str = next(n for n in zf.namelist() if n.endswith("METADATA"))
        meta = Parser().parsestr(zf.read(meta_name).decode())
    requires: list[str] = meta.get_all("Requires-Dist") or []
    core: list[str] = [r for r in requires if "extra ==" not in r]
    assert len(core) == 1 and core[0].startswith("pydantic"), core
    assert sorted(meta.get_all("Provides-Extra") or []) == EXTRAS
    assert meta["Requires-Python"] == ">=3.12"


def test_installed_wheel_imports_in_a_clean_venv_without_third_party_modules(dist: Path, tmp_path: Path) -> None:
    venv: Path = tmp_path / "venv"
    assert run("uv", "venv", venv).returncode == 0
    python: Path = venv / "bin" / "python"
    assert run("uv", "pip", "install", "--python", python, "--no-deps", wheel_path(dist)).returncode == 0
    imported: subprocess.CompletedProcess[str] = run(
        python,
        "-c",
        "import sys, agentic_eval_pylib as p; print(p.__version__); "
        "print(sorted(m for m in ('pydantic','boto3','redis','langfuse','strands','opentelemetry') if m in sys.modules))",
        cwd=tmp_path,
    )
    assert imported.returncode == 0, imported.stderr
    version, third_party = imported.stdout.splitlines()
    assert version == "0.1.0"
    assert third_party == "[]"
