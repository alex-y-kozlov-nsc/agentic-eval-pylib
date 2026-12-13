"""JSON Schemas of the stored contracts. ``make schemas`` (``scripts/export_schemas.py``) writes them to ``schemas/``.

The committed copies live in ``schemas/``. A test fails when they differ from what the models generate, so a change to a
model is always visible in a reviewed schema file.
"""

from __future__ import annotations

import json
from pathlib import Path

from .base import Versioned
from .calibration import CalibrationRecord, LabelSet
from .dataset import Case, CaseChange, DatasetVersion, ReferenceFacts
from .manifest import JobStatus, JudgeManifest, RunManifest
from .summary import JudgeSummary, ScoreExport, TraceIndex
from .trajectory import Trajectory
from .verdict import CaseResult, VerdictCacheEntry

CONTRACTS: dict[str, type[Versioned]] = {
    "case": Case,
    "case_change": CaseChange,
    "calibration_record": CalibrationRecord,
    "case_result": CaseResult,
    "dataset_version": DatasetVersion,
    "job_status": JobStatus,
    "judge_manifest": JudgeManifest,
    "label_set": LabelSet,
    "judge_summary": JudgeSummary,
    "reference_facts": ReferenceFacts,
    "run_manifest": RunManifest,
    "trace_index": TraceIndex,
    "score_export": ScoreExport,
    "trajectory": Trajectory,
    "verdict_cache_entry": VerdictCacheEntry,
}


def all_schemas() -> dict[str, type[Versioned]]:
    """The stored contracts plus the profile. The profile is imported here because it imports the contracts."""

    from ..profile.models import Profile

    return {**CONTRACTS, "profile": Profile}


def schema_text(model: type[Versioned]) -> str:
    return json.dumps(model.model_json_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def export_schemas(directory: Path) -> list[Path]:
    """Write one ``<name>.schema.json`` per contract and return the paths."""

    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, model in sorted(all_schemas().items()):
        path: Path = directory / f"{name}.schema.json"
        path.write_text(schema_text(model), encoding="utf-8")
        written.append(path)
    return written
