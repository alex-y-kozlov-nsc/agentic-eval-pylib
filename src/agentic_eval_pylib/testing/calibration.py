"""A calibration record that matches a profile, for tests and notebooks: every decision step gets a record that passed.

``passing_record`` reads the step (model, form, band, calibration id) and the rubric version from the profile, so the
record matches it; ``put_passing_records`` stores one per decision step. The checkpoint is what the fake gateway
reports for a model.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..contracts import CalibrationRecord, CalibrationTargets, Measures
from ..contracts.manifest import DatasetRef
from ..profile import Profile
from ..rubric_versions import rubric_id
from ..store import Store

WHEN: datetime = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def fake_checkpoint(model: str) -> str:
    """What ``FakeLiteLLM`` reports as the upstream model of a decider."""

    return f"fake-upstream-for-{model}"


def passing_record(
    profile: Profile,
    name: str,
    *,
    checkpoint: Callable[[str], str] = fake_checkpoint,
    label_source: str = "human",
    **change: Any,
) -> CalibrationRecord:
    step = profile.judgements[name].decision  # type: ignore[index]
    assert step is not None and step.band is not None, "the judgement has no decision step with a band"
    record: CalibrationRecord = CalibrationRecord(
        id=step.calibration, judgement=name, model=step.model, checkpoint=checkpoint(step.model),
        rubric=rubric_id(name),
        form=step.form, band=(step.band[0], step.band[1]),
        dataset=DatasetRef(name=profile.dataset.name, version=profile.dataset.version),
        judge_run_id="calibration-synthetic",
        label_source=label_source,  # type: ignore[arg-type]
        targets=CalibrationTargets(),
        measures=Measures(
            labels=60, weighted_items=120.0, agreement=0.95, kappa=0.8, ece=0.03, error_rate=0.02, escalation_rate=0.2
        ),
        passed=True, created_at=WHEN, created_by="synthetic",
    )  # fmt: skip
    return record.model_copy(update=change)


def put_passing_records(store: Store, profile: Profile, **kw: Any) -> list[CalibrationRecord]:
    records: list[CalibrationRecord] = [
        passing_record(profile, name, **kw) for name, judgement in profile.judgements.items() if judgement.decision
    ]
    for record in records:
        store.write_calibration(record)
    return records
