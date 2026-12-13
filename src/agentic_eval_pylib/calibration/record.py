"""Making a calibration record from a calibration run, and the labels, for every judgement with a decision step.

``calibrate`` reads the decision verdicts of a calibration run with the LLM's audit verdicts, takes the labels
(people's if there are some stored for the calibration id, otherwise the LLM's, provisionally), chooses the band with
the lowest escalation that keeps the error target, measures the result, and stores ``calibrations/<id>.json``. The
record passes when every target of the profile is met.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from ..contracts import (
    CalibrationRecord,
    CalibrationTargets,
    JudgeManifest,
    Label,
    LabelSet,
    LabelSource,
    Measures,
)
from ..contracts.verdict import Scalar
from ..decision.build import decision_configs
from ..decision.cascade import DecisionConfig
from ..profile import Profile
from ..rubric_versions import rubric_id
from ..store import Store
from .items import CalibrationItem, collect_items
from .labels import item_key, provisional_labels
from .measures import BandChoice, Item, measure, misses, select_band


def _most_common(values: Sequence[str]) -> tuple[str, bool]:
    counted: Counter[str] = Counter(v for v in values if v)
    return (counted.most_common(1)[0][0], len(counted) > 1) if counted else ("", False)


def _form(config: DecisionConfig) -> str:
    return "noul" if config.form == "noul" else "choice"


def measured_items(items: Sequence[CalibrationItem], labels: Sequence[Label], config: DecisionConfig) -> list[Item]:
    """The questions that have a label, as the measures want them: probability, verdict, label and weight."""

    by_key: dict[str, Label] = {
        "|".join((lb.judgement, lb.case_id, lb.subject or "", lb.source or "")): lb for lb in labels
    }
    form: str = _form(config)
    out: list[Item] = []
    for item in items:
        label: Label | None = by_key.get(item_key(item))
        if label is not None:
            out.append(Item(form, item.probability, item.decision, label.value, label.weight))
    return out


def build_record(
    *,
    name: str,
    config: DecisionConfig,
    items: Sequence[CalibrationItem],
    labels: Sequence[Label],
    label_source: LabelSource,
    manifest: JudgeManifest,
    targets: CalibrationTargets,
    now: datetime,
    created_by: str = "",
) -> CalibrationRecord:
    measured: list[Item] = measured_items(items, labels, config)
    choice: BandChoice = select_band(measured, targets.error_rate_max)
    measures: Measures = measure(measured, choice.band)
    notes: list[str] = misses(measures, targets)
    checkpoint, mixed = _most_common([i.checkpoint for i in items])
    if mixed:
        notes.append("several checkpoints answered in this run: calibrate one model at a time")
    if label_source == "llm":
        notes.append("the labels are the LLM's, not people's: provisional")
    failures: list[str] = [n for n in notes if not n.startswith("the labels are")]  # provisional labels are not a miss
    form: Literal["noul", "choice", "scale"] = config.form  # type: ignore[assignment]
    return CalibrationRecord(
        id=config.calibration,
        judgement=name,
        model=config.model,
        checkpoint=checkpoint,
        rubric=_most_common([i.rubric for i in items])[0] or rubric_id(name),
        form=form,
        band=choice.band,
        dataset=manifest.dataset,
        judge_run_id=manifest.judge_run_id,
        label_source=label_source,
        targets=targets,
        measures=measures,
        passed=not failures and bool(checkpoint),
        created_at=now,
        created_by=created_by,
        notes=notes,
    )


def calibrate(
    store: Store,
    judge_run_id: str,
    profile: Profile,
    *,
    created_by: str = "",
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[CalibrationRecord]:
    """One record per judgement with a decision step, written under the id the profile names for it."""

    manifest: JudgeManifest = store.read_judge_manifest(judge_run_id)
    records: list[CalibrationRecord] = []
    configs: Mapping[str, DecisionConfig] = decision_configs(profile)
    for name, config in configs.items():
        items: list[CalibrationItem] = collect_items(store, judge_run_id, name)
        stored: LabelSet | None = store.read_labels(config.calibration)
        human: list[Label] = [lb for lb in (stored.labels if stored else []) if lb.judgement == name]
        source: LabelSource = "human" if human else "llm"
        labels: list[Label] = human or provisional_labels(items, now=now)
        record: CalibrationRecord = build_record(
            name=name, config=config, items=items, labels=labels, label_source=source, manifest=manifest,
            targets=profile.calibration.targets, now=now(), created_by=created_by,
        )  # fmt: skip
        store.write_calibration(record)
        records.append(record)
    return records


def label_values(labels: Sequence[Label]) -> dict[str, Scalar]:
    return {item_key_of(lb): lb.value for lb in labels}


def item_key_of(label: Label) -> str:
    return "|".join((label.judgement, label.case_id, label.subject or "", label.source or ""))
