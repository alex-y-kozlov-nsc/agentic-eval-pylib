"""The Judge job's protocol: preflight, judge, aggregate, gate, publish, for one or more collect runs.

``judge_runs`` is the whole Judge job as a function. It takes the slots of the scarce models, runs the preflight
(``preflight.py``), judges the trajectories of every run in batches, reads the stored results back, aggregates them,
decides the gates of the profile and publishes ``summary.json`` and the manifest.

- **Resume.** A case result is written once per judging run. Running the same judge run id again judges only the cases
  that have no result, and the numbers are always computed from what is stored, never from what this process did. A
  judge run id that exists with another ``judge_hash`` or other run ids is refused.
- **Stop rules.** The batches are the unit: between two batches the budget (``budgets.llm_calls``), the wall time
  (``budgets.wall_minutes``) and the slots are checked. A stopped run keeps its results, is reported as ``stopped`` and
  its gate is ``unusable``. A stop can overshoot the budget by one batch.
- **Gates.** ``unusable`` (exit 2) when the run was refused, stopped or too many cases could not be judged
  (``budgets.judging_error_limit``); otherwise ``pass``, ``fail`` or ``inconclusive`` from ``metrics.gates``.
  ``fail`` is exit 1, ``inconclusive`` exit 3.
- **Pooling.** Several runs are pooled into one set of rows: use it for shards or repeats of one dataset version.

The manifest and the status hold ids, counts and rule names, never case text.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ..contracts import (
    AuditSummary,
    CalibrationRecord,
    DatasetVersion,
    JobStatus,
    JudgeManifest,
    JudgeSummary,
    ModelUse,
)
from ..contracts.manifest import DatasetRef, GateResult, GateStatus, ProfileRef, RunState, RunType
from ..contracts.summary import Comparison, SliceStats
from ..llm import merge_model_use
from ..metrics import CaseRow, PassPolicy, aggregate, aggregate_slice, audit_summary, compare_runs, evaluate_gates
from ..profile import Profile, judge_hash
from ..profile.hashes import collect_hash
from ..prompts.resolve import pin_refs
from ..state import RunSlot, hold_slots
from ..store import NotFound, Store
from .experiment import run_judging
from .llm_judges import LlmJudges
from .preflight import Preflight, judgements_of, run_preflight
from .rows import load_rows

BATCH_SIZE: int = 20
SLOT_TTL_S: int = 90


class JudgeRefused(ValueError):
    """The judge run id cannot be used. Nothing was judged. The message names what is wrong, never content."""


def _unusable() -> GateResult:
    return GateResult(status="unusable", checks=[])


def _model_use(models: Sequence[Any]) -> list[ModelUse]:
    uses: list[ModelUse] = []
    for model in models:
        meter: Any = getattr(model, "meter", None)
        if meter is not None:
            uses.append(meter.to_model_use(model.model_name))
    return uses


def _calls(models: Sequence[Any]) -> int:
    return sum(use.calls for use in _model_use(models))


async def judge_runs(
    *,
    store: Store,
    profile: Profile,
    judge_run_id: str,
    run_ids: Sequence[str],
    judges: LlmJudges,
    models: Sequence[Any] = (),
    decision_models: Sequence[Any] = (),
    run_type: RunType = "full",
    started_by: str = "",
    code_version: str = "",
    job_id: str | None = None,
    baseline: str | None = None,
    gateway_check: Callable[[], Awaitable[list[str]]] | None = None,
    slots: Mapping[str, RunSlot] | None = None,
    batch_size: int = BATCH_SIZE,
    concurrency: int = 4,
    slot_ttl_s: int = SLOT_TTL_S,
    reports: bool = True,
    tracing: Any = None,
    sink: Any = None,
    preflight_problems: Sequence[str] = (),
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    monotonic: Callable[[], float] = time.monotonic,
) -> JudgeManifest:
    """Judge ``run_ids`` into ``judgements/<judge run id>/``. Returns the final manifest; its gate is the result."""

    profile = pin_refs(profile, (ref for _, ref in judges.prompts.texts.values()))  # the hash says which text judged
    if not run_ids:
        raise JudgeRefused("no run to judge")
    if batch_size < 1 or concurrency < 1:
        raise JudgeRefused("batch size and concurrency must be at least 1")
    owner: str = job_id or f"{judge_run_id}-{uuid.uuid4().hex[:8]}"
    async with hold_slots(slots or {}, owner, ttl_s=slot_ttl_s) as lost:
        return await _judge(
            store=store,
            profile=profile,
            judge_run_id=judge_run_id,
            run_ids=list(run_ids),
            judges=judges,
            models=models,
            decision_models=decision_models,
            run_type=run_type,
            started_by=started_by,
            code_version=code_version,
            job_id=job_id,
            baseline=baseline,
            gateway_check=gateway_check,
            batch_size=batch_size,
            concurrency=concurrency,
            reports=reports,
            tracing=tracing,
            sink=sink,
            preflight_problems=preflight_problems,
            clock=clock,
            monotonic=monotonic,
            slot_lost=lost,
        )


async def _judge(
    *,
    store: Store,
    profile: Profile,
    judge_run_id: str,
    run_ids: list[str],
    judges: LlmJudges,
    models: Sequence[Any],
    decision_models: Sequence[Any],
    run_type: RunType,
    started_by: str,
    code_version: str,
    job_id: str | None,
    baseline: str | None,
    gateway_check: Callable[[], Awaitable[list[str]]] | None,
    batch_size: int,
    concurrency: int,
    reports: bool,
    tracing: Any,
    sink: Any,
    preflight_problems: Sequence[str],
    clock: Callable[[], datetime],
    monotonic: Callable[[], float],
    slot_lost: asyncio.Event,
) -> JudgeManifest:
    profile_ref: ProfileRef = ProfileRef(
        name=profile.profile, collect_hash=collect_hash(profile), judge_hash=judge_hash(profile)
    )
    previous: JudgeManifest | None = None
    with contextlib.suppress(NotFound):
        previous = store.read_judge_manifest(judge_run_id)
    if previous is not None and (previous.profile.judge_hash != profile_ref.judge_hash or previous.run_ids != run_ids):
        raise JudgeRefused("the judge run id exists with a different profile or other runs; use a new id")
    dataset: DatasetVersion | None = None
    with contextlib.suppress(NotFound):
        dataset = store.read_dataset_version(profile.dataset.name, profile.dataset.version)
    started_at: datetime = (previous.started_at if previous and previous.started_at else None) or clock()
    created: datetime = clock()

    def manifest(state: RunState, **change: Any) -> JudgeManifest:
        base: dict[str, Any] = {
            "judge_run_id": judge_run_id,
            "run_ids": run_ids,
            "state": state,
            "started_at": started_at,
            "started_by": started_by,
            "job_id": job_id,
            "profile": profile_ref,
            "dataset": DatasetRef(
                name=profile.dataset.name,
                version=profile.dataset.version,
                content_hash=dataset.content_hash if dataset else None,
            ),
            "judge": profile.judging.judge,
            "source": profile.judging.source,
            "sinks": profile.judging.sinks,
            "code_version": code_version,
            "prompts": [ref for _, ref in judges.prompts.texts.values()],
            "baseline": baseline,
        }
        return JudgeManifest.model_validate(base | change)

    def status(state: RunState, phase: str, detail: str, error: str | None = None) -> None:
        if job_id is None:
            return
        store.write_job_status(
            JobStatus(
                job_id=job_id,
                kind="judge",
                run_id=run_ids[0],
                state=state,
                phase=phase,
                detail=detail,
                created_at=created,
                updated_at=clock(),
                error=error,
                outputs={"manifest": f"judgements/{judge_run_id}/manifest.json"},
            )
        )

    status("running", "preflight", "checking")
    pre: Preflight = await run_preflight(
        store=store,
        profile=profile,
        run_ids=run_ids,
        run_type=run_type,
        baseline=baseline,
        gateway=gateway_check,
        extra_problems=preflight_problems,
    )
    if pre.refused:
        refused: JudgeManifest = manifest(
            "stopped",
            stop_reason="preflight_refused",
            gate=_unusable(),
            ended_at=clock(),
            warnings=[f"refused: {p}" for p in pre.problems] + pre.warnings,
        )
        store.write_judge_manifest(refused)
        status("stopped", "preflight", "refused", error="preflight_refused")
        return refused
    assert dataset is not None
    carried: list[ModelUse] = list(previous.models) if previous else []
    store.write_judge_manifest(manifest("running", warnings=pre.warnings, models=carried))

    budgets = profile.budgets
    started: float = monotonic()
    stop: dict[str, str] = {}
    judgements: list[str] = judgements_of(profile)
    policy: PassPolicy = PassPolicy.from_profile(profile)
    resumed: int = 0
    wanted: dict[str, list[str]] = {
        run_id: [i for i in store.list_trajectory_ids(run_id) if i not in dataset.excluded] for run_id in run_ids
    }

    def over_budget() -> str | None:
        if slot_lost.is_set():
            return "slot_lost"
        if budgets.wall_minutes is not None and monotonic() - started > budgets.wall_minutes * 60:
            return "wall_time"
        if budgets.llm_calls is not None and _calls(models) >= budgets.llm_calls:
            return "budget_llm_calls"
        if budgets.decision_calls is not None and _calls(decision_models) >= budgets.decision_calls:
            return "budget_decision_calls"
        return None

    def finish_interrupted(reason: str) -> None:
        usage: list[ModelUse] = merge_model_use(carried, _model_use([*models, *decision_models]))
        store.write_judge_manifest(
            manifest(
                "stopped", stop_reason=reason, gate=_unusable(), ended_at=clock(), models=usage, warnings=pre.warnings
            )
        )
        status("stopped", "judge", reason, error=reason)

    try:
        for run_id in run_ids:
            done: set[str] = set(store.list_case_result_ids(judge_run_id, run_id))
            resumed += len([i for i in wanted[run_id] if i in done])
            todo: list[str] = [i for i in wanted[run_id] if i not in done]
            for start in range(0, len(todo), batch_size):
                blocked: str | None = over_budget()
                if blocked:
                    stop.setdefault("reason", blocked)
                    break
                batch: list[str] = todo[start : start + batch_size]
                await run_judging(
                    store=store,
                    judge_run_id=judge_run_id,
                    run_id=run_id,
                    dataset_name=dataset.name,
                    dataset_version=dataset.version,
                    judges=judges,
                    policy=policy,
                    concurrency=concurrency,
                    case_ids=batch,
                    judgements=judgements,
                )
                status("running", "judge", f"run {run_id}: {start + len(batch)}/{len(todo)} cases")
            if stop:
                break
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit) as interrupt:  # SIGTERM arrives as SystemExit
        finish_interrupted("cancelled" if isinstance(interrupt, asyncio.CancelledError) else "interrupted")
        raise
    except Exception as error:
        usage = merge_model_use(carried, _model_use([*models, *decision_models]))
        store.write_judge_manifest(manifest("failed", ended_at=clock(), models=usage, warnings=pre.warnings))
        status("failed", "judge", "failed", error=type(error).__name__)
        raise

    status("running", "aggregate", "reading the stored results")
    rows: list[CaseRow] = [
        row for run_id in run_ids for row in load_rows(store, judge_run_id, run_id, dataset.name, dataset.version)
    ]
    cases: int = sum(len(ids) for ids in wanted.values())
    not_judged: int = cases - len(rows)
    errors: int = sum(1 for r in rows if r.result.could_not_evaluate) + not_judged
    error_rate: float | None = errors / cases if cases else None
    judged: int = sum(1 for r in rows if r.passed is not None)

    kinds: list[str] = ["overall", *[s for s in profile.slices if s != "overall"]]
    slices: dict[str, SliceStats] = aggregate(rows, kinds) if rows else {}
    comparison: Comparison | None = None
    baseline_overall: SliceStats | None = None
    if baseline is not None and rows:
        base_manifest: JudgeManifest = store.read_judge_manifest(baseline)
        base_rows: list[CaseRow] = [
            row
            for run_id in base_manifest.run_ids
            for row in load_rows(store, baseline, run_id, dataset.name, dataset.version)
        ]
        comparison = compare_runs(base_rows, rows)
        baseline_overall = aggregate_slice("overall", base_rows)

    reason: str | None = stop.get("reason")
    if reason is None and error_rate is not None and error_rate > budgets.judging_error_limit:
        reason = "judging_error_rate"
    notes: list[str] = list(pre.warnings)
    audit: AuditSummary | None = audit_summary(rows, profile.calibration.drift_min_agreement)
    if audit is not None:
        notes += [
            f"audit: {j} agrees with the LLM on {audit.by_judgement[j]} of {audit.pairs_by_judgement[j]} audited "
            f"verdicts, below {profile.calibration.drift_min_agreement}: run it on the LLM tier until calibrated again"
            for j in audit.demote
        ]
    calibrated: list[CalibrationRecord] = []
    if run_type == "calibration" and reason is None and rows:
        calibrated = _calibrate(store, judge_run_id, profile, started_by, clock)
        notes += [_describe(record) for record in calibrated]
    gate: GateResult
    if reason is not None or not rows:
        gate = _unusable()
    elif run_type == "calibration":
        gate = _calibration_gate(calibrated)
    else:
        gate = evaluate_gates(profile.gates, slices.get("overall"), comparison=comparison, baseline=baseline_overall)
    state: RunState = "stopped" if stop else "finished"
    usage = merge_model_use(carried, _model_use([*models, *decision_models]))
    counts: dict[str, int] = {
        "runs": len(run_ids),
        "cases": cases,
        "judged": judged,
        "could_not_evaluate": errors,
        "not_judged": not_judged,
        "resumed": resumed,
        "estimated_llm_calls": pre.estimated_llm_calls,
        "estimated_decision_calls": pre.estimated_decision_calls,
        "calibration_records": len(calibrated),
    }
    summary: JudgeSummary = JudgeSummary(
        judge_run_id=judge_run_id,
        run_ids=run_ids,
        cases=cases,
        judged=judged,
        could_not_evaluate=cases - judged,
        judging_error_rate=error_rate,
        slices=slices,
        baseline=baseline,
        comparison=comparison,
        audit=audit,
        gate=gate,
    )
    store.write_judge_summary(summary)
    final: JudgeManifest = manifest(
        state,
        ended_at=clock(),
        stop_reason=reason,
        counts=counts,
        judging_error_rate=error_rate,
        gate=gate,
        models=usage,
        warnings=notes,
    )
    store.write_judge_manifest(final)
    store.write_judge_profile(judge_run_id, profile)  # so that a report can be rebuilt later from the store alone
    if tracing is not None and rows:
        experiments = sink.experiments(store, final) if sink is not None else None
        final = _publish_traces(store, tracing, final, experiments)
        if sink is not None:
            final = _publish_sink(store, sink, final)
    if reports and rows:
        final = _publish_reports(store, final, baseline)
    status(state, "done", f"{judged}/{cases} cases judged; gate {gate.status}", error=reason)
    return final


def _publish_reports(store: Store, manifest: JudgeManifest, baseline: str | None) -> JudgeManifest:
    """Render the reports of the run. A failure to render never changes the gate: it is recorded as a warning."""

    from ..report import publish_reports

    written: list[str]
    warnings: list[str] = list(manifest.warnings)
    try:
        try:
            written = publish_reports(store, manifest.judge_run_id, baseline=baseline)
        except ImportError:  # openpyxl is the ``excel`` extra
            written = publish_reports(store, manifest.judge_run_id, baseline=baseline, xlsx=False)
            warnings.append("reports: report.xlsx was not rendered (the excel extra is not installed)")
    except Exception as error:
        written = []
        warnings.append(f"reports: not rendered ({type(error).__name__})")
    updated: JudgeManifest = manifest.model_copy(update={"reports": written, "warnings": warnings})
    store.write_judge_manifest(updated)
    return updated


def _calibrate(
    store: Store, judge_run_id: str, profile: Profile, started_by: str, clock: Callable[[], datetime]
) -> list[CalibrationRecord]:
    """The records of a calibration run: one per judgement with a decision step, on people's labels if stored."""

    from ..calibration import calibrate

    return calibrate(store, judge_run_id, profile, created_by=started_by, now=clock)


def _describe(record: CalibrationRecord) -> str:
    verdict: str = "passed" if record.passed else "did not pass"
    return (
        f"calibration {record.id} ({record.judgement}): {verdict}, band {list(record.band)}, "
        f"{record.measures.labels} labels from {record.label_source}"
    )


def _calibration_gate(records: list[CalibrationRecord]) -> GateResult:
    """``fail`` if a decision model did not pass, ``inconclusive`` while a record rests on the LLM's labels."""

    status: GateStatus = "pass"
    if any(not r.passed for r in records):
        status = "fail"
    elif any(r.label_source == "llm" for r in records):
        status = "inconclusive"
    return GateResult(status=status, checks=[])


def _publish_sink(store: Store, sink: Any, manifest: JudgeManifest) -> JudgeManifest:
    """Write the scores, the dataset mirror and the dataset runs to Langfuse. Never fails the run."""

    warnings: list[str] = list(manifest.warnings)
    counts: dict[str, int] = dict(manifest.counts)
    try:
        report = sink.publish(store, manifest)
        counts.update(report.counts())
        warnings += report.warnings
    except Exception as error:
        warnings.append(f"langfuse sink: not written ({type(error).__name__}); S3 has everything")
    updated: JudgeManifest = manifest.model_copy(update={"counts": counts, "warnings": warnings})
    store.write_judge_manifest(updated)
    return updated


def _publish_traces(store: Store, tracing: Any, manifest: JudgeManifest, experiments: Any = None) -> JudgeManifest:
    """Send the traces of the run to Langfuse. An export failure is a warning with a count, not a failed run."""

    from ..tracing import publish_traces

    warnings: list[str] = list(manifest.warnings)
    counts: dict[str, int] = dict(manifest.counts)
    before: int = tracing.failures
    try:
        counts["traced_cases"] = publish_traces(store, tracing, manifest.judge_run_id, experiments=experiments)
    except Exception as error:
        warnings.append(f"traces: not sent ({type(error).__name__}); S3 has everything")
    lost: int = tracing.failures - before
    if lost:
        warnings.append(f"traces: {lost} spans could not be exported to Langfuse; S3 has everything")
    counts["trace_export_failures"] = lost
    updated: JudgeManifest = manifest.model_copy(update={"counts": counts, "warnings": warnings})
    store.write_judge_manifest(updated)
    return updated
