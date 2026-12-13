"""What a report is built from: a judging run read back from the store.

Everything a report shows comes from stored objects (the manifest, the summary, the case results, the trajectories and
the reference facts), so a report can be rebuilt at any time, in a notebook or by a job, and always agrees with the
published numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import Case, JudgeManifest, JudgeSummary, ReferenceFacts, RunManifest, Trajectory
from ..judge.rows import load_rows
from ..metrics import CaseRow
from ..profile.models import Profile
from ..store import NotFound, Store


@dataclass(frozen=True)
class CaseDetail:
    """One judged case with its conversation and its reference facts."""

    row: CaseRow
    case: Case
    facts: ReferenceFacts | None
    trajectory: Trajectory

    @property
    def key(self) -> tuple[str, str]:
        return self.row.result.run_id, self.row.case_id


@dataclass(frozen=True)
class ReportData:
    judge_run_id: str
    manifest: JudgeManifest
    summary: JudgeSummary
    profile: Profile | None
    runs: list[RunManifest]
    details: list[CaseDetail]

    @property
    def rows(self) -> list[CaseRow]:
        return [d.row for d in self.details]

    @property
    def accuracy_target(self) -> float:
        return self.profile.report.accuracy_target if self.profile is not None else 0.85


def load_report_data(store: Store, judge_run_id: str) -> ReportData:
    """Read a finished (or stopped) judging run. A missing summary or manifest raises ``NotFound``."""

    manifest: JudgeManifest = store.read_judge_manifest(judge_run_id)
    summary: JudgeSummary = store.read_judge_summary(judge_run_id)
    profile: Profile | None
    try:
        profile = store.read_judge_profile(judge_run_id)
    except NotFound:
        profile = None
    cases: dict[str, Case] = {c.id: c for c in store.read_cases(manifest.dataset.name, manifest.dataset.version)}
    try:
        facts: dict[str, ReferenceFacts] = {
            f.case_id: f for f in store.read_reference_facts(manifest.dataset.name, manifest.dataset.version)
        }
    except NotFound:
        facts = {}
    runs: list[RunManifest] = []
    details: list[CaseDetail] = []
    for run_id in manifest.run_ids:
        try:
            runs.append(store.read_run_manifest(run_id))
        except NotFound:
            pass  # a report of a judging run still works when the collect manifest was removed
        for row in load_rows(store, judge_run_id, run_id, manifest.dataset.name, manifest.dataset.version):
            details.append(
                CaseDetail(
                    row=row,
                    case=cases[row.case_id],
                    facts=facts.get(row.case_id),
                    trajectory=store.read_trajectory(run_id, row.case_id),
                )
            )
    return ReportData(
        judge_run_id=judge_run_id, manifest=manifest, summary=summary, profile=profile, runs=runs, details=details
    )
