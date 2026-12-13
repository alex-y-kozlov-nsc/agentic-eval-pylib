"""The store: typed access to datasets, runs, trajectories, judgements, the verdict cache and job status.

It knows the layout (``layout.py``) and the contracts, and nothing about where the bytes live (``Backend``).
Trajectories, case results and verdict cache entries are write-once: writing again is a no-op that returns False, which
is what makes a resumed run skip the work it already did.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel

from ..contracts import (
    CalibrationRecord,
    Case,
    CaseChange,
    CaseResult,
    DatasetVersion,
    JobStatus,
    JudgeManifest,
    JudgeSummary,
    LabelSet,
    ReferenceFacts,
    RunManifest,
    ScoreExport,
    TraceIndex,
    Trajectory,
    VerdictCacheEntry,
    Versioned,
    read_json,
)
from . import layout
from .backend import AlreadyExists, Backend, NotFound

if TYPE_CHECKING:
    from ..profile.models import Profile


class Store:
    def __init__(self, backend: Backend) -> None:
        self._b: Backend = backend

    # ---- helpers

    def _put_json(self, key: str, model: Versioned, *, overwrite: bool = True) -> bool:
        try:
            self._b.put(key, model.model_dump_json().encode("utf-8"), overwrite=overwrite)
        except AlreadyExists:
            return False
        return True

    def _get_json[V: Versioned](self, model: type[V], key: str) -> V:
        return read_json(model, self._b.get(key).decode("utf-8"))

    def _put_lines(self, key: str, items: Sequence[BaseModel]) -> None:
        text: str = "".join(item.model_dump_json() + "\n" for item in items)
        self._b.put(key, text.encode("utf-8"))

    def _get_lines[V: Versioned](self, model: type[V], key: str) -> list[V]:
        text: str = self._b.get(key).decode("utf-8")
        return [read_json(model, line) for line in text.splitlines() if line.strip()]

    @staticmethod
    def _names(prefixes: list[str], parent: str) -> list[str]:
        return [p[len(parent) :].rstrip("/") for p in prefixes]

    # ---- datasets

    def _assert_dataset_writable(self, name: str, version: str) -> None:
        key: str = layout.dataset_prefix(name, version) + layout.DATASET_JSON
        if self._b.exists(key) and self._get_json(DatasetVersion, key).status == "frozen":
            raise AlreadyExists(f"dataset version {name}/{version} is frozen")

    def write_dataset_version(self, dataset: DatasetVersion) -> None:
        """Write ``dataset.json``. A frozen version cannot be written again."""

        self._assert_dataset_writable(dataset.name, dataset.version)
        self._put_json(layout.dataset_prefix(dataset.name, dataset.version) + layout.DATASET_JSON, dataset)

    def read_dataset_version(self, name: str, version: str) -> DatasetVersion:
        return self._get_json(DatasetVersion, layout.dataset_prefix(name, version) + layout.DATASET_JSON)

    def list_dataset_versions(self, name: str) -> list[str]:
        parent: str = layout.dataset_versions_prefix(name)
        return self._names(self._b.list_prefixes(parent), parent)

    def write_cases(self, name: str, version: str, cases: Sequence[Case]) -> None:
        self._assert_dataset_writable(name, version)
        self._put_lines(layout.dataset_prefix(name, version) + layout.CASES_JSONL, cases)

    def read_cases(self, name: str, version: str) -> list[Case]:
        return self._get_lines(Case, layout.dataset_prefix(name, version) + layout.CASES_JSONL)

    def write_reference_facts(self, name: str, version: str, facts: Sequence[ReferenceFacts]) -> None:
        self._assert_dataset_writable(name, version)
        self._put_lines(layout.dataset_prefix(name, version) + layout.FACTS_JSONL, facts)

    def read_reference_facts(self, name: str, version: str) -> list[ReferenceFacts]:
        return self._get_lines(ReferenceFacts, layout.dataset_prefix(name, version) + layout.FACTS_JSONL)

    def write_dataset_source(self, name: str, version: str, file_name: str, data: bytes) -> None:
        """Keep the workbook a version was imported from (``source/<file name>``). Refused once frozen."""

        self._assert_dataset_writable(name, version)
        self._b.put(layout.dataset_source_key(name, version, file_name), data)

    def read_dataset_source(self, name: str, version: str, file_name: str) -> bytes:
        return self._b.get(layout.dataset_source_key(name, version, file_name))

    def list_dataset_sources(self, name: str, version: str) -> list[str]:
        prefix: str = layout.dataset_source_prefix(name, version)
        return [key[len(prefix) :] for key in self._b.list_keys(prefix)]

    def write_changes(self, name: str, version: str, changes: Sequence[CaseChange]) -> None:
        self._assert_dataset_writable(name, version)
        self._put_lines(layout.dataset_prefix(name, version) + layout.CHANGES_JSONL, changes)

    def read_changes(self, name: str, version: str) -> list[CaseChange]:
        return self._get_lines(CaseChange, layout.dataset_prefix(name, version) + layout.CHANGES_JSONL)

    # ---- runs (the Test User)

    def write_run_manifest(self, manifest: RunManifest) -> None:
        """Written when the run is planned and again when it ends, so it can be overwritten."""

        self._put_json(layout.run_manifest_key(manifest.run_id), manifest)

    def read_run_manifest(self, run_id: str) -> RunManifest:
        return self._get_json(RunManifest, layout.run_manifest_key(run_id))

    def list_runs(self) -> list[str]:
        return self._names(self._b.list_prefixes("runs/"), "runs/")

    def write_trajectory(self, trajectory: Trajectory) -> bool:
        """Write once. Returns False, and changes nothing, if this case already has a trajectory in this run."""

        return self._put_json(layout.trajectory_key(trajectory.run_id, trajectory.case_id), trajectory, overwrite=False)

    def read_trajectory(self, run_id: str, case_id: str) -> Trajectory:
        return self._get_json(Trajectory, layout.trajectory_key(run_id, case_id))

    def has_trajectory(self, run_id: str, case_id: str) -> bool:
        return self._b.exists(layout.trajectory_key(run_id, case_id))

    def list_trajectory_ids(self, run_id: str) -> list[str]:
        prefix: str = layout.trajectories_prefix(run_id)
        return [k[len(prefix) : -len(".json")] for k in self._b.list_keys(prefix) if k.endswith(".json")]

    def read_trajectories(self, run_id: str) -> Iterator[Trajectory]:
        for case_id in self.list_trajectory_ids(run_id):
            yield self.read_trajectory(run_id, case_id)

    # ---- judgements (the Judge)

    def write_judge_manifest(self, manifest: JudgeManifest) -> None:
        self._put_json(layout.judge_manifest_key(manifest.judge_run_id), manifest)

    def read_judge_manifest(self, judge_run_id: str) -> JudgeManifest:
        return self._get_json(JudgeManifest, layout.judge_manifest_key(judge_run_id))

    def list_judgements(self) -> list[str]:
        return self._names(self._b.list_prefixes("judgements/"), "judgements/")

    def write_judge_summary(self, summary: JudgeSummary) -> None:
        self._put_json(layout.judge_summary_key(summary.judge_run_id), summary)

    def read_judge_summary(self, judge_run_id: str) -> JudgeSummary:
        return self._get_json(JudgeSummary, layout.judge_summary_key(judge_run_id))

    def write_calibration(self, record: CalibrationRecord) -> None:
        self._put_json(layout.calibration_key(record.id), record)

    def read_calibration(self, calibration_id: str) -> CalibrationRecord:
        return self._get_json(CalibrationRecord, layout.calibration_key(calibration_id))

    def list_calibrations(self) -> list[str]:
        prefix: str = layout.calibrations_prefix()
        return [
            k[len(prefix) : -len(".json")]
            for k in self._b.list_keys(prefix)
            if k.endswith(".json") and "/" not in k[len(prefix) :]
        ]

    def write_labels(self, labels: LabelSet) -> None:
        self._put_json(layout.calibration_labels_key(labels.calibration_id), labels)

    def read_labels(self, calibration_id: str) -> LabelSet | None:
        try:
            return self._get_json(LabelSet, layout.calibration_labels_key(calibration_id))
        except NotFound:
            return None

    def write_trace_index(self, index: TraceIndex) -> None:
        self._put_json(layout.trace_index_key(index.judge_run_id), index)

    def read_trace_index(self, judge_run_id: str) -> TraceIndex | None:
        try:
            return self._get_json(TraceIndex, layout.trace_index_key(judge_run_id))
        except NotFound:
            return None

    def write_score_export(self, export: ScoreExport) -> None:
        self._put_json(layout.score_export_key(export.judge_run_id), export)

    def read_score_export(self, judge_run_id: str) -> ScoreExport | None:
        try:
            return self._get_json(ScoreExport, layout.score_export_key(judge_run_id))
        except NotFound:
            return None

    def has_calibration(self, calibration_id: str) -> bool:
        """Whether a calibration record of this id is stored (``calibrations/<id>.json``)."""

        return self._b.exists(layout.calibration_key(calibration_id))

    def write_judge_profile(self, judge_run_id: str, profile: Versioned) -> None:
        """The resolved profile of a judging run (names of variables only, no secrets), so a report can be rebuilt."""

        self._put_json(layout.judge_profile_key(judge_run_id), profile)

    def read_judge_profile(self, judge_run_id: str) -> Profile:
        from ..profile.models import Profile  # imported here: the profile package imports the contracts

        return self._get_json(Profile, layout.judge_profile_key(judge_run_id))

    def write_report_file(self, judge_run_id: str, file_name: str, data: bytes) -> str:
        """A rendered report (``report.xlsx``, ``report.html`` ...). Overwritten by a later render. Returns the key."""

        key: str = layout.report_key(judge_run_id, file_name)
        self._b.put(key, data, overwrite=True)
        return key

    def read_report_file(self, judge_run_id: str, file_name: str) -> bytes:
        return self._b.get(layout.report_key(judge_run_id, file_name))

    def list_report_files(self, judge_run_id: str) -> list[str]:
        prefix: str = layout.reports_prefix(judge_run_id)
        return [k[len(prefix) :] for k in self._b.list_keys(prefix)]

    def write_case_result(self, result: CaseResult) -> bool:
        """Write once. Returns False if this case was already judged in this judging run."""

        key: str = layout.case_result_key(result.judge_run_id, result.run_id, result.case_id)
        return self._put_json(key, result, overwrite=False)

    def read_case_result(self, judge_run_id: str, run_id: str, case_id: str) -> CaseResult:
        return self._get_json(CaseResult, layout.case_result_key(judge_run_id, run_id, case_id))

    def list_case_result_ids(self, judge_run_id: str, run_id: str) -> list[str]:
        prefix: str = layout.case_results_prefix(judge_run_id, run_id)
        return [k[len(prefix) : -len(".json")] for k in self._b.list_keys(prefix) if k.endswith(".json")]

    # ---- the verdict cache (content-addressed)

    def get_verdicts(self, key_hash: str) -> VerdictCacheEntry | None:
        try:
            return self._get_json(VerdictCacheEntry, layout.verdict_cache_key(key_hash))
        except NotFound:
            return None

    def put_verdicts(self, entry: VerdictCacheEntry) -> bool:
        """Write once under the hash of the inputs. Returns False if another worker already stored this entry."""

        return self._put_json(layout.verdict_cache_key(entry.key), entry, overwrite=False)

    # ---- jobs

    def write_job_status(self, status: JobStatus) -> None:
        self._put_json(layout.job_status_key(status.job_id), status)

    def read_job_status(self, job_id: str) -> JobStatus:
        return self._get_json(JobStatus, layout.job_status_key(job_id))

    def list_jobs(self) -> list[str]:
        return self._names(self._b.list_prefixes("jobs/"), "jobs/")
