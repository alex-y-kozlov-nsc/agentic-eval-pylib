"""The Langfuse sink of a judging run: scores on the traces, the dataset mirror, the dataset runs.

``publish`` never raises. A Langfuse that is down, or a request it refuses, costs a warning with a count; S3 has the
complete record either way (``sinks: [s3]`` does not even build this object). The first error stops the
sink: with an unreachable server every further call would wait for its timeout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..contracts import ExportedScore, JudgeManifest, ScoreExport, TraceIndex
from ..judge.rows import load_rows
from ..langfuse_facade.errors import LangfuseError
from ..langfuse_facade.rest import LangfuseRest
from ..store import NotFound, Store
from ..tracing.spans import ExperimentItem
from .datasets import dataset_name, item_of, link_runs, mirror
from .scores import case_scores


@dataclass
class SinkReport:
    scores: int = 0
    dataset_items: int = 0
    run_items: int = 0
    run_scores: int = 0
    warnings: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {
            "langfuse_scores": self.scores,
            "langfuse_dataset_items": self.dataset_items,
            "langfuse_run_items": self.run_items,
            "langfuse_run_scores": self.run_scores,
        }


class LangfuseSink:
    def __init__(self, rest: LangfuseRest, *, environment: str | None = None, include_text: bool = True) -> None:
        self._rest: LangfuseRest = rest
        self._environment: str | None = environment
        self._include_text: bool = include_text
        self._mirrored: dict[tuple[str, str], tuple[int, str]] = {}  # (name, version) -> (items, Langfuse dataset id)
        self._early_warnings: list[str] = []

    def _mirror(self, store: Store, name: str, version: str) -> tuple[int, str]:
        if (name, version) not in self._mirrored:
            self._mirrored[(name, version)] = mirror(self._rest, store, name, version)
        return self._mirrored[(name, version)]

    def experiments(self, store: Store, manifest: JudgeManifest) -> dict[tuple[str, str], ExperimentItem]:
        """What each conversation trace needs to be an item of an experiment.

        That is the dataset's Langfuse id, the item and its expected output. The dataset is mirrored first, because its
        id is needed before the traces are sent. Never raises: a Langfuse that cannot be reached gives no experiment
        attributes and a warning in the sink's report.
        """

        name, version = manifest.dataset.name, manifest.dataset.version
        try:
            _, dataset_id = self._mirror(store, name, version)
            facts = {f.case_id: f for f in store.read_reference_facts(name, version)}
        except (LangfuseError, NotFound) as error:
            self._early_warnings.append(
                f"langfuse sink: no experiment attributes ({type(error).__name__}); S3 has everything"
            )
            return {}
        cases = {c.id: c for c in store.read_cases(name, version)}
        out: dict[tuple[str, str], ExperimentItem] = {}
        for run_id in manifest.run_ids:
            for case_id, case in cases.items():
                item = item_of(case, facts.get(case_id), dataset=dataset_name(name, version), version=version)
                out[(run_id, case_id)] = ExperimentItem(
                    run_id, run_id, dataset_id, str(item["id"]), item["expectedOutput"]
                )
        return out

    def publish(self, store: Store, manifest: JudgeManifest) -> SinkReport:
        report: SinkReport = SinkReport(warnings=list(self._early_warnings))
        index: TraceIndex | None = store.read_trace_index(manifest.judge_run_id)
        if index is None:
            report.warnings.append("langfuse sink: the traces were not sent, so there is nothing to attach scores to")
            return report
        try:
            report.dataset_items = self._mirror(store, manifest.dataset.name, manifest.dataset.version)[0]
            self._scores(store, manifest, index, report)
            links = link_runs(
                self._rest, store, judge_run_id=manifest.judge_run_id, run_ids=manifest.run_ids,
                dataset=manifest.dataset.name, version=manifest.dataset.version, index=index,
                environment=self._environment,
            )  # fmt: skip
            report.run_items, report.run_scores = links.run_items, links.run_scores
        except LangfuseError as error:
            report.warnings.append(
                f"langfuse sink: stopped after an error ({type(error).__name__}: {error}); S3 has everything"
            )
        return report

    def _scores(self, store: Store, manifest: JudgeManifest, index: TraceIndex, report: SinkReport) -> None:
        trace_of: dict[tuple[str, str], str] = {(e.run_id, e.case_id): e.conversation_trace_id for e in index.entries}
        for run_id in manifest.run_ids:
            for row in load_rows(store, manifest.judge_run_id, run_id, manifest.dataset.name, manifest.dataset.version):
                trace_id: str | None = trace_of.get((run_id, row.case_id))
                if trace_id is None:
                    continue
                for score in case_scores(row.result, include_text=self._include_text):
                    self._rest.post_score(score.body(trace_id=trace_id, environment=self._environment))
                    report.scores += 1

    def export_scores(self, store: Store, judge_run_id: str) -> int:
        """Copy the scores of the Langfuse judge (``hr.*.langfuse``) to S3. Returns how many were copied."""

        index: TraceIndex | None = store.read_trace_index(judge_run_id)
        if index is None:
            return 0
        by_trace: dict[str, tuple[str, str]] = {e.conversation_trace_id: (e.run_id, e.case_id) for e in index.entries}
        copied: list[ExportedScore] = []
        for score in self._rest.list_scores(traceId=",".join(sorted(by_trace))):
            if not str(score.get("name", "")).endswith(".langfuse"):
                continue
            subject: dict[str, Any] = score.get("subject") or {}
            # A rule's score is on an observation: its subject is the observation, with the trace beside it.
            trace_id: str = str(
                subject.get("traceId")
                or (subject.get("id") if subject.get("kind") == "trace" else None)
                or (score.get("metadata") or {}).get("target_trace_id")
                or score.get("traceId")
                or ""
            )
            if trace_id not in by_trace:
                continue
            run_id, case_id = by_trace[trace_id]
            copied.append(
                ExportedScore(
                    trace_id=trace_id, run_id=run_id, case_id=case_id, name=str(score["name"]),
                    value=score.get("value"),
                    data_type=score.get("dataType"), comment=score.get("comment"), metadata=score.get("metadata") or {},
                )
            )  # fmt: skip
        store.write_score_export(ScoreExport(judge_run_id=judge_run_id, scores=copied))
        return len(copied)
