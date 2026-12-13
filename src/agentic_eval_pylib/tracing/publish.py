"""Sending the traces of a whole judging run: the conversation and the judging of every case, from what is stored.

This is the publish step's Langfuse part. It reads the stored case results, trajectories and cases of a judging run,
emits both traces of each case, and flushes. It never raises for an export failure: the caller reads
``tracing.failures``.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..contracts import Case, JudgeManifest, TraceEntry, TraceIndex
from ..judge.rows import load_rows
from ..store import Store
from .setup import Tracing
from .spans import ExperimentItem, trace_conversation, trace_judging


def publish_traces(
    store: Store,
    tracing: Tracing,
    judge_run_id: str,
    *,
    include_content: bool = True,
    experiments: Mapping[tuple[str, str], ExperimentItem] | None = None,
) -> int:
    """Trace every judged case of ``judge_run_id``. Returns the number of cases traced."""

    manifest: JudgeManifest = store.read_judge_manifest(judge_run_id)
    cases: dict[str, Case] = {c.id: c for c in store.read_cases(manifest.dataset.name, manifest.dataset.version)}
    traced: int = 0
    entries: list[TraceEntry] = []
    for run_id in manifest.run_ids:
        for row in load_rows(store, judge_run_id, run_id, manifest.dataset.name, manifest.dataset.version):
            trajectory = store.read_trajectory(run_id, row.case_id)
            conversation = trace_conversation(
                tracing, trajectory, cases[row.case_id], dataset_version=manifest.dataset.version,
                include_content=include_content,
                experiment=(experiments or {}).get((run_id, row.case_id)),
            )  # fmt: skip
            judge = trace_judging(
                tracing, row.result, trajectory, judge_run_id=judge_run_id, judge_hash=manifest.profile.judge_hash,
                dataset_version=manifest.dataset.version, link=conversation, include_content=include_content,
            )  # fmt: skip
            entries.append(
                TraceEntry(
                    run_id=run_id, case_id=row.case_id, session_id=trajectory.conversation_id,
                    conversation_trace_id=f"{conversation.trace_id:032x}", judge_trace_id=f"{judge.trace_id:032x}",
                )
            )  # fmt: skip
            traced += 1
    store.write_trace_index(TraceIndex(judge_run_id=judge_run_id, entries=entries))
    tracing.flush()
    return traced
