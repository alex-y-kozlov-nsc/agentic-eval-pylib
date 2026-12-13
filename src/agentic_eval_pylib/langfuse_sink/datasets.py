"""The mirror of a dataset version in Langfuse, and the dataset runs that link our traces to it.

The dataset is named ``<dataset name>/<version>``. An item has the id of its case, so mirroring again overwrites
the same items and adds none. Input: the persona, the prior turns and the query. Expected output: the golden
answer and the live reference facts. Metadata: the case id, the answer type, the topic and the expected department.

A dataset run is named by the conversation run id. Each item of it links to the conversation trace of that case, and the
run carries the run-level scores (the pass rate and its interval, and the mean of each score metric).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..contracts import Case, ReferenceFacts, TraceIndex
from ..judge.rows import load_rows
from ..langfuse_facade.rest import LangfuseRest
from ..metrics.aggregate import aggregate_slice
from ..store import NotFound, Store
from .scores import score_id, score_name

RUN_SCORES: tuple[tuple[str, str, str], ...] = (
    # (score judgement, statistic, what it is)
    ("pass_rate", "hr_pass.rate", "share of judged cases that passed"),
    ("correctness_mean", "correctness.mean", "mean correctness level"),
    ("fact_coverage_mean", "fact_coverage.mean", "mean share of golden facts stated"),
    ("faithfulness_mean", "faithfulness.mean", "mean share of supported claims"),
)


def dataset_name(name: str, version: str) -> str:
    return f"{name}/{version}"


def item_id(name: str, version: str, case_id: str) -> str:
    """The id of a dataset item.

    Langfuse item ids are unique in the whole project, not in one dataset, so a case id alone would collide with
    the same case of another dataset or version (HTTP 409).
    """

    return f"{name}.{version}.{case_id}"


def item_of(case: Case, facts: ReferenceFacts | None, *, dataset: str, version: str) -> dict[str, Any]:
    live: list[dict[str, str]] = (
        [{"id": f.id, "text": f.text} for f in facts.facts if f.review != "deleted"] if facts else []
    )
    return {
        "datasetName": dataset,
        "id": item_id(dataset.rsplit("/", 1)[0], version, case.id),
        "input": {
            "persona": case.persona,
            "prior_turns": [{"role": m.role, "content": m.content} for m in case.prior_turns],
            "query": case.user_query,
        },
        "expectedOutput": {"golden_answer": case.golden_answer, "facts": live},
        "metadata": {
            "case_id": case.id,
            "answer_type": facts.answer_type if facts else None,
            "topic": case.topic,
            "expected_department": facts.expected_department if facts else None,
            "dataset_version": version,
        },
    }


def mirror_dataset(rest: LangfuseRest, store: Store, name: str, version: str) -> int:
    """Create the dataset and upsert one item per case. Returns the number of items written."""

    return mirror(rest, store, name, version)[0]


def mirror(rest: LangfuseRest, store: Store, name: str, version: str) -> tuple[int, str]:
    """``mirror_dataset`` that also returns the Langfuse id of the dataset (an experiment names the dataset by it)."""

    info = store.read_dataset_version(name, version)
    target: str = dataset_name(name, version)
    created: dict[str, Any] = rest.upsert_dataset(
        target, f"{name} {version}", {"status": info.status, "content_hash": info.content_hash}
    )
    try:
        facts: dict[str, ReferenceFacts] = {f.case_id: f for f in store.read_reference_facts(name, version)}
    except NotFound:
        facts = {}
    written: int = 0
    for case in store.read_cases(name, version):
        rest.upsert_dataset_item(item_of(case, facts.get(case.id), dataset=target, version=version))
        written += 1
    return written, str(created.get("id") or "")


@dataclass
class RunLinks:
    run_items: int = 0
    run_scores: int = 0


def link_runs(
    rest: LangfuseRest,
    store: Store,
    *,
    judge_run_id: str,
    run_ids: list[str],
    dataset: str,
    version: str,
    index: TraceIndex,
    environment: str | None,
) -> RunLinks:
    """One dataset run per conversation run: each case's conversation trace as an item, and the run-level scores."""

    links: RunLinks = RunLinks()
    by_key: dict[tuple[str, str], str] = {(e.run_id, e.case_id): e.conversation_trace_id for e in index.entries}
    target: str = dataset_name(dataset, version)
    for run_id in run_ids:
        run_db_id: str | None = None
        for case_id in sorted(c for (r, c) in by_key if r == run_id):
            made: dict[str, Any] = rest.create_run_item(
                {
                    "runName": run_id,
                    "runDescription": f"conversation run {run_id}, judged by {judge_run_id}",
                    "datasetItemId": item_id(dataset, version, case_id),
                    "traceId": by_key[(run_id, case_id)],
                    "metadata": {"judge_run_id": judge_run_id, "dataset": target},
                }
            )
            run_db_id = str(made.get("datasetRunId") or "") or run_db_id
            links.run_items += 1
        if run_db_id is None:
            continue
        stats = aggregate_slice("overall", load_rows(store, judge_run_id, run_id, dataset, version)).stats
        for judgement, stat_name, _ in RUN_SCORES:
            stat = stats.get(stat_name)
            if stat is None or stat.value is None:
                continue
            for suffix, value in (("", stat.value), ("_low", stat.low), ("_high", stat.high)):
                if value is None:
                    continue
                name: str = score_name(f"{judgement}{suffix}")
                body: dict[str, Any] = {
                    "id": score_id(judge_run_id, run_id, "run", name),
                    "name": name,
                    "value": float(value),
                    "dataType": "NUMERIC",
                    "datasetRunId": run_db_id,
                    "metadata": {"judge_run_id": judge_run_id, "n": stat.n, "implementation": "ours"},
                }
                if environment:
                    body["environment"] = environment
                rest.post_score(body)
                links.run_scores += 1
    return links
