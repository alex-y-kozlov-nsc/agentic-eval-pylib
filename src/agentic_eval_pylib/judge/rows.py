"""The judged rows of a judging run, read back from the store.

A resumed judging run has results from earlier invocations, and a report is built from what is stored, not from what
this process computed. ``load_rows`` reads the stored ``CaseResult`` of every judged case of a run and adds what the
slices need from its trajectory, case and reference facts.
"""

from __future__ import annotations

from ..contracts import Case, ReferenceFacts, Trajectory
from ..metrics import CaseRow, row_of
from ..store import NotFound, Store


def load_rows(store: Store, judge_run_id: str, run_id: str, dataset_name: str, dataset_version: str) -> list[CaseRow]:
    """One row per stored result of ``run_id`` in the judging run, ordered by case id."""

    cases: dict[str, Case] = {c.id: c for c in store.read_cases(dataset_name, dataset_version)}
    try:
        facts: dict[str, ReferenceFacts] = {
            f.case_id: f for f in store.read_reference_facts(dataset_name, dataset_version)
        }
    except NotFound:
        facts = {}
    rows: list[CaseRow] = []
    for case_id in sorted(store.list_case_result_ids(judge_run_id, run_id)):
        case: Case | None = cases.get(case_id)
        if case is None:
            continue  # a result of a case that the dataset version no longer has; it is not part of this report
        trajectory: Trajectory = store.read_trajectory(run_id, case_id)
        rows.append(row_of(store.read_case_result(judge_run_id, run_id, case_id), trajectory, case, facts.get(case_id)))
    return rows
