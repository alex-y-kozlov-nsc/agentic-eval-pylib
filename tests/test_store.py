"""The high-level Store, on every backend: datasets, runs, judgements, the verdict cache and jobs."""

from __future__ import annotations

import json

import pytest
from factories import (
    T0,
    case,
    case_change,
    case_result,
    dataset_version,
    job_status,
    judge_manifest,
    reference_facts,
    run_manifest,
    trajectory,
    verdict_cache_entry,
)

from agentic_eval_pylib.contracts import UnsupportedSchemaVersion
from agentic_eval_pylib.store import AlreadyExists, Backend, NotFound, Store, layout


@pytest.fixture
def store(backend: Backend) -> Store:
    return Store(backend)


# ---------------------------------------------------------------- datasets


def test_a_dataset_round_trips(store: Store) -> None:
    draft = dataset_version().model_copy(update={"status": "draft", "content_hash": None})
    store.write_dataset_version(draft)
    store.write_cases("hr-golden", draft.version, [case()])
    store.write_reference_facts("hr-golden", draft.version, [reference_facts()])
    store.write_changes("hr-golden", draft.version, [case_change()])
    assert store.read_dataset_version("hr-golden", draft.version) == draft
    assert store.read_cases("hr-golden", draft.version) == [case()]
    assert store.read_reference_facts("hr-golden", draft.version) == [reference_facts()]
    assert store.read_changes("hr-golden", draft.version) == [case_change()]
    assert store.list_dataset_versions("hr-golden") == [draft.version]


def test_a_draft_can_be_rewritten_and_a_frozen_version_cannot(store: Store) -> None:
    draft = dataset_version().model_copy(update={"status": "draft", "content_hash": None})
    store.write_dataset_version(draft)
    store.write_cases("hr-golden", draft.version, [case()])
    store.write_cases("hr-golden", draft.version, [case(), case().model_copy(update={"id": "2"})])  # a draft changes
    assert len(store.read_cases("hr-golden", draft.version)) == 2

    store.write_dataset_version(dataset_version())  # draft -> frozen is allowed
    with pytest.raises(AlreadyExists, match="frozen"):
        store.write_cases("hr-golden", draft.version, [case()])
    with pytest.raises(AlreadyExists, match="frozen"):
        store.write_reference_facts("hr-golden", draft.version, [reference_facts()])
    with pytest.raises(AlreadyExists, match="frozen"):
        store.write_dataset_version(dataset_version().model_copy(update={"case_count": 1}))
    assert len(store.read_cases("hr-golden", draft.version)) == 2  # untouched


def test_reading_a_missing_dataset_raises_not_found(store: Store) -> None:
    with pytest.raises(NotFound):
        store.read_dataset_version("hr-golden", "nope")


# ---------------------------------------------------------------- runs


def test_the_run_manifest_can_be_written_at_plan_time_and_again_at_the_end(store: Store) -> None:
    planned = run_manifest().model_copy(update={"state": "planned", "ended_at": None})
    store.write_run_manifest(planned)
    assert store.read_run_manifest("run-1").state == "planned"
    store.write_run_manifest(run_manifest())
    assert store.read_run_manifest("run-1") == run_manifest()
    assert store.list_runs() == ["run-1"]


def test_a_trajectory_is_written_once_and_a_resumed_run_skips_it(store: Store) -> None:
    first = trajectory()
    assert store.write_trajectory(first) is True
    changed = first.model_copy(update={"stop_reason": "guardrail"})
    assert store.write_trajectory(changed) is False  # a resume does not replace the recorded conversation
    assert store.read_trajectory("run-1", "1") == first
    assert store.has_trajectory("run-1", "1") and not store.has_trajectory("run-1", "2")


def test_trajectories_are_listed_and_read_per_run(store: Store) -> None:
    for case_id in ("2", "10", "1"):
        store.write_trajectory(trajectory().model_copy(update={"case_id": case_id}))
    store.write_trajectory(trajectory().model_copy(update={"run_id": "run-2"}))
    assert store.list_trajectory_ids("run-1") == ["1", "10", "2"]
    assert [t.case_id for t in store.read_trajectories("run-1")] == ["1", "10", "2"]
    assert store.list_trajectory_ids("run-2") == ["1"]
    assert store.list_trajectory_ids("run-3") == []


# ---------------------------------------------------------------- judgements


def test_judge_manifest_and_case_results(store: Store) -> None:
    store.write_judge_manifest(judge_manifest())
    assert store.read_judge_manifest("judge-1") == judge_manifest()
    assert store.list_judgements() == ["judge-1"]
    assert store.write_case_result(case_result()) is True
    assert store.write_case_result(case_result().model_copy(update={"passed": False})) is False
    assert store.read_case_result("judge-1", "run-1", "1") == case_result()
    assert store.list_case_result_ids("judge-1", "run-1") == ["1"]


# ---------------------------------------------------------------- verdict cache


def test_the_verdict_cache_is_content_addressed_and_idempotent(store: Store) -> None:
    entry = verdict_cache_entry()
    assert store.get_verdicts(entry.key) is None
    assert store.put_verdicts(entry) is True
    assert store.put_verdicts(entry) is False  # another worker computed it first: no error, nothing changes
    assert store.get_verdicts(entry.key) == entry
    assert layout.verdict_cache_key(entry.key) == f"verdicts/{entry.key[:2]}/{entry.key}.json"


# ---------------------------------------------------------------- jobs


def test_job_status_is_overwritten_as_the_job_progresses(store: Store) -> None:
    store.write_job_status(job_status())
    later = job_status().model_copy(update={"state": "finished", "phase": "done", "updated_at": T0})
    store.write_job_status(later)
    assert store.read_job_status("job-1") == later
    assert store.list_jobs() == ["job-1"]
    assert "token" not in json.dumps(json.loads(later.model_dump_json())).lower()


# ---------------------------------------------------------------- safety


@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".hidden", "x" * 81])
def test_identifiers_are_checked_before_they_become_keys(store: Store, bad: str) -> None:
    with pytest.raises(ValueError, match="not a valid identifier") as info:
        store.write_trajectory(trajectory().model_copy(update={"run_id": bad}))
    assert bad not in str(info.value) or bad == ""


def test_an_object_with_an_unknown_schema_version_is_refused_on_read(store: Store, backend: Backend) -> None:
    payload = json.loads(trajectory().model_dump_json())
    payload["schema_version"] = 2
    backend.put(layout.trajectory_key("run-1", "1"), json.dumps(payload).encode("utf-8"))
    with pytest.raises(UnsupportedSchemaVersion, match="this library reads 1"):
        store.read_trajectory("run-1", "1")
