"""Converting the records of the old ``results.jsonl``: the converted run gives the old numbers, and bad records are refused."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from test_judge_experiment import friendly_model
from test_metrics_parity import DATA, POLICY, expected_metrics

from agentic_eval_pylib.convert import (
    ConvertError,
    OldCase,
    convert_record,
    facts_from_old,
    read_old_results,
    write_old_run,
)
from agentic_eval_pylib.judge import LlmJudges, run_judging
from agentic_eval_pylib.metrics import compute_metrics, judge_case
from agentic_eval_pylib.store import LocalBackend, Store

OLD = Path(__file__).parent / "fixtures" / "metrics" / "old_results.jsonl"
RECORDS: list[dict[str, Any]] = [json.loads(line) for line in OLD.read_text().splitlines() if line.strip()]
CASES: list[OldCase] = read_old_results(OLD, "old-run")


def test_every_record_converts_and_keeps_its_identity() -> None:
    assert len(CASES) == 8 == len(RECORDS)
    for record, item in zip(RECORDS, CASES, strict=True):
        assert item.case.id == record["case_id"] == item.trajectory.case_id and item.trajectory.run_id == "old-run"
        assert item.trajectory.conversation_id == record["run"]["conversation_id"]
        assert item.trajectory.stop_reason == record["run"]["stop_reason"]
        assert len(item.trajectory.turns) == len(record["run"]["turns"])
        assert item.trajectory.golden_answer_hash == item.case.golden_answer_hash
        assert item.facts is not None and item.facts.case_id == item.case.id


@pytest.mark.parametrize("index", range(8))
def test_the_converted_run_gives_the_numbers_the_old_code_gave(index: int) -> None:
    item, scenario = CASES[index], DATA["scenarios"][index]
    metrics = compute_metrics(item.trajectory, item.case, item.facts, item.verdicts)
    for name, expected in expected_metrics(scenario["old_row"]).items():
        if expected is None:
            assert metrics[name] is None, name
        else:
            assert metrics[name] == pytest.approx(expected, abs=1e-9), name
    row = judge_case(
        judge_run_id="j",
        trajectory=item.trajectory,
        case=item.case,
        facts=item.facts,
        verdicts=item.verdicts,
        policy=POLICY,
    )
    assert row.passed is scenario["old_row"]["pass"]


def test_turns_keep_their_replies_and_the_app_trace() -> None:
    mixed = next(c for c in CASES if c.case.id == "5")
    assert [t.outcome for t in mixed.trajectory.turns] == ["clarification", "clarification", "answer"]
    replies = [t.reply for t in mixed.trajectory.turns]
    assert [r.kind if r else None for r in replies] == ["option", "value", None]
    assert replies[0] is not None and replies[0].option_index == 0 and replies[0].reply == "A"
    first = mixed.trajectory.turns[0]
    assert first.clarification is not None and first.clarification.options == ["A", "B"]
    assert first.app_version == "synthetic-1" and first.state_source == "store"


def test_old_annotations_become_reference_facts() -> None:
    unreviewed = facts_from_old(
        {
            "case_id": "1",
            "golden_answer_hash": "0" * 16,
            "answer_type": "documented",
            "facts": [{"id": "f1", "text": "SYNTHETIC"}],
            "reviewed": False,
            "model": "m",
        }
    )
    assert unreviewed.reviewed is False and unreviewed.facts[0].review == "proposed" and unreviewed.model == "m"
    reviewed = facts_from_old(
        {
            "case_id": "1",
            "golden_answer_hash": "0" * 16,
            "answer_type": "contact",
            "expected_department": "SYNTHETIC Department",
            "facts": [],
            "reviewed": True,
        }
    )
    assert reviewed.reviewed is True and reviewed.expected_department == "SYNTHETIC Department" and reviewed.facts == []


def test_old_judgements_become_verdicts_in_the_conventions() -> None:
    gaps = next(c for c in CASES if c.case.id == "1")
    by_judgement: dict[str, list[Any]] = {}
    for v in gaps.verdicts:
        by_judgement.setdefault(v.judgement, []).append(v)
    assert len(by_judgement["fact_support"]) == 6 * 3  # every chunk and every fact
    supported = {(v.subject, v.source) for v in by_judgement["fact_support"] if v.value}
    assert supported == {("f1", "k2"), ("f2", "k5")}
    assert [(v.subject, v.value) for v in by_judgement["fact_coverage"]] == [("f1", True), ("f2", False), ("f3", False)]
    assert [(v.subject, v.value, v.source) for v in by_judgement["faithfulness"]] == [
        ("c1", True, "b.pdf"),
        ("c2", False, None),
    ]
    assert by_judgement["correctness"][0].value == 3 and by_judgement["contradiction"][0].value is False
    assert all(v.tier == "llm" and v.model == "m" and v.impl == "ours" for v in gaps.verdicts)
    contact = next(c for c in CASES if c.case.id == "4")
    assert {v.judgement: v.value for v in contact.verdicts if v.judgement.startswith("contact")} == {
        "contact_routing": True,
        "contact_sensibility": 4,
    }


def test_a_record_without_judgements_or_annotation_still_converts() -> None:
    bare = {"case_id": "1", "run": RECORDS[0]["run"]}
    item = convert_record(bare, "r")
    assert item.facts is None and item.verdicts == [] and item.trajectory.case_id == "1"


def test_bad_records_are_refused_without_echoing_content() -> None:
    broken = json.loads(json.dumps(RECORDS[0]))
    del broken["run"]["turns"][0]["trace"]["outcome"]
    with pytest.raises(ConvertError) as caught:
        convert_record(broken, "r")
    assert "case 1" in str(caught.value) and "SYNTHETIC" not in str(caught.value)
    with pytest.raises(ConvertError, match="case \\?"):
        convert_record({"nothing": True}, "r")


def test_a_line_that_is_not_json_names_its_number(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(OLD.read_text().splitlines()[0] + "\n\nthis is not json SYNTHETIC-SECRET\n")
    with pytest.raises(ConvertError, match="line 3") as caught:
        read_old_results(path, "r")
    assert "SYNTHETIC-SECRET" not in str(caught.value)


def test_an_old_run_is_stored_without_the_cases_that_must_be_collected_again(tmp_path: Path) -> None:
    records = json.loads(json.dumps(RECORDS))
    records[1]["run"]["stop_reason"] = "target_error"
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    store = Store(LocalBackend(tmp_path / "store"))
    written = write_old_run(
        store,
        read_old_results(path, "old-run"),
        run_id="old-run",
        dataset_name="hr-old",
        dataset_version="v1",
        created_by="converter",
    )
    assert written == 7 and "2" not in store.list_trajectory_ids("old-run")
    assert len(store.read_cases("hr-old", "v1")) == 8 and store.read_dataset_version("hr-old", "v1").case_count == 8
    assert len(store.read_reference_facts("hr-old", "v1")) == 8


def test_a_converted_run_can_be_judged_by_the_new_judges(tmp_path: Path) -> None:
    store = Store(LocalBackend(tmp_path / "store"))
    write_old_run(store, CASES, run_id="old-run", dataset_name="hr-old", dataset_version="v1", created_by="converter")
    model = friendly_model()
    result = asyncio.run(
        run_judging(
            store=store,
            judge_run_id="j1",
            run_id="old-run",
            dataset_name="hr-old",
            dataset_version="v1",
            judges=LlmJudges(model),
            policy=POLICY,
        )
    )
    assert len(result.rows) == 8 and result.errors == {}  # the golden hashes of the old run match the dataset
    assert model.count("CorrectnessOut") == 6  # one per answered case; the guardrail and the cap have no answer
