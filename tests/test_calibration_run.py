"""A calibration run end to end: raw decisions with the LLM's audit, the label sheet, the record, and the preflight that uses it."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from openpyxl import load_workbook
from test_decision import BAND, E4B
from test_decision_protocol import decision_step, profile_with
from test_judge_protocol import RUN, metered

from agentic_eval_pylib.calibration import (
    calibrate,
    collect_items,
    export_label_sheet,
    import_label_sheet,
    plan_labelling,
)
from agentic_eval_pylib.contracts import CalibrationTargets, LabelSet
from agentic_eval_pylib.decision import build_judges
from agentic_eval_pylib.judge import judge_runs
from agentic_eval_pylib.judge.preflight import check_calibration
from agentic_eval_pylib.llm import GatewaySettings
from agentic_eval_pylib.profile import Profile
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing import FakeLiteLLM
from agentic_eval_pylib.testing.collected import build_collected_run

WHEN = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
EASY = CalibrationTargets(min_labels=1, kappa_min=-1, ece_max=1, escalation_rate_max=1, error_rate_max=1)


@pytest.fixture
def server() -> Any:
    fake = FakeLiteLLM(key="k", models=(E4B, "judge-model"))
    fake.url = fake.start()  # type: ignore[attr-defined]
    yield fake
    fake.stop()


def calibration_profile() -> Profile:
    profile = profile_with(
        contradiction=decision_step(calibration="cal-contradiction"),
        fact_coverage=decision_step(calibration="cal-fact_coverage"),
    )
    return profile.model_copy(update={"calibration": profile.calibration.model_copy(update={"targets": EASY})})


def calibration_run(tmp_path: Path, server: FakeLiteLLM, **kw: Any) -> tuple[Store, Any, Profile]:
    store = Store(LocalBackend(tmp_path / "store"))
    profile = calibration_profile()
    build_collected_run(store, profile, count=6)
    gateway = GatewaySettings(base_url=server.url, key_env="K", key="k", max_attempts=1)  # type: ignore[attr-defined]
    llm = metered()
    parts = build_judges(profile, gateway, store, calibration=True)
    parts.judges.model = llm  # type: ignore[assignment]
    parts.judges._plain.model = llm  # type: ignore[attr-defined]  # a scripted LLM, so the run is offline
    manifest = asyncio.run(
        judge_runs(
            store=store, profile=profile, judge_run_id="cal-run", run_ids=[RUN], judges=parts.judges, models=[llm],
            decision_models=list(parts.deciders.values()), run_type="calibration", job_id="cal-job", **kw,
        )
    )  # fmt: skip
    return store, manifest, profile


def test_a_calibration_run_keeps_every_decision_with_its_probability_and_judges_every_question_with_the_llm(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    server.noul["contradiction"] = 0.5  # exactly in the middle: a normal run would escalate it
    store, manifest, _ = calibration_run(tmp_path, server)
    results = [store.read_case_result("cal-run", RUN, i) for i in store.list_case_result_ids("cal-run", RUN)]
    decisions = [v for r in results for v in r.verdicts if v.judgement == "contradiction"]
    audits = [v for r in results for v in r.verdicts if v.judgement == "audit.contradiction"]
    assert len(decisions) == len(audits) == 6 and {v.tier for v in decisions} == {"decision"}  # none went to the LLM
    assert {v.probability for v in decisions} == {0.5} and {v.tier for v in audits} == {"llm"}
    assert {v.judgement for r in results for v in r.verdicts} >= {"audit.fact_coverage"}
    assert manifest.counts["calibration_records"] == 2 and manifest.state == "finished"
    assert sorted(store.list_calibrations()) == ["cal-contradiction", "cal-fact_coverage"]


def test_the_items_pair_each_decision_with_the_llms_verdict(tmp_path: Path, server: FakeLiteLLM) -> None:
    server.noul["c_f1"] = 0.03  # the decider says "not stated"; the scripted LLM says "stated"
    store, _, _ = calibration_run(tmp_path, server)
    items = collect_items(store, "cal-run", "fact_coverage")
    assert len(items) == 6 and {i.subject for i in items} == {"f1"}
    assert {(i.probability, i.decision, i.llm) for i in items} == {(0.03, False, True)} and all(
        i.disagrees for i in items
    )
    assert {i.checkpoint for i in items} == {f"fake-upstream-for-{E4B}"} and {i.rubric for i in items} == {
        "fact_coverage@1"
    }
    contradiction = collect_items(store, "cal-run", "contradiction")
    assert len(contradiction) == 6 and all(i.subject is None and i.llm is False for i in contradiction)


def test_the_provisional_record_rests_on_the_llms_labels_and_the_gate_asks_for_people(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    store, manifest, _ = calibration_run(tmp_path, server)
    assert manifest.gate.status == "inconclusive" and manifest.gate.exit_code == 3
    record = store.read_calibration("cal-contradiction")
    assert (record.label_source, record.passed, record.checkpoint) == ("llm", True, f"fake-upstream-for-{E4B}")
    assert record.dataset.name == "hr-golden" and record.judge_run_id == "cal-run" and record.created_by == ""
    assert any(w.startswith("calibration cal-contradiction (contradiction): passed") for w in manifest.warnings)


def test_a_record_that_misses_its_targets_fails_the_calibration_run(tmp_path: Path, server: FakeLiteLLM) -> None:
    server.noul["contradiction"] = (
        0.97  # the decider says "contradicts" and the LLM says not: they disagree on everything
    )
    store = Store(LocalBackend(tmp_path / "store"))
    build_collected_run(store, calibration_profile(), count=6)
    profile = calibration_profile().model_copy(
        update={
            "calibration": calibration_profile().calibration.model_copy(
                update={"targets": CalibrationTargets(min_labels=1, kappa_min=0.6)}
            )
        }
    )
    gateway = GatewaySettings(base_url=server.url, key_env="K", key="k", max_attempts=1)  # type: ignore[attr-defined]
    llm = metered()
    parts = build_judges(profile, gateway, store, calibration=True)
    parts.judges.model = llm  # type: ignore[assignment]
    parts.judges._plain.model = llm  # type: ignore[attr-defined]
    manifest = asyncio.run(
        judge_runs(
            store=store, profile=profile, judge_run_id="cal-bad", run_ids=[RUN], judges=parts.judges, models=[llm],
            decision_models=list(parts.deciders.values()), run_type="calibration",
        )
    )  # fmt: skip
    record = store.read_calibration("cal-contradiction")
    assert not record.passed and any(n.startswith("kappa") for n in record.notes)
    assert manifest.gate.status == "fail" and manifest.gate.exit_code == 1


def test_people_label_the_sample_and_the_record_uses_their_labels_with_their_weights(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    server.noul["c_f1"] = 0.03
    store, _, profile = calibration_run(tmp_path, server)
    items = collect_items(store, "cal-run", "fact_coverage")
    plan = plan_labelling(items, agreement_share=0.5, seed=1)
    assert len(plan) == 6 and all(w == 1.0 for _, w in plan)  # every question is a disagreement: all are labelled
    sheet = export_label_sheet(tmp_path / "labels.xlsx", plan)
    book = load_workbook(sheet)
    rows = book["Labels"]
    header = [c.value for c in rows[1]]
    for number in range(2, rows.max_row + 1):
        rows.cell(number, header.index("label") + 1, "yes")  # the people side with the LLM: the fact is stated
    book.save(sheet)
    labels = import_label_sheet(sheet, labeled_by="a reviewer", now=lambda: WHEN)
    store.write_labels(LabelSet(calibration_id="cal-fact_coverage", labels=labels))
    records = calibrate(store, "cal-run", profile, created_by="a reviewer", now=lambda: WHEN)
    record = next(r for r in records if r.judgement == "fact_coverage")
    assert (record.label_source, record.created_by, record.measures.labels) == ("human", "a reviewer", 6)
    assert record.measures.agreement == 0.0 and record.measures.weighted_items == pytest.approx(6.0)
    provisional = next(r for r in records if r.judgement == "contradiction")
    assert provisional.label_source == "llm"  # no labels were stored for the other calibration: the LLM's, flagged


def test_a_sampled_agreement_carries_the_weight_of_the_agreements_it_stands_for(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    store, _, profile = calibration_run(tmp_path, server)
    items = collect_items(store, "cal-run", "contradiction")  # the decider (0.93: contradicts) against the scripted LLM
    plan = plan_labelling(items, agreement_share=0.5, seed=1)
    assert sum(w for _, w in plan) == pytest.approx(len(items))  # six questions, whatever was drawn
    from agentic_eval_pylib.calibration import provisional_labels

    labels = [
        lb.model_copy(update={"weight": dict((i.case_id, w) for i, w in plan)[lb.case_id]})
        for lb in provisional_labels(items)
        if lb.case_id in {i.case_id for i, _ in plan}
    ]
    store.write_labels(LabelSet(calibration_id="cal-contradiction", labels=labels))
    record = calibrate(store, "cal-run", profile, now=lambda: WHEN)[0]
    assert record.measures.labels == len(plan) and record.measures.weighted_items == pytest.approx(6.0, abs=1e-3)


def test_the_record_then_opens_the_decision_tier_for_a_normal_run_and_a_changed_band_closes_it(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    store, _, profile = calibration_run(tmp_path, server)
    calibrate(store, "cal-run", profile, now=lambda: WHEN)  # provisional
    record = store.read_calibration("cal-contradiction")
    step = decision_step(calibration="cal-contradiction", band=list(record.band))
    ready = profile_with(contradiction=step)
    easy = ready.calibration.model_copy(update={"targets": EASY})
    ready = ready.model_copy(update={"calibration": easy})
    allowed = ready.model_copy(update={"calibration": easy.model_copy(update={"allow_provisional": True})})
    assert check_calibration(store, allowed, "full") == []
    assert check_calibration(store, ready, "full") != []  # the LLM's labels are not enough unless the profile says so
    moved = profile_with(contradiction=decision_step(calibration="cal-contradiction", band=[0.0, 1.0]))
    moved = moved.model_copy(update={"calibration": allowed.calibration})
    problems = check_calibration(store, moved, "full")
    assert len(problems) == 1 and "chose the band" in problems[0] and list(BAND) != [0.0, 1.0]
