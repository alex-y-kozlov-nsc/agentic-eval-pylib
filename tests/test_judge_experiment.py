"""The judge phase as a Strands Evals experiment: the store overlay, error rows, resume and the judging-error rate."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from strands.types.exceptions import ModelThrottledException
from strands_evals.types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE

from agentic_eval_pylib.contracts import Case, DatasetVersion, ReferenceFacts, Trajectory, Verdict
from agentic_eval_pylib.judge import LlmJudges, OverlayStore, StaleTrajectory, run_judging
from agentic_eval_pylib.judge.experiment import _row
from agentic_eval_pylib.metrics import PassPolicy
from agentic_eval_pylib.store import LocalBackend, NotFound, Store
from agentic_eval_pylib.testing.fake_judge_model import ScriptedJudgeModel

DATA: dict[str, Any] = json.loads((Path(__file__).parent / "fixtures" / "metrics" / "scenarios.json").read_text())
BY_NAME: dict[str, dict[str, Any]] = {s["name"]: s for s in DATA["scenarios"]}
NAME, VERSION, RUN = "hr-golden", "examples-1", "run-1"
POLICY = PassPolicy(
    conditions={
        "documented": ("correctness", "no_contradiction", "coverage"),
        "contact": ("correctness", "no_contradiction", "department_correct"),
        "mixed": ("correctness", "no_contradiction", "coverage", "department_correct"),
    }
)


def build_store(tmp_path: Path, names: tuple[str, ...] = ("all_covered", "guardrail", "contact_no_facts")) -> Store:
    store = Store(LocalBackend(tmp_path / "store"))
    scenarios = [BY_NAME[n] for n in names]
    store.write_dataset_version(
        DatasetVersion(
            name=NAME, version=VERSION, case_count=len(scenarios), created_at=datetime(2026, 11, 30, tzinfo=UTC)
        )
    )
    store.write_cases(NAME, VERSION, [Case.model_validate(s["case"]) for s in scenarios])
    store.write_reference_facts(NAME, VERSION, [ReferenceFacts.model_validate(s["facts"]) for s in scenarios])
    for s in scenarios:
        golden_hash = Case.model_validate(
            s["case"]
        ).golden_answer_hash  # the recorded fixtures carry a placeholder hash
        store.write_trajectory(
            Trajectory.model_validate(s["trajectory"] | {"run_id": RUN, "golden_answer_hash": golden_hash})
        )
    return store


def friendly_model(**override: Any) -> ScriptedJudgeModel:
    def coverage(user: str) -> dict[str, Any]:
        ids = [line[1 : line.index("]")] for line in user.splitlines() if line.startswith("[f")]
        return {"verdicts": [{"fact_id": i, "covered": True, "quote": "SYNTHETIC answer"} for i in ids]}

    handlers: dict[str, Any] = {
        "SupportOut": {"supports": []},
        "ClaimsOut": {"claims": ["SYNTHETIC answer"]},
        "ClaimSupportOut": {"verdicts": []},
        "CoverageOut": coverage,
        "ContradictionOut": {"contradicts": False, "details": []},
        "CorrectnessOut": {"score": 5, "reason": "ok"},
        "ContactOut": {"routed": True, "department_correct": True, "sensibility": 5, "reason": "ok"},
    }
    handlers.update(override)
    return ScriptedJudgeModel(**handlers)


def judging(store: Store, model: ScriptedJudgeModel, judge_run_id: str = "j1", **kw: Any) -> Any:
    return asyncio.run(
        run_judging(
            store=store,
            judge_run_id=judge_run_id,
            run_id=RUN,
            dataset_name=NAME,
            dataset_version=VERSION,
            judges=LlmJudges(model),
            policy=POLICY,
            **kw,
        )
    )


# ---- a normal pass


def test_judging_writes_a_case_result_per_case_with_verdicts_and_the_verdict_of_the_policy(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    result = judging(store, friendly_model())
    assert sorted(r.case_id for r in result.rows) == ["2", "4", "6"] and result.errors == {} and result.resumed == []
    by_id = {r.case_id: r for r in result.rows}
    assert by_id["2"].passed is True and by_id["6"].passed is False  # answered and correct; a guardrail gives no answer
    assert by_id["4"].passed is True  # a contact answer: routed to the right department
    stored = store.read_case_result("j1", RUN, "2")
    assert stored == by_id["2"].result and stored.judge_run_id == "j1" and stored.run_id == RUN
    judgements = {v.judgement for v in stored.verdicts}
    assert {"fact_support", "faithfulness", "fact_coverage", "contradiction", "correctness"} <= judgements
    assert "contact_routing" not in judgements  # a documented answer is not given to the contact judge
    assert "contact_routing" in {v.judgement for v in by_id["4"].result.verdicts}
    assert {v.judgement for v in by_id["6"].result.verdicts} <= {"fact_support"}  # unanswered: only the retrieval judge


def test_only_the_cases_that_have_a_trajectory_are_judged(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    result = judging(store, friendly_model(), case_ids=["2"])
    assert [r.case_id for r in result.rows] == ["2"]


def test_a_judging_run_resumes_and_does_not_judge_finished_cases_again(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    first_model = friendly_model()
    judging(store, first_model)
    again = friendly_model()
    result = judging(store, again)
    assert sorted(result.resumed) == ["2", "4", "6"] and result.rows == [] and again.calls == []


# ---- the store overlay: stored data must not override edited facts


def test_edited_facts_are_honoured_by_a_new_judging_run(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    first = friendly_model()
    judging(store, first, judge_run_id="j1", case_ids=["2"])
    old_text = "SYNTHETIC fact 1"
    assert any(old_text in user for name, _, user in first.calls if name == "CoverageOut")
    facts = {f.case_id: f for f in store.read_reference_facts(NAME, VERSION)}
    edited = facts["2"].model_copy(
        update={
            "facts": [
                facts["2"].facts[0].model_copy(update={"text": "SYNTHETIC fact one, EDITED by the reviewer"}),
                *facts["2"].facts[1:],
            ]
        }
    )
    store.write_reference_facts(
        NAME, VERSION, [edited if f.case_id == "2" else f for f in store.read_reference_facts(NAME, VERSION)]
    )
    second = friendly_model()
    judging(store, second, judge_run_id="j2", case_ids=["2"])
    coverage_prompts = [user for name, _, user in second.calls if name == "CoverageOut"]
    assert coverage_prompts and all(
        "EDITED by the reviewer" in u and "[f1] SYNTHETIC fact 1\n" not in u for u in coverage_prompts
    )
    support_prompts = [user for name, _, user in second.calls if name == "SupportOut"]
    assert support_prompts and all("EDITED by the reviewer" in u for u in support_prompts)


def test_a_deleted_fact_is_not_judged(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    facts = store.read_reference_facts(NAME, VERSION)
    gone = [
        f.model_copy(
            update={"facts": [x.model_copy(update={"review": "deleted"}) if x.id == "f3" else x for x in f.facts]}
        )
        if f.case_id == "2"
        else f
        for f in facts
    ]
    store.write_reference_facts(NAME, VERSION, gone)
    model = friendly_model()
    result = judging(store, model, case_ids=["2"])
    coverage = [v for v in result.rows[0].result.verdicts if v.judgement == "fact_coverage"]
    assert [v.subject for v in coverage] == ["f1", "f2"]


def test_a_trajectory_for_a_different_golden_answer_is_refused_and_not_scored(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    cases = store.read_cases(NAME, VERSION)
    store.write_cases(
        NAME,
        VERSION,
        [
            c.model_copy(update={"golden_answer": "SYNTHETIC a corrected golden answer"}) if c.id == "2" else c
            for c in cases
        ],
    )
    model = friendly_model()
    result = judging(store, model)
    assert sorted(r.case_id for r in result.rows) == ["4", "6"]
    assert result.errors == {"2": "the trajectory was collected for a different golden answer"}
    assert result.error_rate == pytest.approx(1 / 3) and result.cases == 3
    assert all(
        "corrected golden answer" not in user for _, _, user in model.calls
    )  # the stale case was not sent to a judge
    with pytest.raises(NotFound):  # no result is written for a refused case
        store.read_case_result("j1", RUN, "2")


def test_the_overlay_takes_expected_data_from_the_current_version(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    overlay = OverlayStore(store, RUN, NAME, VERSION)
    data = overlay.load("2")
    assert data is not None and data.name == "2" and data.expected_output == "SYNTHETIC golden answer 2"
    assert data.actual_output == "SYNTHETIC answer" and data.metadata is not None
    assert data.metadata["facts"]["facts"][0]["text"] == "SYNTHETIC fact 1"
    overlay.save("2", data)  # does nothing: our results are CaseResult objects
    assert overlay.load("2") == data
    assert (
        OverlayStore(store, "no-such-run", NAME, VERSION).load("2") is None
    )  # no trajectory: Strands would run the task
    store.write_cases(
        NAME, VERSION, [c.model_copy(update={"golden_answer": "changed"}) for c in store.read_cases(NAME, VERSION)]
    )
    stale = OverlayStore(store, RUN, NAME, VERSION)
    with pytest.raises(StaleTrajectory):
        stale.load("2")
    assert stale.refused["2"].startswith("the trajectory was collected for a different golden answer")


# ---- judging errors are counted and gated, never scored as 0


def test_a_judge_that_fails_leaves_the_case_unjudged_not_failed(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    model = friendly_model(CorrectnessOut=lambda user: (_ for _ in ()).throw(ModelThrottledException("busy")))
    result = judging(store, model)
    by_id = {r.case_id: r for r in result.rows}
    assert by_id["2"].passed is None and by_id["2"].result.could_not_evaluate == ["correctness"]
    assert by_id["2"].result.metrics["correctness"] is None  # not 0
    assert by_id["6"].passed is False  # an unanswered case is a real failure, not an error
    assert result.error_rate == pytest.approx(2 / 3)  # the two answered cases
    assert result.usable(0.7) is True and result.usable(0.5) is False


def test_the_error_rate_of_a_clean_run_is_zero_and_of_nothing_is_none(tmp_path: Path) -> None:
    result = judging(build_store(tmp_path), friendly_model())
    assert result.error_rate == 0 and result.usable(0.0) is True
    empty = judging(build_store(tmp_path / "other"), friendly_model(), case_ids=[])
    assert empty.error_rate is None and empty.usable(0.0) is True and empty.rows == []


# ---- the Strands rows


def verdict(judgement: str, value: Any = None, status: str = "ok") -> Verdict:
    return Verdict(judgement=judgement, status=status, value=value, tier="llm")  # type: ignore[arg-type]


def test_a_failed_judgement_is_a_flagged_not_applicable_row_and_never_a_score() -> None:
    row = _row([verdict("correctness", status="could_not_evaluate")], "correctness")
    assert row.label == NOT_APPLICABLE and row.not_applicable and row.could_not_evaluate and row.test_pass is False
    assert row.metadata is not None and row.metadata[COULD_NOT_EVALUATE] is True


def test_nothing_to_judge_is_a_not_applicable_row_that_does_not_fail() -> None:
    for verdicts in ([], [verdict("faithfulness", status="not_applicable")]):
        row = _row(verdicts, "faithfulness")
        assert row.not_applicable and not row.could_not_evaluate and row.test_pass is True


def test_a_judged_row_scores_the_judgement() -> None:
    assert _row([verdict("correctness", 4)], "correctness").score == pytest.approx(0.8)
    assert _row([verdict("contradiction", True)], "contradiction").score == 0.0
    assert _row([verdict("contradiction", False)], "contradiction").score == 1.0
    coverage = _row([verdict("fact_coverage", True), verdict("fact_coverage", False)], "fact_coverage")
    assert coverage.score == 0.5 and coverage.label == "JUDGED" and not coverage.not_applicable


def test_rows_without_a_verdict_leave_the_average_instead_of_counting_as_zero() -> None:
    from strands_evals.evaluators.evaluator import Evaluator

    rows = [
        _row([verdict("correctness", 5)], "correctness"),
        _row([verdict("correctness", status="could_not_evaluate")], "correctness"),
    ]
    score, _, _ = Evaluator._aggregate_dropping_na(rows)
    assert score == 1.0  # the failed row is not a 0.0 that would drag the case down to 0.5
    from agentic_eval_pylib.judge import JudgementEvaluator

    judge_evaluator = JudgementEvaluator(LlmJudges(ScriptedJudgeModel()), "correctness", {})
    assert judge_evaluator.aggregator(rows)[0] == 1.0 and judge_evaluator.get_name() == "correctness"
