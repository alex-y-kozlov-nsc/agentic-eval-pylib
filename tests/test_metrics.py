"""The pass policy, NOT_APPLICABLE and could-not-evaluate semantics, slices, the small-sample flag and the comparison of two runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_eval_pylib.contracts import Case, ReferenceFacts, Trajectory, Verdict
from agentic_eval_pylib.metrics import (
    CaseRow,
    PassPolicy,
    PolicyError,
    aggregate,
    compare_runs,
    judge_case,
    judging_error_rate,
    slice_rows,
)
from agentic_eval_pylib.profile import load_profile

DATA: dict[str, Any] = json.loads((Path(__file__).parent / "fixtures" / "metrics" / "scenarios.json").read_text())
BY_NAME: dict[str, dict[str, Any]] = {s["name"]: s for s in DATA["scenarios"]}
EXAMPLES = Path(__file__).parent.parent / "examples" / "profiles"
POLICY = PassPolicy(
    conditions={
        "documented": ("correctness", "no_contradiction", "coverage"),
        "contact": ("correctness", "no_contradiction", "department_correct"),
        "mixed": ("correctness", "no_contradiction", "coverage", "department_correct"),
    }
)


def row_of(
    name: str,
    *,
    drop: tuple[str, ...] = (),
    extra: list[dict[str, Any]] | None = None,
    policy: PassPolicy = POLICY,
    mutate: Any = None,
    case_id: str | None = None,
) -> CaseRow:
    scenario = json.loads(json.dumps(BY_NAME[name]))
    if mutate:
        mutate(scenario)
    verdicts = [v for v in scenario["verdicts"] if v["judgement"] not in drop] + (extra or [])
    if case_id:
        scenario["case"]["id"] = case_id
        scenario["trajectory"]["case_id"] = case_id
    return judge_case(
        judge_run_id="j",
        trajectory=Trajectory.model_validate(scenario["trajectory"]),
        case=Case.model_validate(scenario["case"]),
        facts=ReferenceFacts.model_validate(scenario["facts"]),
        verdicts=[Verdict.model_validate(v) for v in verdicts],
        policy=policy,
    )


def verdict(judgement: str, value: Any = None, status: str = "ok", subject: str | None = None) -> dict[str, Any]:
    return {"judgement": judgement, "subject": subject, "value": value, "status": status, "tier": "llm"}


# ---- the policy from the profile


def test_the_policy_comes_from_the_profile() -> None:
    policy = PassPolicy.from_profile(load_profile(EXAMPLES / "hr-full.yaml", environ={}).profile)
    assert policy.required("documented") == ("correctness", "no_contradiction", "coverage")
    assert policy.required("mixed") == ("correctness", "no_contradiction", "coverage", "department_correct")
    assert (policy.correctness_level, policy.coverage) == (4, 0.8)


def test_changing_the_profile_changes_the_verdict() -> None:
    strict = PassPolicy(conditions=POLICY.conditions, correctness_level=5)
    assert row_of("selection_and_retrieval_gaps").passed is False
    assert row_of("all_covered", policy=strict).passed is True  # correctness 5
    assert row_of("mixed_two_clarifications", policy=strict).passed is False
    lenient = PassPolicy(conditions={**POLICY.conditions, "documented": ("coverage",)}, coverage=0.3)
    assert row_of("selection_and_retrieval_gaps", policy=lenient).passed is True  # f1 of 3 states 0.33


def test_a_condition_needs_its_threshold() -> None:
    with pytest.raises(PolicyError, match="retrieval"):
        PassPolicy(conditions={"documented": ("retrieval",)})
    with pytest.raises(PolicyError, match="faithfulness"):
        PassPolicy(conditions={"documented": ("faithfulness",)})
    with pytest.raises(PolicyError, match="unknown condition"):
        PassPolicy(conditions={"documented": ("charm",)})
    assert PassPolicy(conditions={"documented": ("retrieval",)}, retrieval_recall=0.5).required("documented")
    with pytest.raises(PolicyError, match="no conditions"):
        POLICY.required("other")


def test_retrieval_and_faithfulness_conditions() -> None:
    policy = PassPolicy(
        conditions={"documented": ("coverage", "retrieval", "faithfulness")},
        retrieval_recall=0.5,
        faithfulness_share=0.5,
    )
    good = row_of("all_covered", policy=policy)  # f1..f3 all in the context, one supported claim of one
    assert good.passed is True and good.result.pass_conditions == {
        "coverage": True,
        "retrieval": True,
        "faithfulness": True,
    }
    gaps = row_of(
        "selection_and_retrieval_gaps", policy=policy
    )  # recall at the context is 1/3, 1 of 2 claims supported
    assert gaps.result.pass_conditions["retrieval"] is False and gaps.passed is False


# ---- NOT_APPLICABLE, could-not-evaluate, unanswered


def test_a_contact_answer_without_facts_skips_coverage() -> None:
    policy = PassPolicy(conditions={"contact": ("correctness", "coverage", "department_correct")})
    row = row_of("contact_no_facts", policy=policy)
    assert row.result.pass_conditions == {"correctness": True, "department_correct": True}  # coverage is not applicable
    assert row.passed is True and row.result.could_not_evaluate == []


def test_a_judge_that_says_not_applicable_is_skipped() -> None:
    policy = PassPolicy(conditions={"documented": ("correctness", "faithfulness")}, faithfulness_share=0.5)
    row = row_of(
        "all_covered", policy=policy, drop=("faithfulness",), extra=[verdict("faithfulness", status="not_applicable")]
    )
    assert row.result.pass_conditions == {"correctness": True} and row.passed is True


def test_a_judgement_that_never_ran_makes_the_case_unjudgeable_not_a_failure() -> None:
    row = row_of("all_covered", drop=("correctness",))
    assert row.passed is None and row.result.could_not_evaluate == ["correctness"]
    assert row.result.pass_conditions == {"no_contradiction": True, "coverage": True}


def test_a_judgement_that_failed_is_listed_and_blocks_the_verdict() -> None:
    row = row_of("all_covered", drop=("contradiction",), extra=[verdict("contradiction", status="could_not_evaluate")])
    assert row.passed is None and row.result.could_not_evaluate == ["contradiction"]
    assert row.result.metrics["contradiction"] is None


def test_a_failed_judgement_that_the_policy_does_not_need_is_still_listed_but_does_not_block() -> None:
    policy = PassPolicy(conditions={"documented": ("correctness",)})
    row = row_of(
        "all_covered", policy=policy, extra=[verdict("faithfulness", status="could_not_evaluate", subject="c9")]
    )
    assert row.passed is True and "faithfulness" in row.result.could_not_evaluate


def test_a_missing_fact_verdict_leaves_coverage_empty_and_blocks_it() -> None:
    def drop_f2(scenario: dict[str, Any]) -> None:
        scenario["verdicts"] = [
            v for v in scenario["verdicts"] if not (v["judgement"] == "fact_coverage" and v["subject"] == "f2")
        ]

    row = row_of("all_covered", mutate=drop_f2)
    assert row.result.metrics["fact_coverage"] is None and row.passed is None
    assert row.result.could_not_evaluate == ["fact_coverage"]


@pytest.mark.parametrize("name", ["guardrail", "clarification_cap"])
def test_an_unanswered_case_fails_every_condition(name: str) -> None:
    row = row_of(name)
    assert row.passed is False and row.result.could_not_evaluate == []
    assert set(row.result.pass_conditions.values()) == {False}


def test_a_deleted_fact_is_not_counted() -> None:
    def delete_f3(scenario: dict[str, Any]) -> None:
        scenario["facts"]["facts"][2]["review"] = "deleted"
        scenario["verdicts"] = [v for v in scenario["verdicts"] if v["subject"] != "f3"]

    row = row_of("all_covered", mutate=delete_f3)
    assert row.result.metrics["fact_coverage"] == 1.0 and row.result.metrics["attribution.facts"] == 2


def test_retrieval_is_not_available_when_support_was_never_judged() -> None:
    row = row_of("all_covered", drop=("fact_support",))
    assert row.result.metrics["retrieval.mrr"] is None and row.result.metrics["attribution.covered"] is None
    assert row.passed is True  # the default policy does not read retrieval


# ---- aggregation


def rows() -> list[CaseRow]:
    return [row_of(name) for name in BY_NAME]


def test_the_pass_rate_has_n_and_a_wilson_interval() -> None:
    stat = aggregate(rows())["overall"].stats["hr_pass.rate"]
    assert (stat.n, stat.value) == (8, pytest.approx(2 / 8))  # all_covered and contact_no_facts pass
    assert stat.low is not None and stat.high is not None and stat.low < 0.25 < stat.high
    assert stat.small is True


def test_a_slice_below_thirty_cases_is_small_and_thirty_is_not() -> None:
    many = [row_of("all_covered", case_id=f"c{i}") for i in range(30)]
    assert aggregate(many)["overall"].stats["hr_pass.rate"].small is False
    assert aggregate(many[:29])["overall"].stats["hr_pass.rate"].small is True


def test_cases_that_could_not_be_judged_leave_the_pass_rate_and_count_as_errors() -> None:
    mixed = [row_of("all_covered"), row_of("all_covered", drop=("correctness",), case_id="x"), row_of("guardrail")]
    overall = aggregate(mixed)["overall"]
    assert (overall.cases, overall.judged, overall.could_not_evaluate) == (3, 2, 1)
    assert overall.stats["hr_pass.rate"].n == 2 and overall.stats["hr_pass.rate"].value == 0.5
    assert judging_error_rate(mixed) == pytest.approx(1 / 3) and judging_error_rate([]) is None


def test_not_applicable_metrics_are_left_out_of_n() -> None:
    stats = aggregate(rows())["overall"].stats
    assert stats["contact.department_correct.rate"].n == 2  # only the two contact and mixed cases
    assert stats["fact_coverage.mean"].n == 5  # not the contact case (no facts), nor the guardrail and cap (unanswered)


def test_slices() -> None:
    r = rows()
    groups = slice_rows(r, ("overall", "single_turn", "multi_turn", "persona", "answer_type"))
    assert set(groups) == {
        "overall",
        "single_turn",
        "multi_turn",
        "persona:manager",
        "persona:professional",
        "answer_type:documented",
        "answer_type:contact",
        "answer_type:mixed",
    }
    assert len(groups["multi_turn"]) == 2 and len(groups["single_turn"]) == 6  # the two scenarios with clarifications
    assert sum(len(groups[f"persona:{p}"]) for p in ("manager", "professional")) == 8
    with pytest.raises(ValueError, match="unknown slice"):
        slice_rows(r, ("colour",))


def test_the_topic_slice_uses_the_cases_topic() -> None:
    def topic(label: str) -> Any:
        def mutate(scenario: dict[str, Any]) -> None:
            scenario["case"]["topic"] = label

        return mutate

    members = [
        row_of("all_covered", mutate=topic("leave"), case_id="a"),
        row_of("all_covered", mutate=topic("leave"), case_id="b"),
        row_of("all_covered", case_id="c"),
    ]  # the last has no topic
    stats = aggregate(members, ("overall", "topic"))
    assert set(stats) == {"overall", "topic:leave"} and stats["topic:leave"].cases == 2


def test_aggregation_is_deterministic() -> None:
    first, second = aggregate(rows(), ("overall", "persona")), aggregate(rows(), ("overall", "persona"))
    assert first == second


def test_means_have_bootstrap_intervals_and_percentiles_have_none() -> None:
    stats = aggregate(rows())["overall"].stats
    mean = stats["correctness.mean"]
    assert mean.low is not None and mean.low <= (mean.value or 0) <= (mean.high or 0)
    assert stats["cost.latency_p50_ms"].low is None and stats["cost.latency_p50_ms"].value is not None


def test_stop_reasons_are_shares_of_cases() -> None:
    stats = aggregate(rows())["overall"].stats
    assert stats["stop.answer"].value == pytest.approx(5 / 8) and stats["stop.guardrail"].value == pytest.approx(1 / 8)


# ---- comparing two runs


def test_a_run_compared_with_itself_has_no_change() -> None:
    r = rows()
    c = compare_runs(r, r)
    assert (c.pairs, c.only_first, c.only_second, c.p_value) == (8, 0, 0, 1.0)
    assert c.pass_delta.value == 0 and c.no_measurable_change is True
    assert c.skipped == []


def test_discordant_pairs_and_the_mcnemar_test() -> None:
    first = [row_of("all_covered", case_id=f"c{i}") for i in range(12)]
    second = [
        row_of("all_covered", case_id=f"c{i}") if i >= 10 else row_of("contradiction", case_id=f"c{i}")
        for i in range(12)
    ]
    c = compare_runs(first, second)
    assert (c.pairs, c.only_first, c.only_second, c.both_pass, c.both_fail) == (12, 10, 0, 2, 0)
    assert c.p_value == pytest.approx(2 / 1024) and c.pass_delta.value == pytest.approx(-10 / 12)
    assert c.pass_delta.measurable is True and c.no_measurable_change is False


def test_only_cases_judged_in_both_runs_are_compared() -> None:
    first = [
        row_of("all_covered", case_id="a"),
        row_of("all_covered", case_id="b"),
        row_of("all_covered", case_id="only-first"),
    ]
    second = [
        row_of("all_covered", case_id="a"),
        row_of("all_covered", drop=("correctness",), case_id="b"),
        row_of("all_covered", case_id="only-second"),
    ]
    c = compare_runs(first, second)
    assert c.pairs == 1 and c.skipped == ["b", "only-first", "only-second"]


def test_a_paired_score_difference_is_in_the_noise_or_not() -> None:
    low = [row_of("all_covered", case_id=f"c{i}") for i in range(10)]
    same = [row_of("all_covered", case_id=f"c{i}") for i in range(10)]
    assert compare_runs(low, same, metrics=["correctness"]).metrics["correctness"].measurable is False
    worse = [row_of("selection_and_retrieval_gaps", case_id=f"c{i}") for i in range(10)]
    delta = compare_runs(low, worse, metrics=["correctness"]).metrics["correctness"]
    assert delta.value == pytest.approx(-2.0) and delta.measurable is True and delta.n == 10


def test_a_metric_missing_in_one_run_is_not_paired() -> None:
    first = [row_of("all_covered", case_id=f"c{i}") for i in range(4)]
    second = [row_of("all_covered", drop=("fact_support",), case_id=f"c{i}") for i in range(4)]
    assert compare_runs(first, second, metrics=["retrieval.mrr"]).metrics["retrieval.mrr"].n == 0
