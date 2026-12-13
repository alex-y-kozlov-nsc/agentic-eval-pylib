"""Gates: held, violated with confidence, or undecided, at and around the threshold, with and without a baseline."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_eval_pylib.contracts import Comparison, Delta, SliceStats, Stat
from agentic_eval_pylib.metrics import evaluate_gates, is_known_metric, unknown_gate_metrics
from agentic_eval_pylib.profile.models import Gate


def overall(**stats: Stat) -> SliceStats:
    return SliceStats(slice="overall", cases=100, judged=100, could_not_evaluate=0, stats=dict(stats))


def stat(value: float | None, low: float | None = None, high: float | None = None, n: int = 100) -> Stat:
    return Stat(value=value, n=n, low=low, high=high)


def gate(**kw: Any) -> Gate:
    return Gate.model_validate({"metric": "hr_pass.rate", **kw})


def one(gates: list[Gate], slice_: SliceStats, **kw: Any) -> tuple[str, bool | None]:
    result = evaluate_gates(gates, slice_, **kw)
    return result.status, result.checks[0].passed


# ---- a gate on the point value: no interval to wait for


def test_a_point_gate_is_held_or_violated() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.86, 0.78, 0.92)})
    assert one([gate(min=0.85)], sl) == ("pass", True)
    assert one([gate(min=0.90)], sl) == ("fail", False)


def test_a_point_exactly_at_the_threshold_is_held() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.85, 0.7, 0.9)})
    assert one([gate(min=0.85)], sl) == ("pass", True)
    assert one([gate(max=0.85)], sl) == ("pass", True)


# ---- a gate on the lower bound of the interval


def test_a_lower_bound_above_the_threshold_holds() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.92, 0.86, 0.96)})
    result = evaluate_gates([gate(min=0.85, use="ci_lower_95")], sl)
    assert result.status == "pass" and result.checks[0].observed == 0.86 and result.checks[0].bound == "ci_lower_95"


def test_a_lower_bound_exactly_at_the_threshold_holds() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.92, 0.85, 0.96)})
    assert one([gate(min=0.85, use="ci_lower_95")], sl) == ("pass", True)


def test_an_interval_that_contains_the_threshold_is_inconclusive_not_a_failure() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.84, 0.75, 0.91)})  # the point is below 0.85, the interval reaches above it
    result = evaluate_gates([gate(min=0.85, use="ci_lower_95")], sl)
    assert result.status == "inconclusive" and result.exit_code == 3
    assert result.checks[0].passed is None and "interval" in result.checks[0].note


def test_an_interval_wholly_below_the_threshold_is_a_failure() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.70, 0.62, 0.78)})
    result = evaluate_gates([gate(min=0.85, use="ci_lower_95")], sl)
    assert result.status == "fail" and result.exit_code == 1


def test_an_interval_whose_top_is_exactly_the_threshold_is_inconclusive() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.80, 0.70, 0.85)})
    assert one([gate(min=0.85, use="ci_lower_95")], sl) == ("inconclusive", None)


def test_a_maximum_on_the_upper_bound_mirrors_the_minimum() -> None:
    gate_ = gate(metric="contradiction.rate", max=0.05, use="ci_upper_95")
    assert one([gate_], overall(**{"contradiction.rate": stat(0.02, 0.01, 0.05)})) == ("pass", True)
    assert one([gate_], overall(**{"contradiction.rate": stat(0.05, 0.03, 0.09)})) == ("inconclusive", None)
    assert one([gate_], overall(**{"contradiction.rate": stat(0.12, 0.08, 0.16)})) == ("fail", False)


# ---- what cannot be decided


def test_a_metric_with_no_cases_is_inconclusive() -> None:
    sl = overall(**{"hr_pass.rate": stat(None, n=0)})
    result = evaluate_gates([gate(min=0.85)], sl)
    assert result.status == "inconclusive" and result.checks[0].note == "no case measures this metric"


def test_a_missing_metric_is_inconclusive() -> None:
    assert one([gate(min=0.85)], overall()) == ("inconclusive", None)
    assert evaluate_gates([gate(min=0.85)], None).status == "inconclusive"


def test_a_metric_without_an_interval_cannot_be_held_on_a_bound() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.9)})
    result = evaluate_gates([gate(min=0.85, use="ci_lower_95")], sl)
    assert result.status == "inconclusive" and result.checks[0].note == "this metric has no interval"


# ---- the drop against a baseline


def comparison(delta: Delta, **metrics: Delta) -> Comparison:
    return Comparison(
        pairs=100,
        only_first=3,
        only_second=1,
        both_pass=80,
        both_fail=16,
        p_value=0.6,
        pass_delta=delta,
        metrics=dict(metrics),
    )


def drop_gate(**kw: Any) -> Gate:
    return Gate.model_validate(
        {"metric": "hr_pass.rate", "max_drop": 0.03, "against": "baseline", "paired": True, **kw}
    )


def test_a_paired_drop_within_the_limit_even_at_its_worst_is_held() -> None:
    cmp_ = comparison(Delta(value=-0.01, n=100, low=-0.03, high=0.01))  # the drop is at most 0.03
    result = evaluate_gates([drop_gate()], overall(), comparison=cmp_)
    assert result.status == "pass" and result.checks[0].observed == pytest.approx(0.03)


def test_a_paired_drop_that_may_exceed_the_limit_is_inconclusive() -> None:
    cmp_ = comparison(Delta(value=-0.02, n=100, low=-0.06, high=0.02))
    result = evaluate_gates([drop_gate()], overall(), comparison=cmp_)
    assert result.status == "inconclusive" and result.checks[0].passed is None


def test_a_paired_drop_that_exceeds_the_limit_even_at_its_best_is_a_failure() -> None:
    cmp_ = comparison(Delta(value=-0.08, n=100, low=-0.12, high=-0.05))  # the drop is between 0.05 and 0.12
    result = evaluate_gates([drop_gate()], overall(), comparison=cmp_)
    assert result.status == "fail" and result.exit_code == 1


def test_an_improvement_holds_a_drop_gate() -> None:
    cmp_ = comparison(Delta(value=0.04, n=100, low=0.01, high=0.07))
    assert evaluate_gates([drop_gate()], overall(), comparison=cmp_).status == "pass"


def test_a_drop_gate_without_a_baseline_is_inconclusive_and_says_why() -> None:
    result = evaluate_gates([drop_gate()], overall())
    assert result.status == "inconclusive" and result.checks[0].note == "no baseline was given"


def test_a_paired_drop_of_a_mean_metric_reads_the_per_case_metric() -> None:
    cmp_ = comparison(
        Delta(value=0.0, n=100, low=-0.01, high=0.01), correctness=Delta(value=-0.5, n=100, low=-0.7, high=-0.3)
    )
    result = evaluate_gates([drop_gate(metric="correctness.mean", max_drop=0.1)], overall(), comparison=cmp_)
    assert result.status == "fail"
    missing = evaluate_gates([drop_gate(metric="fact_coverage.mean")], overall(), comparison=cmp_)
    assert missing.status == "inconclusive"


def test_a_paired_drop_with_no_interval_is_inconclusive() -> None:
    cmp_ = comparison(Delta(value=-0.01, n=2))
    result = evaluate_gates([drop_gate()], overall(), comparison=cmp_)
    assert result.status == "inconclusive" and result.checks[0].note == "too few pairs for an interval"


def test_an_unpaired_drop_compares_the_points() -> None:
    gate_ = drop_gate(paired=False)
    current = overall(**{"hr_pass.rate": stat(0.82)})
    assert evaluate_gates([gate_], current, baseline=overall(**{"hr_pass.rate": stat(0.84)})).status == "pass"
    assert evaluate_gates([gate_], current, baseline=overall(**{"hr_pass.rate": stat(0.90)})).status == "fail"
    assert evaluate_gates([gate_], current).status == "inconclusive"


# ---- the result of several gates


def test_a_failure_beats_an_inconclusive_check_and_no_gates_pass() -> None:
    sl = overall(**{"hr_pass.rate": stat(0.84, 0.75, 0.91), "contradiction.rate": stat(0.20, 0.15, 0.26)})
    gates = [gate(min=0.85, use="ci_lower_95"), gate(metric="contradiction.rate", max=0.05, use="ci_upper_95")]
    assert evaluate_gates(gates, sl).status == "fail"
    assert evaluate_gates(gates[:1], sl).status == "inconclusive"
    assert evaluate_gates([], sl).status == "pass" and evaluate_gates([], sl).exit_code == 0


def test_the_exit_codes_are_the_documented_ones() -> None:
    from agentic_eval_pylib.contracts import GATE_EXIT_CODES

    assert GATE_EXIT_CODES == {"pass": 0, "fail": 1, "unusable": 2, "inconclusive": 3}


# ---- the metric names


def test_gate_metric_names_are_checked_against_what_aggregation_produces() -> None:
    assert is_known_metric("hr_pass.rate") and is_known_metric("correctness.mean") and is_known_metric("stop.answer")
    assert unknown_gate_metrics([gate(metric="hr_pas.rate", min=0.5), gate(min=0.5)]) == ["hr_pas.rate"]


def test_every_name_in_the_profile_example_is_a_known_metric() -> None:
    from pathlib import Path

    from agentic_eval_pylib.profile import load_profile

    profile = load_profile(Path(__file__).parent.parent / "examples" / "profiles" / "hr-full.yaml").profile
    assert unknown_gate_metrics(profile.gates) == []


def test_aggregation_produces_every_metric_the_gate_names_allow() -> None:
    from agentic_eval_pylib.metrics import GATE_METRICS, aggregate_slice

    produced = set(aggregate_slice("overall", []).stats)
    assert GATE_METRICS <= produced
