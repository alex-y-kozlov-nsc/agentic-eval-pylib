"""The agreement functions of the parity check, on constructed verdicts."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_eval_pylib.contracts import Verdict
from agentic_eval_pylib.judge.parity import Agreement, agreement, pass_agreement, within_noise


def v(judgement: str, value: Any, subject: str | None = None, source: str | None = None, status: str = "ok") -> Verdict:
    return Verdict(judgement=judgement, subject=subject, source=source, value=value, status=status, tier="llm")  # type: ignore[arg-type]


def test_identical_judgings_agree_completely() -> None:
    case = [
        v("contradiction", False),
        v("correctness", 4),
        v("fact_coverage", True, "f1"),
        v("fact_support", False, "f1", "k1"),
    ]
    result = agreement({"1": case, "2": case}, {"1": case, "2": case})
    assert {name: (a.n, a.same) for name, a in result.items()} == {
        "contradiction": (2, 2),
        "correctness": (2, 2),
        "fact_coverage": (2, 2),
        "fact_support": (2, 2),
    }
    assert all(a.share_same == 1 and a.mean_abs_diff == 0 for a in result.values())


def test_the_differences_are_counted_per_judgement() -> None:
    first = {
        "1": [v("correctness", 5), v("contradiction", False), v("contact_routing", True)],
        "2": [v("correctness", 3), v("contradiction", True)],
    }
    second = {
        "1": [v("correctness", 4), v("contradiction", False), v("contact_routing", False)],
        "2": [v("correctness", 1), v("contradiction", True)],
    }
    result = agreement(first, second)
    assert (result["correctness"].n, result["correctness"].same, result["correctness"].near) == (2, 0, 1)
    assert result["correctness"].mean_abs_diff == pytest.approx(1.5)
    assert (result["contradiction"].same, result["contradiction"].n) == (2, 2)
    assert (result["contact_routing"].same, result["contact_routing"].n, result["contact_routing"].near) == (0, 1, 0)


def test_pairs_are_matched_by_fact_and_chunk() -> None:
    first = {
        "1": [
            v("fact_support", True, "f1", "k1"),
            v("fact_support", False, "f1", "k2"),
            v("fact_support", True, "f2", "k1"),
        ]
    }
    second = {
        "1": [
            v("fact_support", True, "f1", "k1"),
            v("fact_support", True, "f1", "k2"),
            v("fact_support", False, "f9", "k1"),
        ]
    }
    result = agreement(first, second)["fact_support"]
    assert (result.n, result.same) == (2, 1)  # (f2, k1) and (f9, k1) are in only one of the two


def test_faithfulness_compares_the_share_of_supported_claims_not_the_claims() -> None:
    first = {"1": [v("faithfulness", True, "c1"), v("faithfulness", False, "c2")]}  # 0.5
    second = {
        "1": [v("faithfulness", True, "c1"), v("faithfulness", True, "c2"), v("faithfulness", False, "c3")]
    }  # 0.67
    result = agreement(first, second)["faithfulness"]
    assert result.n == 1 and result.same == 0 and result.mean_abs_diff == pytest.approx(1 / 6)


def test_verdicts_that_are_not_ok_are_not_compared() -> None:
    first = {"1": [v("correctness", None, status="could_not_evaluate"), v("contradiction", False)]}
    second = {"1": [v("correctness", 4), v("contradiction", False, status="not_applicable")]}
    assert agreement(first, second) == {}


def test_only_the_cases_in_both_are_compared() -> None:
    assert agreement({"1": [v("correctness", 3)]}, {"2": [v("correctness", 3)]}) == {}


def test_agreement_with_nothing_has_no_share() -> None:
    empty = Agreement(n=0, same=0, near=0, mean_abs_diff=None)
    assert empty.share_same is None and empty.share_near is None


def test_pass_agreement() -> None:
    from agentic_eval_pylib.contracts import CaseResult
    from agentic_eval_pylib.metrics import CaseRow

    def row(case_id: str, passed: bool | None) -> CaseRow:
        result = CaseResult(judge_run_id="j", run_id="r", case_id=case_id, passed=passed)
        return CaseRow(
            result=result,
            persona="manager",
            answer_type="documented",
            topic=None,
            turn_type="single_turn",
            stop_reason="answer",
        )

    first = [row("1", True), row("2", False), row("3", None), row("4", True)]
    second = [row("1", True), row("2", True), row("3", True), row("4", True)]
    result = pass_agreement(first, second)
    assert (result.n, result.same) == (3, 2)  # case 3 was not judged in the first


def test_within_noise() -> None:
    cross = Agreement(n=20, same=15, near=15, mean_abs_diff=0.25)  # 0.75
    noisy = Agreement(n=20, same=16, near=16, mean_abs_diff=0.2)  # 0.80
    steady = Agreement(n=20, same=19, near=19, mean_abs_diff=0.05)  # 0.95
    assert within_noise(cross, [noisy, noisy]) is True
    assert within_noise(cross, [steady, noisy]) is True  # the lower self-agreement is the yardstick
    assert within_noise(cross, [steady, steady]) is False  # the judges are steadier than the gap between them
    assert within_noise(cross, [steady, steady], tolerance=0.25) is True
    assert within_noise(None, [noisy]) is None and within_noise(cross, [None]) is None
