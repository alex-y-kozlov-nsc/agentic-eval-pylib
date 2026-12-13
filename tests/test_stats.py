"""The statistical functions against known values."""

from __future__ import annotations

import math

import pytest

from agentic_eval_pylib.stats import (
    bootstrap_interval,
    mcnemar_exact,
    paired_bootstrap_interval,
    percentile,
    wilson_interval,
)


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        (8, 10, 0.4902, 0.9433),
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (50, 100, 0.4038, 0.5962),
        (1, 1, 0.2065, 1.0),
        (85, 100, 0.7672, 0.9069),
    ],
)
def test_wilson_matches_published_values(successes: int, n: int, low: float, high: float) -> None:
    interval = wilson_interval(successes, n)
    assert interval is not None
    assert interval[0] == pytest.approx(low, abs=1e-4) and interval[1] == pytest.approx(high, abs=1e-4)


def test_wilson_edge_cases() -> None:
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(7, 20) or (0.0, 0.0)
    assert 0 <= low < 7 / 20 < high <= 1
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_interval(-1, 10)


def test_wilson_is_narrower_with_more_cases() -> None:
    small = wilson_interval(8, 10) or (0, 0)
    large = wilson_interval(80, 100) or (0, 0)
    assert large[1] - large[0] < small[1] - small[0]


@pytest.mark.parametrize(
    ("first", "second", "p"),
    [(3, 10, 0.092285), (0, 5, 0.0625), (5, 5, 1.0), (0, 0, 1.0), (1, 9, 0.021484), (2, 2, 1.0), (0, 10, 0.001953)],
)
def test_mcnemar_exact_matches_the_binomial(first: int, second: int, p: float) -> None:
    assert mcnemar_exact(first, second) == pytest.approx(p, abs=1e-6)
    assert mcnemar_exact(second, first) == mcnemar_exact(first, second)  # two-sided: symmetric


def test_mcnemar_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 3)


def test_mcnemar_with_many_pairs_does_not_overflow() -> None:
    assert 0 <= mcnemar_exact(400, 520) <= 1


@pytest.mark.parametrize(("q", "expected"), [(0, 1.0), (0.5, 3.0), (1, 5.0), (0.25, 2.0), (0.9, 4.6)])
def test_percentile_interpolates_linearly(q: float, expected: float) -> None:
    assert percentile([5.0, 1.0, 3.0, 2.0, 4.0], q) == pytest.approx(expected)


def test_percentile_edge_cases() -> None:
    assert percentile([], 0.5) is None and percentile([7.0], 0.95) == 7.0
    with pytest.raises(ValueError):
        percentile([1.0], 1.5)


def test_bootstrap_of_a_constant_is_that_constant() -> None:
    assert bootstrap_interval([0.7] * 20) == (pytest.approx(0.7), pytest.approx(0.7))
    assert bootstrap_interval([]) is None
    assert bootstrap_interval([3.0]) == (3.0, 3.0)


def test_bootstrap_is_deterministic_for_a_seed_and_differs_between_seeds() -> None:
    values = [i / 37 for i in range(50)]  # continuous, so different resamples give different means
    assert bootstrap_interval(values, seed=1) == bootstrap_interval(values, seed=1)
    assert bootstrap_interval(values, seed=1) != bootstrap_interval(values, seed=2)


def test_bootstrap_matches_the_normal_approximation() -> None:
    """For 50 zeros and 50 ones the mean is 0.5 and its standard error 0.05, so about (0.40, 0.60)."""

    low, high = bootstrap_interval([0.0, 1.0] * 50, n_boot=4000) or (0, 0)
    assert low == pytest.approx(0.5 - 1.96 * 0.05, abs=0.02) and high == pytest.approx(0.5 + 1.96 * 0.05, abs=0.02)


def test_bootstrap_interval_covers_the_true_mean_about_95_percent_of_the_time() -> None:
    import random

    rng = random.Random(123)
    covered = 0
    trials = 200
    for trial in range(trials):
        sample = [rng.gauss(10, 2) for _ in range(30)]
        low, high = bootstrap_interval(sample, n_boot=300, seed=trial) or (0, 0)
        covered += low <= 10 <= high
    assert 0.88 <= covered / trials <= 0.99


def test_paired_bootstrap_of_no_change_holds_zero_and_of_a_clear_gain_excludes_it() -> None:
    before = [0.5, 0.7, 0.6, 0.8, 0.4] * 6
    low, high = paired_bootstrap_interval(before, list(before)) or (1, 1)
    assert low == 0 == high  # identical runs: no difference at all
    gain = paired_bootstrap_interval(before, [v + 0.1 for v in before]) or (0, 0)
    assert gain[0] == pytest.approx(0.1) and gain[1] == pytest.approx(0.1)  # a constant gain has no spread
    noisy_after = [v + (0.2 if i % 2 else -0.2) for i, v in enumerate(before)]
    low, high = paired_bootstrap_interval(before, noisy_after, n_boot=2000) or (0, 0)
    assert low < 0 < high  # a change that averages to zero stays inside the noise


def test_paired_bootstrap_needs_equal_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_interval([1.0], [1.0, 2.0])
    assert paired_bootstrap_interval([], []) is None


def test_the_normal_quantile_constant_is_right() -> None:
    from agentic_eval_pylib.stats import Z_95

    assert math.isclose(Z_95, 1.959963984540054)
