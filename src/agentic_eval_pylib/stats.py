"""Statistics for the reports: intervals and a paired test. Standard library only, deterministic for a given seed.

- ``wilson_interval``: the Wilson score interval of a proportion, for pass rates and other yes/no shares.
- ``bootstrap_interval``: a percentile bootstrap interval of the mean over cases, for scores that are not yes/no.
- ``paired_bootstrap_interval``: the same for the mean of paired differences (two runs over the same cases).
- ``mcnemar_exact``: the exact two-sided McNemar test on the discordant pairs of a paired pass/fail comparison.
- ``percentile``: linear interpolation between ranks, as in NumPy's default.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Z_95: float = 1.959963984540054  # the 97.5th percentile of the standard normal distribution
SMALL_SAMPLE: int = 30  # below this many cases a slice is marked small


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """The Wilson score interval for ``successes`` out of ``n``. ``None`` when ``n`` is 0."""

    if n < 0 or successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n")
    if n == 0:
        return None
    p: float = successes / n
    z2: float = z * z
    centre: float = (p + z2 / (2 * n)) / (1 + z2 / n)
    half: float = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q`` quantile (0 to 1) by linear interpolation. ``None`` for no values."""

    if not 0 <= q <= 1:
        raise ValueError("q must be between 0 and 1")
    if not values:
        return None
    ordered: list[float] = sorted(values)
    position: float = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_interval(
    values: Sequence[float], *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 7
) -> tuple[float, float] | None:
    """A percentile bootstrap interval of the mean. ``None`` for no values; one value gives a zero-width interval."""

    if not values:
        return None
    return _bootstrap_mean(list(values), n_boot=n_boot, alpha=alpha, seed=seed)


def paired_bootstrap_interval(
    before: Sequence[float], after: Sequence[float], *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 7
) -> tuple[float, float] | None:
    """A percentile bootstrap interval of the mean of ``after - before``, resampling the pairs together."""

    if len(before) != len(after):
        raise ValueError("the two runs must have the same cases")
    if not before:
        return None
    return _bootstrap_mean([b - a for a, b in zip(before, after, strict=True)], n_boot=n_boot, alpha=alpha, seed=seed)


def _bootstrap_mean(values: list[float], *, n_boot: int, alpha: float, seed: int) -> tuple[float, float]:
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("n_boot must be at least 1 and alpha between 0 and 1")
    rng: random.Random = random.Random(seed)
    n: int = len(values)
    means: list[float] = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    low: float | None = percentile(means, alpha / 2)
    high: float | None = percentile(means, 1 - alpha / 2)
    assert low is not None and high is not None
    return low, high


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """The exact two-sided McNemar p-value from the two kinds of discordant pair (pass then fail, fail then pass).

    Under no change a discordant pair is equally likely to go either way, so the smaller count follows
    Binomial(b + c, 1/2). No discordant pair gives 1.0.
    """

    if only_first < 0 or only_second < 0:
        raise ValueError("counts must not be negative")
    n: int = only_first + only_second
    if n == 0:
        return 1.0
    tail: int = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / (1 << n))
