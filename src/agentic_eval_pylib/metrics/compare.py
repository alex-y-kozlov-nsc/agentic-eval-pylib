"""Comparing two runs over the same cases, paired by case.

Only cases that are in both runs and were judged in both count. The pass/fail change is the pair of discordant counts
with an exact McNemar test; the change of a score is the mean paired difference with a bootstrap interval. A
difference whose interval holds 0 is reported as "no measurable change". Whether the two runs are comparable at all
(equal ``judge_hash``) is checked by the caller, from the run manifests.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..contracts.summary import Comparison, Delta
from ..stats import mcnemar_exact, paired_bootstrap_interval
from .aggregate import MEAN_METRICS, RATE_METRICS
from .case import CaseRow


def _delta(pairs: Sequence[tuple[float, float]], n_boot: int, seed: int) -> Delta:
    if not pairs:
        return Delta(value=None, n=0)
    before, after = [a for a, _ in pairs], [b for _, b in pairs]
    interval: tuple[float, float] | None = paired_bootstrap_interval(before, after, n_boot=n_boot, seed=seed)
    return Delta(
        value=sum(b - a for a, b in pairs) / len(pairs),
        n=len(pairs),
        low=interval[0] if interval else None,
        high=interval[1] if interval else None,
    )


def compare_runs(
    first: Sequence[CaseRow],
    second: Sequence[CaseRow],
    *,
    metrics: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 7,
) -> Comparison:
    """Compare two runs. ``metrics`` defaults to every score and yes/no metric."""

    left: dict[str, CaseRow] = {r.case_id: r for r in first}
    right: dict[str, CaseRow] = {r.case_id: r for r in second}
    both: list[str] = sorted(
        i for i in left if i in right and left[i].passed is not None and right[i].passed is not None
    )
    skipped: list[str] = sorted((set(left) | set(right)) - set(both))
    outcome: list[tuple[bool, bool]] = [(bool(left[i].passed), bool(right[i].passed)) for i in both]
    only_first: int = sum(1 for a, b in outcome if a and not b)
    only_second: int = sum(1 for a, b in outcome if b and not a)
    names: Sequence[str] = metrics if metrics is not None else (*MEAN_METRICS, *RATE_METRICS)
    deltas: dict[str, Delta] = {}
    for name in names:
        pairs: list[tuple[float, float]] = [
            (float(a), float(b))
            for i in sorted(set(left) & set(right))
            if (a := left[i].metric(name)) is not None and (b := right[i].metric(name)) is not None
        ]
        deltas[name] = _delta(pairs, n_boot, seed)
    return Comparison(
        pairs=len(both),
        only_first=only_first,
        only_second=only_second,
        both_pass=sum(1 for a, b in outcome if a and b),
        both_fail=sum(1 for a, b in outcome if not a and not b),
        p_value=mcnemar_exact(only_first, only_second),
        pass_delta=_delta([(float(a), float(b)) for a, b in outcome], n_boot, seed),
        metrics=deltas,
        skipped=skipped,
    )
