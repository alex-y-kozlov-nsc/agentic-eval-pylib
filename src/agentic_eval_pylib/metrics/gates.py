"""Gates: the conditions of the profile on the aggregated numbers, decided with the uncertainty in view.

A gate is ``min`` or ``max`` of a metric of the overall slice, or ``max_drop`` against a baseline run. Its ``use`` names
the number that must hold: the point value, or an end of the 95 % interval. Each check is one of three things:

* **held** (``passed`` is ``True``): the number named by ``use`` is on the right side of the threshold;
* **violated with confidence** (``passed`` is ``False``): even the most favourable end of the interval is on the wrong
  side of the threshold;
* **undecided** (``passed`` is ``None``): the named number is on the wrong side, but the interval still holds values on
  the right side. More cases would settle it. Also undecided: no baseline, no interval, no cases, no such metric.

A gate on the point value has no interval to wait for: it is held or violated. The result of the run is ``fail`` if any
check is violated, else ``inconclusive`` if any is undecided, else ``pass``. ``unusable`` is not decided here: the run
protocol sets it when a run stopped or too many cases could not be judged.

A ``max_drop`` gate reads the drop of a metric against the baseline: the baseline's value minus this run's. With
``paired: true`` it uses the paired difference per case (``Comparison``) and its bootstrap interval, so the check is
held when even the upper end of the drop is within the limit, and violated when even the lower end is above it. With
``paired: false`` it compares the two aggregate values by their points.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ..contracts.manifest import GateCheck, GateResult, GateStatus
from ..contracts.summary import Comparison, Delta, SliceStats, Stat
from ..profile.models import Gate
from .aggregate import MEAN_METRICS, RATE_METRICS
from .case import ATTRIBUTIONS

GATE_METRICS: frozenset[str] = frozenset(
    {
        "hr_pass.rate",
        *(f"{name}.rate" for name in RATE_METRICS),
        *(f"{name}.mean" for name in MEAN_METRICS),
        "conversation.clarification_rate",
        "conversation.unnecessary_rate",
        "conversation.off_target_rate",
        *(f"attribution.{name}_{kind}" for name in ATTRIBUTIONS for kind in ("share", "count")),
        "cost.latency_p50_ms",
        "cost.latency_p95_ms",
        "cost.turn_latency_p50_ms",
        "cost.turn_latency_p95_ms",
    }
)
STOP_PREFIX: str = "stop."


def is_known_metric(name: str) -> bool:
    """A metric that ``aggregate`` can produce. ``stop.<reason>`` depends on the reasons found, so any is accepted."""

    return name in GATE_METRICS or name.startswith(STOP_PREFIX)


def unknown_gate_metrics(gates: Sequence[Gate]) -> list[str]:
    """The metric names of the gates that no aggregation produces, for preflight to refuse."""

    return sorted({g.metric for g in gates if not is_known_metric(g.metric)})


def _per_case_name(metric: str) -> str:
    """``correctness.mean`` and ``contradiction.rate`` aggregate the per-case metrics ``correctness`` and so on."""

    for suffix in (".mean", ".rate"):
        if metric.endswith(suffix):
            return metric[: -len(suffix)]
    return metric


Comparator = Literal["min", "max", "max_drop"]
BoundName = Literal["point", "ci_lower_95", "ci_upper_95"]


def _check(
    gate: Gate,
    comparator: Comparator,
    threshold: float,
    *,
    bound: BoundName = "point",
    observed: float | None = None,
    passed: bool | None = None,
    note: str = "",
) -> GateCheck:
    return GateCheck(
        metric=gate.metric,
        comparison=comparator,
        threshold=threshold,
        observed=observed,
        bound=bound,
        passed=passed,
        note=note,
    )


def _holds(value: float, gate: Gate) -> bool:
    if gate.min is not None:
        return value >= gate.min
    assert gate.max is not None
    return value <= gate.max


def _bounded(gate: Gate, stat: Stat | None) -> GateCheck:
    comparator: Comparator = "min" if gate.min is not None else "max"
    threshold: float = gate.min if gate.min is not None else (gate.max or 0.0)
    if stat is None:
        return _check(gate, comparator, threshold, bound=gate.use, note="the run has no such metric")
    if stat.value is None or stat.n == 0:
        return _check(gate, comparator, threshold, bound=gate.use, note="no case measures this metric")
    if gate.use == "point":
        return _check(gate, comparator, threshold, observed=stat.value, passed=_holds(stat.value, gate))
    named: float | None = stat.low if gate.use == "ci_lower_95" else stat.high
    if named is None:
        return _check(
            gate, comparator, threshold, bound=gate.use, observed=stat.value, note="this metric has no interval"
        )
    if _holds(named, gate):
        return _check(gate, comparator, threshold, bound=gate.use, observed=named, passed=True)
    # The named end is on the wrong side. It is a violation only if the most favourable end is on the wrong side too.
    favourable: float | None = stat.high if gate.min is not None else stat.low
    if favourable is None or not _holds(favourable, gate):
        return _check(gate, comparator, threshold, bound=gate.use, observed=named, passed=False)
    return _check(gate, comparator, threshold, bound=gate.use, observed=named, note="the interval holds the threshold")


def _drop_paired(gate: Gate, limit: float, delta: Delta | None, pairs: int) -> GateCheck:
    if delta is None or delta.value is None or delta.n == 0:
        return _check(gate, "max_drop", limit, bound="ci_upper_95", note=f"{pairs} paired cases measure this metric")
    if delta.low is None or delta.high is None:
        return _check(
            gate, "max_drop", limit, bound="ci_upper_95", observed=-delta.value, note="too few pairs for an interval"
        )
    worst: float = -delta.low  # the largest drop the interval allows
    best: float = -delta.high  # the smallest
    if worst <= limit:
        return _check(gate, "max_drop", limit, bound="ci_upper_95", observed=worst, passed=True)
    if best > limit:
        return _check(gate, "max_drop", limit, bound="ci_upper_95", observed=worst, passed=False)
    return _check(gate, "max_drop", limit, bound="ci_upper_95", observed=worst, note="the interval holds the threshold")


def _drop_unpaired(gate: Gate, limit: float, current: Stat | None, baseline: Stat | None) -> GateCheck:
    if current is None or baseline is None or current.value is None or baseline.value is None:
        return _check(gate, "max_drop", limit, note="the run or the baseline has no such metric")
    drop: float = baseline.value - current.value
    return _check(gate, "max_drop", limit, observed=drop, passed=drop <= limit)


def evaluate_gates(
    gates: Sequence[Gate],
    overall: SliceStats | None,
    *,
    comparison: Comparison | None = None,
    baseline: SliceStats | None = None,
) -> GateResult:
    """Decide every gate of the profile on the overall slice. Without gates the result is ``pass``."""

    stats: dict[str, Stat] = overall.stats if overall is not None else {}
    baseline_stats: dict[str, Stat] = baseline.stats if baseline is not None else {}
    checks: list[GateCheck] = []
    for gate in gates:
        if gate.max_drop is None:
            checks.append(_bounded(gate, stats.get(gate.metric)))
        elif not gate.paired:
            checks.append(_drop_unpaired(gate, gate.max_drop, stats.get(gate.metric), baseline_stats.get(gate.metric)))
        elif comparison is None:
            checks.append(_check(gate, "max_drop", gate.max_drop, bound="ci_upper_95", note="no baseline was given"))
        else:
            delta: Delta | None = (
                comparison.pass_delta
                if gate.metric == "hr_pass.rate"
                else comparison.metrics.get(_per_case_name(gate.metric))
            )
            checks.append(_drop_paired(gate, gate.max_drop, delta, comparison.pairs))
    results: list[bool | None] = [c.passed for c in checks]
    status: GateStatus = (
        "fail" if any(r is False for r in results) else "inconclusive" if any(r is None for r in results) else "pass"
    )
    return GateResult(status=status, checks=checks)
