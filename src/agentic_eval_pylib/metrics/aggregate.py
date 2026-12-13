"""Aggregation over cases, per slice, with uncertainty.

Every number comes with its ``n`` and, where it makes sense, a 95 % interval: Wilson for yes/no shares and pooled
ratios, a bootstrap over cases for scores, none for percentiles and counts. A slice below 30 cases is marked
``small``. A metric that does not apply to a case (``None``) is left out of ``n``. A case that could not be judged
(``passed`` is ``None``) is left out of the pass rate and counted in the judging-error rate, never as a failure.

Names: ``hr_pass.rate``; ``<metric>.mean`` for scores; ``<metric>.rate`` for yes/no metrics;
``conversation.unnecessary_rate`` and ``off_target_rate`` pooled over replies; ``attribution.<x>_share`` pooled over
facts; ``stop.<reason>`` shares of cases; ``cost.*`` percentiles and token means. ``docs/metrics.md`` describes each
one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..contracts.summary import SliceStats, Stat
from ..stats import SMALL_SAMPLE, bootstrap_interval, percentile, wilson_interval
from .case import ATTRIBUTIONS, K_LABELS, RANKED, CaseRow

SLICE_KINDS: tuple[str, ...] = ("overall", "single_turn", "multi_turn", "persona", "answer_type", "topic")
# The yes/no metrics (Wilson) and the score metrics (bootstrap), by the per-case metric name.
RATE_METRICS: tuple[str, ...] = (
    "contradiction",
    "contact.department_correct",
    *(f"retrieval.hit_at_{k}" for k in K_LABELS),
)
MEAN_METRICS: tuple[str, ...] = (
    "correctness",
    "fact_coverage",
    "faithfulness",
    "reference_support",
    "contact.sensibility",
    "conversation.clarifications",
    "retrieval.mrr",
    "retrieval.store_fact_recall",
    "retrieval.useless_query_rate",
    *(f"retrieval.{n}_at_{k}" for n in RANKED if n != "hit" for k in K_LABELS),
    "cost.input_tokens",
    "cost.output_tokens",
)


def _wilson(successes: int, n: int) -> Stat:
    interval: tuple[float, float] | None = wilson_interval(successes, n)
    return Stat(
        value=successes / n if n else None,
        n=n,
        low=interval[0] if interval else None,
        high=interval[1] if interval else None,
        small=n < SMALL_SAMPLE,
    )


def _mean(values: Sequence[float], n_boot: int, seed: int) -> Stat:
    interval: tuple[float, float] | None = bootstrap_interval(values, n_boot=n_boot, seed=seed)
    return Stat(
        value=sum(values) / len(values) if values else None,
        n=len(values),
        low=interval[0] if interval else None,
        high=interval[1] if interval else None,
        small=len(values) < SMALL_SAMPLE,
    )


def _number(row: CaseRow, name: str) -> float:
    value = row.metric(name)
    return float(value) if value is not None and not isinstance(value, str) else 0.0


def _values(rows: Sequence[CaseRow], name: str) -> list[float]:
    return [float(v) for row in rows if (v := row.metric(name)) is not None]


def _total(rows: Sequence[CaseRow], name: str) -> int:
    return sum(int(v) for row in rows if (v := row.metric(name)) is not None)


def slice_rows(rows: Sequence[CaseRow], kinds: Sequence[str]) -> dict[str, list[CaseRow]]:
    """The slices a profile asks for. ``persona``, ``answer_type`` and ``topic`` give one slice per value."""

    groups: dict[str, list[CaseRow]] = {}
    for kind in kinds:
        if kind not in SLICE_KINDS:
            raise ValueError(f"unknown slice {kind}; expected one of {', '.join(SLICE_KINDS)}")
        if kind == "overall":
            groups["overall"] = list(rows)
        elif kind in ("single_turn", "multi_turn"):
            groups[kind] = [r for r in rows if r.turn_type == kind]
        else:
            getter: Callable[[CaseRow], str | None] = {
                "persona": lambda r: r.persona,
                "answer_type": lambda r: r.answer_type,
                "topic": lambda r: r.topic,
            }[kind]
            for value in sorted({v for r in rows if (v := getter(r)) is not None}):
                groups[f"{kind}:{value}"] = [r for r in rows if getter(r) == value]
    return {name: members for name, members in groups.items() if members}


def aggregate_slice(name: str, rows: Sequence[CaseRow], *, n_boot: int = 1000, seed: int = 7) -> SliceStats:
    stats: dict[str, Stat] = {}
    judged: list[CaseRow] = [r for r in rows if r.passed is not None]
    stats["hr_pass.rate"] = _wilson(sum(1 for r in judged if r.passed), len(judged))
    for metric in RATE_METRICS:
        values: list[float] = _values(rows, metric)
        stats[f"{metric}.rate"] = _wilson(sum(1 for v in values if v), len(values))
    for metric in MEAN_METRICS:
        stats[f"{metric}.mean"] = _mean(_values(rows, metric), n_boot, seed)
    stats["conversation.clarification_rate"] = _wilson(
        sum(1 for r in rows if _number(r, "conversation.clarifications") > 0), len(rows)
    )
    replied: int = _total(rows, "conversation.replied")
    stats["conversation.unnecessary_rate"] = _wilson(_total(rows, "conversation.unnecessary"), replied)
    stats["conversation.off_target_rate"] = _wilson(_total(rows, "conversation.off_target"), replied)
    facts: int = _total(rows, "attribution.facts")
    for attribution in ATTRIBUTIONS:
        count: int = _total(rows, f"attribution.{attribution}")
        stats[f"attribution.{attribution}_share"] = _wilson(count, facts)
        stats[f"attribution.{attribution}_count"] = Stat(value=float(count), n=facts, small=facts < SMALL_SAMPLE)
    for reason in sorted({r.stop_reason for r in rows}):
        stats[f"stop.{reason}"] = _wilson(sum(1 for r in rows if r.stop_reason == reason), len(rows))
    case_latency: list[float] = _values(rows, "cost.latency_ms")
    turn_latency: list[float] = [v for r in rows for v in r.turn_latencies_ms]
    for label, values_, q in (
        ("latency_p50_ms", case_latency, 0.5),
        ("latency_p95_ms", case_latency, 0.95),
        ("turn_latency_p50_ms", turn_latency, 0.5),
        ("turn_latency_p95_ms", turn_latency, 0.95),
    ):
        stats[f"cost.{label}"] = Stat(value=percentile(values_, q), n=len(values_), small=len(values_) < SMALL_SAMPLE)
    return SliceStats(
        slice=name, cases=len(rows), judged=len(judged), could_not_evaluate=len(rows) - len(judged), stats=stats
    )


def aggregate(
    rows: Sequence[CaseRow], kinds: Sequence[str] = ("overall",), *, n_boot: int = 1000, seed: int = 7
) -> dict[str, SliceStats]:
    """Aggregate every slice the profile names. Empty slices are left out."""

    groups: dict[str, list[CaseRow]] = slice_rows(rows, kinds)
    return {name: aggregate_slice(name, members, n_boot=n_boot, seed=seed) for name, members in groups.items()}


def judging_error_rate(rows: Sequence[CaseRow]) -> float | None:
    """The share of cases with at least one judgement that could not be evaluated. ``None`` for no cases."""

    return sum(1 for r in rows if r.result.could_not_evaluate) / len(rows) if rows else None
