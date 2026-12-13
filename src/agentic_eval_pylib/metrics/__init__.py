"""Deterministic metrics, the pass policy, statistics per slice, and the paired comparison of two runs.

Nothing here calls a model.

``judge_case`` turns a trajectory, its reference facts and the verdicts of the judges into a ``CaseRow``;
``aggregate`` gives the numbers of a report with their uncertainty; ``compare_runs`` compares two runs over the same
cases. ``docs/metrics.md`` defines every metric.
"""

from ..contracts.summary import Comparison, Delta, SliceStats, Stat
from .aggregate import aggregate, aggregate_slice, judging_error_rate, slice_rows
from .case import CaseRow, compute_metrics, judge_case, live_facts, row_of
from .compare import compare_runs
from .drift import MIN_PAIRS, audit_pairs, audit_summary
from .gates import GATE_METRICS, evaluate_gates, is_known_metric, unknown_gate_metrics
from .policy import CONDITIONS, PassPolicy, PolicyError

__all__ = [
    "CONDITIONS",
    "MIN_PAIRS",
    "GATE_METRICS",
    "CaseRow",
    "Comparison",
    "Delta",
    "PassPolicy",
    "PolicyError",
    "SliceStats",
    "Stat",
    "aggregate",
    "aggregate_slice",
    "audit_pairs",
    "audit_summary",
    "compare_runs",
    "compute_metrics",
    "evaluate_gates",
    "is_known_metric",
    "judge_case",
    "judging_error_rate",
    "live_facts",
    "row_of",
    "slice_rows",
    "unknown_gate_metrics",
]
