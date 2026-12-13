"""The summary of a judging run: aggregated numbers per slice, the comparison with a baseline, and the gate result.

``judgements/<judge run id>/summary.json``. The numbers are computed by ``metrics`` (``aggregate``, ``compare_runs``)
and the gate by ``metrics.gates``; the models live here so that the store can read and write them without importing
the metrics code. Report rendering (story 15) reads this file.
"""

from __future__ import annotations

from pydantic import Field

from .base import Contract, Versioned
from .calibration import AuditSummary
from .manifest import GateResult


class Stat(Contract):
    """One number of a report. ``low`` and ``high`` are the 95 % interval, when there is one."""

    value: float | None
    n: int = Field(ge=0)
    low: float | None = None
    high: float | None = None
    small: bool = False  # fewer than 30 cases


class SliceStats(Contract):
    slice: str
    cases: int
    judged: int  # cases with a verdict on pass or fail
    could_not_evaluate: int  # cases that could not be judged
    stats: dict[str, Stat] = Field(default_factory=dict)


class Delta(Contract):
    """The mean of ``second - first`` over the pairs where both runs have the metric."""

    value: float | None
    n: int = Field(ge=0)
    low: float | None = None
    high: float | None = None

    @property
    def measurable(self) -> bool:
        """The interval excludes 0: a change larger than the noise."""

        return self.low is not None and self.high is not None and (self.low > 0 or self.high < 0)


class Comparison(Contract):
    pairs: int  # cases judged in both runs
    only_first: int  # passed in the first run, failed in the second
    only_second: int  # failed in the first run, passed in the second
    both_pass: int
    both_fail: int
    p_value: float  # exact McNemar, two-sided
    pass_delta: Delta
    metrics: dict[str, Delta] = Field(default_factory=dict)
    skipped: list[str] = Field(default_factory=list)  # case ids that are not in both runs, or not judged in both

    @property
    def no_measurable_change(self) -> bool:
        return not self.pass_delta.measurable and self.p_value >= 0.05


class JudgeSummary(Versioned):
    """What a judging run found, in one file: slices, the paired comparison with the baseline, and the gate."""

    judge_run_id: str
    run_ids: list[str] = Field(min_length=1)
    cases: int = Field(ge=0)  # trajectories to judge, over all the runs
    judged: int = Field(ge=0)  # cases with a pass or fail verdict
    could_not_evaluate: int = Field(ge=0)  # cases not judged: a judgement failed, or the case was refused
    judging_error_rate: float | None = Field(default=None, ge=0, le=1)
    slices: dict[str, SliceStats] = Field(default_factory=dict)
    baseline: str | None = None  # the judge run id compared with, when there is one
    comparison: Comparison | None = None
    audit: AuditSummary | None = None  # the drift audit, when the run audited decision verdicts
    gate: GateResult


class TraceEntry(Contract):
    run_id: str
    case_id: str
    session_id: str
    conversation_trace_id: str  # 32 hex digits, as Langfuse shows it
    judge_trace_id: str


class TraceIndex(Versioned):
    """``judgements/<judge run id>/traces.json``: which Langfuse trace belongs to which case, so that scores, dataset
    run items and a reader find them without searching."""

    judge_run_id: str
    entries: list[TraceEntry] = Field(default_factory=list)


class ExportedScore(Contract):
    """A score read back from Langfuse (the Langfuse judge's, name ``hr.<judgement>.langfuse``)."""

    trace_id: str
    run_id: str
    case_id: str
    name: str
    value: float | bool | str | None
    data_type: str | None = None
    comment: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class ScoreExport(Versioned):
    """``judgements/<judge run id>/langfuse-scores.json``: what the Langfuse judge wrote, copied to S3 so that the
    record stays complete when Langfuse is gone."""

    judge_run_id: str
    scores: list[ExportedScore] = Field(default_factory=list)
