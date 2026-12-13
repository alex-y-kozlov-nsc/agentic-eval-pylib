"""The tables of the reports, as plain rows: pure functions of a ``ReportData``, so every format shows the same numbers.

A table is a header and rows of numbers, booleans and short strings. Text that is HR content (questions, answers,
facts, chunks, quotes) is added only when ``include_text`` is true; without it a table holds ids, counts, flags and
numbers, which is what a notebook shown in Cursor may display.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..contracts import Comparison, GateResult, JudgeSummary, Verdict
from ..contracts.summary import SliceStats, Stat
from ..metrics import CaseRow, compare_runs
from .data import CaseDetail, ReportData

PERCENT_MARKERS: tuple[str, ...] = (
    "pass", "accuracy", "recall", "precision", "hit_at", "ndcg", "rate", "coverage", "faithfulness", "support", "share",
)  # fmt: skip


@dataclass(frozen=True)
class Table:
    header: list[str]
    rows: list[list[Any]] = field(default_factory=list)


def is_percent(metric: str) -> bool:
    """Whether a metric is a share between 0 and 1 and should be shown as a percentage."""

    return any(marker in metric for marker in PERCENT_MARKERS) and not metric.startswith("cost.")


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ---- the run and the gate


def run_table(data: ReportData) -> Table:
    manifest = data.manifest
    gate = manifest.gate
    rows: list[list[Any]] = [
        ["judge run", manifest.judge_run_id],
        ["collect runs", ", ".join(manifest.run_ids)],
        ["state", manifest.state],
        ["stop reason", manifest.stop_reason or ""],
        ["gate", gate.status if gate else ""],
        ["started", manifest.started_at.isoformat() if manifest.started_at else ""],
        ["ended", manifest.ended_at.isoformat() if manifest.ended_at else ""],
        ["started by", manifest.started_by],
        ["job", manifest.job_id or ""],
        ["code version", manifest.code_version],
        ["profile", manifest.profile.name],
        ["collect hash", manifest.profile.collect_hash],
        ["judge hash", manifest.profile.judge_hash],
        ["dataset", f"{manifest.dataset.name}@{manifest.dataset.version}"],
        ["dataset content hash", manifest.dataset.content_hash or ""],
        ["judge implementation", manifest.judge],
        ["baseline", manifest.baseline or ""],
        ["judging error rate", _round(manifest.judging_error_rate)],
    ]
    rows += [[f"count: {name}", value] for name, value in sorted(manifest.counts.items())]
    for m in manifest.models:
        upstream: str = f", upstream {m.upstream_model}" if m.upstream_model else ""
        rows.append(
            [f"model: {m.model_name}", f"{m.calls} calls, {m.input_tokens} in, {m.output_tokens} out{upstream}"]
        )
    rows += [[f"prompt: {p.name}", f"{p.source}, sha256 {p.sha256[:12]}"] for p in manifest.prompts]
    for run in data.runs:
        rows.append([f"collect run {run.run_id}", f"{run.state}, environment {run.environment or '?'}"])
        if run.app_versions:
            rows.append([f"app versions of {run.run_id}", ", ".join(run.app_versions)])
    rows += [[f"warning {i}", w] for i, w in enumerate(manifest.warnings, 1)]
    return Table(["item", "value"], rows)


def gate_table(gate: GateResult) -> Table:
    names: dict[bool | None, str] = {True: "held", False: "violated", None: "undecided"}
    rows: list[list[Any]] = [
        [c.metric, c.comparison, c.threshold, c.bound, _round(c.observed), names[c.passed], c.note] for c in gate.checks
    ]
    return Table(["metric", "condition", "threshold", "bound used", "observed", "result", "note"], rows)


# ---- the aggregates


def summary_table(summary: JudgeSummary) -> Table:
    """One row per metric; for every slice a value, the 95 % interval and ``n``."""

    names: list[str] = list(summary.slices)
    header: list[str] = ["metric"]
    for name in names:
        header += [name, f"{name} low", f"{name} high", f"{name} n"]
    metrics: list[str] = []
    for slice_ in summary.slices.values():
        metrics += [m for m in slice_.stats if m not in metrics]
    rows: list[list[Any]] = []
    for metric in metrics:
        row: list[Any] = [metric]
        for name in names:
            stat: Stat | None = summary.slices[name].stats.get(metric)
            if stat is None:
                row += [None, None, None, 0]
            else:
                row += [_round(stat.value), _round(stat.low), _round(stat.high), stat.n]
        rows.append(row)
    return Table(header, rows)


def slice_overview(summary: JudgeSummary) -> Table:
    rows: list[list[Any]] = []
    for name, slice_ in summary.slices.items():
        rate: Stat | None = slice_.stats.get("hr_pass.rate")
        rows.append([
            name, slice_.cases, slice_.judged, slice_.could_not_evaluate,
            _round(rate.value) if rate else None, _round(rate.low) if rate else None,
            _round(rate.high) if rate else None, bool(rate and rate.small),
        ])  # fmt: skip
    return Table(["slice", "cases", "judged", "could not be judged", "pass rate", "low", "high", "small sample"], rows)


# ---- the cases


def _verdicts(detail: CaseDetail, judgement: str) -> list[Verdict]:
    return [v for v in detail.row.result.verdicts if v.judgement == judgement]


def failed_conditions(row: CaseRow) -> str:
    return ", ".join(name for name, ok in row.result.pass_conditions.items() if not ok)


def cases_table(details: Sequence[CaseDetail], *, include_text: bool) -> Table:
    header: list[str] = [
        "run", "case", "persona", "answer type", "topic", "turns", "stop reason", "passed", "failed conditions",
        "could not be judged", "correctness", "contradiction", "fact coverage", "faithfulness",
        "retrieval recall at ctx", "latency ms",
    ]  # fmt: skip
    if include_text:
        header += ["question", "answer", "golden answer"]
    rows: list[list[Any]] = []
    for d in details:
        r: CaseRow = d.row
        metrics = r.result.metrics
        final = d.trajectory.final_turn()
        row: list[Any] = [
            r.result.run_id, r.case_id, r.persona, r.answer_type, r.topic or "", len(d.trajectory.turns),
            r.stop_reason, r.passed, failed_conditions(r), ", ".join(r.result.could_not_evaluate),
            metrics.get("correctness"), metrics.get("contradiction"), _round(_num(metrics.get("fact_coverage"))),
            _round(_num(metrics.get("faithfulness"))), _round(_num(metrics.get("retrieval.fact_recall_at_ctx"))),
            _round(_num(metrics.get("cost.latency_ms")), 1),
        ]  # fmt: skip
        if include_text:
            row += [d.case.user_query, final.emitted_text if final else "", d.case.golden_answer]
        rows.append(row)
    return Table(header, rows)


def facts_table(details: Sequence[CaseDetail], *, include_text: bool) -> Table:
    """For every live fact: whether the answer states it, whether a chunk supports it, and whether the app read it."""

    header: list[str] = [
        "run",
        "case",
        "fact",
        "stated in the answer",
        "supported by a retrieved chunk",
        "in the context",
    ]
    if include_text:
        header += ["fact text", "quote"]
    rows: list[list[Any]] = []
    for d in details:
        if d.facts is None:
            continue
        turn = d.trajectory.final_turn()
        context_keys: set[str] = {c.key for c in turn.context_chunks()} if turn else set()
        support: list[Verdict] = [v for v in _verdicts(d, "fact_support") if v.status == "ok" and v.value is True]
        coverage: dict[str | None, Verdict] = {v.subject: v for v in _verdicts(d, "fact_coverage") if v.status == "ok"}
        for fact in d.facts.facts:
            if fact.review == "deleted":
                continue
            supported: list[Verdict] = [v for v in support if v.subject == fact.id]
            stated: Verdict | None = coverage.get(fact.id)
            row: list[Any] = [
                d.row.result.run_id, d.row.case_id, fact.id, None if stated is None else bool(stated.value),
                bool(supported), any(v.source in context_keys for v in supported),
            ]  # fmt: skip
            if include_text:
                row += [fact.text, (stated.quote if stated else "") or ""]
            rows.append(row)
    return Table(header, rows)


def retrieval_table(details: Sequence[CaseDetail]) -> Table:
    names: list[str] = sorted({k for d in details for k in d.row.result.metrics if k.startswith("retrieval.")})
    rows: list[list[Any]] = [
        [d.row.result.run_id, d.row.case_id, *[_round(_num(d.row.result.metrics.get(n))) for n in names]]
        for d in details
    ]
    return Table(["run", "case", *[n.removeprefix("retrieval.") for n in names]], rows)


def claims_table(details: Sequence[CaseDetail], *, include_text: bool) -> Table:
    header: list[str] = ["run", "case", "claim", "supported", "supporting file"]
    if include_text:
        header += ["quote"]
    rows: list[list[Any]] = []
    for d in details:
        for v in _verdicts(d, "faithfulness"):
            if v.status != "ok":
                continue
            row: list[Any] = [d.row.result.run_id, d.row.case_id, v.subject or "", bool(v.value), v.source or ""]
            if include_text:
                row.append(v.quote or "")
            rows.append(row)
    return Table(header, rows)


def turns_table(details: Sequence[CaseDetail], *, include_text: bool) -> Table:
    header: list[str] = [
        "run", "case", "turn", "outcome", "state source", "chunks", "context chunks", "queries", "latency ms",
        "app latency ms", "app version", "clarification options", "reply kind",
    ]  # fmt: skip
    if include_text:
        header += ["clarification question", "reply"]
    rows: list[list[Any]] = []
    for d in details:
        for t in d.trajectory.turns:
            row: list[Any] = [
                d.row.result.run_id, d.row.case_id, t.index, t.outcome, t.state_source, len(t.chunks),
                len(t.context_chunks()), len(t.queries), _round(t.latency_ms, 1), _round(t.app_latency_ms, 1),
                t.app_version or "", len(t.clarification.options) if t.clarification else None,
                t.reply.kind if t.reply else "",
            ]  # fmt: skip
            if include_text:
                row += [t.clarification.question if t.clarification else "", t.reply.reply if t.reply else ""]
            rows.append(row)
    return Table(header, rows)


def chunks_table(details: Sequence[CaseDetail], *, include_text: bool) -> Table:
    header: list[str] = ["run", "case", "turn", "rank", "key", "file", "page", "relevance", "in the context"]
    if include_text:
        header += ["text"]
    rows: list[list[Any]] = []
    for d in details:
        turn = d.trajectory.final_turn()
        if turn is None:
            continue
        context: set[str] = {c.key for c in turn.context_chunks()}
        for c in turn.chunks:
            row: list[Any] = [
                d.row.result.run_id, d.row.case_id, turn.index, c.rank, c.key, c.source_file_name, c.page_number,
                _round(c.relevance), c.key in context,
            ]  # fmt: skip
            if include_text:
                row.append(c.text)
            rows.append(row)
    return Table(header, rows)


def queries_table(details: Sequence[CaseDetail], *, include_text: bool) -> Table:
    header: list[str] = ["run", "case", "turn", "query id", "round", "hits"]
    if include_text:
        header += ["query"]
    rows: list[list[Any]] = []
    for d in details:
        for t in d.trajectory.turns:
            for q in t.queries:
                row: list[Any] = [d.row.result.run_id, d.row.case_id, t.index, q.query_id, q.round_id, q.hit_count]
                if include_text:
                    row.append(q.query)
                rows.append(row)
    return Table(header, rows)


# ---- the comparison of two judging runs


def compare(first: ReportData, second: ReportData) -> Comparison:
    """The paired comparison, ``second - first``, over the cases judged in both."""

    return compare_runs(first.rows, second.rows)


def compare_overview(first: ReportData, second: ReportData, comparison: Comparison) -> Table:
    rows: list[list[Any]] = [
        ["first judge run", first.judge_run_id],
        ["second judge run", second.judge_run_id],
        ["same judge_hash", first.manifest.profile.judge_hash == second.manifest.profile.judge_hash],
        ["pairs (judged in both)", comparison.pairs],
        ["passed only in the first", comparison.only_first],
        ["passed only in the second", comparison.only_second],
        ["passed in both", comparison.both_pass],
        ["failed in both", comparison.both_fail],
        ["exact McNemar p", _round(comparison.p_value)],
        ["pass rate change", _round(comparison.pass_delta.value)],
        ["pass rate change, 95 % low", _round(comparison.pass_delta.low)],
        ["pass rate change, 95 % high", _round(comparison.pass_delta.high)],
        ["no measurable change", comparison.no_measurable_change],
        ["cases not in both runs, or not judged in both", len(comparison.skipped)],
    ]
    return Table(["item", "value"], rows)


def compare_metrics(comparison: Comparison) -> Table:
    rows: list[list[Any]] = [
        [name, d.n, _round(d.value), _round(d.low), _round(d.high), d.measurable]
        for name, d in comparison.metrics.items()
        if d.n
    ]
    return Table(["metric", "pairs", "change", "95 % low", "95 % high", "measurable"], rows)


def changed_cases(first: ReportData, second: ReportData, *, include_text: bool) -> Table:
    """Cases whose pass or fail changed, and how their main metrics moved."""

    left: dict[str, CaseDetail] = {d.row.case_id: d for d in first.details}
    right: dict[str, CaseDetail] = {d.row.case_id: d for d in second.details}
    header: list[str] = [
        "case", "answer type", "first", "second", "change", "correctness first", "correctness second",
        "coverage first", "coverage second", "failed conditions second",
    ]  # fmt: skip
    if include_text:
        header += ["question"]
    rows: list[list[Any]] = []
    for case_id in sorted(set(left) & set(right)):
        a, b = left[case_id], right[case_id]
        if a.row.passed is None or b.row.passed is None or a.row.passed == b.row.passed:
            continue
        row: list[Any] = [
            case_id, a.row.answer_type, a.row.passed, b.row.passed, "fixed" if b.row.passed else "broken",
            a.row.result.metrics.get("correctness"), b.row.result.metrics.get("correctness"),
            _round(_num(a.row.result.metrics.get("fact_coverage"))),
            _round(_num(b.row.result.metrics.get("fact_coverage"))), failed_conditions(b.row),
        ]  # fmt: skip
        if include_text:
            row.append(a.case.user_query)
        rows.append(row)
    return Table(header, rows)


def stat_of(slice_: SliceStats | None, metric: str) -> Stat | None:
    return slice_.stats.get(metric) if slice_ is not None else None
