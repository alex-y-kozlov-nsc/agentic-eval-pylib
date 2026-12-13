"""``report.html``, ``business_report.html`` and ``compare.html``: self-contained pages, standard library only.

Every number is shown with its ``n`` and its 95 % interval; there is no small-sample caution because the interval is the
caution. Every value is escaped. Text of the case (questions, answers, golden answers) appears only when
``include_text`` is true.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any

from ..contracts import Comparison, GateResult
from ..contracts.summary import SliceStats, Stat
from .data import CaseDetail, ReportData
from .tables import (
    Table,
    changed_cases,
    compare_metrics,
    compare_overview,
    failed_conditions,
    gate_table,
    is_percent,
    run_table,
    slice_overview,
    stat_of,
)

STYLE: str = """
body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:1100px;color:#1d2733;line-height:1.45}
h1{font-size:1.6rem}h2{font-size:1.2rem;margin-top:2rem;border-bottom:1px solid #d5dbe2;padding-bottom:.2rem}
table{border-collapse:collapse;margin:.6rem 0;font-size:.9rem}
th,td{border:1px solid #d5dbe2;padding:.3rem .55rem;text-align:left;vertical-align:top}
th{background:#eef1f5}.num{text-align:right;white-space:nowrap}
.banner{padding:.8rem 1rem;border-radius:6px;margin:1rem 0;font-weight:600}
.pass{background:#dff3e4;color:#1b5e2e}.fail{background:#fbe0de;color:#8c1d18}.warn{background:#fff1cc;color:#7a5600}
.unusable{background:#e3e6ea;color:#333}.cards{display:flex;flex-wrap:wrap;gap:.8rem}
.card{border:1px solid #d5dbe2;border-radius:6px;padding:.7rem 1rem;min-width:200px}
.card b{font-size:1.4rem;display:block}
.muted{color:#5b6773;font-size:.85rem}.bar{display:flex;height:1.2rem;border-radius:4px;overflow:hidden;margin:.4rem 0}
.bar span{display:block;height:100%}pre{white-space:pre-wrap;background:#f6f8fa;padding:.5rem;border-radius:4px}
"""
BANNER: dict[str, tuple[str, str]] = {
    "pass": ("pass", "Every gate holds."),
    "fail": ("fail", "A gate is violated."),
    "inconclusive": ("warn", "Inconclusive: an interval contains a threshold, so more cases are needed to decide."),
    "unusable": ("unusable", "Unusable: the run was refused or stopped, or too many cases could not be judged."),
}


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def fmt(value: float | None, metric: str = "") -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%" if is_percent(metric) else f"{value:.2f}"


def fmt_stat(stat: Stat | None, metric: str = "") -> str:
    """``86.0% (79.1% to 91.0%), n=143``."""

    if stat is None or stat.value is None:
        return "-"
    text: str = fmt(stat.value, metric)
    if stat.low is not None and stat.high is not None:
        text += f" ({fmt(stat.low, metric)} to {fmt(stat.high, metric)})"
    return f"{text}, n={stat.n}"


def page(title: str, body: str) -> str:
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title>'
        f"<style>{STYLE}</style></head><body><h1>{esc(title)}</h1>{body}</body></html>"
    )


def table_html(table: Table, *, numeric: Sequence[str] = ()) -> str:
    head: str = "".join(f"<th>{esc(h)}</th>" for h in table.header)
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        for name, value in zip(table.header, row, strict=False):
            css: str = ' class="num"' if name in numeric or isinstance(value, (int, float)) else ""
            cells.append(f"<td{css}>{esc('' if value is None else value)}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def gate_banner(gate: GateResult | None) -> str:
    if gate is None:
        return ""
    css, text = BANNER[gate.status]
    return f'<div class="banner {css}">Gate: {esc(gate.status)}. {esc(text)}</div>'


# ---- report.html


def _summary_html(data: ReportData) -> str:
    """One table per slice: every metric with its value, interval and n."""

    parts: list[str] = []
    for name, slice_ in data.summary.slices.items():
        rows: list[list[Any]] = [[m, fmt_stat(s, m)] for m, s in slice_.stats.items() if s.value is not None]
        parts.append(
            f'<h3>{esc(name)}</h3><p class="muted">{slice_.cases} cases, {slice_.judged} judged, '
            f"{slice_.could_not_evaluate} could not be judged</p>"
            + table_html(Table(["metric", "value (95 % interval), n"], rows))
        )
    return "".join(parts)


def _failed_html(details: Sequence[CaseDetail], include_text: bool) -> str:
    failed: list[CaseDetail] = [d for d in details if d.row.passed is False]
    if not failed:
        return "<p>No case failed.</p>"
    rows: list[list[Any]] = []
    for d in failed:
        row: list[Any] = [d.row.result.run_id, d.row.case_id, d.row.answer_type, failed_conditions(d.row)]
        if include_text:
            final = d.trajectory.final_turn()
            row += [d.case.user_query, final.emitted_text if final else "", d.case.golden_answer]
        rows.append(row)
    header: list[str] = ["run", "case", "answer type", "failed conditions"] + (
        ["question", "answer", "golden answer"] if include_text else []
    )
    return table_html(Table(header, rows))


def render_report_html(data: ReportData, *, include_text: bool = True) -> str:
    unjudged: list[CaseDetail] = [d for d in data.details if d.row.passed is None]
    body: str = (
        gate_banner(data.manifest.gate)
        + "<h2>Gate checks</h2>"
        + (
            table_html(gate_table(data.summary.gate))
            if data.summary.gate.checks
            else "<p>The profile has no gates.</p>"
        )
        + "<h2>Slices</h2>"
        + table_html(slice_overview(data.summary))
        + "<h2>Metrics</h2>"
        + _summary_html(data)
        + "<h2>Cases that failed</h2>"
        + _failed_html(data.details, include_text)
        + (
            f"<h2>Cases that could not be judged</h2><p>{', '.join(esc(d.row.case_id) for d in unjudged)}</p>"
            if unjudged
            else ""
        )
        + "<h2>Run</h2>"
        + table_html(run_table(data))
    )
    return page(f"HR evaluation report: {data.judge_run_id}", body)


# ---- business_report.html

ATTRIBUTION_ORDER: tuple[tuple[str, str, str], ...] = (
    ("covered", "stated in the answer", "#2e8b57"),
    ("generation", "read by the app but not stated", "#e0a030"),
    ("selection", "retrieved but not read", "#d9772b"),
    ("retrieval", "never retrieved", "#c0392b"),
    ("unanswered", "no answer was given", "#8a8f98"),
)


def _headline(data: ReportData) -> str:
    stat: Stat | None = stat_of(data.summary.slices.get("overall"), "hr_pass.rate")
    target: float = data.accuracy_target
    if stat is None or stat.value is None or stat.low is None or stat.high is None:
        return '<div class="banner unusable">There is no accuracy to report: no case could be judged.</div>'
    if stat.low >= target:
        css, verdict = "pass", "meets the target: even the low end of the interval is above it"
    elif stat.high < target:
        css, verdict = "fail", "is below the target: even the high end of the interval is under it"
    else:
        css, verdict = "warn", "cannot be told from the target with this many cases: the interval contains it"
    return (
        f'<div class="banner {css}">Accuracy {fmt(stat.value, "pass")} (95 % interval {fmt(stat.low, "pass")} to '
        f"{fmt(stat.high, 'pass')}) on {stat.n} cases {verdict}. Target: {fmt(target, 'pass')}.</div>"
    )


def _card(label: str, stat: Stat | None, metric: str, note: str = "") -> str:
    value: str = fmt(stat.value, metric) if stat else "-"
    detail: str = fmt_stat(stat, metric) if stat and stat.value is not None else "no case measures this"
    return (
        f'<div class="card"><span>{esc(label)}</span><b>{esc(value)}</b><span class="muted">{esc(detail)}</span>'
        + (f'<br><span class="muted">{esc(note)}</span>' if note else "")
        + "</div>"
    )


def _scorecards(overall: SliceStats | None) -> str:
    def get(metric: str) -> Stat | None:
        return stat_of(overall, metric)

    cards: list[str] = [
        _card("Accuracy (all conditions of the pass policy)", get("hr_pass.rate"), "hr_pass.rate"),
        _card("Correctness, 1 to 5", get("correctness.mean"), "correctness.mean"),
        _card("Facts stated", get("fact_coverage.mean"), "fact_coverage.mean"),
        _card("Claims supported by what the app read", get("faithfulness.mean"), "faithfulness.mean"),
        _card("Answers that contradict the reference", get("contradiction.rate"), "contradiction.rate"),
        _card("Right department", get("contact.department_correct.rate"), "contact.department_correct.rate"),
    ]
    return f'<div class="cards">{"".join(cards)}</div>'


def _breakdown(summary_slices: dict[str, SliceStats]) -> str:
    rows: list[list[Any]] = []
    for name, slice_ in summary_slices.items():
        stat: Stat | None = slice_.stats.get("hr_pass.rate")
        rows.append([name, slice_.cases, fmt_stat(stat, "hr_pass.rate") if stat and stat.value is not None else "-"])
    return table_html(Table(["group", "cases", "accuracy (95 % interval), n"], rows))


def _facts_go(overall: SliceStats | None) -> str:
    stats: dict[str, Stat | None] = {
        key: stat_of(overall, f"attribution.{key}_share") for key, _, _ in ATTRIBUTION_ORDER
    }
    total: float = sum(s.value or 0 for s in stats.values() if s)
    if not total:
        return "<p>No reference facts to place.</p>"
    segments: list[str] = []
    for key, label, color in ATTRIBUTION_ORDER:
        stat: Stat | None = stats[key]
        if stat is not None:
            width: float = (stat.value or 0) / total * 100
            segments.append(f'<span style="width:{width:.2f}%;background:{color}" title="{esc(label)}"></span>')
    bar: str = "".join(segments)
    rows: list[list[Any]] = [
        [label, fmt_stat(stats[key], "share")] for key, label, _ in ATTRIBUTION_ORDER if stats[key]
    ]
    return f'<div class="bar">{bar}</div>' + table_html(
        Table(["where the reference facts go", "share (95 % interval), n=facts"], rows)
    )


def _conversation(overall: SliceStats | None) -> str:
    items: list[tuple[str, str]] = [
        ("Cases with a clarifying question", "conversation.clarification_rate"),
        ("Clarifying questions that were unnecessary", "conversation.unnecessary_rate"),
        ("Median time to an answer, ms", "cost.latency_p50_ms"),
        ("95th percentile, ms", "cost.latency_p95_ms"),
    ]
    rows: list[list[Any]] = [[label, fmt_stat(stat_of(overall, m), m)] for label, m in items]
    return table_html(Table(["", "value"], rows))


def render_business_html(data: ReportData, *, include_text: bool = False) -> str:
    overall: SliceStats | None = data.summary.slices.get("overall")
    unjudged: int = data.summary.could_not_evaluate
    note: str = (
        f'<p class="muted">{unjudged} of {data.summary.cases} cases could not be judged and are not counted '
        "as failures.</p>"
        if unjudged
        else ""
    )
    body: str = (
        _headline(data) + note + "<h2>Scorecards</h2>" + _scorecards(overall) + "<h2>By group</h2>"
        + _breakdown(data.summary.slices) + "<h2>Where the reference facts go</h2>" + _facts_go(overall)
        + "<h2>Conversation and speed</h2>" + _conversation(overall) + "<h2>Cases to review</h2>"
        + _failed_html(data.details, include_text)
    )  # fmt: skip
    return page(f"HR assistant: how well does it answer? ({data.judge_run_id})", body)


# ---- compare.html


def render_compare_html(
    first: ReportData, second: ReportData, comparison: Comparison, *, include_text: bool = True
) -> str:
    verdict: str = (
        "No measurable change: the interval of the change contains zero, and the discordant pairs do not "
        "tell the runs apart."
        if comparison.no_measurable_change
        else "The two runs differ by more than the noise."
    )
    css: str = (
        "warn" if comparison.no_measurable_change else ("pass" if (comparison.pass_delta.value or 0) > 0 else "fail")
    )
    same: bool = first.manifest.profile.judge_hash == second.manifest.profile.judge_hash
    body: str = (
        f'<div class="banner {css}">{esc(verdict)}</div>'
        + ("" if same else '<div class="banner warn">Different judge_hash values: the scores do not compare.</div>')
        + "<h2>Overview</h2>" + table_html(compare_overview(first, second, comparison))
        + "<h2>Metrics</h2>" + table_html(compare_metrics(comparison))
        + "<h2>Cases whose result changed</h2>" + table_html(changed_cases(first, second, include_text=include_text))
    )  # fmt: skip
    return page(f"Comparison: {first.judge_run_id} and {second.judge_run_id}", body)
