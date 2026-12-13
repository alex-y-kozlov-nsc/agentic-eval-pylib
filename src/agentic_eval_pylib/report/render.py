"""Rendering the reports of a judging run into the store: the same function for the Judge job and for a notebook.

``publish_reports`` reads a judging run back from the store and writes ``report.html``, ``business_report.html`` and
``report.xlsx`` (the workbook needs the ``excel`` extra), and, when the run has a baseline or one is given,
``compare.html`` and ``compare.xlsx``, under ``judgements/<judge run id>/reports/``. ``include_text=False`` leaves out
every question, answer, fact, chunk and quote, which is the form a notebook shows in Cursor.
"""

from __future__ import annotations

from ..contracts import Comparison
from ..store import Store
from .data import ReportData, load_report_data
from .html import render_business_html, render_compare_html, render_report_html
from .tables import (
    Table,
    cases_table,
    changed_cases,
    chunks_table,
    claims_table,
    compare,
    compare_metrics,
    compare_overview,
    facts_table,
    gate_table,
    queries_table,
    retrieval_table,
    run_table,
    slice_overview,
    summary_table,
    turns_table,
)

REPORT_HTML: str = "report.html"
BUSINESS_HTML: str = "business_report.html"
REPORT_XLSX: str = "report.xlsx"
COMPARE_HTML: str = "compare.html"
COMPARE_XLSX: str = "compare.xlsx"


def report_sheets(data: ReportData, *, include_text: bool) -> dict[str, Table]:
    """The sheets of ``report.xlsx``, in order."""

    details = data.details
    sheets: dict[str, Table] = {
        "Summary": summary_table(data.summary),
        "Slices": slice_overview(data.summary),
        "Gate": gate_table(data.summary.gate),
        "Run": run_table(data),
        "Cases": cases_table(details, include_text=include_text),
        "Facts": facts_table(details, include_text=include_text),
        "Retrieval": retrieval_table(details),
        "Claims": claims_table(details, include_text=include_text),
        "Turns": turns_table(details, include_text=include_text),
        "Chunks": chunks_table(details, include_text=include_text),
        "Queries": queries_table(details, include_text=include_text),
    }
    return sheets


def compare_sheets(
    first: ReportData, second: ReportData, comparison: Comparison, *, include_text: bool
) -> dict[str, Table]:
    return {
        "Overview": compare_overview(first, second, comparison),
        "Metrics": compare_metrics(comparison),
        "Changed cases": changed_cases(first, second, include_text=include_text),
    }


def publish_reports(
    store: Store, judge_run_id: str, *, baseline: str | None = None, include_text: bool = True, xlsx: bool = True
) -> list[str]:
    """Render and store the reports. Returns the file names written. A missing ``openpyxl`` raises ``ImportError``."""

    data: ReportData = load_report_data(store, judge_run_id)
    written: list[str] = []

    def put(name: str, content: str | bytes) -> None:
        store.write_report_file(judge_run_id, name, content.encode("utf-8") if isinstance(content, str) else content)
        written.append(name)

    put(REPORT_HTML, render_report_html(data, include_text=include_text))
    put(BUSINESS_HTML, render_business_html(data, include_text=include_text))
    other: str | None = baseline or data.manifest.baseline
    other_data: ReportData | None = load_report_data(store, other) if other else None
    comparison: Comparison | None = compare(other_data, data) if other_data else None
    if xlsx:
        from .xlsx import render_workbook

        put(REPORT_XLSX, render_workbook(report_sheets(data, include_text=include_text)))
    if other_data is not None and comparison is not None:
        put(COMPARE_HTML, render_compare_html(other_data, data, comparison, include_text=include_text))
        if xlsx:
            put(COMPARE_XLSX, render_workbook(compare_sheets(other_data, data, comparison, include_text=include_text)))
    return written
