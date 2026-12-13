"""Reports of a judging run: ``report.xlsx``, ``report.html``, ``business_report.html`` and the comparison of two runs.

Built from what is stored (``load_report_data``), by pure table builders (``tables``) that every format shares, so the
numbers agree everywhere. ``publish_reports`` is called at the end of the Judge job and from the reporting notebook.
``report.xlsx`` needs the ``excel`` extra; the HTML pages need nothing.
"""

from .data import CaseDetail, ReportData, load_report_data
from .html import render_business_html, render_compare_html, render_report_html
from .render import (
    BUSINESS_HTML,
    COMPARE_HTML,
    COMPARE_XLSX,
    REPORT_HTML,
    REPORT_XLSX,
    compare_sheets,
    publish_reports,
    report_sheets,
)
from .tables import Table, compare

__all__ = [
    "BUSINESS_HTML",
    "COMPARE_HTML",
    "COMPARE_XLSX",
    "REPORT_HTML",
    "REPORT_XLSX",
    "CaseDetail",
    "ReportData",
    "Table",
    "compare",
    "compare_sheets",
    "load_report_data",
    "publish_reports",
    "render_business_html",
    "render_compare_html",
    "render_report_html",
    "report_sheets",
]
