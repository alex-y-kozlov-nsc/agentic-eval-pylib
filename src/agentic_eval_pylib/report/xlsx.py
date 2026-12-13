"""``report.xlsx``: one sheet per table. Needs the ``excel`` extra (``openpyxl``).

Cells that hold text of the case (answers, chunks) can contain control characters, which a workbook refuses, or start
with ``=``, which a workbook would run as a formula; both are made safe. A cell is cut at 32 000 characters.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from io import BytesIO
from typing import Any

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .tables import Table, is_percent

CELL_LIMIT: int = 32000
HEADER_FILL: PatternFill = PatternFill("solid", fgColor="DDE3EA")
TEXT_COLUMNS: frozenset[str] = frozenset({
    "question", "answer", "golden answer", "fact text", "quote", "text", "query", "reply", "clarification question",
})  # fmt: skip


def safe_cell(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return safe_cell(json.dumps(value, ensure_ascii=False))
    if isinstance(value, str):
        value = ILLEGAL_CHARACTERS_RE.sub(" ", value)
        if len(value) > CELL_LIMIT:
            return value[:CELL_LIMIT] + " ...(truncated)"
    return value


def render_workbook(sheets: Mapping[str, Table]) -> bytes:
    """The workbook with one sheet per table, in the order given."""

    workbook: Workbook = Workbook()
    workbook.remove(workbook.active)  # type: ignore[arg-type]
    for title, table in sheets.items():
        sheet: Any = workbook.create_sheet(title[:31])
        sheet.append(table.header)
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = HEADER_FILL
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for row in table.rows:
            sheet.append([safe_cell(v) for v in row])
            for cell in sheet[sheet.max_row]:
                if cell.data_type == "f":  # a string that starts with "=" is stored as a formula; ours is text
                    cell.data_type = "s"
        sheet.freeze_panes = "A2"
        if table.rows:
            sheet.auto_filter.ref = f"A1:{get_column_letter(len(table.header))}{len(table.rows) + 1}"
        for index, name in enumerate(table.header, 1):
            sheet.column_dimensions[get_column_letter(index)].width = 60 if name in TEXT_COLUMNS else 16
            if name in TEXT_COLUMNS:
                for cell in sheet[get_column_letter(index)][1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
        _percentages(sheet, table)
    out: BytesIO = BytesIO()
    workbook.save(out)
    return out.getvalue()


def _percentages(sheet: Any, table: Table) -> None:
    """Show shares as percentages (the value stays a number). The summary has a metric per row, others per column."""

    def mark(cell: Any) -> None:
        if isinstance(cell.value, float) and 0 <= cell.value <= 1:
            cell.number_format = "0.0%"

    if table.header[0] == "metric":  # the summary: a value, a low, a high and an n per slice
        for position, row in enumerate(table.rows, 2):
            if is_percent(str(row[0])):
                for index, name in enumerate(table.header, 1):
                    if index > 1 and not name.endswith(" n"):
                        mark(sheet.cell(row=position, column=index))
        return
    for index, name in enumerate(table.header, 1):
        if is_percent(name) or name in ("low", "high"):
            for row in sheet.iter_rows(min_row=2, min_col=index, max_col=index):
                mark(row[0])
