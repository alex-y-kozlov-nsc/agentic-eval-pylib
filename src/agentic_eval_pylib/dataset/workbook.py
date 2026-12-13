"""Reading the golden workbooks: the column contract of today's ``cases.py``, and the change log of a corrected one.

The first sheet is the case sheet. Required columns (header matched without case or extra spaces): ``user query``,
``persona``, ``golden answer``. Optional: ``id`` (a case without one is called ``row-<n>`` after its sheet row),
``expected sources`` (separated by ``;``) and ``topic``. A bad row fails the whole load before anything is written.
Error messages name the file, the row and the column, and never repeat a cell: cells are HR content.

The change log is the sheet ``Change Log`` of a corrected workbook, with the columns ``id`` and ``why`` (the other
columns hold the old and the new text and are not read).

Needs the ``excel`` extra (``openpyxl``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from .._xlsx import cell_text as _text
from .._xlsx import header_key as _key
from ..contracts import Case, CaseChange
from ..contracts.base import safe_errors
from ..contracts.dataset import Persona

REQUIRED_COLUMNS: tuple[str, ...] = ("user query", "persona", "golden answer")
PERSONAS: tuple[str, ...] = ("executive", "manager", "professional", "craft")
CHANGE_LOG_SHEET: str = "Change Log"


class CaseLoadError(ValueError):
    """The workbook cannot be turned into cases or changes. The message names the file, the row and the column."""


def file_sha256(path: Path) -> str:
    """SHA-256 of the file, kept in ``dataset.json`` so a version can be traced to the exact workbook."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_rows(path: Path, sheet: str | None) -> list[tuple[Any, ...]]:
    from openpyxl import load_workbook  # only reading a workbook needs the excel extra, not verifying a version

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet is None:
            worksheet = workbook.worksheets[0]
        elif sheet in workbook.sheetnames:
            worksheet = workbook[sheet]
        else:
            raise CaseLoadError(f"{path.name}: there is no sheet named {sheet!r}")
        return list(worksheet.iter_rows(values_only=True))
    finally:
        workbook.close()


def _columns(path: Path, header: tuple[Any, ...], required: tuple[str, ...]) -> dict[str, int]:
    columns: dict[str, int] = {}
    for position, value in enumerate(header):
        key: str = _key(value)
        if key and key not in columns:
            columns[key] = position
    missing: list[str] = [name for name in required if name not in columns]
    if missing:
        raise CaseLoadError(f"{path.name}: missing required column(s): {', '.join(missing)}")
    return columns


def _cell(row: tuple[Any, ...], columns: dict[str, int], name: str) -> str:
    position: int | None = columns.get(name)
    if position is None or position >= len(row):
        return ""
    return _text(row[position])


def load_cases(path: Path) -> list[Case]:
    """Every case on the first sheet. Any bad row fails the whole load."""

    rows: list[tuple[Any, ...]] = _read_rows(path, None)
    if not rows:
        raise CaseLoadError(f"{path.name}: the first sheet is empty")
    columns: dict[str, int] = _columns(path, rows[0], REQUIRED_COLUMNS)
    cases: list[Case] = []
    seen: set[str] = set()
    for row_number, row in enumerate(rows[1:], start=2):
        if all(not _text(value) for value in row):
            continue
        for name in REQUIRED_COLUMNS:
            if not _cell(row, columns, name):
                raise CaseLoadError(f"{path.name}: row {row_number}: empty {name}")
        persona: str = _cell(row, columns, "persona").lower()
        if persona not in PERSONAS:
            raise CaseLoadError(
                f"{path.name}: row {row_number}: unknown persona (expected one of {', '.join(sorted(PERSONAS))})"
            )
        case_id: str = _cell(row, columns, "id") or f"row-{row_number}"
        try:
            case: Case = Case(
                id=case_id,
                persona=cast(Persona, persona),  # checked against PERSONAS above
                user_query=" ".join(_cell(row, columns, "user query").split()),
                golden_answer=_cell(row, columns, "golden answer"),
                expected_sources=[p.strip() for p in _cell(row, columns, "expected sources").split(";") if p.strip()],
                topic=_cell(row, columns, "topic") or None,
            )
        except ValidationError as exc:
            raise CaseLoadError(f"{path.name}: row {row_number}: {safe_errors(exc)}") from None
        if case.id in seen:
            raise CaseLoadError(f"{path.name}: row {row_number}: duplicate id")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise CaseLoadError(f"{path.name}: the first sheet has no cases")
    return cases


def load_change_log(path: Path, *, sheet: str = CHANGE_LOG_SHEET) -> list[CaseChange]:
    """One ``CaseChange`` (kind ``changed``) per row of the change-log sheet, with the ``why`` column as the reason.

    A case can have more than one row: the 24 rows of the corrected workbook cover 23 cases.
    """

    rows: list[tuple[Any, ...]] = _read_rows(path, sheet)
    if not rows:
        raise CaseLoadError(f"{path.name}: sheet {sheet!r} is empty")
    columns: dict[str, int] = _columns(path, rows[0], ("id", "why"))
    changes: list[CaseChange] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if all(not _text(value) for value in row):
            continue
        case_id: str = _cell(row, columns, "id")
        if not case_id:
            raise CaseLoadError(f"{path.name}: sheet {sheet!r}: row {row_number}: empty id")
        try:
            changes.append(CaseChange(case_id=case_id, kind="changed", reason=_cell(row, columns, "why")))
        except ValidationError as exc:
            raise CaseLoadError(f"{path.name}: sheet {sheet!r}: row {row_number}: {safe_errors(exc)}") from None
    return changes
