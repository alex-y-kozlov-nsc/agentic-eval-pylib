"""Synthetic golden workbooks for tests and notebooks. Every text is marked ``SYNTHETIC``: never real HR content.

Needs the ``excel`` extra (``openpyxl``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from openpyxl import Workbook

CASE_HEADER: tuple[str, ...] = ("user query", "persona", "golden answer", "expected sources", "id")
CHANGE_LOG_HEADER: tuple[str, ...] = (
    "id",
    "sheet row",
    "user query",
    "original text (changed part)",
    "new text",
    "evidence from UAT (thumbs-up = 1)",
    "why",
)


def synthetic_rows(count: int, *, start: int = 1) -> list[dict[str, str]]:
    """``count`` synthetic cases with ids ``start``..``start+count-1``, alternating personas."""

    personas: tuple[str, ...] = ("professional", "manager")
    return [
        {
            "id": str(n),
            "user query": f"SYNTHETIC question {n}",
            "persona": personas[n % 2],
            "golden answer": f"SYNTHETIC golden answer {n}. It states fact {n}a and fact {n}b.",
            "expected sources": f"SYNTHETIC-doc-{n}.pdf; SYNTHETIC-doc-{n + 1}.pdf" if n % 3 else "",
        }
        for n in range(start, start + count)
    ]


def write_synthetic_workbook(
    path: Path,
    *,
    rows: Sequence[Mapping[str, str]] | None = None,
    count: int = 10,
    id_column: bool = True,
    change_log: Sequence[tuple[str, str]] | None = None,
) -> Path:
    """Write a workbook in the layout of the golden sheets. ``change_log`` is (case id, reason) rows for sheet two."""

    cases: list[Mapping[str, str]] = list(rows) if rows is not None else list(synthetic_rows(count))
    workbook: Workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Sheet1"
    header: tuple[str, ...] = CASE_HEADER if id_column else CASE_HEADER[:-1]
    sheet.append(list(header))
    for row in cases:
        sheet.append([row.get(column, "") for column in header])
    if change_log is not None:
        log = workbook.create_sheet("Change Log")
        log.append(list(CHANGE_LOG_HEADER))
        for position, (case_id, why) in enumerate(change_log, start=2):
            log.append([case_id, position, "SYNTHETIC question", "SYNTHETIC old text", "SYNTHETIC new text", 1, why])
    workbook.save(path)
    return path


def corrected_rows(rows: Sequence[Mapping[str, str]], corrections: Mapping[str, str]) -> list[dict[str, str]]:
    """A copy of ``rows`` where the golden answer of each case id in ``corrections`` is replaced."""

    return [{**row, "golden answer": corrections.get(row["id"], row["golden answer"])} for row in rows]
