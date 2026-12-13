"""The label workflow: which questions people label, the Excel sheet they label them in, and the labels that come back.

People cannot label every question, so they label a sample: **every question where the decider and the LLM disagree**,
and a seeded share of the agreements, drawn within the strata of answer type and topic. A sampled agreement stands for
the agreements that were not drawn, so it carries a weight (the stratum's agreements divided by those drawn); the
measures are weighted, and the error rate of the decider is not inflated by the extra disagreements.

The sheet has one row per sampled question, the question and the two verdicts, and an empty ``label`` column. Rows
with an empty label are ignored; a label that cannot be read stops the import with the row number and the reason,
never the cell.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..contracts import Label
from ..contracts.verdict import Scalar
from ..errors import SafeMessage
from .items import CalibrationItem

SHEET: str = "Labels"
HEADER: tuple[str, ...] = (
    "item", "judgement", "case", "subject", "passage", "probability", "decider", "llm", "label", "weight", "labeled by",
    "notes",
)  # fmt: skip
TRUE: frozenset[str] = frozenset({"true", "yes", "y", "1", "t"})
FALSE: frozenset[str] = frozenset({"false", "no", "n", "0", "f"})


class LabelSheetError(SafeMessage, ValueError):
    """A sheet that cannot be read. The message names rows and rules, never a cell."""


def item_key(item: CalibrationItem) -> str:
    return "|".join((item.judgement, item.case_id, item.subject or "", item.source or ""))


def _order(item: CalibrationItem, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{item_key(item)}".encode()).hexdigest()


def plan_labelling(
    items: Sequence[CalibrationItem], *, agreement_share: float = 0.2, seed: int = 7
) -> list[tuple[CalibrationItem, float]]:
    """The questions to label and the weight of each: every disagreement, and a share of the agreements per stratum."""

    if not 0 < agreement_share <= 1:
        raise ValueError("the share of agreements to label is above 0 and at most 1")
    chosen: list[tuple[CalibrationItem, float]] = [(i, 1.0) for i in items if i.llm is None or i.disagrees]
    strata: dict[tuple[str, str], list[CalibrationItem]] = defaultdict(list)
    for item in items:
        if item.llm is not None and not item.disagrees:
            strata[(item.judgement, item.stratum)].append(item)
    for group in strata.values():
        drawn: int = max(1, math.ceil(agreement_share * len(group)))
        picked: list[CalibrationItem] = sorted(group, key=lambda i: _order(i, seed))[:drawn]
        chosen += [(item, len(group) / drawn) for item in picked]
    return sorted(chosen, key=lambda pair: item_key(pair[0]))


def export_label_sheet(
    path: Path,
    plan: Sequence[tuple[CalibrationItem, float]],
    context: Callable[[CalibrationItem], Mapping[str, str]] | None = None,
) -> Path:
    """Write the sheet. ``context`` adds columns of text (the question, the fact) for the people who label; optional so
    that a sheet can also be written without any case text."""

    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font

    extra: list[str] = sorted({name for item, _ in plan for name in (context(item) if context else {})})
    book: Workbook = Workbook()
    sheet: Any = book.active
    sheet.title = SHEET
    sheet.append([*HEADER[:8], *extra, *HEADER[8:]])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for item, weight in plan:
        described: Mapping[str, str] = context(item) if context else {}
        row: list[Any] = [
            item_key(item), item.judgement, item.case_id, item.subject or "", item.source or "",
            round(item.probability, 4),
            str(item.decision), "" if item.llm is None else str(item.llm),
            *[ILLEGAL_CHARACTERS_RE.sub(" ", str(described.get(name, "")))[:32000] for name in extra],
            "", round(weight, 6), "", "",
        ]  # fmt: skip
        sheet.append(row)
        for cell in sheet[sheet.max_row]:
            if cell.data_type == "f":
                cell.data_type = "s"
    sheet.freeze_panes = "A2"
    book.save(path)
    return path


def parse_value(text: str) -> Scalar:
    """A label from the sheet: yes or no (and the like), or a whole number (a correctness grade)."""

    cleaned: str = text.strip().lower()
    if cleaned in TRUE and cleaned != "1":
        return True
    if cleaned in FALSE and cleaned != "0":
        return False
    try:
        return int(cleaned)
    except ValueError:
        raise ValueError("a label is yes, no, or a whole number") from None


def import_label_sheet(
    path: Path, *, labeled_by: str, now: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> list[Label]:
    """The labels of a filled sheet. All or nothing: one bad row stops the import and names the row."""

    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if SHEET not in book.sheetnames:
            raise LabelSheetError(f"the workbook has no sheet {SHEET}")
        rows: list[tuple[Any, ...]] = list(book[SHEET].iter_rows(values_only=True))
    finally:
        book.close()
    if not rows:
        raise LabelSheetError("the sheet is empty")
    header: list[str] = [str(c or "").strip() for c in rows[0]]
    missing: list[str] = [c for c in ("item", "judgement", "case", "label", "weight") if c not in header]
    if missing:
        raise LabelSheetError(f"the sheet lacks the columns {', '.join(missing)}")
    labels: list[Label] = []
    seen: set[str] = set()
    for number, values in enumerate(rows[1:], start=2):
        cells: dict[str, Any] = dict(zip(header, values, strict=False))
        raw: Any = cells.get("label")
        if raw is None or str(raw).strip() == "":
            continue
        key: str = str(cells["item"])
        if key in seen:
            raise LabelSheetError(f"row {number}: the question appears twice")
        seen.add(key)
        try:
            value: Scalar = parse_value(str(raw))
            weight: float = float(cells.get("weight") or 1.0)
            if weight <= 0:
                raise ValueError("a weight is above 0")
        except ValueError as error:
            raise LabelSheetError(f"row {number}: {error}") from None
        labels.append(
            Label(
                judgement=str(cells["judgement"]), case_id=str(cells["case"]),
                subject=str(cells.get("subject") or "") or None,
                source=str(cells.get("passage") or "") or None, value=value,
                labeled_by=str(cells.get("labeled by") or labeled_by), labeled_at=now(), weight=weight,
            )
        )  # fmt: skip
    return labels


def provisional_labels(
    items: Sequence[CalibrationItem], *, now: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> list[Label]:
    """The LLM's verdicts as labels, for a calibration that people have not labelled yet. The record says so."""

    return [
        Label(
            judgement=i.judgement,
            case_id=i.case_id,
            subject=i.subject,
            source=i.source,
            value=i.llm,
            labeled_by="llm",
            labeled_at=now(),
        )
        for i in items
        if i.llm is not None
    ]
