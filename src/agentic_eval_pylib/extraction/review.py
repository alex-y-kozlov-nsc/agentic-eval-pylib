"""The review loop for the HR experts: export the facts to Excel, import the corrections.

One row per live fact (a case with none gets one blank-fact row). A reviewer can edit a fact's text, mark a row in the
``delete`` column, add a row (blank ``fact id``), and change the answer type and the expected department. On import
every case that is in the sheet becomes reviewed, and each fact gets a state: ``accepted`` (text unchanged),
``edited`` (text changed, or added by the reviewer) or ``deleted`` (marked, or its row removed). Deleted facts stay in
the list so that ids are stable.

The whole sheet is validated before anything is written. The golden answer in the sheet must equal the case's: a
correction of the golden answer is a new workbook and a new dataset version, not an edit here. Messages name case ids
and columns, never cell text.

``select_sample`` picks the same cases for the same seed, by hashing the case id, so a spot check can be repeated.
``accept_cases`` is the explicit decision to accept the extraction as it is for cases nobody opened.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from pydantic import ValidationError

from .._xlsx import cell_text, header_key
from ..contracts import Case, DatasetVersion, Fact, ReferenceFacts
from ..contracts.base import safe_errors
from ..contracts.dataset import AnswerType
from ..sampling import select_sample
from ..store import Store
from .guards import ANSWER_TYPES

REVIEW_COLUMNS: tuple[str, ...] = (
    "case id",
    "user query",
    "golden answer",
    "answer type",
    "expected department",
    "fact id",
    "fact",
    "delete",
)
_WIDTHS: tuple[int, ...] = (16, 40, 60, 12, 24, 8, 70, 8)


class ReviewSheetError(ValueError):
    """The review sheet cannot be applied. Nothing was written. The message names case ids and columns."""


@dataclass(frozen=True)
class ExportSummary:
    cases: int
    rows: int


@dataclass(frozen=True)
class ImportSummary:
    cases: tuple[str, ...]
    accepted: int
    edited: int
    deleted: int
    added: int


def _facts_by_case(store: Store, name: str, version: str) -> dict[str, ReferenceFacts]:
    return {f.case_id: f for f in store.read_reference_facts(name, version)}


def export_review_sheet(
    store: Store,
    name: str,
    version: str,
    path: Path,
    *,
    sample: int | None = None,
    seed: int = 7,
    only_unreviewed: bool = False,
    case_ids: Sequence[str] | None = None,
) -> ExportSummary:
    """Write the review sheet. ``sample`` exports that many cases (by ``seed``); ``case_ids`` names them."""

    cases: dict[str, Case] = {c.id: c for c in store.read_cases(name, version)}
    facts: dict[str, ReferenceFacts] = _facts_by_case(store, name, version)
    wanted: list[str] = [i for i in cases if i in facts] if case_ids is None else list(case_ids)
    unknown: list[str] = [i for i in wanted if i not in facts]
    if unknown:
        raise ReviewSheetError(f"no extracted facts for case(s): {', '.join(unknown[:10])}")
    if only_unreviewed:
        wanted = [i for i in wanted if not facts[i].reviewed]
    if sample is not None:
        wanted = select_sample(wanted, sample, seed)
    workbook: Workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Facts"
    sheet.append(list(REVIEW_COLUMNS))
    for header_cell in sheet[1]:
        header_cell.font = Font(bold=True)
    rows: int = 0
    for case_id in wanted:
        case: Case = cases[case_id]
        entry: ReferenceFacts = facts[case_id]
        live: list[Fact] = [f for f in entry.facts if f.review != "deleted"] or [Fact.model_construct(id="", text="")]
        for fact in live:
            sheet.append(
                [
                    case.id,
                    case.user_query,
                    case.golden_answer,
                    entry.answer_type,
                    entry.expected_department or "",
                    fact.id,
                    fact.text,
                    "",
                ]
            )
            rows += 1
    for column, width in zip("ABCDEFGH", _WIDTHS, strict=True):
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return ExportSummary(cases=len(wanted), rows=rows)


def _read_sheet(path: Path) -> list[dict[str, str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows: list[tuple[Any, ...]] = list(workbook.worksheets[0].iter_rows(values_only=True))
    finally:
        workbook.close()
    header: list[str] = [header_key(v) for v in rows[0]] if rows else []
    missing: list[str] = [c for c in REVIEW_COLUMNS if c not in header]
    if missing:
        raise ReviewSheetError(f"{path.name}: not a review sheet, missing column(s): {', '.join(missing)}")
    position: dict[str, int] = {c: header.index(c) for c in REVIEW_COLUMNS}
    return [
        {c: " ".join(cell_text(row[i] if i < len(row) else None).split()) for c, i in position.items()}
        for row in rows[1:]
    ]


def _next_fact_number(existing: Sequence[Fact], used: set[str]) -> int:
    highest: int = max((int(f.id[1:]) for f in existing if f.id[1:].isdigit()), default=0)
    return max(highest, max((int(i[1:]) for i in used if i[1:].isdigit()), default=0)) + 1


def import_review_sheet(
    store: Store, name: str, version: str, path: Path, *, reviewer: str, reviewed_at: datetime | None = None
) -> ImportSummary:
    """Apply a reviewed sheet. All or nothing: a problem in any case writes nothing."""

    if not reviewer.strip():
        raise ReviewSheetError("a reviewer name is required")
    when: datetime = reviewed_at or datetime.now(UTC)
    cases: dict[str, Case] = {c.id: c for c in store.read_cases(name, version)}
    facts: dict[str, ReferenceFacts] = _facts_by_case(store, name, version)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in _read_sheet(path):
        if row["case id"]:
            grouped.setdefault(row["case id"], []).append(row)
    if not grouped:
        raise ReviewSheetError(f"{path.name}: the sheet has no rows with a case id")
    updated: dict[str, ReferenceFacts] = {}
    counts: dict[str, int] = {"accepted": 0, "edited": 0, "deleted": 0, "added": 0}
    for case_id, rows in grouped.items():
        entry: ReferenceFacts | None = facts.get(case_id)
        if entry is None or case_id not in cases:
            raise ReviewSheetError(f"{path.name}: case {case_id} has no extracted facts in {name}/{version}")
        golden: str = " ".join(cases[case_id].golden_answer.split())
        if any(row["golden answer"] and row["golden answer"] != golden for row in rows):
            raise ReviewSheetError(
                f"{path.name}: case {case_id}: the golden answer in the sheet differs from the dataset; correct the "
                "workbook and import a new version instead"
            )
        updated[case_id] = _apply_case(path, case_id, entry, rows, reviewer, when, counts)
    for case_id, entry in updated.items():
        facts[case_id] = entry
    store.write_reference_facts(name, version, [facts[i] for i in cases if i in facts])
    return ImportSummary(
        cases=tuple(updated),
        accepted=counts["accepted"],
        edited=counts["edited"],
        deleted=counts["deleted"],
        added=counts["added"],
    )


def _agreed(path: Path, case_id: str, rows: list[dict[str, str]], column: str, current: str, fold: Any) -> str:
    """The one value the rows of a case give for ``column``; blank cells (new rows) inherit it. Disagreement raises."""

    values: set[str] = {fold(row[column]) for row in rows if row[column]}
    if len(values) > 1:
        raise ReviewSheetError(f"{path.name}: case {case_id}: the rows disagree on {column}")
    return next(iter(values)) if values else current


def _apply_case(
    path: Path,
    case_id: str,
    entry: ReferenceFacts,
    rows: list[dict[str, str]],
    reviewer: str,
    when: datetime,
    counts: dict[str, int],
) -> ReferenceFacts:
    answer_type: str = _agreed(path, case_id, rows, "answer type", entry.answer_type, str.lower)
    if answer_type not in ANSWER_TYPES:
        raise ReviewSheetError(f"{path.name}: case {case_id}: answer type must be one of {', '.join(ANSWER_TYPES)}")
    department: str = _agreed(path, case_id, rows, "expected department", entry.expected_department or "", str)
    if answer_type in ("contact", "mixed") and not department:
        raise ReviewSheetError(f"{path.name}: case {case_id}: answer type {answer_type} needs an expected department")
    live: dict[str, Fact] = {f.id: f for f in entry.facts if f.review != "deleted"}
    given: list[str] = [r["fact id"] for r in rows if r["fact id"]]
    repeated: list[str] = sorted({i for i in given if given.count(i) > 1})
    if repeated:
        raise ReviewSheetError(
            f"{path.name}: case {case_id}: fact id {', '.join(repeated)} is on more than one row "
            "(leave the fact id blank on a new row)"
        )
    unknown: list[str] = sorted(set(given) - set(live))
    if unknown:
        raise ReviewSheetError(f"{path.name}: case {case_id}: unknown fact id {', '.join(unknown)}")
    result: list[Fact] = [f for f in entry.facts if f.review == "deleted"]  # earlier deletions stay
    seen: set[str] = set()
    used: set[str] = {f.id for f in entry.facts} | set(given)
    number: int = _next_fact_number(entry.facts, used)
    for row in rows:
        text: str = row["fact"]
        if not text:
            continue
        fact_id: str = row["fact id"]
        if row["delete"]:
            if fact_id:
                seen.add(fact_id)
                result.append(Fact(id=fact_id, text=live[fact_id].text, review="deleted"))
                counts["deleted"] += 1
            continue
        if not fact_id:
            while f"f{number}" in used:
                number += 1
            fact_id = f"f{number}"
            used.add(fact_id)
            result.append(Fact(id=fact_id, text=text, review="edited"))
            counts["added"] += 1
            continue
        seen.add(fact_id)
        unchanged: bool = " ".join(live[fact_id].text.split()) == text
        kept_text: str = live[fact_id].text if unchanged else text
        result.append(Fact(id=fact_id, text=kept_text, review="accepted" if unchanged else "edited"))
        counts["accepted" if unchanged else "edited"] += 1
    for fact_id, fact in live.items():  # a row that was removed from the sheet counts as a deletion
        if fact_id not in seen:
            result.append(Fact(id=fact_id, text=fact.text, review="deleted"))
            counts["deleted"] += 1
    result.sort(key=lambda f: int(f.id[1:]))
    try:
        return ReferenceFacts.model_validate(
            entry.model_dump()
            | {
                "answer_type": cast(AnswerType, answer_type),
                "expected_department": department if answer_type != "documented" else None,
                "facts": [f.model_dump() for f in result],
                "reviewed": True,
                "reviewed_by": reviewer,
                "reviewed_at": when,
            }
        )
    except ValidationError as exc:
        raise ReviewSheetError(f"{path.name}: case {case_id}: {safe_errors(exc)}") from None


def accept_cases(
    store: Store,
    name: str,
    version: str,
    case_ids: Iterable[str],
    *,
    reviewer: str,
    reviewed_at: datetime | None = None,
) -> int:
    """Accept the extraction as it is for these cases: every live fact becomes ``accepted`` and the case reviewed.

    This is a decision, recorded with the reviewer's name, for cases nobody opened (for example after a spot check of a
    sample found no problem). It never touches a case that is already reviewed.
    """

    if not reviewer.strip():
        raise ReviewSheetError("a reviewer name is required")
    dataset: DatasetVersion = store.read_dataset_version(name, version)
    facts: dict[str, ReferenceFacts] = _facts_by_case(store, name, version)
    when: datetime = reviewed_at or datetime.now(UTC)
    wanted: list[str] = list(dict.fromkeys(case_ids))
    unknown: list[str] = [i for i in wanted if i not in facts]
    if unknown:
        raise ReviewSheetError(f"no extracted facts for case(s): {', '.join(unknown[:10])}")
    accepted: int = 0
    for case_id in wanted:
        entry: ReferenceFacts = facts[case_id]
        if entry.reviewed or case_id in dataset.excluded:
            continue
        facts[case_id] = entry.model_copy(
            update={
                "facts": [
                    f if f.review == "deleted" else f.model_copy(update={"review": "accepted"}) for f in entry.facts
                ],
                "reviewed": True,
                "reviewed_by": reviewer,
                "reviewed_at": when,
            }
        )
        accepted += 1
    order: dict[str, int] = {c.id: n for n, c in enumerate(store.read_cases(name, version))}
    store.write_reference_facts(name, version, sorted(facts.values(), key=lambda f: order[f.case_id]))
    return accepted
