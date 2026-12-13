"""Dataset versions: import a workbook as a draft, compare versions, review, and freeze.

Lifecycle (``configuration-and-data.md``, section 4): a workbook is imported as a **draft** version. Facts are
extracted and reviewed on the draft (story 8). A version is **frozen** when every case is reviewed or excluded with a
reason. Freezing fixes the content hash and refuses every later write. A corrected workbook is imported as a new draft
whose ``parent_version`` is a frozen version. Only a frozen version is a parent, and runs read frozen versions.

The content hash covers what a run is measured against: the cases, the reference facts and the exclusions, in a fixed
order. It does not cover the change log, the time or the author, so it is stable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..contracts import Case, CaseChange, DatasetVersion, ReferenceFacts
from ..contracts.base import content_hash
from ..store import NotFound, Store
from .workbook import file_sha256, load_cases, load_change_log


class DatasetError(ValueError):
    """A dataset operation was refused. Messages name ids and counts, never case text."""


class NotReviewed(DatasetError):
    """The version cannot be frozen: some cases have no reviewed, current facts and are not excluded."""

    def __init__(self, missing: list[str], stale: list[str]) -> None:
        self.missing: list[str] = missing
        self.stale: list[str] = stale
        super().__init__(
            f"{len(missing)} case(s) have no reviewed facts and {len(stale)} have facts for an older golden answer; "
            "review them or exclude them with a reason"
        )


class ChangeLogMismatch(DatasetError):
    """The change log of the workbook disagrees with the difference computed against the parent version."""


@dataclass(frozen=True)
class DatasetDiff:
    """The difference between two versions, by case id. ``changed`` means any field differs."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]
    unchanged: tuple[str, ...]
    answer_changed: tuple[str, ...]  # the part of ``changed`` where the golden answer differs: these need new facts


def dataset_content_hash(
    cases: Sequence[Case], facts: Sequence[ReferenceFacts] = (), excluded: Mapping[str, str] | None = None
) -> str:
    """SHA-256 of the canonical JSON of the cases, the facts and the exclusions, each sorted by case id."""

    return content_hash(
        {
            "cases": [c.model_dump(mode="json") for c in sorted(cases, key=lambda c: c.id)],
            "facts": [f.model_dump(mode="json") for f in sorted(facts, key=lambda f: f.case_id)],
            "excluded": dict(sorted((excluded or {}).items())),
        }
    )


def diff_cases(old: Sequence[Case], new: Sequence[Case]) -> DatasetDiff:
    """Compare two lists of cases. An id in both counts as changed when any field of the case differs."""

    before: dict[str, Case] = {c.id: c for c in old}
    after: dict[str, Case] = {c.id: c for c in new}
    changed: list[str] = []
    unchanged: list[str] = []
    answer_changed: list[str] = []
    for case_id in sorted(set(before) & set(after)):
        if before[case_id] == after[case_id]:
            unchanged.append(case_id)
            continue
        changed.append(case_id)
        if before[case_id].golden_answer_hash != after[case_id].golden_answer_hash:
            answer_changed.append(case_id)
    return DatasetDiff(
        added=tuple(sorted(set(after) - set(before))),
        removed=tuple(sorted(set(before) - set(after))),
        changed=tuple(changed),
        unchanged=tuple(unchanged),
        answer_changed=tuple(answer_changed),
    )


def diff_versions(store: Store, name: str, old_version: str, new_version: str) -> DatasetDiff:
    return diff_cases(store.read_cases(name, old_version), store.read_cases(name, new_version))


@dataclass(frozen=True)
class ImportResult:
    dataset: DatasetVersion
    cases: list[Case]
    changes: list[CaseChange]
    diff: DatasetDiff | None  # against the parent, when there is one


def _check_change_log(diff: DatasetDiff, log: Sequence[CaseChange]) -> None:
    logged: set[str] = {c.case_id for c in log}
    differs: set[str] = set(diff.changed) | set(diff.added) | set(diff.removed)
    unlogged: list[str] = sorted(differs - logged)
    spurious: list[str] = sorted(logged - differs)
    if unlogged or spurious:
        raise ChangeLogMismatch(
            "the change log does not match the parent version: "
            f"{len(unlogged)} changed case(s) are not in the log ({', '.join(unlogged[:10])}) and "
            f"{len(spurious)} logged case(s) did not change ({', '.join(spurious[:10])})"
        )


def _changes_from_diff(diff: DatasetDiff) -> list[CaseChange]:
    lines: list[CaseChange] = [CaseChange(case_id=i, kind="added") for i in diff.added]
    lines += [CaseChange(case_id=i, kind="removed") for i in diff.removed]
    lines += [CaseChange(case_id=i, kind="changed") for i in diff.changed]
    return sorted(lines, key=lambda c: (c.case_id, c.kind))


def import_workbook(
    store: Store,
    path: Path,
    *,
    name: str,
    version: str,
    created_by: str,
    parent_version: str | None = None,
    change_log_sheet: str | None = None,
    created_at: datetime | None = None,
    keep_source: bool = True,
) -> ImportResult:
    """Import a golden workbook as a new draft version.

    With ``parent_version`` (which must be frozen) the changes against it are recorded in ``changes.jsonl``: the rows
    of the workbook's change-log sheet when ``change_log_sheet`` names one (they must agree with the computed
    difference), else the computed difference itself. ``dataset.json`` is written last, so a version without it is an
    import that did not finish. An existing version is never overwritten.
    """

    if change_log_sheet is not None and parent_version is None:
        raise DatasetError("a change log needs a parent version to compare with")
    if version in store.list_dataset_versions(name):
        raise DatasetError(f"dataset version {name}/{version} already exists; import under a new version")
    cases: list[Case] = load_cases(path)
    diff: DatasetDiff | None = None
    changes: list[CaseChange] = []
    if parent_version is not None:
        parent: DatasetVersion = store.read_dataset_version(name, parent_version)
        if parent.status != "frozen":
            raise DatasetError(f"parent version {name}/{parent_version} is not frozen")
        diff = diff_cases(store.read_cases(name, parent_version), cases)
        if change_log_sheet is not None:
            changes = load_change_log(path, sheet=change_log_sheet)
            _check_change_log(diff, changes)
        else:
            changes = _changes_from_diff(diff)
    dataset: DatasetVersion = DatasetVersion(
        name=name,
        version=version,
        status="draft",
        parent_version=parent_version,
        case_count=len(cases),
        created_at=created_at or datetime.now(UTC),
        created_by=created_by,
        source_sha256=file_sha256(path),
    )
    store.write_cases(name, version, cases)
    if parent_version is not None:
        store.write_changes(name, version, changes)
    if keep_source:
        store.write_dataset_source(name, version, path.name, path.read_bytes())
    store.write_dataset_version(dataset)
    return ImportResult(dataset=dataset, cases=cases, changes=changes, diff=diff)


@dataclass(frozen=True)
class ReviewStatus:
    total: int
    excluded: int
    reviewed: int
    missing: tuple[str, ...]  # no facts, or facts not reviewed
    stale: tuple[str, ...]  # facts for an older golden answer

    @property
    def complete(self) -> bool:
        return not self.missing and not self.stale


def review_status(store: Store, name: str, version: str) -> ReviewStatus:
    """Which cases are ready: reviewed facts for the current golden answer, or an exclusion with a reason."""

    dataset: DatasetVersion = store.read_dataset_version(name, version)
    cases: list[Case] = store.read_cases(name, version)
    facts: dict[str, ReferenceFacts] = {f.case_id: f for f in _read_facts(store, name, version)}
    missing: list[str] = []
    stale: list[str] = []
    reviewed: int = 0
    for case in sorted(cases, key=lambda c: c.id):
        if case.id in dataset.excluded:
            continue
        entry: ReferenceFacts | None = facts.get(case.id)
        if entry is None or not entry.reviewed:
            missing.append(case.id)
        elif entry.golden_answer_hash != case.golden_answer_hash:
            stale.append(case.id)
        else:
            reviewed += 1
    return ReviewStatus(
        total=len(cases), excluded=len(dataset.excluded), reviewed=reviewed, missing=tuple(missing), stale=tuple(stale)
    )


def _read_facts(store: Store, name: str, version: str) -> list[ReferenceFacts]:
    try:
        return store.read_reference_facts(name, version)
    except NotFound:
        return []


def exclude_cases(store: Store, name: str, version: str, reasons: Mapping[str, str]) -> DatasetVersion:
    """Leave cases out of runs, each with a reason. Only a draft or reviewed version can change."""

    dataset: DatasetVersion = store.read_dataset_version(name, version)
    known: set[str] = {c.id for c in store.read_cases(name, version)}
    unknown: list[str] = sorted(set(reasons) - known)
    if unknown:
        raise DatasetError(f"not cases of {name}/{version}: {', '.join(unknown[:10])}")
    blank: list[str] = sorted(i for i, why in reasons.items() if not why.strip())
    if blank:
        raise DatasetError(f"an exclusion needs a reason: {', '.join(blank[:10])}")
    updated: DatasetVersion = DatasetVersion.model_validate(
        dataset.model_dump() | {"excluded": {**dataset.excluded, **dict(reasons)}}
    )
    store.write_dataset_version(updated)
    return updated


def mark_reviewed(store: Store, name: str, version: str) -> DatasetVersion:
    """Set the status to ``reviewed`` once every case is reviewed or excluded."""

    status: ReviewStatus = review_status(store, name, version)
    if not status.complete:
        raise NotReviewed(list(status.missing), list(status.stale))
    dataset: DatasetVersion = store.read_dataset_version(name, version)
    updated: DatasetVersion = DatasetVersion.model_validate(dataset.model_dump() | {"status": "reviewed"})
    store.write_dataset_version(updated)
    return updated


def stored_content_hash(store: Store, name: str, version: str) -> str:
    """The content hash of what is stored now (the cases, the facts and the exclusions as read back)."""

    dataset: DatasetVersion = store.read_dataset_version(name, version)
    return dataset_content_hash(store.read_cases(name, version), _read_facts(store, name, version), dataset.excluded)


def freeze(store: Store, name: str, version: str) -> DatasetVersion:
    """Fix the version: every case reviewed or excluded, then the content hash, then no more writes."""

    dataset: DatasetVersion = store.read_dataset_version(name, version)
    if dataset.status == "frozen":
        raise DatasetError(f"dataset version {name}/{version} is already frozen")
    status: ReviewStatus = review_status(store, name, version)
    if not status.complete:
        raise NotReviewed(list(status.missing), list(status.stale))
    frozen: DatasetVersion = DatasetVersion.model_validate(
        dataset.model_dump() | {"status": "frozen", "content_hash": stored_content_hash(store, name, version)}
    )
    store.write_dataset_version(frozen)
    return frozen


def verify_frozen(store: Store, name: str, version: str) -> bool:
    """Recompute the content hash of a frozen version and compare it with the one in ``dataset.json``."""

    dataset: DatasetVersion = store.read_dataset_version(name, version)
    return dataset.status == "frozen" and dataset.content_hash == stored_content_hash(store, name, version)
