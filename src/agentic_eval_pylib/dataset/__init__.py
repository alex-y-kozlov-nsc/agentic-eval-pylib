"""Golden datasets as immutable, versioned objects. Needs the ``excel`` extra for the workbook importer.

``import_workbook`` makes a draft version from a golden workbook, ``diff_versions`` compares two versions, and
``freeze`` fixes a version once every case is reviewed or excluded. See ``versions.py`` for the lifecycle.
"""

from .versions import (
    ChangeLogMismatch,
    DatasetDiff,
    DatasetError,
    ImportResult,
    NotReviewed,
    ReviewStatus,
    dataset_content_hash,
    diff_cases,
    diff_versions,
    exclude_cases,
    freeze,
    import_workbook,
    mark_reviewed,
    review_status,
    stored_content_hash,
    verify_frozen,
)
from .workbook import CaseLoadError, file_sha256, load_cases, load_change_log

__all__ = [
    "CaseLoadError",
    "ChangeLogMismatch",
    "DatasetDiff",
    "DatasetError",
    "ImportResult",
    "NotReviewed",
    "ReviewStatus",
    "dataset_content_hash",
    "diff_cases",
    "diff_versions",
    "exclude_cases",
    "file_sha256",
    "freeze",
    "import_workbook",
    "load_cases",
    "load_change_log",
    "mark_reviewed",
    "review_status",
    "stored_content_hash",
    "verify_frozen",
]
