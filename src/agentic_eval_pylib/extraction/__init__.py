"""Fact extraction and the review loop. Needs the ``excel`` extra; ``GatewayFactModel`` also needs ``strands``.

``FactExtractor`` extracts the facts of one case through a ``FactModel`` and the guards of today's ``annotate``.
``extract_version`` does it for a dataset version, only for new or changed cases (the rest is copied from the parent).
``export_review_sheet`` and ``import_review_sheet`` round-trip the facts through Excel for the HR experts.
"""

from ..sampling import select_sample
from .extract import (
    ExtractionFailed,
    ExtractionPlan,
    ExtractionResult,
    FactExtractor,
    extract_version,
    plan_extraction,
)
from .guards import ANSWER_TYPES, Extraction, ExtractionInvalid, dedupe_facts, validate_extraction
from .model import ExtractionSchema, FactModel, GatewayFactModel
from .prompt import FACTS_PROMPT_NAME, packaged_facts_prompt
from .review import (
    ExportSummary,
    ImportSummary,
    ReviewSheetError,
    accept_cases,
    export_review_sheet,
    import_review_sheet,
)

__all__ = [
    "ANSWER_TYPES",
    "FACTS_PROMPT_NAME",
    "ExportSummary",
    "Extraction",
    "ExtractionFailed",
    "ExtractionInvalid",
    "ExtractionPlan",
    "ExtractionResult",
    "ExtractionSchema",
    "FactExtractor",
    "FactModel",
    "GatewayFactModel",
    "ImportSummary",
    "ReviewSheetError",
    "accept_cases",
    "dedupe_facts",
    "export_review_sheet",
    "extract_version",
    "import_review_sheet",
    "packaged_facts_prompt",
    "plan_extraction",
    "select_sample",
    "validate_extraction",
]
