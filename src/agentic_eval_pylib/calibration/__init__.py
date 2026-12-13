"""Calibration of the decision tier: the label workflow, the measures, the records, the drift audit and the LLM noise.

A decision model is the first tier for a question only when a record of a calibration that passed matches it
(checkpoint, rubric version, form, band). Needs the ``strands`` extra for ``calibrate`` (it reads the decision
profile) and ``excel`` for the label sheet.
"""

from ..metrics.drift import MIN_PAIRS, audit_pairs, audit_summary
from .items import CalibrationItem, collect_items
from .labels import (
    LabelSheetError,
    export_label_sheet,
    import_label_sheet,
    item_key,
    plan_labelling,
    provisional_labels,
)
from .measures import BandChoice, Item, agreement, ece, evaluate_band, kappa, measure, misses, reliability, select_band
from .noise import Noise, measure_llm_noise, noise_of
from .record import build_record, calibrate

__all__ = [
    "MIN_PAIRS",
    "BandChoice",
    "CalibrationItem",
    "Item",
    "LabelSheetError",
    "Noise",
    "agreement",
    "audit_pairs",
    "audit_summary",
    "build_record",
    "calibrate",
    "collect_items",
    "ece",
    "evaluate_band",
    "export_label_sheet",
    "import_label_sheet",
    "item_key",
    "kappa",
    "measure",
    "measure_llm_noise",
    "misses",
    "noise_of",
    "plan_labelling",
    "provisional_labels",
    "reliability",
    "select_band",
]
