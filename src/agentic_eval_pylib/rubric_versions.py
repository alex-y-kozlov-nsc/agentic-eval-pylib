"""The version of the decision rubric of each judgement, in a module of its own so that preflight and calibration
can name it without importing the decision tier.

A calibration holds for one rubric version: any change to a question or its form raises the number here, and the old
records stop matching (``decision/rubrics.py`` has the wording).
"""

from __future__ import annotations

RUBRIC_VERSION: dict[str, int] = {
    "fact_support": 1,
    "fact_coverage": 1,
    "contradiction": 1,
    "correctness": 1,
    "contact_routing": 1,
    "faithfulness": 1,
}


def rubric_id(judgement: str) -> str:
    """``fact_coverage@1``: what a verdict and a calibration record name as the rubric."""

    return f"{judgement}@{RUBRIC_VERSION[judgement]}"
