"""The decision tier: closed questions answered first by a Strands Decider, escalated to the LLM when unsure.

``CascadeJudges`` is an ``LlmJudges`` whose judgements with a ``decision`` step in the profile ask the decider first
(``judges``), with the rubrics of the questions (``rubrics``) and the band rule (``cascade``). Needs the ``strands``
extra.
"""

from .build import (
    DeciderNotReady,
    JudgeParts,
    build_judges,
    decider_canary,
    decision_configs,
    departments_of,
    raw_configs,
    verify_checkpoint,
)
from .cascade import DecisionConfig, Outcome, choice_outcome, in_band, noul_outcome
from .judges import PROFILE_NAME, CascadeJudges, Decider, Resolved
from .rubrics import RUBRIC_VERSION, rubric_id

__all__ = [
    "PROFILE_NAME",
    "RUBRIC_VERSION",
    "CascadeJudges",
    "DeciderNotReady",
    "JudgeParts",
    "build_judges",
    "decider_canary",
    "decision_configs",
    "raw_configs",
    "verify_checkpoint",
    "departments_of",
    "Decider",
    "DecisionConfig",
    "Outcome",
    "Resolved",
    "choice_outcome",
    "in_band",
    "noul_outcome",
    "rubric_id",
]
