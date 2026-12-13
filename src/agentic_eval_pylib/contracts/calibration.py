"""Calibration of the decision tier: labels, measures and the record that lets a profile use a decision model.

A decision model is the first tier for a question only when that question passes calibration for that checkpoint
(``judging.md``, section 5). The record ties the result to what it holds for: the judgement, the LiteLLM model and the
checkpoint that answered, the rubric version, the question form, the band and the dataset. Preflight refuses a decision
step that does not match a record that passed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, Field

from .base import Contract, Versioned
from .dataset import CaseId
from .manifest import DatasetRef
from .verdict import Scalar

LabelSource = Literal["human", "llm"]


class Label(Contract):
    """The right answer to one question, from a person (``human``) or, provisionally, from the LLM judge (``llm``)."""

    judgement: str
    case_id: CaseId
    subject: str | None = None  # a fact id or a claim id
    source: str | None = None  # the passage of a fact-support question
    value: Scalar
    labeled_by: str = ""
    labeled_at: AwareDatetime | None = None
    weight: float = Field(default=1.0, gt=0)  # the questions it stands for: a sampled agreement stands for several


class LabelSet(Versioned):
    """``calibrations/<id>/labels.json``: the labels collected for one calibration."""

    calibration_id: str
    labels: list[Label] = Field(default_factory=list)


class CalibrationTargets(Contract):
    """What a decision model must achieve on the labelled questions. The values are proposed, to be agreed."""

    error_rate_max: float = Field(default=0.05, ge=0, le=1)  # errors among the verdicts the decider keeps
    kappa_min: float = Field(default=0.6, ge=-1, le=1)  # agreement with the labels beyond chance
    ece_max: float = Field(default=0.10, ge=0, le=1)  # expected calibration error of the probabilities
    escalation_rate_max: float = Field(default=0.5, ge=0, le=1)  # the share that still goes to the LLM
    min_labels: int = Field(default=30, ge=1)  # labelled questions (before weighting) the record needs


class ReliabilityBin(Contract):
    """Questions whose probability falls in [low, high): the probability said, and how often the decider was right."""

    low: float
    high: float
    n: float  # weighted count
    mean_probability: float
    observed: float


class Measures(Contract):
    labels: int = Field(ge=0)  # labelled questions
    weighted_items: float = Field(ge=0)  # the questions they stand for (sampled agreements count for several)
    agreement: float | None = None  # the decider's verdict equals the label
    kappa: float | None = None
    ece: float | None = None
    error_rate: float | None = None  # among the questions that the band does not escalate
    escalation_rate: float | None = None
    curve: list[ReliabilityBin] = Field(default_factory=list)


class CalibrationRecord(Versioned):
    """``calibrations/<id>.json``: one judgement, one checkpoint, one rubric version, one band."""

    id: str
    judgement: str  # the name in the profile, for example fact_coverage
    model: str  # the LiteLLM model_name
    checkpoint: str  # the upstream model that answered, as the response reports it
    rubric: str  # for example fact_coverage@1
    form: Literal["noul", "choice", "scale"]
    band: tuple[float, float]
    dataset: DatasetRef
    judge_run_id: str  # the calibration run whose verdicts were measured
    label_source: LabelSource
    targets: CalibrationTargets
    measures: Measures
    passed: bool
    created_at: AwareDatetime
    created_by: str = ""
    notes: list[str] = Field(default_factory=list)  # why it did not pass, or what to look at: no content


class AuditPair(Contract):
    judgement: str
    case_id: CaseId
    subject: str | None = None
    decided: Scalar
    audited: Scalar


class AuditSummary(Contract):
    """The drift audit of a judging run: decision verdicts that the LLM also judged, and how often they agree."""

    pairs: int = Field(ge=0)
    agreement: float | None = None
    by_judgement: dict[str, float | None] = Field(default_factory=dict)
    pairs_by_judgement: dict[str, int] = Field(default_factory=dict)
    demote: list[str] = Field(default_factory=list)  # judgements whose agreement is below the profile's target


def target_misses(measures: Measures, targets: CalibrationTargets) -> list[str]:
    """The targets that the measures do not meet, as sentences with numbers only. Empty means the record passes."""

    notes: list[str] = []
    if measures.labels < targets.min_labels:
        notes.append(f"labels: {measures.labels} of the {targets.min_labels} needed")
    if measures.kappa is None:  # every verdict and every label in one category: chance explains nothing, agreement does
        if measures.agreement != 1.0:
            notes.append("kappa: undefined, and the agreement is not complete")
    elif measures.kappa < targets.kappa_min:
        notes.append(f"kappa: {measures.kappa} is below {targets.kappa_min}")
    if measures.ece is None or measures.ece > targets.ece_max:
        notes.append(f"ece: {measures.ece} is above {targets.ece_max}")
    if measures.error_rate is not None and measures.error_rate > targets.error_rate_max:
        notes.append(f"error rate: {measures.error_rate} is above {targets.error_rate_max}")
    if measures.escalation_rate is None or measures.escalation_rate > targets.escalation_rate_max:
        notes.append(f"escalation rate: {measures.escalation_rate} is above {targets.escalation_rate_max}")
    return notes
