"""The cascade rule: when a decision model's probability is sure enough to decide, and when the question escalates.

A question escalates when its gating probability falls inside the band, ends included (the rule of Strands' ``Band``).
The gating probability is P(true) of a yes/no question, and the probability of the most likely option of a choice or a
scale. Outside the band the question is decided: a yes/no by the side of 0.5 the probability is on, a choice by its most
likely option. A band and its calibration belong to one checkpoint of one model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..contracts.verdict import PathStep
from ..profile.models import DecisionStep, Judgement

NOUL_FORMS: tuple[str, ...] = ("fact_support", "fact_coverage", "contradiction", "faithfulness")


@dataclass(frozen=True)
class DecisionConfig:
    """What the profile says about the decision step of one judgement."""

    model: str
    form: str
    band: tuple[float, float]
    calibration: str
    levels: int | None = None
    second_opinion: str | None = None

    @classmethod
    def of(cls, judgement: Judgement) -> DecisionConfig | None:
        step: DecisionStep | None = judgement.decision
        if step is None:
            return None
        second: str | None = judgement.second_opinion.model if judgement.second_opinion else None
        return cls(
            model=step.model, form=step.form, band=step.band or (0.0, 1.0), calibration=step.calibration,
            levels=step.levels, second_opinion=second,
        )  # fmt: skip

    def signature(self) -> list[object]:
        """Everything that decides a decision verdict, for the verdict cache key."""

        return [self.model, self.form, list(self.band), self.calibration, self.levels, self.second_opinion]


@dataclass(frozen=True)
class Outcome:
    """What one decision model made of one question."""

    value: bool | str  # True or False for a yes/no, the most likely option for a choice
    probability: float  # the gating probability
    uncertain: bool
    checkpoint: str = ""  # the upstream model that answered

    def step(self, model: str, band: tuple[float, float], *, decided: bool | None = None) -> PathStep:
        settled: bool = (not self.uncertain) if decided is None else decided
        return PathStep(
            tier="decision", model=model, probability=self.probability, band=band, decided=settled,
            reason=None if settled else "in_band",
        )  # fmt: skip


def in_band(probability: float, band: tuple[float, float]) -> bool:
    return band[0] <= probability <= band[1]


def noul_outcome(probabilities: Mapping[str, float], band: tuple[float, float], checkpoint: str = "") -> Outcome:
    p_true: float = probabilities["true"]
    return Outcome(value=p_true >= 0.5, probability=p_true, uncertain=in_band(p_true, band), checkpoint=checkpoint)


def choice_outcome(probabilities: Mapping[str, float], band: tuple[float, float], checkpoint: str = "") -> Outcome:
    best: str = max(probabilities, key=lambda option: probabilities[option])
    return Outcome(
        value=best, probability=probabilities[best], uncertain=in_band(probabilities[best], band), checkpoint=checkpoint
    )
