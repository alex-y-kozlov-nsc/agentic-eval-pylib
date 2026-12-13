"""The pass policy: which named conditions a case must meet, by answer type, and the thresholds they use.

It comes from the profile (``pass_policy`` and ``thresholds``). The conditions:

| Name | Met when | |---|---| | ``correctness`` | the correctness level is at least
``thresholds.correctness_pass_level`` | | ``no_contradiction`` | the answer does not contradict the golden answer | |
``coverage`` | the share of golden facts the answer states is at least ``thresholds.coverage`` | |
``department_correct`` | the answer routes to the expected department | | ``retrieval`` | the share of golden facts
found in the context is at least ``thresholds.retrieval_fact_recall_at_ctx`` | | ``faithfulness`` | the share of
supported claims is at least ``thresholds.faithfulness_supported_share`` |

A condition whose metric does not apply to the case (no golden facts for ``coverage``, no claims for ``faithfulness``)
is NOT_APPLICABLE: it is skipped, not failed. A condition whose judgement failed (``could_not_evaluate``) or never ran
makes the case unjudgeable (``passed`` is ``None``), never a failure.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..profile import Profile

CONDITIONS: tuple[str, ...] = (
    "correctness",
    "no_contradiction",
    "coverage",
    "department_correct",
    "retrieval",
    "faithfulness",
)
# The per-case metric each condition reads.
CONDITION_METRIC: dict[str, str] = {
    "correctness": "correctness",
    "no_contradiction": "contradiction",
    "coverage": "fact_coverage",
    "department_correct": "contact.department_correct",
    "retrieval": "retrieval.fact_recall_at_ctx",
    "faithfulness": "faithfulness",
}
# The judgement a condition needs, for the list of judgements that could not be evaluated.
CONDITION_JUDGEMENT: dict[str, str] = {
    "correctness": "correctness",
    "no_contradiction": "contradiction",
    "coverage": "fact_coverage",
    "department_correct": "contact_routing",
    "retrieval": "fact_support",
    "faithfulness": "faithfulness",
}


class PolicyError(ValueError):
    """The profile's pass policy cannot be applied (a condition without its threshold, or an unknown condition)."""


@dataclass(frozen=True)
class PassPolicy:
    conditions: Mapping[str, tuple[str, ...]]  # answer type -> condition names
    correctness_level: int = 4
    coverage: float = 0.8
    retrieval_recall: float | None = None
    faithfulness_share: float | None = None

    def __post_init__(self) -> None:
        for answer_type, names in self.conditions.items():
            unknown: list[str] = [n for n in names if n not in CONDITIONS]
            if unknown:
                raise PolicyError(f"unknown condition for {answer_type}: {', '.join(unknown)}")
            if "retrieval" in names and self.retrieval_recall is None:
                raise PolicyError("the condition retrieval needs thresholds.retrieval_fact_recall_at_ctx")
            if "faithfulness" in names and self.faithfulness_share is None:
                raise PolicyError("the condition faithfulness needs thresholds.faithfulness_supported_share")

    @classmethod
    def from_profile(cls, profile: Profile) -> PassPolicy:
        thresholds = profile.thresholds
        return cls(
            conditions={answer_type: tuple(names) for answer_type, names in profile.pass_policy.items()},
            correctness_level=thresholds.correctness_pass_level,
            coverage=thresholds.coverage,
            retrieval_recall=thresholds.retrieval_fact_recall_at_ctx,
            faithfulness_share=thresholds.faithfulness_supported_share,
        )

    def required(self, answer_type: str) -> tuple[str, ...]:
        try:
            return tuple(self.conditions[answer_type])
        except KeyError:
            raise PolicyError(f"the pass policy has no conditions for answer type {answer_type}") from None

    def met(self, condition: str, value: float) -> bool:
        """Whether a metric value meets the named condition."""

        if condition == "correctness":
            return value >= self.correctness_level
        if condition == "no_contradiction":
            return value == 0
        if condition == "coverage":
            return value >= self.coverage
        if condition == "department_correct":
            return value == 1
        if condition == "retrieval":
            return self.retrieval_recall is not None and value >= self.retrieval_recall
        if condition == "faithfulness":
            return self.faithfulness_share is not None and value >= self.faithfulness_share
        raise PolicyError(f"unknown condition {condition}")
