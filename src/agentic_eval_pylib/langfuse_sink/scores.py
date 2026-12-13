"""The scores of a judged case, named ``hr.<judgement>.<implementation>``.

One score per judgement per case, plus ``hr.pass.<implementation>``. The value is the case metric the judgement
produced (a share, a level, or a yes/no). The metadata says how the verdict was reached: the tiers and models that
decided, the probability band of the decision step, the rubric, and whether any step passed the question on. The
comment is the reason of a whole-answer verdict and is written only when text may be sent (``include_text``): Langfuse
holds the case text anyway, so this is the one place where reasons may go.

The score id is a hash of the judging run, the conversation run, the case and the name, so that writing it again
overwrites the same score instead of adding one.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from ..contracts import CaseResult, Verdict
from ..contracts.verdict import Scalar

SCORE_NAME: re.Pattern[str] = re.compile(r"^hr\.[a-z][a-z0-9_]*\.(ours|langfuse)$")
Impl = Literal["ours", "langfuse"]
DataType = Literal["NUMERIC", "BOOLEAN"]

# judgement -> the case metric that holds its value
JUDGEMENT_METRICS: dict[str, str] = {
    "correctness": "correctness",
    "contradiction": "contradiction",
    "fact_coverage": "fact_coverage",
    "faithfulness": "faithfulness",
    "contact_routing": "contact.department_correct",
    "contact_sensibility": "contact.sensibility",
}
BOOLEAN_JUDGEMENTS: frozenset[str] = frozenset({"contradiction", "contact_routing"})
COMMENT_LIMIT: int = 500


def score_name(judgement: str, impl: Impl = "ours") -> str:
    """``hr.<judgement>.<implementation>``; the name is checked so that a typo cannot create a new score series."""

    name: str = f"hr.{judgement}.{impl}"
    if not SCORE_NAME.fullmatch(name):
        raise ValueError(f"{name!r} is not a valid score name: hr.<judgement>.<ours|langfuse>")
    return name


def score_id(judge_run_id: str, run_id: str, case_id: str, name: str) -> str:
    return hashlib.sha256(f"{judge_run_id}|{run_id}|{case_id}|{name}".encode()).hexdigest()[:32]


@dataclass(frozen=True)
class ScoreSpec:
    id: str
    name: str
    value: float | bool
    data_type: DataType
    comment: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def body(self, *, trace_id: str, environment: str | None) -> dict[str, Any]:
        """The request body. A boolean goes out as 0 or 1, as the API wants."""

        body: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "value": float(self.value),
            "dataType": self.data_type,
            "traceId": trace_id,
            "metadata": self.metadata,
        }
        if self.comment:
            body["comment"] = self.comment
        if environment:
            body["environment"] = environment
        return body


def _how(verdicts: list[Verdict]) -> dict[str, Any]:
    tiers: dict[str, int] = {}
    models: set[str] = set()
    band: tuple[float, float] | None = None
    escalated: bool = False
    rubric: str | None = None
    for verdict in verdicts:
        tiers[verdict.tier] = tiers.get(verdict.tier, 0) + 1
        if verdict.model:
            models.add(verdict.model)
        rubric = rubric or verdict.rubric
        for step in verdict.path:
            if step.model:
                models.add(step.model)
            if step.band is not None:
                band = step.band
            escalated = escalated or not step.decided
    how: dict[str, Any] = {"tiers": tiers, "models": sorted(models), "escalated": escalated, "verdicts": len(verdicts)}
    if band is not None:
        how["band"] = list(band)
    if rubric:
        how["rubric"] = rubric
    return how


def _numeric(value: Scalar | None) -> float | None:
    if value is None or isinstance(value, str):
        return None
    return float(value)


def case_scores(result: CaseResult, *, impl: Impl = "ours", include_text: bool = True) -> list[ScoreSpec]:
    """The scores of one case. A judgement without a value (not applicable, or could not be evaluated) has none."""

    common: dict[str, Any] = {
        "judge_run_id": result.judge_run_id,
        "run_id": result.run_id,
        "case_id": result.case_id,
        "implementation": impl,
    }
    scores: list[ScoreSpec] = []
    for judgement, metric in JUDGEMENT_METRICS.items():
        value: float | None = _numeric(result.metrics.get(metric))
        if value is None:
            continue
        verdicts: list[Verdict] = [v for v in result.verdicts if v.judgement == judgement and v.status == "ok"]
        name: str = score_name(judgement, impl)
        comment: str | None = None
        if include_text:
            reasons: list[str] = [v.reason for v in verdicts if v.subject is None and v.reason]
            comment = reasons[0][:COMMENT_LIMIT] if reasons else None
        scores.append(
            ScoreSpec(
                id=score_id(result.judge_run_id, result.run_id, result.case_id, name),
                name=name,
                value=bool(value) if judgement in BOOLEAN_JUDGEMENTS else value,
                data_type="BOOLEAN" if judgement in BOOLEAN_JUDGEMENTS else "NUMERIC",
                comment=comment,
                metadata={**common, **_how(verdicts)},
            )
        )
    if result.passed is not None:
        name = score_name("pass", impl)
        failed: list[str] = sorted(k for k, ok in result.pass_conditions.items() if not ok)
        scores.append(
            ScoreSpec(
                id=score_id(result.judge_run_id, result.run_id, result.case_id, name),
                name=name,
                value=result.passed,
                data_type="BOOLEAN",
                comment=("failed: " + ", ".join(failed)) if failed else None,
                metadata={**common, "conditions": dict(sorted(result.pass_conditions.items()))},
            )
        )
    return scores
