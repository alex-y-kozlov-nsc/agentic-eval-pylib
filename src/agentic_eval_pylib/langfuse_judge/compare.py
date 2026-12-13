"""Our verdicts and the Langfuse judge's, on the same conversations.

``compare_judges`` pairs, per case, a score ``hr.<judgement>.langfuse`` (copied to S3 by ``export_scores``) with the
metric of our own case result, and says how far they agree: yes/no judgements by agreement and Cohen's kappa, numbers
by the mean and largest difference. The disagreeing cases are listed by id, so that a person opens them in Langfuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..calibration.measures import Item, kappa
from ..langfuse_sink.scores import BOOLEAN_JUDGEMENTS, JUDGEMENT_METRICS
from ..store import NotFound, Store


@dataclass
class JudgementComparison:
    judgement: str
    pairs: int
    agreement: float | None  # yes/no: the share of equal verdicts; number: the share within the tolerance
    kappa: float | None = None
    mean_difference: float | None = None  # langfuse minus ours
    largest_difference: float | None = None
    disagreements: list[tuple[str, str]] = field(default_factory=list)  # (run id, case id)


@dataclass
class JudgeComparison:
    judge_run_id: str
    judgements: list[JudgementComparison]
    unmatched_scores: int = 0  # Langfuse scores with no case result of ours (not judged, or another judgement)


def _judgement_of(name: str) -> str | None:
    parts: list[str] = name.split(".")
    return parts[1] if len(parts) == 3 and parts[0] == "hr" and parts[2] == "langfuse" else None


def compare_judges(store: Store, judge_run_id: str, *, tolerance: float = 0.5) -> JudgeComparison:
    """``tolerance``: two numbers agree when they differ by at most this (half a level on the 1 to 5 scale)."""

    export = store.read_score_export(judge_run_id)
    grouped: dict[str, list[tuple[str, str, float, float]]] = {}  # judgement -> (run, case, ours, theirs)
    unmatched: int = 0
    for score in export.scores if export is not None else []:
        judgement: str | None = _judgement_of(score.name)
        theirs = score.value
        if judgement is None or judgement not in JUDGEMENT_METRICS or theirs is None or isinstance(theirs, str):
            unmatched += 1
            continue
        try:
            ours = store.read_case_result(judge_run_id, score.run_id, score.case_id).metrics.get(
                JUDGEMENT_METRICS[judgement]
            )
        except NotFound:
            ours = None  # a case that we did not judge
        if ours is None or isinstance(ours, str):
            unmatched += 1
            continue
        grouped.setdefault(judgement, []).append((score.run_id, score.case_id, float(ours), float(theirs)))
    result: list[JudgementComparison] = []
    for judgement, rows in sorted(grouped.items()):
        differences: list[float] = [theirs - ours for _, _, ours, theirs in rows]
        is_boolean: bool = judgement in BOOLEAN_JUDGEMENTS
        limit: float = 0.0 if is_boolean else tolerance
        same: list[bool] = [abs(d) <= limit for d in differences]
        comparison = JudgementComparison(
            judgement, len(rows), sum(same) / len(same),
            mean_difference=sum(differences) / len(differences), largest_difference=max(abs(d) for d in differences),
            disagreements=[(r, c) for (r, c, _, _), ok in zip(rows, same, strict=True) if not ok],
        )  # fmt: skip
        if is_boolean:
            comparison.kappa = kappa([Item("noul", 1.0, bool(ours), bool(theirs)) for _, _, ours, theirs in rows])
        result.append(comparison)
    return JudgeComparison(judge_run_id, result, unmatched)
