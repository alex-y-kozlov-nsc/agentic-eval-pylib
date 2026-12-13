"""The noise of the LLM judges: the same questions judged three times, and how much the answers move.

A change smaller than this noise is not a change of the app. ``measure_llm_noise`` judges the same cases ``repeats``
times with judges that have a fresh, empty cache each time (a cached verdict would repeat itself and show no noise),
and compares the verdicts of each question across the repeats.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from ..contracts import Case, ReferenceFacts, Trajectory, Verdict
from ..judge import JUDGEMENTS, LlmJudges, judge_trajectory
from ..metrics.case import AUDIT_PREFIX

Key = tuple[str, str, str | None, str | None]


@dataclass(frozen=True)
class Noise:
    judgement: str
    questions: int  # judged in every repeat
    unanimous: float | None  # the share of questions on which every repeat gave the same answer
    mean_spread: float | None  # for scores: the mean of (highest - lowest) over the repeats


def _spread(values: Sequence[bool | int | float | str]) -> float | None:
    numbers: list[float] = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return max(numbers) - min(numbers) if len(numbers) == len(values) and numbers else None


def noise_of(repeats: Sequence[Sequence[Verdict]], case_ids: Sequence[Sequence[str]] | None = None) -> list[Noise]:
    """Compare the verdicts of the repeats question by question. A question missing in a repeat is left out."""

    by_question: dict[Key, list[bool | int | float | str]] = defaultdict(list)
    for repeat_number, verdicts in enumerate(repeats):
        ids: Sequence[str] = case_ids[repeat_number] if case_ids else [""] * len(verdicts)
        for verdict, case_id in zip(verdicts, ids, strict=True):
            if verdict.status != "ok" or verdict.value is None or verdict.judgement.startswith(AUDIT_PREFIX):
                continue
            by_question[(verdict.judgement, case_id, verdict.subject, verdict.source)].append(verdict.value)
    grouped: dict[str, list[list[bool | int | float | str]]] = defaultdict(list)
    for (judgement, *_), values in by_question.items():
        if len(values) == len(repeats):
            grouped[judgement].append(values)
    out: list[Noise] = []
    for judgement, questions in sorted(grouped.items()):
        spreads: list[float] = [s for q in questions if (s := _spread(q)) is not None]
        out.append(
            Noise(
                judgement=judgement, questions=len(questions),
                unanimous=sum(1 for q in questions if len(set(q)) == 1) / len(questions),
                mean_spread=sum(spreads) / len(spreads) if spreads else None,
            )
        )  # fmt: skip
    return out


async def measure_llm_noise(
    make_judges: Callable[[], LlmJudges],
    cases: Sequence[tuple[Trajectory, Case, ReferenceFacts | None]],
    *,
    repeats: int = 3,
    judgements: Sequence[str] = JUDGEMENTS,
    on_repeat: Callable[[int], Awaitable[None]] | None = None,
) -> list[Noise]:
    """Judge ``cases`` ``repeats`` times. ``make_judges`` must give judges with an empty cache every time."""

    if repeats < 2:
        raise ValueError("noise needs at least two repeats")
    runs: list[list[Verdict]] = []
    ids: list[list[str]] = []
    for number in range(repeats):
        judges: LlmJudges = make_judges()
        verdicts: list[Verdict] = []
        owners: list[str] = []
        for trajectory, case, facts in cases:
            got: list[Verdict] = await judge_trajectory(judges, trajectory, case, facts, judgements)
            verdicts += got
            owners += [case.id] * len(got)
        runs.append(verdicts)
        ids.append(owners)
        if on_repeat is not None:
            await on_repeat(number)
    return noise_of(runs, ids)
