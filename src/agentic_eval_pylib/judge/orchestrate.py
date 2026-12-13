"""Which judges run on a case: the rules of today's ``judge_case``, one judgement at a time.

Fact support runs on every case that has facts. The generation judges run only when the final turn gave an answer; the
faithfulness judge also needs the app to have read a context (``finalize_context_count`` is set); the contact judge
runs for contact and mixed answers. Deleted facts are not judged.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from ..contracts import Case, ReferenceFacts, Trajectory, Turn, Verdict
from ..metrics import live_facts
from .llm_judges import LlmJudges

# The verdicts a bundled judgement of the decision tier owns.
BUNDLE_VERDICTS: dict[str, frozenset[str]] = {
    "fact_coverage": frozenset({"fact_coverage"}),
    "contradiction": frozenset({"contradiction"}),
    "correctness": frozenset({"correctness"}),
    "contact": frozenset({"contact_routing", "contact_sensibility"}),
}
JUDGEMENTS: tuple[str, ...] = (
    "fact_support",
    "faithfulness",
    "fact_coverage",
    "contradiction",
    "correctness",
    "contact",
)


async def judge_one(
    judges: LlmJudges, judgement: str, trajectory: Trajectory, case: Case, facts: ReferenceFacts | None
) -> list[Verdict]:
    """The verdicts of one judgement on one case. An empty list means the judgement does not apply to the case.

    When the judges audit their decision verdicts (``CascadeJudges.audit``), the LLM's check of the selected verdicts
    follows them as ``audit.<judgement>`` verdicts, which no metric reads.
    """

    verdicts: list[Verdict] = await _judge_one(judges, judgement, trajectory, case, facts)
    audit = getattr(judges, "audit", None)
    if audit is not None and verdicts:
        verdicts = [*verdicts, *await audit(judgement, trajectory, case, facts, verdicts)]
    return verdicts


async def _judge_one(
    judges: LlmJudges, judgement: str, trajectory: Trajectory, case: Case, facts: ReferenceFacts | None
) -> list[Verdict]:

    turn: Turn | None = trajectory.final_turn()
    if turn is None:
        return []
    live = live_facts(facts)
    if judgement == "fact_support":
        return await judges.fact_support(live, turn.chunks)
    if not turn.is_answered():
        return []  # only answered turns get the generation judges
    if judgement in getattr(judges, "bundled_judgements", ()):  # the decision tier asks these together, once per case
        together: list[Verdict] = await judges.answer_level(case, facts, live, turn)  # type: ignore[attr-defined]
        return [v for v in together if v.judgement in BUNDLE_VERDICTS[judgement]]
    answer: str = turn.emitted_text
    if judgement == "faithfulness":
        if turn.finalize_context_count is None:
            return []
        return await judges.faithfulness(answer, turn.context_chunks())
    if judgement == "fact_coverage":
        return await judges.fact_coverage(live, answer)
    if judgement == "contradiction":
        return await judges.contradiction(case.user_query, case.golden_answer, answer)
    if judgement == "correctness":
        return await judges.correctness(case.user_query, case.golden_answer, answer)
    if judgement == "contact":
        if facts is None or facts.answer_type not in ("contact", "mixed"):
            return []
        return await judges.contact(
            case.user_query, case.golden_answer, facts.expected_department or "", answer, turn.deflection
        )
    raise ValueError(f"unknown judgement {judgement}")


async def judge_trajectory(
    judges: LlmJudges,
    trajectory: Trajectory,
    case: Case,
    facts: ReferenceFacts | None,
    judgements: Sequence[str] = JUDGEMENTS,
) -> list[Verdict]:
    """All the verdicts of a case, the judgements running together."""

    groups: list[list[Verdict]] = await asyncio.gather(
        *(judge_one(judges, name, trajectory, case, facts) for name in judgements)
    )
    return [verdict for group in groups for verdict in group]
