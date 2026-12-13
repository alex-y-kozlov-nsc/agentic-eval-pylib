"""The judge phase as a Strands Evals experiment, with the store overlay.

Strands Evals loads stored evaluation data and evaluates it as saved, including the expected output and the metadata.
So after the facts were edited, the evaluators would still see the old ones (``strands-notes.md``, section 2).
``OverlayStore`` takes only the conversation from the stored trajectory and everything expected (the golden answer,
the facts, the answer type) from the **current** dataset version, and it refuses a trajectory that was collected for a
different golden answer.

An evaluator error becomes a score-0 row in Strands. Ours never raises for a judge failure: it returns a row that is
``NOT_APPLICABLE`` and flagged ``COULD_NOT_EVALUATE``, which Strands leaves out of averages, and the verdicts keep the
status. A case the overlay refuses is an error of the case, listed in ``errors``; it is not scored.

The experiment is the runner (concurrency, one span per case and per evaluator, error isolation). The verdicts are
collected in a side dictionary, so nothing depends on the shape of Strands' report.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from strands_evals import Case as EvalCase
from strands_evals import Experiment
from strands_evals.evaluators.evaluator import Evaluator
from strands_evals.types import EvaluationData, EvaluationOutput
from strands_evals.types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE

from ..contracts import Case, ReferenceFacts, Trajectory, Verdict
from ..metrics import CaseRow, PassPolicy, judge_case
from ..metrics.case import AUDIT_PREFIX
from ..store import NotFound, Store
from .llm_judges import LlmJudges
from .orchestrate import JUDGEMENTS, judge_one

logger: logging.Logger = logging.getLogger(__name__)


class StaleTrajectory(RuntimeError):
    """The stored trajectory was collected for a different golden answer than the current dataset version has."""


class MissingTrajectory(RuntimeError):
    """The run has no trajectory for the case."""


class OverlayStore:
    """An ``EvaluationDataStore``: the run's conversation, everything expected from the current dataset version."""

    def __init__(self, store: Store, run_id: str, dataset_name: str, dataset_version: str) -> None:
        self._store: Store = store
        self._run_id: str = run_id
        self.cases: dict[str, Case] = {c.id: c for c in store.read_cases(dataset_name, dataset_version)}
        try:
            self.facts: dict[str, ReferenceFacts] = {
                f.case_id: f for f in store.read_reference_facts(dataset_name, dataset_version)
            }
        except NotFound:
            self.facts = {}
        self.refused: dict[str, str] = {}  # case id -> why the overlay refused it (content-free)

    def trajectory(self, case_id: str) -> Trajectory:
        case: Case | None = self.cases.get(case_id)
        if case is None:
            self.refused[case_id] = "the case is not in the dataset version"
            raise StaleTrajectory(f"case {case_id} is not in the dataset version")
        try:
            trajectory: Trajectory = self._store.read_trajectory(self._run_id, case_id)
        except NotFound:
            raise MissingTrajectory(f"case {case_id} has no trajectory in run {self._run_id}") from None
        if trajectory.golden_answer_hash != case.golden_answer_hash:
            self.refused[case_id] = "the trajectory was collected for a different golden answer"
            raise StaleTrajectory(f"case {case_id}: the trajectory was collected for a different golden answer")
        return trajectory

    def load(self, case_name: str) -> EvaluationData | None:
        try:
            trajectory: Trajectory = self.trajectory(case_name)
        except MissingTrajectory:
            return None
        case: Case = self.cases[case_name]
        facts: ReferenceFacts | None = self.facts.get(case_name)
        final = trajectory.final_turn()
        return EvaluationData(
            input=case.user_query,
            actual_output=final.emitted_text if final else "",
            expected_output=case.golden_answer,
            name=case_name,
            metadata={
                "case": case.model_dump(mode="json"),
                "facts": facts.model_dump(mode="json") if facts else None,
                "trajectory": trajectory.model_dump(mode="json"),
            },
        )

    def save(self, case_name: str, result: EvaluationData) -> None:
        return None  # our results are saved as CaseResult objects, not as Strands data


async def _no_task(_: Any) -> str:
    raise MissingTrajectory("the run has no trajectory for this case")


def _row(verdicts: Sequence[Verdict], judgement: str) -> EvaluationOutput:
    """A Strands row for one judgement: judged, not applicable, or could not be evaluated (never a score of 0)."""

    payload: dict[str, Any] = {"verdicts": [v.model_dump(mode="json") for v in verdicts]}
    verdicts = [v for v in verdicts if not v.judgement.startswith(AUDIT_PREFIX)]  # the audit is not a result
    if not verdicts or all(v.status == "not_applicable" for v in verdicts):
        return EvaluationOutput(
            score=0.0, test_pass=True, reason="not applicable", label=NOT_APPLICABLE, metadata=payload
        )
    if any(v.status == "could_not_evaluate" for v in verdicts):
        return EvaluationOutput(
            score=0.0,
            test_pass=False,
            reason="could not evaluate",
            label=NOT_APPLICABLE,
            metadata={**payload, COULD_NOT_EVALUATE: True},
        )
    flags: list[float] = [float(v.value) for v in verdicts if isinstance(v.value, (bool, int, float))]
    score: float = sum(flags) / len(flags) if flags else 0.0
    if judgement == "correctness":
        score /= 5
    elif judgement == "contradiction":
        score = 1.0 - score  # 1 when the answer does not contradict
    return EvaluationOutput(score=score, test_pass=True, reason=f"{judgement} judged", label="JUDGED", metadata=payload)


class JudgementEvaluator(Evaluator[Any, Any]):  # type: ignore[misc]  # the package ships no type information
    """One evaluator per judgement. The pass policy is not here: it lives in ``metrics`` and reads the verdicts."""

    def __init__(self, judges: LlmJudges, judgement: str, collected: dict[str, dict[str, list[Verdict]]]) -> None:
        super().__init__(name=judgement)
        # Rows with no verdict (not applicable, could not be evaluated) leave the average; they are not zeros.
        self.aggregator = Evaluator._aggregate_dropping_na
        self._judges: LlmJudges = judges
        self._judgement: str = judgement
        self._collected: dict[str, dict[str, list[Verdict]]] = collected

    async def evaluate_async(self, evaluation_case: EvaluationData[Any, Any]) -> list[EvaluationOutput]:
        meta: dict[str, Any] = evaluation_case.metadata or {}
        case: Case = Case.model_validate(meta["case"])
        facts: ReferenceFacts | None = ReferenceFacts.model_validate(meta["facts"]) if meta.get("facts") else None
        trajectory: Trajectory = Trajectory.model_validate(meta["trajectory"])
        verdicts: list[Verdict] = await judge_one(self._judges, self._judgement, trajectory, case, facts)
        self._collected.setdefault(case.id, {})[self._judgement] = verdicts
        return [_row(verdicts, self._judgement)]

    def evaluate(self, evaluation_case: EvaluationData[Any, Any]) -> list[EvaluationOutput]:
        return asyncio.run(self.evaluate_async(evaluation_case))


@dataclass
class JudgingRun:
    judge_run_id: str
    rows: list[CaseRow] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)  # case id -> why it was not judged
    resumed: list[str] = field(default_factory=list)  # cases that already had a result and were not judged again
    report: Any = None

    @property
    def cases(self) -> int:
        return len(self.rows) + len(self.errors) + len(self.resumed)

    @property
    def error_rate(self) -> float | None:
        """The share of cases not fully judged: a judgement that could not be evaluated, or a refused case."""

        total: int = len(self.rows) + len(self.errors)
        if not total:
            return None
        return (sum(1 for r in self.rows if r.result.could_not_evaluate) + len(self.errors)) / total

    def usable(self, limit: float) -> bool:
        """Whether the judging-error rate is within the profile's limit. An unusable run is not a failed run."""

        rate: float | None = self.error_rate
        return rate is None or rate <= limit


async def run_judging(
    *,
    store: Store,
    judge_run_id: str,
    run_id: str,
    dataset_name: str,
    dataset_version: str,
    judges: LlmJudges,
    policy: PassPolicy,
    concurrency: int = 4,
    case_ids: Sequence[str] | None = None,
    judgements: Sequence[str] = JUDGEMENTS,
) -> JudgingRun:
    """Judge the trajectories of a run. A case that already has a result in this judging run is skipped (resume)."""

    overlay: OverlayStore = OverlayStore(store, run_id, dataset_name, dataset_version)
    stored: list[str] = store.list_trajectory_ids(run_id)
    wanted: list[str] = [i for i in stored if case_ids is None or i in case_ids]
    done: set[str] = set(store.list_case_result_ids(judge_run_id, run_id))
    result: JudgingRun = JudgingRun(judge_run_id=judge_run_id)
    result.resumed = [i for i in wanted if i in done]
    todo: list[str] = [i for i in wanted if i not in done]
    if not todo:
        return result
    collected: dict[str, dict[str, list[Verdict]]] = {}
    experiment: Experiment = Experiment(
        cases=[
            EvalCase(name=i, input=overlay.cases[i].user_query if i in overlay.cases else "", session_id=i)
            for i in todo
        ],
        evaluators=[JudgementEvaluator(judges, name, collected) for name in judgements],
    )
    result.report = await experiment.run_evaluations_async(
        _no_task, max_workers=concurrency, evaluation_data_store=overlay
    )
    for case_id in todo:
        if case_id in overlay.refused:
            result.errors[case_id] = overlay.refused[case_id]
            continue
        if case_id not in collected or len(collected[case_id]) < len(judgements):
            result.errors[case_id] = "the judges did not finish"
            continue
        trajectory: Trajectory = overlay.trajectory(case_id)
        verdicts: list[Verdict] = [v for name in judgements for v in collected[case_id][name]]
        row: CaseRow = judge_case(
            judge_run_id=judge_run_id,
            trajectory=trajectory,
            case=overlay.cases[case_id],
            facts=overlay.facts.get(case_id),
            verdicts=verdicts,
            policy=policy,
        )
        store.write_case_result(row.result)
        result.rows.append(row)
    return result
