"""The metrics of one case: pure functions of its trajectory, its reference facts and the verdicts of the judges.

Nothing here calls a model. The judges produce verdicts; this module turns them, with the trajectory, into the numbers
of ``docs/metrics.md`` and decides the pass policy. It is a port of today's ``metrics.py`` onto the new contracts,
checked against recorded outputs of the old code (``tests/fixtures/metrics``).

The verdict conventions (``judgement``, ``subject``, ``value``):

| Judgement | Subject | Value | Other fields |
|---|---|---|---|
| ``fact_coverage`` | a fact id | the answer states the fact (bool) | |
| ``fact_support`` | a fact id | the chunk supports the fact (bool) | ``source``: the chunk key |
| ``faithfulness`` | a claim id | the claim is supported (bool) | ``source``: the file of the supporting chunk |
| ``contradiction`` | none | the answer contradicts the golden answer (bool) | |
| ``correctness`` | none | the level, 1 to 5 | |
| ``contact_routing`` | none | the department is correct (bool) | |
| ``contact_sensibility`` | none | how sensible the routing is (a number) | |

A verdict with the status ``not_applicable`` is skipped; ``could_not_evaluate`` leaves its metric empty and is listed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..contracts import Case, CaseResult, Chunk, Fact, ReferenceFacts, Trajectory, Turn, Verdict
from ..contracts.verdict import Scalar
from .policy import CONDITION_JUDGEMENT, CONDITION_METRIC, PassPolicy

K_VALUES: tuple[int, ...] = (5, 10, 20)
K_LABELS: tuple[str, ...] = ("5", "10", "20", "ctx")
RANKED: tuple[str, ...] = ("fact_recall", "precision", "hit", "ndcg", "source_recall")
ATTRIBUTIONS: tuple[str, ...] = ("covered", "retrieval", "selection", "generation", "unanswered")
Metrics = dict[str, Scalar | None]


@dataclass(frozen=True)
class CaseRow:
    """A judged case, with what the aggregation slices and percentiles need."""

    result: CaseResult
    persona: str
    answer_type: str
    topic: str | None
    turn_type: str  # single_turn or multi_turn
    stop_reason: str
    turn_latencies_ms: list[float] = field(default_factory=list)

    @property
    def case_id(self) -> str:
        return self.result.case_id

    @property
    def passed(self) -> bool | None:
        return self.result.passed

    def metric(self, name: str) -> Scalar | None:
        return self.result.metrics.get(name)


AUDIT_PREFIX: str = "audit."  # a verdict of the drift audit: the LLM's check of a decision verdict, not a result


class _Verdicts:
    def __init__(self, verdicts: Iterable[Verdict]) -> None:
        self._all: list[Verdict] = [v for v in verdicts if not v.judgement.startswith(AUDIT_PREFIX)]

    def of(self, judgement: str) -> list[Verdict]:
        return [v for v in self._all if v.judgement == judgement]

    def ok(self, judgement: str) -> list[Verdict]:
        return [v for v in self.of(judgement) if v.status == "ok"]

    def one(self, judgement: str) -> Verdict | None:
        found: list[Verdict] = self.ok(judgement)
        return found[0] if found else None

    def judged(self, judgement: str) -> bool:
        return bool(self.of(judgement))

    def not_applicable(self, judgement: str) -> bool:
        verdicts: list[Verdict] = self.of(judgement)
        return bool(verdicts) and all(v.status == "not_applicable" for v in verdicts)

    def failed(self) -> list[str]:
        return list(dict.fromkeys(v.judgement for v in self._all if v.status == "could_not_evaluate"))


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _flag(value: object) -> float | None:
    return None if value is None else (1.0 if bool(value) else 0.0)


def _ranked(
    chunks: Sequence[Chunk], support: dict[str, set[str]], fact_count: int, k: int, expected_sources: Sequence[str]
) -> dict[str, float | None]:
    top: Sequence[Chunk] = chunks[:k]
    gains: list[int] = [len(support.get(chunk.key, set())) for chunk in top]
    covered: set[str] = set().union(*(support.get(chunk.key, set()) for chunk in top)) if top else set()
    ideal: list[int] = sorted((len(support.get(chunk.key, set())) for chunk in chunks), reverse=True)[:k]
    dcg: float = sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))
    idcg: float = sum(gain / math.log2(position + 2) for position, gain in enumerate(ideal))
    source_recall: float | None = None
    if expected_sources:
        wanted: set[str] = {source.lower() for source in expected_sources}
        found: set[str] = {chunk.source_file_name.lower() for chunk in top}
        source_recall = _ratio(len(wanted & found), len(wanted))
    return {
        "fact_recall": _ratio(len(covered), fact_count),
        "precision": _ratio(sum(1 for gain in gains if gain), min(k, len(chunks))),
        "hit": 1.0 if any(gains) else 0.0,
        "ndcg": _ratio(dcg, idcg),
        "source_recall": source_recall,
    }


def live_facts(facts: ReferenceFacts | None) -> list[Fact]:
    """The facts a reviewer did not delete."""

    return [f for f in facts.facts if f.review != "deleted"] if facts is not None else []


def compute_metrics(
    trajectory: Trajectory, case: Case, facts: ReferenceFacts | None, verdicts: Sequence[Verdict]
) -> Metrics:
    """All the metrics of one case. ``None`` means the metric does not apply to the case (or could not be computed)."""

    found: _Verdicts = _Verdicts(verdicts)
    metrics: Metrics = {}
    clarifications: list[Turn] = [t for t in trajectory.turns if t.outcome == "clarification"]
    replies = [t.reply for t in clarifications if t.reply is not None]
    metrics["conversation.clarifications"] = len(clarifications)
    metrics["conversation.replied"] = len(replies)
    metrics["conversation.unnecessary"] = sum(1 for r in replies if r.kind in ("all", "not_sure"))
    metrics["conversation.off_target"] = sum(
        1
        for t in clarifications
        if t.reply is not None and t.reply.kind == "value" and t.clarification is not None and t.clarification.options
    )
    llm_calls: list[dict[str, Any]] = [c for t in trajectory.turns for c in t.llm_calls]
    metrics["cost.latency_ms"] = round(sum(t.latency_ms for t in trajectory.turns), 1)
    metrics["cost.input_tokens"] = sum(int(c.get("input_tokens") or 0) for c in llm_calls)
    metrics["cost.output_tokens"] = sum(int(c.get("output_tokens") or 0) for c in llm_calls)

    correctness: Verdict | None = found.one("correctness")
    metrics["correctness"] = float(correctness.value) if correctness and correctness.value is not None else None
    contradiction: Verdict | None = found.one("contradiction")
    metrics["contradiction"] = _flag(contradiction.value) if contradiction else None
    routing: Verdict | None = found.one("contact_routing")
    metrics["contact.department_correct"] = _flag(routing.value) if routing else None
    sensibility: Verdict | None = found.one("contact_sensibility")
    metrics["contact.sensibility"] = float(sensibility.value) if sensibility and sensibility.value is not None else None

    live: list[Fact] = live_facts(facts)
    covered_ids: set[str] = {str(v.subject) for v in found.ok("fact_coverage") if v.value is True}
    coverage_ready: bool = bool(live) and all(any(v.subject == f.id for v in found.ok("fact_coverage")) for f in live)
    metrics["fact_coverage"] = (
        _ratio(sum(1 for f in live if f.id in covered_ids), len(live)) if coverage_ready else None
    )
    claims: list[Verdict] = found.ok("faithfulness")
    supported: list[Verdict] = [v for v in claims if v.value is True]
    metrics["faithfulness"] = _ratio(len(supported), len(claims)) if claims else None
    turn: Turn | None = trajectory.final_turn()
    references: list[dict[str, object]] = turn.references if turn is not None else []
    if references and claims and all(v.source is not None for v in supported):
        files: set[str] = {str(v.source).lower() for v in supported if v.source}
        backed: int = sum(1 for ref in references if str(ref.get("file") or "").lower() in files)
        metrics["reference_support"] = _ratio(backed, len(references))
    else:
        metrics["reference_support"] = None

    metrics.update(_retrieval(trajectory, case, live, found, covered_ids if found.ok("fact_coverage") else None))
    return metrics


def _retrieval(
    trajectory: Trajectory, case: Case, live: list[Fact], found: _Verdicts, covered_ids: set[str] | None
) -> Metrics:
    empty: Metrics = {f"retrieval.{n}_at_{k}": None for n in RANKED for k in K_LABELS}
    empty.update(
        {
            "retrieval.mrr": None,
            "retrieval.store_fact_recall": None,
            "retrieval.useless_query_rate": None,
            "retrieval.chunks": None,
            "retrieval.context": None,
            **{f"attribution.{a}": None for a in ATTRIBUTIONS},
            "attribution.facts": None,
        }
    )
    turn: Turn | None = trajectory.final_turn()
    # Nothing to judge when the app retrieved nothing: the retrieval metrics are then all zero, as they always were.
    if turn is None or not live or not (found.judged("fact_support") or not turn.chunks):
        return empty
    chunks: list[Chunk] = turn.chunks
    support: dict[str, set[str]] = {}
    for verdict in found.ok("fact_support"):
        if verdict.value is True and verdict.source and verdict.subject:
            support.setdefault(verdict.source, set()).add(verdict.subject)
    context_size: int | None = turn.finalize_context_count
    fact_count: int = len(live)
    out: Metrics = dict(empty)
    for k in K_VALUES:
        for name, value in _ranked(chunks, support, fact_count, k, case.expected_sources).items():
            out[f"retrieval.{name}_at_{k}"] = value
    if context_size is not None:
        for name, value in _ranked(chunks, support, fact_count, context_size, case.expected_sources).items():
            out[f"retrieval.{name}_at_ctx"] = value
    first_relevant: int | None = next((chunk.rank for chunk in chunks if support.get(chunk.key)), None)
    relevant_queries: set[int] = {hit.query_id for chunk in chunks if support.get(chunk.key) for hit in chunk.hits}
    useless: int = sum(1 for query in turn.queries if query.query_id not in relevant_queries)
    in_store: set[str] = {f.id for f in live if any(f.id in support.get(chunk.key, set()) for chunk in chunks)}
    out["retrieval.mrr"] = 1.0 / first_relevant if first_relevant else 0.0
    out["retrieval.store_fact_recall"] = _ratio(len(in_store), fact_count)
    out["retrieval.useless_query_rate"] = _ratio(useless, len(turn.queries)) if turn.queries else None
    out["retrieval.chunks"] = len(chunks)
    out["retrieval.context"] = context_size
    answered: bool = turn.is_answered()
    # Generation judges run only on answered turns, so an unanswered case has no coverage verdicts and needs none here.
    if covered_ids is not None or not answered:
        covered_ids = covered_ids or set()
        in_context: set[str] = {
            f.id for f in live if any(f.id in support.get(chunk.key, set()) for chunk in turn.context_chunks())
        }
        counts: dict[str, int] = dict.fromkeys(ATTRIBUTIONS, 0)
        for fact in live:
            if fact.id in covered_ids:
                counts["covered"] += 1
            elif not answered:
                counts["unanswered"] += 1
            elif fact.id not in in_store:
                counts["retrieval"] += 1
            elif fact.id not in in_context:
                counts["selection"] += 1
            else:
                counts["generation"] += 1
        out.update({f"attribution.{name}": count for name, count in counts.items()})
        out["attribution.facts"] = fact_count
    return out


def evaluate_pass(
    policy: PassPolicy, answer_type: str, metrics: Metrics, answered: bool, found: _Verdicts, has_facts: bool
) -> tuple[dict[str, bool], list[str], bool | None]:
    """The named conditions, the judgements that stopped a decision, and the verdict on the case.

    An unanswered case fails every condition. Otherwise each required condition is met, failed, skipped
    (NOT_APPLICABLE: nothing to measure, or the judge said so) or blocked (its judgement failed or never ran). A
    blocked condition makes the verdict ``None``; with nothing applicable the verdict is ``None`` too.
    """

    required: tuple[str, ...] = policy.required(answer_type)
    if not answered:
        return {name: False for name in required}, [], False
    conditions: dict[str, bool] = {}
    blocked: list[str] = []
    for name in required:
        value: Scalar | None = metrics.get(CONDITION_METRIC[name])
        judgement: str = CONDITION_JUDGEMENT[name]
        if value is not None:
            conditions[name] = policy.met(name, float(value))
        elif found.not_applicable(judgement) or _nothing_to_measure(name, metrics, has_facts, found):
            continue
        else:
            blocked.append(judgement)
    if blocked or not conditions:
        return conditions, blocked, None
    return conditions, [], all(conditions.values())


def _nothing_to_measure(condition: str, metrics: Metrics, has_facts: bool, found: _Verdicts) -> bool:
    """A condition that has no input by nature: no golden facts to cover or find, or no context to search in."""

    if condition == "coverage":
        return not has_facts
    if condition == "retrieval":
        return not has_facts or (found.judged("fact_support") and metrics.get("retrieval.context") is None)
    return False


def judge_case(
    *,
    judge_run_id: str,
    trajectory: Trajectory,
    case: Case,
    facts: ReferenceFacts | None,
    verdicts: Sequence[Verdict],
    policy: PassPolicy,
) -> CaseRow:
    """The result row of one case: metrics, named conditions, the verdict, and what could not be evaluated."""

    found: _Verdicts = _Verdicts(verdicts)
    metrics: Metrics = compute_metrics(trajectory, case, facts, verdicts)
    answer_type: str = facts.answer_type if facts is not None else "documented"
    conditions, blocked, passed = evaluate_pass(
        policy, answer_type, metrics, trajectory.is_answered(), found, bool(live_facts(facts))
    )
    unevaluated: list[str] = list(dict.fromkeys([*found.failed(), *blocked]))
    result: CaseResult = CaseResult(
        judge_run_id=judge_run_id,
        run_id=trajectory.run_id,
        case_id=case.id,
        verdicts=list(verdicts),
        metrics=metrics,
        pass_conditions=conditions,
        passed=passed,
        could_not_evaluate=unevaluated,
    )
    return row_of(result, trajectory, case, facts)


def row_of(result: CaseResult, trajectory: Trajectory, case: Case, facts: ReferenceFacts | None) -> CaseRow:
    """A stored result with what the slices need from its trajectory, case and facts."""

    return CaseRow(
        result=result,
        persona=case.persona,
        answer_type=facts.answer_type if facts is not None else "documented",
        topic=case.topic,
        turn_type="multi_turn" if any(t.outcome == "clarification" for t in trajectory.turns) else "single_turn",
        stop_reason=trajectory.stop_reason,
        turn_latencies_ms=[round(t.latency_ms, 1) for t in trajectory.turns],
    )
