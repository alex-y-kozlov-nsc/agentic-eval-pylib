"""The span trees of a case: its conversation, and its judging, built from what is stored.

Both functions take stored objects (a ``Trajectory``, a ``Case``, a ``CaseResult``) and emit spans with explicit
times, so one function serves the tester (when a case ends), the Judge (when a case is judged) and a notebook, and a
tree can be rebuilt at any time. Times that were measured are the trajectory's: the case from ``started_at`` to
``ended_at`` and each turn by its measured latency. Everything else is **reconstructed** (``hr.reconstructed``): the
retrieval and the app's own model calls are placed inside their turn, because the app's trace event carries no per-
step times.

The conversation trace and the judge trace of a case share the session id, which is the conversation id sent to the
app, so the Langfuse session view lists both. The judge trace links to the conversation trace.

Content (the question, the answer, chunk text, quotes, reasons) goes into the spans only with ``include_content``; the
tracer exports to Langfuse only, so none of it reaches Datadog or the logs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Link, Span, SpanContext

from ..contracts import Case, CaseResult, Trajectory, Turn, Verdict
from ..metrics.case import AUDIT_PREFIX
from . import attributes as attr
from .setup import Tracing

SUITE_TAG: str = "suite:hr-documents"
NOT_APPLICABLE: str = "NOT_APPLICABLE"
COULD_NOT_EVALUATE: str = "COULD_NOT_EVALUATE"
JUDGED: str = "JUDGED"


@dataclass(frozen=True)
class CaseTrace:
    """Where a case's conversation trace is, for the judge trace to link to."""

    trace_id: int
    span_id: int
    context: SpanContext


class _SessionTracer:
    """A tracer that puts the session id on every span it starts: Langfuse filters observations by it, and a child span
    does not inherit the attribute of its root."""

    def __init__(self, tracer: Any, session: str) -> None:
        self._tracer: Any = tracer
        self._session: str = session

    def start_span(self, name: str, **kwargs: Any) -> Span:
        attributes: dict[str, Any] = {**(kwargs.pop("attributes", None) or {}), attr.SESSION: self._session}
        return self._tracer.start_span(name, attributes=attributes, **kwargs)  # type: ignore[no-any-return]


def _ns(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000_000)


def _tags(run_id: str, suite: str) -> list[str]:
    return [f"run:{run_id}", suite]


def _root_attributes(
    trajectory: Trajectory, name: str, run_id: str, dataset_version: str, tracing: Tracing, extra: dict[str, str]
) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        attr.SESSION: trajectory.conversation_id,
        attr.TRACE_NAME: name,
        attr.TRACE_TAGS: _tags(run_id, SUITE_TAG),
        attr.ENVIRONMENT: tracing.environment,
        f"{attr.TRACE_METADATA}run_id": run_id,
        f"{attr.TRACE_METADATA}case_id": trajectory.case_id,
        f"{attr.TRACE_METADATA}dataset_version": dataset_version,
    }
    for key, value in extra.items():
        attributes[f"{attr.TRACE_METADATA}{key}"] = value
    return attributes


@dataclass(frozen=True)
class ExperimentItem:
    """Marks the root observation of a conversation trace as one item of an experiment (a dataset run) in Langfuse.

    ``experiment_id`` and ``name`` identify the run, ``dataset_id`` is the Langfuse id of the mirrored dataset (not its
    name), ``item_id`` is the dataset item (the case id), and ``expected_output`` is what the item holds: the golden
    answer and the facts. With it a rule on experiment items can give an evaluator ``{{expected_output}}``.
    """

    experiment_id: str
    name: str
    dataset_id: str
    item_id: str
    expected_output: dict[str, Any]


def trace_conversation(
    tracing: Tracing,
    trajectory: Trajectory,
    case: Case,
    *,
    dataset_version: str = "",
    include_content: bool = False,
    experiment: ExperimentItem | None = None,
) -> CaseTrace:
    """One trace per case: ``execute_case`` with a ``collect`` span, a ``turn`` per request and what happened in it."""

    tracer = _SessionTracer(tracing.tracer, trajectory.conversation_id)
    started, ended = _ns(trajectory.started_at), _ns(trajectory.ended_at)
    versions: list[str] = trajectory.app_versions()
    root_attributes: dict[str, Any] = _root_attributes(
        trajectory, f"hr-eval/{trajectory.case_id}", trajectory.run_id, dataset_version, tracing,
        {"app_version": ",".join(versions), "stop_reason": trajectory.stop_reason, "persona": case.persona},
    )  # fmt: skip
    root_attributes[attr.OBSERVATION_TYPE] = "span"
    if include_content:
        root_attributes[attr.OBSERVATION_INPUT] = case.user_query
        final = trajectory.final_turn()
        root_attributes[attr.OBSERVATION_OUTPUT] = final.emitted_text if final else ""
        # the judging view: what an observation-level evaluator of Langfuse sees, since it reads only this observation
        root_attributes[f"{attr.OBSERVATION_METADATA}outcome"] = final.outcome if final else ""
        root_attributes[f"{attr.OBSERVATION_METADATA}app_version"] = ",".join(versions)
        root_attributes[f"{attr.OBSERVATION_METADATA}context"] = json.dumps(
            [c.text for c in final.context_chunks()] if final else []
        )
    if experiment is not None:
        root_attributes.update({
            attr.EXPERIMENT_ID: experiment.experiment_id,
            attr.EXPERIMENT_NAME: experiment.name,
            attr.EXPERIMENT_DATASET_ID: experiment.dataset_id,
            attr.EXPERIMENT_ITEM_ID: experiment.item_id,
            attr.EXPERIMENT_ITEM_EXPECTED_OUTPUT: json.dumps(experiment.expected_output) if include_content else "{}",
        })  # fmt: skip
        if include_content:
            # Langfuse 4.90.0 kept the attributes above as plain metadata (`attributes.langfuse.experiment.*`), so an
            # evaluator reads the golden answer from the observation's own metadata, which any rule can map.
            root_attributes[f"{attr.OBSERVATION_METADATA}expected_output"] = json.dumps(experiment.expected_output)
            root_attributes[f"{attr.OBSERVATION_METADATA}golden_answer"] = str(
                experiment.expected_output.get("golden_answer", "")
            )
            root_attributes[f"{attr.OBSERVATION_METADATA}facts"] = json.dumps(
                experiment.expected_output.get("facts", [])
            )
    root: Span = tracer.start_span("execute_case", attributes=root_attributes, start_time=started)
    parent = trace.set_span_in_context(root)
    collect: Span = tracer.start_span(
        "collect", context=parent, start_time=started,
        attributes={attr.OBSERVATION_TYPE: "span", "hr.turns": len(trajectory.turns)},
    )  # fmt: skip
    collect_context = trace.set_span_in_context(collect)
    cursor: int = started
    for turn in trajectory.turns:
        length: int = max(int(turn.latency_ms * 1_000_000), 1_000)
        turn_end: int = min(cursor + length, max(ended, cursor + 1_000))
        _turn_spans(tracer, collect_context, turn, cursor, turn_end, include_content)
        cursor = turn_end
    collect.end(end_time=max(cursor, started))
    root.set_attribute("hr.error", trajectory.error or "")
    if experiment is not None:
        root.set_attribute(attr.EXPERIMENT_ITEM_ROOT_OBSERVATION_ID, f"{root.get_span_context().span_id:016x}")
    root.end(end_time=max(ended, cursor))
    context: SpanContext = root.get_span_context()
    return CaseTrace(trace_id=context.trace_id, span_id=context.span_id, context=context)


def _turn_spans(tracer: Any, parent: Any, turn: Turn, start: int, end: int, include_content: bool) -> None:
    attributes: dict[str, Any] = {
        attr.OBSERVATION_TYPE: "span", "hr.turn": turn.index, "hr.outcome": turn.outcome,
        "hr.state_source": turn.state_source,
        "hr.app_version": turn.app_version or "", "hr.latency_ms": round(turn.latency_ms, 1),
        "hr.app_latency_ms": round(turn.app_latency_ms, 1) if turn.app_latency_ms is not None else -1.0,
        "hr.chunks": len(turn.chunks), "hr.context_chunks": len(turn.context_chunks()),
        "hr.message_id": turn.message_id,
    }  # fmt: skip
    if include_content:
        attributes[attr.OBSERVATION_INPUT] = turn.messages[-1].content if turn.messages else ""
        attributes[attr.OBSERVATION_OUTPUT] = turn.emitted_text
    span: Span = tracer.start_span(f"turn {turn.index + 1}", context=parent, start_time=start, attributes=attributes)
    inside = trace.set_span_in_context(span)
    rounds: dict[int, list[Any]] = defaultdict(list)
    for query in turn.queries:
        rounds[query.round_id].append(query)
    slice_ns: int = max((end - start) // (2 * max(len(rounds), 1)), 1)
    for number, (round_id, queries) in enumerate(sorted(rounds.items())):
        begin: int = start + number * slice_ns
        keys: list[str] = [c.key for c in turn.chunks if any(h.round_id == round_id for h in c.hits)]
        retrieval: dict[str, Any] = {
            attr.OBSERVATION_TYPE: "retriever", attr.RECONSTRUCTED: True, "hr.round": round_id,
            "hr.queries": len(queries), "hr.hits": sum(q.hit_count for q in queries), "hr.chunk_keys": keys,
        }  # fmt: skip
        if include_content:
            retrieval[attr.OBSERVATION_INPUT] = [q.query for q in queries]
            retrieval[attr.OBSERVATION_OUTPUT] = [c.text for c in turn.chunks if c.key in keys]
        tracer.start_span(f"retrieval {round_id}", context=inside, start_time=begin, attributes=retrieval).end(
            end_time=begin + slice_ns
        )
    for call_number, call in enumerate(turn.llm_calls):
        begin = start + (end - start) // 2
        tracer.start_span(
            f"app llm call {call_number + 1}", context=inside, start_time=begin,
            attributes={
                attr.OBSERVATION_TYPE: "generation", attr.RECONSTRUCTED: True,
                attr.GEN_AI_MODEL: str(call.get("model") or call.get("model_id") or ""),
            },
        ).end(end_time=end)  # fmt: skip
    if turn.reply is not None:
        reply: dict[str, Any] = {
            attr.OBSERVATION_TYPE: "span",
            "hr.reply_kind": turn.reply.kind,
            attr.GEN_AI_MODEL: turn.reply.model or "",
        }
        if include_content:
            reply[attr.OBSERVATION_OUTPUT] = turn.reply.reply
        tracer.start_span("answerer", context=inside, start_time=end, attributes=reply).end(end_time=end)
    span.end(end_time=end)


# ---- judging


def _score(judgement: str, verdicts: Sequence[Verdict]) -> tuple[float, str, bool]:
    """The score, the label and the pass flag of an evaluator span, as the Strands evaluator writes them."""

    if not verdicts or all(v.status == "not_applicable" for v in verdicts):
        return 0.0, NOT_APPLICABLE, True
    if any(v.status == "could_not_evaluate" for v in verdicts):
        return 0.0, COULD_NOT_EVALUATE, False
    values: list[float] = [float(v.value) for v in verdicts if isinstance(v.value, (bool, int, float))]
    score: float = sum(values) / len(values) if values else 0.0
    if judgement == "correctness":
        score /= 5
    elif judgement == "contradiction":
        score = 1.0 - score
    return score, JUDGED, True


def trace_judging(
    tracing: Tracing,
    result: CaseResult,
    trajectory: Trajectory,
    *,
    judge_run_id: str,
    judge_hash: str = "",
    dataset_version: str = "",
    link: CaseTrace | None = None,
    include_content: bool = False,
    now: datetime | None = None,
) -> CaseTrace:
    """A second trace for the judging of one case: an evaluator span per judgement, with the decision and chat spans."""

    tracer = _SessionTracer(tracing.tracer, trajectory.conversation_id)
    moment: int = _ns(now or datetime.now(UTC))
    links: list[Link] = [Link(link.context)] if link is not None else []
    attributes: dict[str, Any] = _root_attributes(
        trajectory, f"hr-eval/judge/{result.case_id}", result.run_id, dataset_version, tracing,
        {"judge_run_id": judge_run_id, "judge_hash": judge_hash, "passed": str(result.passed)},
    )  # fmt: skip
    attributes[attr.OBSERVATION_TYPE] = "span"
    attributes["hr.passed"] = "none" if result.passed is None else str(result.passed).lower()
    root: Span = tracer.start_span("judge_case", attributes=attributes, links=links, start_time=moment)
    parent = trace.set_span_in_context(root)
    by_judgement: dict[str, list[Verdict]] = defaultdict(list)
    for verdict in result.verdicts:
        if not verdict.judgement.startswith(AUDIT_PREFIX):
            by_judgement[verdict.judgement].append(verdict)
    for judgement, verdicts in sorted(by_judgement.items()):
        _evaluator(tracer, parent, judgement, verdicts, moment, include_content)
    root.set_attribute("hr.judgements", len(by_judgement))
    root.end(end_time=moment + 1_000_000 * (len(by_judgement) + 1))
    context: SpanContext = root.get_span_context()
    return CaseTrace(trace_id=context.trace_id, span_id=context.span_id, context=context)


def _evaluator(
    tracer: Any, parent: Any, judgement: str, verdicts: Sequence[Verdict], start: int, content: bool
) -> None:
    score, label, passed = _score(judgement, verdicts)
    tiers: list[str] = sorted({v.tier for v in verdicts})
    decided: list[Verdict] = [v for v in verdicts if v.tier == "decision"]
    escalated: int = sum(1 for v in verdicts if v.tier == "llm" and any(s.tier == "decision" for s in v.path))
    probabilities: list[float] = [v.probability for v in decided if v.probability is not None]
    attributes: dict[str, Any] = {
        attr.OBSERVATION_TYPE: "evaluator", attr.EVAL_NAME: judgement, attr.EVAL_SCORE: round(score, 6),
        attr.EVAL_LABEL: label, attr.EVAL_PASS: passed, "hr.tiers": tiers, "hr.verdicts": len(verdicts),
        "hr.decided_by_decision_model": len(decided), "hr.escalated_to_llm": escalated,
        "hr.min_probability": round(min(probabilities), 4) if probabilities else -1.0,
        "hr.quotes_verified": sum(1 for v in verdicts if v.status == "ok" and v.quote),
        "hr.could_not_evaluate": sum(1 for v in verdicts if v.status == "could_not_evaluate"),
        "hr.path": sorted({_path(v) for v in verdicts}),
        "hr.rubric": sorted({v.rubric for v in verdicts if v.rubric}),
    }  # fmt: skip
    bands: set[tuple[float, float]] = {s.band for v in verdicts for s in v.path if s.band is not None}
    if bands:
        attributes["hr.band"] = [list(b) for b in sorted(bands)]
    if content:
        attributes["gen_ai.evaluation.explanation"] = " | ".join(v.reason for v in verdicts if v.reason)[:4000]
    span: Span = tracer.start_span(f"evaluator {judgement}", context=parent, start_time=start, attributes=attributes)
    inside = trace.set_span_in_context(span)
    by_model: dict[tuple[str, str], list[Verdict]] = defaultdict(list)
    for verdict in verdicts:
        for step in verdict.path:
            by_model[(step.tier, step.model or verdict.model or "")].append(verdict)
    for (tier, model), group in sorted(by_model.items()):
        kind: str = "decision" if tier == "decision" else "chat"
        child: dict[str, Any] = {
            attr.OBSERVATION_TYPE: "generation", attr.RECONSTRUCTED: True, attr.GEN_AI_MODEL: model,
            attr.GEN_AI_OPERATION: kind, "hr.questions": len(group),
        }  # fmt: skip
        tracer.start_span(kind, context=inside, start_time=start, attributes=child).end(end_time=start + 1_000_000)
    span.end(end_time=start + 1_000_000)


def _path(verdict: Verdict) -> str:
    """The path of a verdict: ``decision:<model>:decided``, or ``decision:<model>:in_band > llm:<model>:decided``."""

    return " > ".join(
        f"{s.tier}:{s.model or ''}:{'decided' if s.decided else s.reason or 'unsure'}" for s in verdict.path
    )
