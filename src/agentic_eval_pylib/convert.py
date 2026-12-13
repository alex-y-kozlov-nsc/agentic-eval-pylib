"""Converting a run of the old tool (`results.jsonl` and its annotations) to trajectories, reference facts and verdicts.

The old runner wrote one JSON record per case: ``{"case_id", "run": <CaseRun>, "annotation": ..., "judgements":
...}``. This turns a record into the new contracts so that an old run can be judged, reported and compared by the new
tools, and so that the old judgements can be compared with the new ones (the parity run). Only the standard library
and the contracts are needed.

The old judgements become verdicts in the conventions of ``docs/metrics.md``: one ``fact_support`` verdict for every
chunk and fact (true for the chunks the old judge listed), one ``fact_coverage`` verdict per fact, one
``faithfulness`` verdict per claim, and ``contradiction``, ``correctness``, ``contact_routing`` and
``contact_sensibility``. They are marked ``impl="ours"`` and ``tier="llm"``, with the old judge's model name.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contracts import (
    Case,
    Chunk,
    DatasetVersion,
    Fact,
    Message,
    ReferenceFacts,
    Trajectory,
    Turn,
    Verdict,
)
from .contracts.trajectory import Clarification, Query, SimulatedUserReply
from .contracts.verdict import PathStep, Scalar
from .store import Store


class ConvertError(ValueError):
    """An old record cannot be converted. The message names the case id and the field, never a value."""


@dataclass
class OldCase:
    case: Case
    trajectory: Trajectory
    facts: ReferenceFacts | None
    verdicts: list[Verdict] = field(default_factory=list)


def _case(raw: Mapping[str, Any]) -> Case:
    return Case(
        id=raw["id"],
        persona=raw["persona"],
        user_query=raw["user_query"],
        golden_answer=raw["golden_answer"],
        expected_sources=list(raw.get("expected_sources") or []),
        prior_turns=[Message(role=m["role"], content=m["content"]) for m in raw.get("prior_turns") or []],
    )


def _turn(raw: Mapping[str, Any]) -> Turn:
    trace: Mapping[str, Any] = raw["trace"]
    decision: Mapping[str, Any] | None = raw.get("decision")
    clarification: Mapping[str, Any] | None = trace.get("clarification")
    return Turn(
        index=raw["index"],
        message_id=raw["message_id"],
        messages=[Message(role=m["role"], content=m["content"]) for m in raw["messages"]],
        content_text=raw["content_text"],
        emitted_text=trace["emitted_text"],
        outcome=trace["outcome"],
        state_source=trace.get("state_source") or "none",
        clarification=Clarification.model_validate(clarification) if clarification else None,
        deflection=trace.get("deflection"),
        resolved_query=trace.get("resolved_query"),
        slots=dict(trace.get("slots") or {}),
        chunks=[Chunk.model_validate(c) for c in trace.get("chunks") or []],
        finalize_context_count=trace.get("finalize_context_count"),
        queries=[Query.model_validate(q) for q in trace.get("queries") or []],
        references=list(trace.get("references") or []),
        llm_calls=list(trace.get("llm_calls") or []),
        events=list(trace.get("events") or []),
        latency_ms=raw["latency_ms"],
        app_latency_ms=trace.get("latency_ms"),
        app_version=trace.get("app_version"),
        reply=SimulatedUserReply(
            kind=decision["kind"],
            option_index=decision.get("option_index"),
            value=decision.get("value"),
            rationale=decision.get("rationale") or "",
            reply=decision["reply"],
        )
        if decision
        else None,
    )


def _moment(text: str) -> datetime:
    parsed: datetime = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def trajectory_from_old(run: Mapping[str, Any], run_id: str) -> Trajectory:
    case: Case = _case(run["case"])
    return Trajectory(
        run_id=run_id,
        case_id=case.id,
        conversation_id=run["conversation_id"],
        golden_answer_hash=case.golden_answer_hash,
        turns=[_turn(t) for t in run["turns"]],
        stop_reason=run["stop_reason"],
        error=run.get("error"),
        warnings=list(run.get("warnings") or []),
        started_at=_moment(run["started_at"]),
        ended_at=_moment(run["ended_at"]),
        wall_ms=run["wall_ms"],
    )


def facts_from_old(annotation: Mapping[str, Any]) -> ReferenceFacts:
    reviewed: bool = bool(annotation.get("reviewed"))
    return ReferenceFacts(
        case_id=annotation["case_id"],
        golden_answer_hash=annotation["golden_answer_hash"],
        answer_type=annotation["answer_type"],
        expected_department=annotation.get("expected_department"),
        facts=[
            Fact(id=f["id"], text=f["text"], review="accepted" if reviewed else "proposed") for f in annotation["facts"]
        ],
        reviewed=reviewed,
        model=annotation.get("model") or "",
    )


def verdicts_from_old(
    judgements: Mapping[str, Any] | None, facts: ReferenceFacts | None, chunks: Iterable[Chunk]
) -> list[Verdict]:
    """The old judgements as verdicts. An absent judgement gives no verdict."""

    if not judgements:
        return []
    model: str = str(judgements.get("judge_model") or "old-judge")
    out: list[Verdict] = []

    def add(
        judgement: str,
        value: Scalar | None,
        *,
        subject: str | None = None,
        source: str | None = None,
        quote: str | None = None,
        reason: str | None = None,
    ) -> None:
        out.append(
            Verdict(
                judgement=judgement,
                subject=subject,
                value=value,
                tier="llm",
                model=model,
                impl="ours",
                source=source,
                quote=quote,
                reason=reason,
                path=[PathStep(tier="llm", model=model, decided=True, reason="generative")],
            )
        )

    chunk_list: list[Chunk] = list(chunks)
    support: Mapping[str, Any] = judgements.get("fact_support") or {}
    if facts is not None and (support or chunk_list):
        for chunk in chunk_list:
            quotes: dict[str, str] = {q["fact_id"]: q.get("quote") or "" for q in support.get(chunk.key) or []}
            for fact in facts.facts:
                add(
                    "fact_support",
                    fact.id in quotes,
                    subject=fact.id,
                    source=chunk.key,
                    quote=quotes.get(fact.id) or None,
                )
    for item in judgements.get("coverage") or []:
        add("fact_coverage", bool(item["covered"]), subject=item["fact_id"], quote=item.get("quote"))
    for number, claim in enumerate(judgements.get("claims") or [], start=1):
        add(
            "faithfulness",
            bool(claim["supported"]),
            subject=f"c{number}",
            source=claim.get("source_file_name"),
            quote=claim.get("quote"),
            reason=claim.get("claim"),
        )
    contradiction: Mapping[str, Any] | None = judgements.get("contradiction")
    if contradiction:
        add(
            "contradiction",
            bool(contradiction["contradicts"]),
            reason=" | ".join(contradiction.get("details") or []) or None,
        )
    correctness: Mapping[str, Any] | None = judgements.get("correctness")
    if correctness:
        add("correctness", int(correctness["score"]), reason=correctness.get("reason") or None)
    contact: Mapping[str, Any] | None = judgements.get("contact")
    if contact:
        add("contact_routing", bool(contact["department_correct"]), reason=contact.get("reason") or None)
        add("contact_sensibility", int(contact["sensibility"]), reason=contact.get("reason") or None)
    return out


def convert_record(record: Mapping[str, Any], run_id: str) -> OldCase:
    """One record of the old ``results.jsonl``. An old annotation, if present, gives the reference facts."""

    case_id: str = str(record.get("case_id") or record.get("run", {}).get("case", {}).get("id") or "?")
    try:
        trajectory: Trajectory = trajectory_from_old(record["run"], run_id)
        facts: ReferenceFacts | None = facts_from_old(record["annotation"]) if record.get("annotation") else None
        final: Turn | None = trajectory.final_turn()
        verdicts: list[Verdict] = verdicts_from_old(record.get("judgements"), facts, final.chunks if final else [])
        return OldCase(case=_case(record["run"]["case"]), trajectory=trajectory, facts=facts, verdicts=verdicts)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConvertError(f"case {case_id}: the record does not have the old format ({type(exc).__name__})") from None


def read_old_results(path: Path, run_id: str) -> list[OldCase]:
    """Every record of an old ``results.jsonl``, converted."""

    cases: list[OldCase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record: Any = json.loads(line)
        except ValueError:
            raise ConvertError(f"{path.name}: line {number} is not JSON") from None
        cases.append(convert_record(record, run_id))
    return cases


def write_old_run(
    store: Store,
    cases: Iterable[OldCase],
    *,
    run_id: str,
    dataset_name: str,
    dataset_version: str,
    created_by: str,
    created_at: datetime | None = None,
) -> int:
    """Store an old run: a draft dataset version (cases and facts), and the trajectories that reached an outcome.

    A case that ended before the app gave an outcome (``no_trace``, ``target_error``, ``answerer_error``) is not
    stored as a trajectory, as in a new run. Returns the number of trajectories written.
    """

    items: list[OldCase] = list(cases)
    store.write_cases(dataset_name, dataset_version, [c.case for c in items])
    store.write_reference_facts(dataset_name, dataset_version, [c.facts for c in items if c.facts is not None])
    store.write_dataset_version(
        DatasetVersion(
            name=dataset_name,
            version=dataset_version,
            case_count=len(items),
            created_by=created_by,
            created_at=created_at or datetime.now(UTC),
        )
    )
    written: int = 0
    for item in items:
        if not item.trajectory.needs_retry() and store.write_trajectory(item.trajectory):
            written += 1
    return written
