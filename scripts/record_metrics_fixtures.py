"""Record golden outputs of today's ``metrics.py`` on synthetic scenarios. By hand, needs the old repository's source.

    HR_EVAL_OLD_SRC=/path/to/nsiq-hr-eval/src .venv/bin/python scripts/record_metrics_fixtures.py

Each scenario is built once in the OLD representation (CaseRun, Annotation, Judgements), run through the old
``case_metrics`` and ``aggregate``, and converted to the NEW contracts (Trajectory, ReferenceFacts, verdicts). Both sides go to
``tests/fixtures/metrics/scenarios.json`` so that ``tests/test_metrics_parity.py`` needs neither the old code nor a model. Every
text is synthetic. The pass threshold of the old code is 4 (the profile default).
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.environ["HR_EVAL_OLD_SRC"])

from hr_eval.annotate import Annotation, Fact  # noqa: E402
from hr_eval.answerer import AnswerDecision  # noqa: E402
from hr_eval.cases import Case  # noqa: E402
from hr_eval.driver import CaseRun, TurnRecord  # noqa: E402
from hr_eval.judges import (  # noqa: E402
    ClaimVerdict,
    ContactVerdict,
    Contradiction,
    Correctness,
    CoverageVerdict,
    Judgements,
    SupportQuote,
)
from hr_eval.metrics import aggregate, case_metrics  # noqa: E402
from hr_eval.trace import Chunk, Clarification, Hit, Query, TurnTrace  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "metrics" / "scenarios.json"


def chunk(rank: int, key: str, source: str, hits: list[tuple[int, int]]) -> Chunk:
    return Chunk(
        rank=rank,
        key=key,
        text=f"SYNTHETIC chunk {key}",
        source_file_name=source,
        hits=[Hit(round_id=r, query_id=q) for r, q in hits],
    )


def trace(
    outcome: str,
    text: str,
    chunks: list[Chunk],
    ctx: int | None,
    queries: list[tuple[int, int, str]],
    clarification: Clarification | None = None,
    refs: list[str] | None = None,
    tokens: int = 0,
) -> TurnTrace:
    return TurnTrace(
        outcome=outcome,
        emitted_text=text,
        state_source="store",
        chunks=chunks,
        finalize_context_count=ctx,
        queries=[Query(query_id=q, round_id=r, query=t) for q, r, t in queries],
        clarification=clarification,
        references=[{"file": f} for f in refs or []],
        llm_calls=[{"input_tokens": tokens, "output_tokens": tokens // 10}] if tokens else [],
        latency_ms=5.0,
        app_version="synthetic-1",
    )


def turn(index: int, tr: TurnTrace, latency: float, decision: AnswerDecision | None = None) -> TurnRecord:
    return TurnRecord(
        index=index,
        message_id=f"m{index}",
        messages=[{"role": "user", "content": "SYNTHETIC"}],
        content_text=tr.emitted_text,
        latency_ms=latency,
        trace=tr,
        decision=decision,
    )


def scenarios() -> list[dict[str, Any]]:
    docs = [
        chunk(1, "k1", "a.pdf", [(1, 1)]),
        chunk(2, "k2", "b.pdf", [(1, 1), (2, 2)]),
        chunk(3, "k3", "c.pdf", [(1, 2)]),
        chunk(4, "k4", "d.pdf", [(2, 2)]),
        chunk(5, "k5", "e.pdf", [(2, 3)]),
        chunk(6, "k6", "f.pdf", [(3, 3)]),
    ]
    facts3 = [
        Fact(id="f1", text="SYNTHETIC fact 1"),
        Fact(id="f2", text="SYNTHETIC fact 2"),
        Fact(id="f3", text="SYNTHETIC fact 3"),
    ]
    out: list[dict[str, Any]] = []

    def add(
        name: str, case: Case, annotation: Annotation, run_turns: list[TurnRecord], j: Judgements, stop: str
    ) -> None:
        run = CaseRun(
            case=case,
            conversation_id="c",
            turns=run_turns,
            stop_reason=stop,
            started_at="2026-11-30T00:00:00+00:00",
            ended_at="2026-11-30T00:00:01+00:00",
            wall_ms=1.0,
        )
        out.append(
            {
                "name": name,
                "old_case": case,
                "old_annotation": annotation,
                "old_run": run,
                "old_judgements": j,
                "old_row": case_metrics(run, annotation, j, pass_threshold=4),
            }
        )

    def case(cid: str, persona: str = "manager", sources: list[str] | None = None, topic_text: str = "") -> Case:
        return Case(
            id=cid,
            persona=persona,
            user_query=f"SYNTHETIC question {cid}",
            golden_answer="SYNTHETIC golden answer " + cid,
            expected_sources=sources or [],
        )

    def ann(cid: str, answer_type: str, facts: list[Fact], dept: str | None = None) -> Annotation:
        return Annotation(
            case_id=cid, golden_answer_hash="0" * 16, answer_type=answer_type, expected_department=dept, facts=facts
        )

    # 1. documented, answered: f1 in store+context+answer, f2 in store but not in context, f3 not in store
    j1 = Judgements(
        judge_model="m",
        fact_support={"k2": [SupportQuote(fact_id="f1", quote="q")], "k5": [SupportQuote(fact_id="f2", quote="q")]},
        coverage=[
            CoverageVerdict(fact_id="f1", covered=True),
            CoverageVerdict(fact_id="f2", covered=False),
            CoverageVerdict(fact_id="f3", covered=False),
        ],
        claims=[
            ClaimVerdict(claim="c1", supported=True, source_file_name="b.pdf"),
            ClaimVerdict(claim="c2", supported=False),
        ],
        contradiction=Contradiction(contradicts=False),
        correctness=Correctness(score=3),
    )
    add(
        "selection_and_retrieval_gaps",
        case("1", sources=["b.pdf", "x.pdf"]),
        ann("1", "documented", facts3),
        [
            turn(
                0,
                trace(
                    "answer",
                    "SYNTHETIC answer",
                    docs,
                    4,
                    [(1, 1, "q one"), (2, 2, "q two"), (3, 3, "q three")],
                    refs=["b.pdf", "z.pdf"],
                    tokens=1000,
                ),
                120.0,
            )
        ],
        j1,
        "answer",
    )
    # 2. documented, all covered, correct
    j2 = Judgements(
        judge_model="m",
        fact_support={
            "k1": [SupportQuote(fact_id="f1", quote="q")],
            "k3": [SupportQuote(fact_id="f2", quote="q"), SupportQuote(fact_id="f3", quote="q")],
        },
        coverage=[CoverageVerdict(fact_id=f.id, covered=True) for f in facts3],
        claims=[ClaimVerdict(claim="c1", supported=True, source_file_name="a.pdf")],
        contradiction=Contradiction(contradicts=False),
        correctness=Correctness(score=5),
    )
    add(
        "all_covered",
        case("2", persona="professional", sources=["a.pdf"]),
        ann("2", "documented", facts3),
        [
            turn(
                0,
                trace(
                    "answer",
                    "SYNTHETIC answer",
                    docs,
                    3,
                    [(1, 1, "q one"), (2, 2, "q two")],
                    refs=["a.pdf"],
                    tokens=500,
                ),
                80.0,
            )
        ],
        j2,
        "answer",
    )
    # 3. contradiction, low correctness
    j3 = Judgements(
        judge_model="m",
        fact_support={"k1": [SupportQuote(fact_id="f1", quote="q")]},
        coverage=[
            CoverageVerdict(fact_id="f1", covered=True),
            CoverageVerdict(fact_id="f2", covered=True),
            CoverageVerdict(fact_id="f3", covered=True),
        ],
        contradiction=Contradiction(contradicts=True, details=["x"]),
        correctness=Correctness(score=4),
    )
    add(
        "contradiction",
        case("3", persona="professional"),
        ann("3", "documented", facts3),
        [turn(0, trace("answer", "SYNTHETIC answer", docs, 6, [(1, 1, "q")]), 60.0)],
        j3,
        "answer",
    )
    # 4. contact, no facts
    add(
        "contact_no_facts",
        case("4"),
        ann("4", "contact", [], "SYNTHETIC Department"),
        [turn(0, trace("route_to_contact", "SYNTHETIC contact answer", [], None, []), 40.0)],
        Judgements(
            judge_model="m",
            contradiction=Contradiction(contradicts=False),
            correctness=Correctness(score=5),
            contact=ContactVerdict(routed=True, department_correct=True, sensibility=4),
        ),
        "route_to_contact",
    )
    # 5. mixed with two clarifications: an option reply and a value reply that is off target
    cl1 = Clarification(question="SYNTHETIC which?", options=["A", "B"])
    cl2 = Clarification(question="SYNTHETIC what plan?", options=["X", "Y"])
    d1 = AnswerDecision(kind="option", option_index=0, reply="A")
    d2 = AnswerDecision(kind="value", value="SYNTHETIC plan", reply="SYNTHETIC plan")
    j5 = Judgements(
        judge_model="m",
        fact_support={"k4": [SupportQuote(fact_id="f1", quote="q")]},
        coverage=[CoverageVerdict(fact_id="f1", covered=True), CoverageVerdict(fact_id="f2", covered=True)],
        contradiction=Contradiction(contradicts=False),
        correctness=Correctness(score=4),
        contact=ContactVerdict(routed=True, department_correct=False, sensibility=2),
    )
    add(
        "mixed_two_clarifications",
        case("5", persona="professional"),
        ann("5", "mixed", facts3[:2], "SYNTHETIC Department"),
        [
            turn(0, trace("clarification", "SYNTHETIC which?", [], None, [], clarification=cl1), 30.0, d1),
            turn(1, trace("clarification", "SYNTHETIC what plan?", [], None, [], clarification=cl2), 35.0, d2),
            turn(2, trace("answer", "SYNTHETIC answer", docs, 5, [(1, 1, "q"), (2, 2, "q2")], tokens=200), 90.0),
        ],
        j5,
        "answer",
    )
    # 6. a guardrail: no answer
    add(
        "guardrail",
        case("6"),
        ann("6", "documented", facts3[:2]),
        [turn(0, trace("guardrail", "", docs[:2], None, [(1, 1, "q")]), 20.0)],
        Judgements(judge_model="m", fact_support={"k1": [SupportQuote(fact_id="f1", quote="q")]}),
        "guardrail",
    )
    # 7. the clarification cap: it ends on a clarification
    add(
        "clarification_cap",
        case("7"),
        ann("7", "documented", facts3[:1]),
        [
            turn(0, trace("clarification", "SYNTHETIC q", [], None, [], clarification=cl1), 25.0, d1),
            turn(1, trace("clarification", "SYNTHETIC q2", [], None, [], clarification=cl2), 25.0, d1),
        ],
        Judgements(judge_model="m"),
        "clarification_cap",
    )
    # 8. answered with no chunks at all
    add(
        "no_chunks",
        case("8", persona="professional", sources=["a.pdf"]),
        ann("8", "documented", facts3[:2]),
        [turn(0, trace("answer", "SYNTHETIC answer", [], None, []), 10.0)],
        Judgements(
            judge_model="m",
            coverage=[CoverageVerdict(fact_id="f1", covered=False), CoverageVerdict(fact_id="f2", covered=True)],
            contradiction=Contradiction(contradicts=False),
            correctness=Correctness(score=4),
        ),
        "answer",
    )
    return out


def new_representation(s: dict[str, Any]) -> dict[str, Any]:
    case, ann, run, j = s["old_case"], s["old_annotation"], s["old_run"], s["old_judgements"]
    final = run.turns[-1]
    turns = []
    for t in run.turns:
        reply = None
        if t.decision is not None:
            d = t.decision
            reply = {"kind": d.kind, "option_index": d.option_index, "value": d.value, "reply": d.reply}
        turns.append(
            {
                "index": t.index,
                "message_id": t.message_id,
                "messages": t.messages,
                "content_text": t.content_text,
                "emitted_text": t.trace.emitted_text,
                "outcome": t.trace.outcome,
                "state_source": "store",
                "clarification": t.trace.clarification.model_dump() if t.trace.clarification else None,
                "chunks": [c.model_dump() for c in t.trace.chunks],
                "finalize_context_count": t.trace.finalize_context_count,
                "queries": [q.model_dump() for q in t.trace.queries],
                "references": t.trace.references,
                "llm_calls": t.trace.llm_calls,
                "latency_ms": t.latency_ms,
                "reply": reply,
            }
        )
    verdicts: list[dict[str, Any]] = []

    def v(judgement: str, value: Any, subject: str | None = None, source: str | None = None, tier: str = "llm") -> None:
        verdicts.append({"judgement": judgement, "subject": subject, "value": value, "source": source, "tier": tier})

    if j.coverage is not None:
        for c in j.coverage:
            v("fact_coverage", c.covered, c.fact_id)
    if j.fact_support or final.trace.chunks:
        for ch in final.trace.chunks:
            supported = {q.fact_id for q in j.fact_support.get(ch.key, [])}
            for f in ann.facts:
                v("fact_support", f.id in supported, f.id, ch.key)
    for i, claim in enumerate(j.claims or [], start=1):
        v("faithfulness", claim.supported, f"c{i}", claim.source_file_name)
    if j.contradiction is not None:
        v("contradiction", j.contradiction.contradicts)
    if j.correctness is not None:
        v("correctness", j.correctness.score)
    if j.contact is not None:
        v("contact_routing", j.contact.department_correct)
        v("contact_sensibility", j.contact.sensibility)
    return {
        "case": {
            "id": case.id,
            "persona": case.persona,
            "user_query": case.user_query,
            "golden_answer": case.golden_answer,
            "expected_sources": case.expected_sources,
        },
        "facts": {
            "case_id": ann.case_id,
            "golden_answer_hash": ann.golden_answer_hash,
            "answer_type": ann.answer_type,
            "expected_department": ann.expected_department,
            "facts": [{"id": f.id, "text": f.text} for f in ann.facts],
        },
        "trajectory": {
            "run_id": "r",
            "case_id": case.id,
            "conversation_id": "c",
            "golden_answer_hash": "0" * 16,
            "turns": turns,
            "stop_reason": run.stop_reason,
            "started_at": "2026-11-30T00:00:00+00:00",
            "ended_at": "2026-11-30T00:00:01+00:00",
            "wall_ms": 1.0,
        },
        "verdicts": verdicts,
    }


def main() -> None:
    items = scenarios()
    rows = [s["old_row"] for s in items]
    payload = {
        "pass_threshold": 4,
        "scenarios": [{"name": s["name"], "old_row": s["old_row"], **new_representation(s)} for s in items],
        "old_aggregate": aggregate(rows),
    }
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n")
    # The same cases in the file format of the old runner: one record per case (run, annotation, judgements).
    records = [
        {
            "case_id": s["old_case"].id,
            "run": s["old_run"].model_dump(mode="json"),
            "annotation": s["old_annotation"].model_dump(),
            "judgements": s["old_judgements"].model_dump(mode="json"),
        }
        for s in items
    ]
    OUT.with_name("old_results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"recorded {len(items)} scenarios to {OUT.relative_to(OUT.parents[3])}")


if __name__ == "__main__":
    main()
