"""Builders of synthetic contract objects for tests. All text is invented and marked SYNTHETIC."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from agentic_eval_pylib.contracts import (
    CalibrationRecord,
    CalibrationTargets,
    Case,
    CaseChange,
    CaseResult,
    Chunk,
    Clarification,
    Comparison,
    DatasetRef,
    DatasetVersion,
    Delta,
    ExportedScore,
    Fact,
    GateCheck,
    GateResult,
    JobStatus,
    JudgeManifest,
    JudgeSummary,
    Label,
    LabelSet,
    Measures,
    Message,
    ModelUse,
    PathStep,
    ProfileRef,
    PromptRef,
    ReferenceFacts,
    ReliabilityBin,
    RunManifest,
    ScoreExport,
    SimulatedUserReply,
    SliceStats,
    Stat,
    TraceEntry,
    TraceIndex,
    Trajectory,
    Turn,
    Verdict,
    VerdictCacheEntry,
    Versioned,
)

T0: datetime = datetime(2026, 11, 30, 12, 0, 0, tzinfo=UTC)


def prompt_ref() -> PromptRef:
    return PromptRef(name="judge_coverage", version=3, sha256="a" * 64)


def case() -> Case:
    return Case(
        id="1",
        persona="professional",
        user_query="SYNTHETIC: how many vacation days after five years?",
        golden_answer="SYNTHETIC: fifteen days per year after five years of service.",
        expected_sources=["policy-a.pdf"],
        topic="Benefits",
        prior_turns=[Message(role="user", content="SYNTHETIC earlier question")],
    )


def reference_facts() -> ReferenceFacts:
    c: Case = case()
    return ReferenceFacts(
        case_id=c.id,
        golden_answer_hash=c.golden_answer_hash,
        answer_type="documented",
        facts=[
            Fact(id="f1", text="SYNTHETIC: fifteen days per year after five years."),
            Fact(id="f2", text="SYNTHETIC: some days carry over.", review="edited"),
        ],
        reviewed=True,
        extracted_with=prompt_ref(),
        model="synthetic-model",
    )


def dataset_version() -> DatasetVersion:
    return DatasetVersion(
        name="hr-golden",
        version="2026-11-20-corrected",
        status="frozen",
        parent_version="2026-11",
        content_hash="b" * 64,
        case_count=144,
        created_at=T0,
        created_by="synthetic-user",
        source_sha256="c" * 64,
    )


def case_change() -> CaseChange:
    return CaseChange(case_id="7", kind="changed", reason="SYNTHETIC: corrected golden answer")


def turn(index: int = 0, outcome: str = "answer", text: str = "SYNTHETIC answer") -> Turn:
    return Turn(
        index=index,
        message_id=f"msg-{index}",
        messages=[Message(role="user", content="SYNTHETIC question")],
        content_text=text,
        emitted_text=text,
        outcome=outcome,  # type: ignore[arg-type]
        state_source="store",
        clarification=Clarification(question="SYNTHETIC?", options=["a", "b"]) if outcome == "clarification" else None,
        chunks=[Chunk(rank=1, key="k1", text="SYNTHETIC one"), Chunk(rank=2, key="k2", text="SYNTHETIC two")],
        finalize_context_count=1,
        latency_ms=120.0,
        app_latency_ms=100.0,
        app_version="synthetic-1",
        reply=SimulatedUserReply(kind="option", option_index=0, reply="a", model="synthetic") if index == 0 else None,
    )


def trajectory() -> Trajectory:
    c: Case = case()
    return Trajectory(
        run_id="run-1",
        case_id=c.id,
        conversation_id="eval-synthetic",
        golden_answer_hash=c.golden_answer_hash,
        turns=[turn(0, "clarification", "SYNTHETIC question?"), turn(1)],
        stop_reason="answer",
        started_at=T0,
        ended_at=T0 + timedelta(seconds=2),
        wall_ms=2000.0,
    )


def verdict() -> Verdict:
    return Verdict(
        judgement="fact_coverage",
        subject="f1",
        value=True,
        probability=0.93,
        tier="decision",
        model="strands-decider-12b",
        path=[PathStep(tier="decision", model="strands-decider-12b", probability=0.93, band=(0.15, 0.85))],
        prompt=prompt_ref(),
        rubric="coverage@1",
        reason="SYNTHETIC",
        quote="SYNTHETIC quote",
    )


def case_result() -> CaseResult:
    return CaseResult(
        judge_run_id="judge-1",
        run_id="run-1",
        case_id="1",
        verdicts=[verdict()],
        metrics={"fact_coverage": 1.0, "correctness": 4, "retrieval_recall_at_5": None},
        pass_conditions={"correctness": True, "no_contradiction": True},
        passed=True,
    )


def run_manifest() -> RunManifest:
    return RunManifest(
        run_id="run-1",
        run_type="full",
        state="finished",
        started_at=T0,
        ended_at=T0 + timedelta(minutes=30),
        started_by="synthetic-user",
        profile=ProfileRef(name="hr-full", collect_hash="d" * 16, judge_hash="e" * 16),
        dataset=DatasetRef(name="hr-golden", version="2026-11-20-corrected", content_hash="b" * 64),
        code_version="0.1.0",
        target_url="http://localhost:8000/chat/completions",
        environment="test",
        app_versions=["synthetic-1"],
        prompts=[prompt_ref()],
        models=[ModelUse(model_name="strands-decider-e4b", upstream_model="synthetic-upstream", calls=12)],
        counts={"cases": 144, "finished": 144},
    )


def judge_manifest() -> JudgeManifest:
    return JudgeManifest(
        judge_run_id="judge-1",
        run_ids=["run-1"],
        state="finished",
        started_at=T0,
        ended_at=T0 + timedelta(minutes=5),
        profile=ProfileRef(name="hr-full", collect_hash="d" * 16, judge_hash="e" * 16),
        dataset=DatasetRef(name="hr-golden", version="2026-11-20-corrected"),
        judge="both",
        source="s3",
        sinks=["s3", "langfuse"],
        prompts=[prompt_ref()],
        counts={"cases": 144, "judging_errors": 1},
        judging_error_rate=0.007,
        gate=GateResult(
            status="inconclusive",
            checks=[
                GateCheck(
                    metric="hr_pass.rate",
                    comparison="min",
                    threshold=0.85,
                    observed=0.86,
                    bound="ci_lower_95",
                    passed=None,
                )
            ],
        ),
    )


def trace_index() -> TraceIndex:
    return TraceIndex(
        judge_run_id="judge-1",
        entries=[
            TraceEntry(
                run_id="run-1", case_id="c1", session_id="eval-1", conversation_trace_id="a" * 32,
                judge_trace_id="b" * 32,
            )
        ],
    )  # fmt: skip


def score_export() -> ScoreExport:
    return ScoreExport(
        judge_run_id="judge-1",
        scores=[
            ExportedScore(
                trace_id="a" * 32, run_id="run-1", case_id="c1", name="hr.pass.langfuse", value=True,
                data_type="BOOLEAN", metadata={"k": 1},
            )
        ],
    )  # fmt: skip


def judge_summary() -> JudgeSummary:
    return JudgeSummary(
        judge_run_id="judge-1",
        run_ids=["run-1"],
        cases=144,
        judged=143,
        could_not_evaluate=1,
        judging_error_rate=0.007,
        slices={
            "overall": SliceStats(
                slice="overall",
                cases=144,
                judged=143,
                could_not_evaluate=1,
                stats={"hr_pass.rate": Stat(value=0.86, n=143, low=0.8, high=0.9)},
            )
        },
        baseline="judge-0",
        comparison=Comparison(
            pairs=143,
            only_first=3,
            only_second=5,
            both_pass=115,
            both_fail=20,
            p_value=0.7,
            pass_delta=Delta(value=0.01, n=143, low=-0.03, high=0.05),
            skipped=["9"],
        ),
        gate=GateResult(status="pass", checks=[]),
    )


def calibration_record() -> CalibrationRecord:
    return CalibrationRecord(
        id="cal-contra-e4b-r1",
        judgement="contradiction",
        model="strands-decider-e4b",
        checkpoint="strands-decider-E4B-gemma4-v2-2611",
        rubric="contradiction@1",
        form="noul",
        band=(0.1, 0.8),
        dataset=DatasetRef(name="hr-golden", version="2026-11-20-corrected", content_hash="b" * 64),
        judge_run_id="calibration-1",
        label_source="human",
        targets=CalibrationTargets(),
        measures=Measures(
            labels=60,
            weighted_items=144.0,
            agreement=0.93,
            kappa=0.71,
            ece=0.04,
            error_rate=0.03,
            escalation_rate=0.31,
            curve=[ReliabilityBin(low=0.0, high=0.1, n=40.0, mean_probability=0.03, observed=0.05)],
        ),
        passed=True,
        created_at=T0,
        created_by="synthetic-user",
        notes=[],
    )


def label_set() -> LabelSet:
    return LabelSet(
        calibration_id="cal-contra-e4b-r1",
        labels=[
            Label(
                judgement="contradiction",
                case_id="1",
                value=False,
                labeled_by="synthetic-user",
                labeled_at=T0,
                weight=2.5,
            )
        ],
    )


def verdict_cache_entry() -> VerdictCacheEntry:
    return VerdictCacheEntry(key="f" * 64, verdicts=[verdict()], created_at=T0)


def job_status() -> JobStatus:
    return JobStatus(
        job_id="job-1",
        kind="collect",
        run_id="run-1",
        state="running",
        phase="collect",
        detail="ran 12/144 cases",
        created_at=T0,
        updated_at=T0 + timedelta(minutes=1),
        outputs={"manifest": "runs/run-1/manifest.json"},
    )


BUILDERS: dict[str, Callable[[], Versioned]] = {
    "case": case,
    "case_change": case_change,
    "calibration_record": calibration_record,
    "case_result": case_result,
    "dataset_version": dataset_version,
    "job_status": job_status,
    "judge_manifest": judge_manifest,
    "judge_summary": judge_summary,
    "trace_index": trace_index,
    "score_export": score_export,
    "label_set": label_set,
    "reference_facts": reference_facts,
    "run_manifest": run_manifest,
    "trajectory": trajectory,
    "verdict_cache_entry": verdict_cache_entry,
}
