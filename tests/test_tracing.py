"""Traces: the span tree of a case and of its judging, the attributes, the content rule and the export failures."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from test_decision import config, judges, scenario

from agentic_eval_pylib.contracts import CaseResult, Verdict
from agentic_eval_pylib.judge import judge_trajectory
from agentic_eval_pylib.langfuse_facade import LangfuseSettings
from agentic_eval_pylib.metrics import PassPolicy, judge_case
from agentic_eval_pylib.testing import FakeLiteLLM
from agentic_eval_pylib.tracing import Tracing, datadog_otel_enabled, trace_conversation, trace_judging

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
POLICY = PassPolicy(
    conditions={
        "documented": ("correctness", "no_contradiction", "coverage"),
        "contact": ("correctness", "no_contradiction", "department_correct"),
        "mixed": ("correctness", "no_contradiction", "coverage", "department_correct"),
    }
)


def by_name(spans: list[ReadableSpan]) -> dict[str, list[ReadableSpan]]:
    out: dict[str, list[ReadableSpan]] = {}
    for span in spans:
        out.setdefault(span.name, []).append(span)
    return out


def children(spans: list[ReadableSpan], parent: ReadableSpan) -> list[ReadableSpan]:
    return [s for s in spans if s.parent is not None and s.parent.span_id == parent.context.span_id]  # type: ignore[union-attr]


def traced(name: str = "mixed_two_clarifications", *, content: bool = False) -> tuple[Tracing, list[ReadableSpan], Any]:
    tracing = Tracing.in_memory()
    trajectory, case, _ = scenario(name, run_id="run-1")
    case_trace = trace_conversation(tracing, trajectory, case, dataset_version="examples-1", include_content=content)
    return tracing, tracing.finished_spans(), (trajectory, case, case_trace)


# ---- the conversation


def test_a_case_is_one_trace_with_a_collect_span_and_a_span_per_turn() -> None:
    tracing, spans, (trajectory, _, case_trace) = traced()
    (root,) = by_name(spans)["execute_case"]
    assert root.parent is None and root.context.trace_id == case_trace.trace_id
    (collect,) = children(spans, root)
    turns = children(spans, collect)
    assert collect.name == "collect" and [t.name for t in turns] == [
        f"turn {i + 1}" for i in range(len(trajectory.turns))
    ]
    assert len(trajectory.turns) > 1  # a conversation with clarifications
    assert {s.context.trace_id for s in spans} == {case_trace.trace_id}  # one trace for the case
    tracing.shutdown()


def test_the_root_span_carries_the_session_the_name_the_tags_and_the_metadata_langfuse_reads() -> None:
    _, spans, (trajectory, _, _) = traced()
    root = by_name(spans)["execute_case"][0]
    a = root.attributes or {}
    assert a["langfuse.session.id"] == trajectory.conversation_id  # the conversation id the app received
    assert a["langfuse.trace.name"] == f"hr-eval/{trajectory.case_id}"
    assert list(a["langfuse.trace.tags"]) == ["run:run-1", "suite:hr-documents"]
    assert (
        a["langfuse.trace.metadata.run_id"] == "run-1" and a["langfuse.trace.metadata.dataset_version"] == "examples-1"
    )
    assert a["langfuse.trace.metadata.case_id"] == trajectory.case_id and a["langfuse.environment"] == "hr-eval"
    assert root.resource.attributes["deployment.environment.name"] == "hr-eval"


def test_the_times_are_the_measured_ones_and_the_turns_follow_each_other_inside_the_case() -> None:
    _, spans, (trajectory, _, _) = traced()
    root = by_name(spans)["execute_case"][0]
    assert root.start_time == int(trajectory.started_at.timestamp() * 1e9)
    assert root.end_time >= int(trajectory.ended_at.timestamp() * 1e9)
    turns = sorted((s for s in spans if s.name.startswith("turn ")), key=lambda s: s.start_time or 0)
    for before, after in zip(turns, turns[1:], strict=False):
        assert (before.end_time or 0) <= (after.start_time or 0)
    for turn, measured in zip(turns, trajectory.turns, strict=True):
        assert (turn.attributes or {})["hr.latency_ms"] == round(measured.latency_ms, 1)
        assert (turn.attributes or {})["hr.outcome"] == measured.outcome
        assert (turn.attributes or {})["hr.message_id"] == measured.message_id


def test_the_retrieval_and_the_apps_model_calls_are_marked_as_reconstructed_and_sit_inside_their_turn() -> None:
    _, spans, _ = traced("all_covered")
    retrievals = [s for s in spans if s.name.startswith("retrieval ")]
    assert retrievals and all((s.attributes or {})["hr.reconstructed"] is True for s in retrievals)
    (turn,) = [s for s in spans if s.name == "turn 1"]
    for span in retrievals:
        assert (turn.start_time or 0) <= (span.start_time or 0) and (span.end_time or 0) <= (turn.end_time or 0)
        assert (span.attributes or {})["langfuse.observation.type"] == "retriever"
    assert all(isinstance(k, str) for s in retrievals for k in (s.attributes or {})["hr.chunk_keys"])


def test_a_simulated_users_reply_gets_an_answerer_span() -> None:
    _, spans, (trajectory, _, _) = traced()
    replied = [t for t in trajectory.turns if t.reply is not None]
    answerers = [s for s in spans if s.name == "answerer"]
    assert len(answerers) == len(replied) > 0
    assert all((s.attributes or {})["hr.reply_kind"] for s in answerers)


def test_no_content_is_in_the_spans_unless_it_is_asked_for() -> None:
    _, plain, (trajectory, case, _) = traced("all_covered")
    text = " ".join(str(v) for s in plain for v in (s.attributes or {}).values())
    assert (
        case.user_query not in text
        and trajectory.turns[-1].emitted_text not in text
        and "SYNTHETIC" not in text.replace("SYNTHETIC-", "")
    )
    assert not any("langfuse.observation.input" in (s.attributes or {}) for s in plain)
    _, rich, (_, case2, _) = traced("all_covered", content=True)
    root = by_name(rich)["execute_case"][0]
    assert (root.attributes or {})["langfuse.observation.input"] == case2.user_query
    assert any("langfuse.observation.output" in (s.attributes or {}) for s in rich if s.name.startswith("retrieval"))


# ---- the judging


@pytest.fixture
def server() -> Any:
    fake = FakeLiteLLM(key="k", models=("decider-e4b", "judge-model"))
    fake.url = fake.start()  # type: ignore[attr-defined]
    yield fake
    fake.stop()


def judged_result(server: FakeLiteLLM) -> tuple[Any, CaseResult]:
    server.noul["contradiction"] = 0.02  # decided by the decider
    server.noul["c_f1"] = 0.5  # escalated to the LLM
    j, _ = judges(server, {"contradiction": config(), "fact_coverage": config()})
    trajectory, case, facts = scenario("all_covered", run_id="run-1")
    import asyncio

    verdicts: list[Verdict] = asyncio.run(judge_trajectory(j, trajectory, case, facts))
    row = judge_case(judge_run_id="j1", trajectory=trajectory, case=case, facts=facts, verdicts=verdicts, policy=POLICY)
    return trajectory, row.result


def test_the_judge_trace_has_an_evaluator_per_judgement_and_links_to_the_conversation(server: FakeLiteLLM) -> None:
    trajectory, result = judged_result(server)
    tracing = Tracing.in_memory()
    _, case, _ = scenario("all_covered", run_id="run-1")
    case_trace = trace_conversation(tracing, trajectory, case)
    trace_judging(tracing, result, trajectory, judge_run_id="j1", judge_hash="abc", link=case_trace, now=NOW)
    spans = tracing.finished_spans()
    (root,) = by_name(spans)["judge_case"]
    assert root.parent is None and root.context.trace_id != case_trace.trace_id  # a trace of its own...
    assert [(link.context.trace_id, link.context.span_id) for link in root.links] == [
        (case_trace.trace_id, case_trace.span_id)
    ]
    assert (root.attributes or {})["langfuse.session.id"] == trajectory.conversation_id  # ...in the same session
    assert (root.attributes or {})["langfuse.trace.metadata.judge_run_id"] == "j1"
    names = {s.name for s in children(spans, root)}
    assert {
        "evaluator contradiction",
        "evaluator fact_coverage",
        "evaluator correctness",
        "evaluator fact_support",
    } <= names
    assert not any("audit" in s.name for s in spans)


def test_an_evaluator_span_carries_the_score_the_path_the_band_and_the_tiers(server: FakeLiteLLM) -> None:
    trajectory, result = judged_result(server)
    tracing = Tracing.in_memory()
    trace_judging(tracing, result, trajectory, judge_run_id="j1", now=NOW)
    spans = tracing.finished_spans()
    evaluators = {s.name.removeprefix("evaluator "): s for s in spans if s.name.startswith("evaluator ")}
    contradiction = evaluators["contradiction"].attributes or {}
    assert (
        contradiction["gen_ai.evaluation.score.value"] == 1.0
        and contradiction["gen_ai.evaluation.score.label"] == "JUDGED"
    )
    assert contradiction["gen_ai.evaluation.test_pass"] is True and list(contradiction["hr.tiers"]) == ["decision"]
    assert contradiction["hr.decided_by_decision_model"] == 1 and contradiction["hr.min_probability"] == 0.02
    assert list(contradiction["hr.path"]) == ["decision:decider-e4b:decided"] and contradiction["hr.band"] == (
        (0.1, 0.9),
    )
    coverage = evaluators["fact_coverage"].attributes or {}
    assert set(coverage["hr.tiers"]) == {"decision", "llm"} and coverage["hr.escalated_to_llm"] >= 1
    assert any("decision:decider-e4b:in_band > llm:fake-judge:decided" in p for p in coverage["hr.path"])
    assert coverage["hr.quotes_verified"] >= 1  # the LLM's quotes passed the check; the decider has none
    correctness = evaluators["correctness"].attributes or {}
    assert correctness["gen_ai.evaluation.score.value"] == 1.0 and list(correctness["hr.tiers"]) == ["llm"]


def test_each_evaluator_has_a_decision_span_and_a_chat_span_for_the_models_it_used(server: FakeLiteLLM) -> None:
    trajectory, result = judged_result(server)
    tracing = Tracing.in_memory()
    trace_judging(tracing, result, trajectory, judge_run_id="j1", now=NOW)
    spans = tracing.finished_spans()
    coverage = next(s for s in spans if s.name == "evaluator fact_coverage")
    kids = {(c.name, (c.attributes or {})["gen_ai.request.model"]) for c in children(spans, coverage)}
    assert kids == {("decision", "decider-e4b"), ("chat", "fake-judge")}
    assert all((c.attributes or {})["hr.reconstructed"] is True for c in children(spans, coverage))
    only_decider = next(s for s in spans if s.name == "evaluator contradiction")
    assert {c.name for c in children(spans, only_decider)} == {"decision"}


def test_a_judgement_that_could_not_be_evaluated_is_labelled_so_and_never_a_zero_score() -> None:
    trajectory, case, facts = scenario("all_covered", run_id="run-1")
    failed = CaseResult(
        judge_run_id="j", run_id="run-1", case_id=trajectory.case_id,
        verdicts=[Verdict(judgement="correctness", status="could_not_evaluate", tier="llm", error="x")],
    )  # fmt: skip
    tracing = Tracing.in_memory()
    trace_judging(tracing, failed, trajectory, judge_run_id="j", now=NOW)
    span = next(s for s in tracing.finished_spans() if s.name == "evaluator correctness")
    a = span.attributes or {}
    assert a["gen_ai.evaluation.score.label"] == "COULD_NOT_EVALUATE" and a["gen_ai.evaluation.test_pass"] is False
    assert a["hr.could_not_evaluate"] == 1


# ---- setup, export failures and Datadog


@pytest.mark.parametrize(
    ("value", "enabled"), [("true", True), ("1", True), ("TRUE", True), ("false", False), ("", False), (None, False)]
)
def test_the_datadog_bridge_is_detected(value: str | None, enabled: bool) -> None:
    env = {} if value is None else {"DD_TRACE_OTEL_ENABLED": value}
    assert datadog_otel_enabled(env) is enabled


class Broken(SpanExporter):
    def export(self, spans: Any) -> SpanExportResult:
        raise ConnectionError("a message that could hold content")

    def shutdown(self) -> None:
        return None


def test_an_export_failure_is_counted_and_never_raises() -> None:
    settings = LangfuseSettings(
        host="http://127.0.0.1:9", public_key_env="P", secret_key_env="S", public_key="pk", secret_key="sk"
    )
    tracing = Tracing.to_langfuse(settings, exporter=Broken())
    trajectory, case, _ = scenario("all_covered", run_id="run-1")
    trace_conversation(tracing, trajectory, case)
    assert tracing.flush() in (True, False)
    assert tracing.failures > 0
    assert tracing.shutdown() is False  # told, not raised
    assert tracing.shutdown() is True  # a second call has nothing left to do


def test_the_langfuse_exporter_points_at_the_otlp_route_with_the_basic_key_and_never_prints_the_keys() -> None:
    settings = LangfuseSettings(
        host="http://localhost:3000/", public_key_env="P", secret_key_env="S", public_key="pk-x", secret_key="sk-y"
    )
    tracing = Tracing.to_langfuse(settings)
    inner: Any = tracing.exporter._inner
    assert inner._endpoint == "http://localhost:3000/api/public/otel/v1/traces"
    import base64

    assert inner._client._headers["authorization"] == "Basic " + base64.b64encode(b"pk-x:sk-y").decode()
    assert inner._client._headers["x-langfuse-ingestion-version"] == "4"
    assert "sk-y" not in repr(tracing) and "pk-x" not in repr(tracing)
    tracing.provider.shutdown()


def test_every_span_of_both_traces_carries_the_session_so_that_langfuse_can_filter_by_it(server: FakeLiteLLM) -> None:
    trajectory, result = judged_result(server)
    tracing = Tracing.in_memory()
    _, case, _ = scenario("all_covered", run_id="run-1")
    case_trace = trace_conversation(tracing, trajectory, case)
    trace_judging(tracing, result, trajectory, judge_run_id="j1", link=case_trace, now=NOW)
    spans = tracing.finished_spans()
    assert len(spans) > 10 and {(s.attributes or {})["langfuse.session.id"] for s in spans} == {
        trajectory.conversation_id
    }


# ---- in a judging run


def run_with(tracing: Tracing | None, tmp_path: Any, **kw: Any) -> tuple[Any, Any]:
    from test_judge_protocol import build, make_profile, run

    store = build(tmp_path)
    manifest = run(store, make_profile(), judges_friendly(), tracing=tracing, **kw)
    return store, manifest


def judges_friendly() -> Any:
    from test_judge_experiment import friendly_model

    return friendly_model()


def test_a_judging_run_sends_both_traces_of_every_judged_case(tmp_path: Any) -> None:
    tracing = Tracing.in_memory()
    _, manifest = run_with(tracing, tmp_path)
    spans = tracing.finished_spans()
    assert manifest.counts["traced_cases"] == 3 and manifest.counts["trace_export_failures"] == 0
    assert len(by_name(spans)["execute_case"]) == 3 and len(by_name(spans)["judge_case"]) == 3
    judge_roots = by_name(spans)["judge_case"]
    case_traces = {s.context.trace_id for s in by_name(spans)["execute_case"]}
    assert {link.context.trace_id for root in judge_roots for link in root.links} == case_traces
    sessions_of = {
        s.context.trace_id: (s.attributes or {})["langfuse.session.id"] for s in by_name(spans)["execute_case"]
    }
    for root in judge_roots:  # the judge trace is in the session of the conversation it judges
        assert (root.attributes or {})["langfuse.session.id"] == sessions_of[root.links[0].context.trace_id]
    assert manifest.warnings == []


def test_a_run_without_tracing_sends_nothing_and_counts_nothing(tmp_path: Any) -> None:
    _, manifest = run_with(None, tmp_path)
    assert "traced_cases" not in manifest.counts


def test_langfuse_down_costs_a_warning_with_a_count_and_not_the_run(tmp_path: Any) -> None:
    settings = LangfuseSettings(
        host="http://127.0.0.1:9", public_key_env="P", secret_key_env="S", public_key="pk", secret_key="sk"
    )
    tracing = Tracing.to_langfuse(settings, exporter=Broken())
    store, manifest = run_with(tracing, tmp_path)
    assert (
        manifest.gate.status == "pass" and manifest.state == "finished"
    )  # the verdicts are in S3, whatever Langfuse does
    assert manifest.counts["trace_export_failures"] > 0
    assert any(
        w.startswith("traces: ") and "could not be exported to Langfuse; S3 has everything" in w
        for w in manifest.warnings
    )
    assert len(store.list_case_result_ids("j1", "run-1")) == 3


def test_the_problems_of_the_caller_refuse_the_run_before_any_judge_call(tmp_path: Any) -> None:
    from test_judge_protocol import build, make_profile, run

    from agentic_eval_pylib.testing.fake_judge_model import ScriptedJudgeModel

    store = build(tmp_path)
    model = ScriptedJudgeModel()
    manifest = run(store, make_profile(), model, preflight_problems=["tracing: DD_TRACE_OTEL_ENABLED is on"])
    assert manifest.stop_reason == "preflight_refused" and manifest.warnings == [
        "refused: tracing: DD_TRACE_OTEL_ENABLED is on"
    ]
    assert model.calls == []
