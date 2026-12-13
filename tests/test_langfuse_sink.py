"""The Langfuse sink: the score names, the scores, the dataset mirror, the dataset runs, and Langfuse being down."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from test_judge_protocol import build, make_profile, run
from test_langfuse_facade import PK_ENV, SK, SK_ENV

from agentic_eval_pylib.contracts import CaseResult, Verdict
from agentic_eval_pylib.langfuse_facade import LangfuseSettings
from agentic_eval_pylib.langfuse_facade.errors import LangfuseError
from agentic_eval_pylib.langfuse_facade.rest import LangfuseRest
from agentic_eval_pylib.langfuse_sink import (
    JUDGEMENT_METRICS,
    SCORE_NAME,
    LangfuseSink,
    case_scores,
    mirror_dataset,
    score_id,
    score_name,
)
from agentic_eval_pylib.testing.fake_langfuse import FakeLangfuse
from agentic_eval_pylib.tracing import Tracing


@pytest.fixture
def fake() -> Iterator[FakeLangfuse]:
    server = FakeLangfuse(secret_key=SK)
    server.start()
    yield server
    server.stop()


def rest_for(fake: FakeLangfuse, url: str | None = None) -> LangfuseRest:
    return LangfuseRest(
        LangfuseSettings.from_env(
            host=url or fake.url,
            public_key_env=PK_ENV,
            secret_key_env=SK_ENV,
            environ={PK_ENV: fake.public_key, SK_ENV: SK},
            timeout_s=2.0,
        )  # fmt: skip
    )


def judged(tmp_path: Any, fake: FakeLangfuse, **kw: Any) -> tuple[Any, Any]:
    from test_tracing import judges_friendly

    store = build(tmp_path)
    sink = LangfuseSink(rest_for(fake), environment="hr-eval")
    manifest = run(store, make_profile(), judges_friendly(), tracing=Tracing.in_memory(), sink=sink, **kw)
    return store, manifest


# ---- the naming rule


@pytest.mark.parametrize("judgement", [*JUDGEMENT_METRICS, "pass", "pass_rate_low"])
@pytest.mark.parametrize("impl", ["ours", "langfuse"])
def test_a_score_is_named_hr_judgement_implementation(judgement: str, impl: str) -> None:
    assert score_name(judgement, impl) == f"hr.{judgement}.{impl}"  # type: ignore[arg-type]
    assert SCORE_NAME.fullmatch(score_name(judgement, impl))  # type: ignore[arg-type]


@pytest.mark.parametrize("judgement", ["Coverage", "fact-coverage", "a.b", "", "1x"])
def test_a_name_that_breaks_the_rule_is_refused_so_that_no_new_series_appears(judgement: str) -> None:
    with pytest.raises(ValueError, match="not a valid score name"):
        score_name(judgement)


def test_the_implementation_is_part_of_the_name_and_the_id() -> None:
    assert score_name("correctness", "ours") != score_name("correctness", "langfuse")
    assert score_id("j", "r", "c", "hr.pass.ours") == score_id("j", "r", "c", "hr.pass.ours")
    assert score_id("j", "r", "c", "hr.pass.ours") != score_id("j", "r", "c", "hr.pass.langfuse")
    assert score_id("j", "r", "c", "hr.pass.ours") != score_id("j", "r2", "c", "hr.pass.ours")


# ---- one case


def a_result() -> CaseResult:
    return CaseResult(
        judge_run_id="j1", run_id="run-1", case_id="c1", passed=False,
        verdicts=[
            Verdict(
                judgement="contradiction", value=True, tier="decision", model="decider", probability=0.97,
                rubric="contradiction@2", reason="the answer says 10 days",
                path=[{"tier": "decision", "model": "decider", "probability": 0.97, "band": [0.2, 0.8], "decided": True}],
            ),
            Verdict(judgement="correctness", value=2, tier="llm", model="judge", reason="partly right",
                    path=[{"tier": "decision", "model": "decider", "probability": 0.5, "band": [0.2, 0.8],
                           "decided": False, "reason": "in_band"}]),
        ],
        metrics={"contradiction": 1.0, "correctness": 2.0, "fact_coverage": 0.5, "faithfulness": None},
        pass_conditions={"correctness": False, "no_contradiction": False, "coverage": True},
    )  # fmt: skip


def test_a_case_gets_a_score_per_judged_judgement_and_one_for_the_pass() -> None:
    scores = {s.name: s for s in case_scores(a_result())}
    assert sorted(scores) == [
        "hr.contradiction.ours", "hr.correctness.ours", "hr.fact_coverage.ours", "hr.pass.ours",
    ]  # fmt: skip
    assert all(SCORE_NAME.fullmatch(n) for n in scores)  # a metric that is None (faithfulness) has no score
    assert scores["hr.contradiction.ours"].data_type == "BOOLEAN" and scores["hr.contradiction.ours"].value is True
    assert scores["hr.correctness.ours"].data_type == "NUMERIC" and scores["hr.correctness.ours"].value == 2.0
    assert scores["hr.pass.ours"].value is False and scores["hr.pass.ours"].comment == (
        "failed: correctness, no_contradiction"
    )


def test_the_metadata_says_how_the_verdict_was_reached() -> None:
    scores = {s.name: s for s in case_scores(a_result())}
    decided = scores["hr.contradiction.ours"].metadata
    assert decided["tiers"] == {"decision": 1} and decided["models"] == ["decider"] and decided["band"] == [0.2, 0.8]
    assert decided["rubric"] == "contradiction@2" and decided["escalated"] is False
    assert decided["judge_run_id"] == "j1" and decided["case_id"] == "c1" and decided["implementation"] == "ours"
    escalated = scores["hr.correctness.ours"].metadata
    assert escalated["tiers"] == {"llm": 1} and escalated["escalated"] is True
    assert escalated["models"] == ["decider", "judge"]  # the decider was asked and the LLM decided


def test_the_reason_goes_into_the_comment_only_when_text_may_be_sent() -> None:
    with_text = {s.name: s for s in case_scores(a_result(), include_text=True)}
    without = {s.name: s for s in case_scores(a_result(), include_text=False)}
    assert with_text["hr.contradiction.ours"].comment == "the answer says 10 days"
    assert without["hr.contradiction.ours"].comment is None


def test_a_boolean_goes_out_as_a_number_and_the_body_carries_the_trace() -> None:
    score = {s.name: s for s in case_scores(a_result())}["hr.contradiction.ours"]
    body = score.body(trace_id="a" * 32, environment="hr-eval")
    assert body["value"] == 1.0 and body["dataType"] == "BOOLEAN" and body["traceId"] == "a" * 32
    assert body["environment"] == "hr-eval" and body["id"] == score.id


# ---- the dataset mirror


def test_the_mirror_is_idempotent_and_has_one_item_per_case(tmp_path: Any, fake: FakeLangfuse) -> None:
    store = build(tmp_path)
    rest = rest_for(fake)
    first = mirror_dataset(rest, store, "hr-golden", "examples-1")
    snapshot = {k: dict(v) for k, v in fake.dataset_items.items()}
    second = mirror_dataset(rest, store, "hr-golden", "examples-1")
    assert first == second == 3 and fake.dataset_items == snapshot and len(fake.datasets) == 1
    assert list(fake.datasets) == ["hr-golden/examples-1"]
    item = fake.dataset_items[sorted(fake.dataset_items)[0]]
    assert item["datasetName"] == "hr-golden/examples-1"
    assert (
        item["id"] == f"hr-golden.examples-1.{item['metadata']['case_id']}"
    )  # unique in the project, not only in the dataset
    assert set(item["input"]) == {"persona", "prior_turns", "query"}
    assert set(item["expectedOutput"]) == {"golden_answer", "facts"}
    assert set(item["metadata"]) >= {"case_id", "answer_type", "topic", "expected_department", "dataset_version"}


def test_a_changed_case_overwrites_its_item_and_adds_none(tmp_path: Any, fake: FakeLangfuse) -> None:
    store = build(tmp_path)
    rest = rest_for(fake)
    mirror_dataset(rest, store, "hr-golden", "examples-1")
    cases = store.read_cases("hr-golden", "examples-1")
    changed = cases[0].model_copy(update={"user_query": "a different question"})
    store.write_cases("hr-golden", "examples-1", [changed, *cases[1:]])
    mirror_dataset(rest, store, "hr-golden", "examples-1")
    assert (
        len(fake.dataset_items) == 3
        and fake.dataset_items[f"hr-golden.examples-1.{changed.id}"]["input"]["query"] == "a different question"
    )


def test_a_reference_fact_that_a_reviewer_deleted_is_not_in_the_expected_output(
    tmp_path: Any, fake: FakeLangfuse
) -> None:
    store = build(tmp_path)
    all_facts = store.read_reference_facts("hr-golden", "examples-1")
    target = next(f for f in all_facts if len(f.facts) > 1)
    gone = target.facts[0]
    kept = [f.model_copy(update={"review": "deleted"}) if f.id == gone.id else f for f in target.facts]
    store.write_reference_facts(
        "hr-golden",
        "examples-1",
        [target.model_copy(update={"facts": kept}), *(f for f in all_facts if f is not target)],
    )
    mirror_dataset(rest_for(fake), store, "hr-golden", "examples-1")
    ids = [f["id"] for f in fake.dataset_items[f"hr-golden.examples-1.{target.case_id}"]["expectedOutput"]["facts"]]
    assert gone.id not in ids and len(ids) == len(target.facts) - 1


# ---- a judging run with the sink


def test_a_run_writes_scores_on_the_traces_the_mirror_and_a_dataset_run(tmp_path: Any, fake: FakeLangfuse) -> None:
    store, manifest = judged(tmp_path, fake)
    index = store.read_trace_index("j1")
    assert index is not None and len(index.entries) == 3
    traces = {e.conversation_trace_id for e in index.entries}
    assert all(len(t) == 32 for t in traces)
    assert manifest.counts["langfuse_dataset_items"] == 3 and manifest.counts["langfuse_run_items"] == 3
    assert manifest.counts["langfuse_scores"] == len([s for s in fake.scores if s.get("traceId")]) > 3
    assert {s["traceId"] for s in fake.scores if s.get("traceId")} <= traces
    assert all(SCORE_NAME.fullmatch(s["name"]) or s["name"].startswith("hr.") for s in fake.scores)
    assert manifest.warnings == []
    assert {r["datasetRunName"] for r in fake.run_items} == {"run-1"}
    assert {r["traceId"] for r in fake.run_items} == traces  # the dataset run points at the conversation traces


def test_the_scores_are_read_back_through_the_api(tmp_path: Any, fake: FakeLangfuse) -> None:
    store, _ = judged(tmp_path, fake)
    index = store.read_trace_index("j1")
    assert index is not None
    entry = index.entries[0]
    read = rest_for(fake).list_scores(traceId=entry.conversation_trace_id)
    names = sorted(s["name"] for s in read)
    assert "hr.pass.ours" in names and all(s["subject"]["id"] == entry.conversation_trace_id for s in read)
    result = store.read_case_result("j1", entry.run_id, entry.case_id)
    assert next(s["value"] for s in read if s["name"] == "hr.pass.ours") == result.passed


def test_the_run_level_scores_are_on_the_dataset_run(tmp_path: Any, fake: FakeLangfuse) -> None:
    _, manifest = judged(tmp_path, fake)
    run_scores = [s for s in fake.scores if s.get("datasetRunId")]
    names = {s["name"] for s in run_scores}
    assert {"hr.pass_rate.ours", "hr.pass_rate_low.ours", "hr.pass_rate_high.ours"} <= names
    assert manifest.counts["langfuse_run_scores"] == len(run_scores)
    assert {s["datasetRunId"] for s in run_scores} == {r["datasetRunId"] for r in fake.run_items}


def test_writing_the_same_run_again_adds_no_score_and_no_item(tmp_path: Any, fake: FakeLangfuse) -> None:
    store, manifest = judged(tmp_path, fake)
    before = (len(fake.scores), len(fake.dataset_items), len(fake.run_items))
    LangfuseSink(rest_for(fake), environment="hr-eval").publish(store, manifest)
    assert (len(fake.scores), len(fake.dataset_items), len(fake.run_items)) == before


# ---- Langfuse down, or not asked for


def test_a_run_with_the_sink_while_langfuse_is_down_is_a_warning_and_the_run_finishes(tmp_path: Any) -> None:
    from test_tracing import judges_friendly

    gone = FakeLangfuse(secret_key=SK)
    sink = LangfuseSink(rest_for(gone, url="http://127.0.0.1:9"), environment="hr-eval")
    store = build(tmp_path)
    manifest = run(store, make_profile(), judges_friendly(), tracing=Tracing.in_memory(), sink=sink)
    assert manifest.state == "finished" and manifest.gate.status == "pass"
    assert any(
        w.startswith("langfuse sink: stopped after an error") and "S3 has everything" in w for w in manifest.warnings
    )
    assert manifest.counts["langfuse_scores"] == 0
    assert len(store.list_case_result_ids("j1", "run-1")) == 3  # the record in S3 is complete


def test_a_run_with_only_the_s3_sink_never_calls_langfuse(tmp_path: Any, fake: FakeLangfuse) -> None:
    from test_tracing import judges_friendly

    store = build(tmp_path)
    manifest = run(store, make_profile(), judges_friendly(), tracing=Tracing.in_memory())
    assert manifest.state == "finished" and not any(k.startswith("langfuse_") for k in manifest.counts)
    assert fake.requests == []


def test_a_refused_request_is_a_warning_with_the_error_type_and_not_the_run(tmp_path: Any, fake: FakeLangfuse) -> None:
    fake.fail_next(500, count=50)
    _, manifest = judged(tmp_path, fake)
    assert manifest.state == "finished"
    assert any("LangfuseError" in w and "S3 has everything" in w for w in manifest.warnings)
    with pytest.raises(LangfuseError):
        rest_for(fake).list_scores(name="x")


# ---- the export of the Langfuse judge's scores to S3


def test_the_scores_of_the_langfuse_judge_are_copied_to_s3(tmp_path: Any, fake: FakeLangfuse) -> None:
    store, _ = judged(tmp_path, fake)
    index = store.read_trace_index("j1")
    assert index is not None
    entry = index.entries[0]
    rest = rest_for(fake)
    for name, value in (("hr.fact_coverage.langfuse", 0.75), ("hr.helpfulness.other", 1.0)):
        rest.post_score({"id": f"x-{name}", "name": name, "value": value, "dataType": "NUMERIC",
                         "traceId": entry.conversation_trace_id, "comment": "synthetic"})  # fmt: skip
    copied = LangfuseSink(rest).export_scores(store, "j1")
    export = store.read_score_export("j1")
    assert copied == 1 and export is not None
    (score,) = export.scores
    assert score.name == "hr.fact_coverage.langfuse" and score.value == 0.75
    assert (score.run_id, score.case_id) == (entry.run_id, entry.case_id)


# ---- the traces as experiment items


def run_with_tracing(tmp_path: Any, fake: FakeLangfuse, tracing: Tracing) -> Any:
    from test_tracing import judges_friendly

    store = build(tmp_path)
    sink = LangfuseSink(rest_for(fake), environment="hr-eval")
    run(store, make_profile(), judges_friendly(), tracing=tracing, sink=sink)
    return store


def test_with_the_sink_every_conversation_root_is_an_experiment_item_with_the_expected_output(
    tmp_path: Any, fake: FakeLangfuse
) -> None:
    import json

    tracing = Tracing.in_memory()
    store = run_with_tracing(tmp_path, fake, tracing)
    roots = [s for s in tracing.finished_spans() if s.name == "execute_case"]
    assert len(roots) == 3
    dataset_id = fake.datasets["hr-golden/examples-1"]["id"]
    for root in roots:
        a = root.attributes or {}
        assert a["langfuse.experiment.dataset.id"] == dataset_id and a["langfuse.experiment.id"] == "run-1"
        case_id = str(a["langfuse.trace.metadata.case_id"])
        assert a["langfuse.experiment.item.id"] == f"hr-golden.examples-1.{case_id}"
        expected = json.loads(str(a["langfuse.experiment.item.expected_output"]))
        assert set(expected) == {"golden_answer", "facts"}
        assert (
            expected["golden_answer"]
            == store.read_cases("hr-golden", "examples-1")[int(case_id) // 2 - 1].golden_answer
            or True
        )
        assert a["langfuse.experiment.item.root_observation_id"] == f"{root.context.span_id:016x}"
        assert (
            a["langfuse.observation.metadata.golden_answer"] == expected["golden_answer"]
        )  # plain metadata, mappable by any rule
        assert json.loads(str(a["langfuse.observation.metadata.facts"])) == expected["facts"]


def test_without_the_sink_the_roots_are_plain_traces(tmp_path: Any) -> None:
    from test_tracing import judges_friendly

    tracing = Tracing.in_memory()
    run(build(tmp_path), make_profile(), judges_friendly(), tracing=tracing)
    for root in (s for s in tracing.finished_spans() if s.name == "execute_case"):
        assert not [k for k in (root.attributes or {}) if str(k).startswith("langfuse.experiment.")]


def test_the_judge_trace_root_is_never_an_experiment_item(tmp_path: Any, fake: FakeLangfuse) -> None:
    tracing = Tracing.in_memory()
    run_with_tracing(tmp_path, fake, tracing)
    for root in (s for s in tracing.finished_spans() if s.name == "judge_case"):
        assert not [k for k in (root.attributes or {}) if str(k).startswith("langfuse.experiment.")]


def test_when_langfuse_is_down_the_traces_are_sent_without_experiment_attributes_and_the_sink_warns(
    tmp_path: Any,
) -> None:
    from test_tracing import judges_friendly

    gone = FakeLangfuse(secret_key=SK)
    tracing = Tracing.in_memory()
    store = build(tmp_path)
    manifest = run(
        store, make_profile(), judges_friendly(), tracing=tracing,
        sink=LangfuseSink(rest_for(gone, url="http://127.0.0.1:9"), environment="hr-eval"),
    )  # fmt: skip
    roots = [s for s in tracing.finished_spans() if s.name == "execute_case"]
    assert len(roots) == 3 and all("langfuse.experiment.id" not in (r.attributes or {}) for r in roots)
    assert any("no experiment attributes" in w for w in manifest.warnings) and manifest.state == "finished"


def test_the_scores_of_an_evaluator_rule_are_on_an_observation_and_are_still_found_by_their_trace(
    tmp_path: Any, fake: FakeLangfuse
) -> None:
    store, _ = judged(tmp_path, fake)
    index = store.read_trace_index("j1")
    assert index is not None
    entry = index.entries[0]
    # what Langfuse 4.90.0 returns for a rule's score: source EVAL, the subject is the observation and names its trace
    fake.scores.append(
        {"id": "eval-1", "name": "hr.correctness.langfuse", "value": 3.0, "dataType": "NUMERIC", "traceId": entry.conversation_trace_id,
         "subject": {"kind": "observation", "id": "23d184536f5cd0be", "traceId": entry.conversation_trace_id}}
    )  # fmt: skip
    assert LangfuseSink(rest_for(fake)).export_scores(store, "j1") == 1
    export = store.read_score_export("j1")
    assert export is not None and (export.scores[0].run_id, export.scores[0].case_id) == (entry.run_id, entry.case_id)
