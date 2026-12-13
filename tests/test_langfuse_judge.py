"""The Langfuse judge: the evaluator requests, their setup and check, the judging view, and the comparison with ours."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import pytest
from langfuse.api.evaluation_rules.types.create_evaluation_rule_request import CreateEvaluationRuleRequest
from langfuse.api.evaluators.types.create_llm_as_judge_evaluator_request import CreateLlmAsJudgeEvaluatorRequest
from test_langfuse_facade import SK
from test_langfuse_sink import judged, rest_for
from test_tracing import traced

from agentic_eval_pylib.contracts import ExportedScore, ScoreExport
from agentic_eval_pylib.langfuse_judge import (
    EVALUATORS,
    bodies,
    check_evaluators,
    compare_judges,
    decision_body,
    llm_body,
    managed_note,
    rule_body,
    setup_evaluators,
)
from agentic_eval_pylib.langfuse_sink.scores import SCORE_NAME
from agentic_eval_pylib.prompts.catalog import CATALOG
from agentic_eval_pylib.prompts.resolve import PromptSet, packaged_set
from agentic_eval_pylib.testing.fake_langfuse import FakeLangfuse
from agentic_eval_pylib.tracing import attributes as attr


def snake(value: Any) -> Any:
    """The SDK's models use python names; the wire uses camelCase. Convert the keys to validate a wire body."""

    if isinstance(value, dict):
        return {re.sub(r"(?<!^)(?=[A-Z])", "_", k).lower(): snake(v) for k, v in value.items()}
    if isinstance(value, list):
        return [snake(v) for v in value]
    return value


@pytest.fixture
def fake() -> Iterator[FakeLangfuse]:
    server = FakeLangfuse(secret_key=SK)
    server.start()
    yield server
    server.stop()


def used() -> PromptSet:
    return packaged_set([d.prompt for d in EVALUATORS.values()])


# ---- the requests


@pytest.mark.parametrize("judgement", sorted(EVALUATORS))
def test_an_llm_evaluator_request_is_accepted_by_the_sdks_model_and_named_after_its_score(judgement: str) -> None:
    definition = EVALUATORS[judgement]
    body = llm_body(definition, used().items[definition.prompt])
    CreateLlmAsJudgeEvaluatorRequest.model_validate(snake(body))  # the shape that Langfuse 4.90.0 accepted
    assert body["name"] == f"hr.{judgement}.langfuse" and SCORE_NAME.fullmatch(body["name"])
    assert body["prompt"][0] == {"role": "system", "content": CATALOG[definition.prompt].packaged()}
    assert "modelConfig" not in body  # the project's default evaluation model


def test_every_variable_of_the_prompt_has_a_mapping_and_the_mapping_names_a_variable_of_the_prompt() -> None:
    for definition in EVALUATORS.values():
        body = llm_body(definition, used().items[definition.prompt])
        text = "\n".join(m["content"] for m in body["prompt"])
        in_prompt = {v for v in ("input", "output", "expected_output", "context") if "{{" + v + "}}" in text}
        assert in_prompt == {m["variable"] for m in body["variableMapping"]} == set(definition.variables)


def test_a_model_and_a_provider_make_a_model_config() -> None:
    definition = EVALUATORS["correctness"]
    body = llm_body(definition, used().items[definition.prompt], provider="openai", model="claude-sonnet-4.5")
    assert body["modelConfig"] == {"provider": "openai", "model": "claude-sonnet-4.5"}


def test_the_output_definition_says_the_scale() -> None:
    correctness = llm_body(EVALUATORS["correctness"], used().items["hr.judge.correctness"])["outputDefinition"]
    contradiction = llm_body(EVALUATORS["contradiction"], used().items["hr.judge.contradiction"])["outputDefinition"]
    assert (correctness["dataType"], correctness["minValue"], correctness["maxValue"]) == ("NUMERIC", 1, 5)
    assert contradiction["dataType"] == "BOOLEAN" and "minValue" not in contradiction


def test_the_description_records_the_managed_prompt_and_its_hash() -> None:
    definition = EVALUATORS["contradiction"]
    item = used().items[definition.prompt]
    body = llm_body(definition, item)
    assert body["description"] == managed_note(item)
    assert "hr.judge.contradiction" in body["description"] and item.ref.sha256 in body["description"]


def test_a_decision_model_evaluator_has_a_boolean_question_with_an_id_and_a_score_name() -> None:
    definition = EVALUATORS["contradiction"]
    body = decision_body(definition, used().items[definition.prompt])
    (question,) = body["questions"]
    assert body["type"] == "decision_model" and body["modelConfig"]["model"] == "strands-decider-e4b"
    assert question["type"] == "boolean" and question["id"] == "contradiction"
    assert question["scoreName"] == "hr.contradiction.langfuse" and "{{output}}" in question["instructions"]
    assert body["variableMapping"] and body["name"].endswith(".decision")
    with pytest.raises(ValueError, match="no decision-model question"):
        decision_body(EVALUATORS["correctness"], used().items["hr.judge.correctness"])


def test_a_rule_for_the_experiment_items_of_a_dataset_is_disabled_until_told_otherwise() -> None:
    body = rule_body("hr golden", ["ev-1", "ev-2"], dataset_ids=["ds-1"], sampling=0.5)
    CreateEvaluationRuleRequest.model_validate(snake(body))
    assert body["enabled"] is False and body["sampling"] == 0.5
    assert {f["column"] for f in body["filter"]} == {"isExperimentItemRootSpan", "datasetId"}
    live = rule_body("monitor", ["ev-1"])
    assert [f["column"] for f in live["filter"]] == ["isRootObservation", "name"]  # not the judge trace's root


# ---- setup and check


def test_setup_without_apply_changes_nothing_and_with_apply_creates_every_evaluator_once(fake: FakeLangfuse) -> None:
    rest = rest_for(fake)
    requests = bodies(used(), decision=True)
    assert len(requests) == 5  # four llm evaluators and the decision-model one of the contradiction
    dry = setup_evaluators(rest, requests)
    assert {r.action for r in dry} == {"would_create"} and fake.evaluators == []
    done = setup_evaluators(rest, requests, apply=True)
    assert {r.action for r in done} == {"created"} and len(fake.evaluators) == 5
    again = setup_evaluators(rest, requests, apply=True)
    assert {r.action for r in again} == {"unchanged"} and len(fake.evaluators) == 5


def test_an_edit_of_the_managed_prompt_updates_the_evaluator_and_does_not_add_one(fake: FakeLangfuse) -> None:
    rest = rest_for(fake)
    setup_evaluators(rest, bodies(used()), apply=True)
    edited = used()
    item = edited.items["hr.judge.correctness"]
    edited.items["hr.judge.correctness"] = type(item)("A reworded correctness prompt.", item.ref.model_copy(
        update={"sha256": "0123456789abcdef", "version": 2}))  # fmt: skip
    results = {r.name: r.action for r in setup_evaluators(rest, bodies(edited), apply=True)}
    assert results["hr.correctness.langfuse"] == "updated" and results["hr.contradiction.langfuse"] == "unchanged"
    assert len(fake.evaluators) == 4
    patched = next(e for e in fake.evaluators if e["name"] == "hr.correctness.langfuse")
    assert patched["version"] == 2 and "version 2" in patched["description"]


def test_the_check_says_current_stale_or_missing(fake: FakeLangfuse) -> None:
    rest = rest_for(fake)
    assert {c.state for c in check_evaluators(rest, used())} == {"missing"}
    setup_evaluators(rest, bodies(used()), apply=True)
    assert {c.state for c in check_evaluators(rest, used())} == {"current"}
    edited = used()
    item = edited.items["hr.judge.coverage"]
    edited.items["hr.judge.coverage"] = type(item)(
        "changed", item.ref.model_copy(update={"sha256": "ffffffffffffffff"})
    )
    states = {c.name: c.state for c in check_evaluators(rest, edited)}
    assert states["hr.fact_coverage.langfuse"] == "stale" and list(states.values()).count("current") == 3


# ---- the judging view


def test_the_root_observation_carries_what_an_evaluator_reads_when_content_may_be_sent() -> None:
    _, spans, _ = traced("all_covered", content=True)
    root = next(s for s in spans if s.name == "execute_case")
    a = root.attributes or {}
    assert a[attr.OBSERVATION_INPUT] and a[attr.OBSERVATION_OUTPUT]
    assert a[f"{attr.OBSERVATION_METADATA}outcome"] in ("answer", "contact", "clarification", "refusal", "error", "")
    assert isinstance(json.loads(str(a[f"{attr.OBSERVATION_METADATA}context"])), list)
    assert f"{attr.OBSERVATION_METADATA}app_version" in a


def test_without_content_the_root_has_no_judging_view() -> None:
    _, spans, _ = traced("all_covered", content=False)
    a = next(s for s in spans if s.name == "execute_case").attributes or {}
    assert not [k for k in a if str(k).startswith(attr.OBSERVATION_METADATA)] and attr.OBSERVATION_INPUT not in a


# ---- the comparison with ours


def exported(store: Any, entries: list[tuple[str, str, float | bool]]) -> None:
    store.write_score_export(
        ScoreExport(
            judge_run_id="j1",
            scores=[
                ExportedScore(trace_id="a" * 32, run_id="run-1", case_id=case, name=name, value=value)
                for name, case, value in entries  # type: ignore[misc]
            ],
        )
    )


def test_the_comparison_pairs_the_scores_by_case_and_measures_agreement(tmp_path: Any, fake: FakeLangfuse) -> None:
    store, _ = judged(tmp_path, fake)
    cases = sorted(store.list_case_result_ids("j1", "run-1"))
    ours = {c: store.read_case_result("j1", "run-1", c).metrics for c in cases}
    entries: list[tuple[str, str, float | bool]] = []
    for case in cases:
        if ours[case]["contradiction"] is not None:
            entries.append(("hr.contradiction.langfuse", case, bool(ours[case]["contradiction"])))  # agrees
        entries.append(("hr.correctness.langfuse", case, float(ours[case]["correctness"] or 0) - 2))  # off by 2
    exported(store, entries)
    comparison = compare_judges(store, "j1")
    by = {j.judgement: j for j in comparison.judgements}
    applicable = [c for c in cases if ours[c]["contradiction"] is not None]
    assert by["contradiction"].agreement == 1.0 and by["contradiction"].pairs == len(applicable)
    assert by["correctness"].agreement == 0.0 and by["correctness"].mean_difference == -2.0
    assert by["correctness"].largest_difference == 2.0
    graded = [c for c in cases if ours[c]["correctness"] is not None]
    assert sorted(c for _, c in by["correctness"].disagreements) == graded
    assert comparison.unmatched_scores == len(cases) - len(graded)  # a score for a case that we did not grade


def test_a_score_of_a_case_that_we_did_not_judge_or_of_another_name_is_unmatched_not_an_error(
    tmp_path: Any, fake: FakeLangfuse
) -> None:
    store, _ = judged(tmp_path, fake)
    case = sorted(store.list_case_result_ids("j1", "run-1"))[0]
    exported(store, [("hr.correctness.langfuse", "no-such-case", 3.0), ("hr.helpfulness.langfuse", case, 1.0)])
    comparison = compare_judges(store, "j1")
    assert comparison.judgements == [] and comparison.unmatched_scores == 2


def test_without_an_export_the_comparison_is_empty(tmp_path: Any, fake: FakeLangfuse) -> None:
    store, _ = judged(tmp_path, fake)
    comparison = compare_judges(store, "j1")
    assert comparison.judgements == [] and comparison.unmatched_scores == 0
