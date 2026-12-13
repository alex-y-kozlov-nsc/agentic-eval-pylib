"""The decision tier in a judging run: the preflight rules, the builder, the canary, and a whole run with paths in the store."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from test_decision import BAND, BIG, E4B
from test_judge_protocol import NAME, RUN, VERSION, build, make_profile, metered, profile_dict

from agentic_eval_pylib.contracts import CalibrationTargets, Verdict
from agentic_eval_pylib.decision import (
    CascadeJudges,
    DeciderNotReady,
    build_judges,
    decider_canary,
    decision_configs,
    departments_of,
)
from agentic_eval_pylib.judge import LlmJudges, expected_checkpoints, judge_runs
from agentic_eval_pylib.judge.preflight import check_calibration, check_decision_steps, scarce_models
from agentic_eval_pylib.llm import GatewayAuthError, GatewaySettings, SystemOneDecisionModel
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing import FakeLiteLLM
from agentic_eval_pylib.testing.calibration import passing_record, put_passing_records

LLM = {"model": "judge-model", "prompt": "judge@1"}


def decision_step(model: str = E4B, form: str = "noul", **kw: Any) -> dict[str, Any]:
    return {"model": model, "form": form, "calibration": "cal-1", "band": list(BAND), **kw}


def profile_with(**steps: Any) -> Any:
    judgements = profile_dict()["judgements"]
    for name, step in steps.items():
        judgements = {**judgements, name: {**judgements[name], "decision": step}}
    return make_profile(judgements=judgements)


# ---- the preflight rules of the decision tier


def test_a_decision_step_with_the_right_form_and_band_passes_the_profile_checks() -> None:
    profile = profile_with(
        contradiction=decision_step(), contact_routing=decision_step(form="choice", band=[0.0, 0.7]),
        correctness=decision_step(form="scale", levels=5, band=[0.0, 0.6]),
    )  # fmt: skip
    assert check_decision_steps(profile) == []
    assert scarce_models(make_profile(gateway={"base_url": "http://x", "key_env": "K", "limits": {E4B: 1}})) == []


@pytest.mark.parametrize(
    ("judgement", "step", "text"),
    [
        ("contradiction", decision_step(form="choice"), "use noul for this judgement"),
        ("contact_routing", decision_step(form="noul"), "use choice for this judgement"),
        ("correctness", decision_step(form="scale", levels=4, band=[0, 0.6]), "the correctness scale has 5 levels"),
        ("contradiction", decision_step(band=[0.6, 0.9]), "the band of a yes/no question must contain 0.5"),
        ("contradiction", {k: v for k, v in decision_step().items() if k != "band"}, "the band that decides"),
    ],
)
def test_a_decision_step_that_cannot_work_is_named(judgement: str, step: dict[str, Any], text: str) -> None:
    problems = check_decision_steps(profile_with(**{judgement: step}))
    assert any(text in p for p in problems), problems


def test_the_second_opinion_must_be_another_model() -> None:
    judgements = profile_dict()["judgements"] | {
        "contradiction": {"llm": LLM, "decision": decision_step(), "second_opinion": {"model": E4B}}
    }
    problems = check_decision_steps(make_profile(judgements=judgements, audit_sample=0.05))
    assert any("ask a different model" in p for p in problems) and not any("audit_sample" in p for p in problems)


def test_a_decision_step_needs_a_calibration_record_that_matches_it(tmp_path: Path) -> None:
    store = Store(LocalBackend(tmp_path))
    profile = profile_with(contradiction=decision_step())
    assert check_calibration(store, profile, "full") == [
        "judgements.contradiction.decision.calibration: there is no calibration record cal-1 in the store"
    ]
    assert check_calibration(store, profile, "calibration") == []  # a calibration run is how a record is made
    put_passing_records(store, profile)
    assert check_calibration(store, profile, "full") == []
    assert check_calibration(store, make_profile(), "full") == []


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"model": "another-decider"}, "was made for another-decider, the step names decider-e4b"),
        ({"form": "choice"}, "holds for the form choice, the step uses noul"),
        ({"rubric": "contradiction@0"}, "is for rubric contradiction@0, the current one is contradiction@1"),
        ({"band": (0.2, 0.8)}, "chose the band [0.2, 0.8], the step uses [0.1, 0.9]"),
        ({"judgement": "fact_coverage"}, "is for fact_coverage, not contradiction"),
        ({"passed": False, "notes": ["kappa: 0.4 is below 0.6"]}, "did not pass its targets (kappa: 0.4 is below 0.6)"),
        ({"label_source": "llm"}, "is made from the LLM's labels, not people's"),
    ],
)
def test_a_record_that_does_not_match_the_step_is_refused_with_the_reason(
    tmp_path: Path, change: dict[str, Any], text: str
) -> None:
    store = Store(LocalBackend(tmp_path))
    profile = profile_with(contradiction=decision_step())
    store.write_calibration(passing_record(profile, "contradiction", **change))
    problems = check_calibration(store, profile, "full")
    assert len(problems) == 1 and text in problems[0], problems


def test_provisional_labels_are_accepted_only_when_the_profile_allows_them(tmp_path: Path) -> None:
    store = Store(LocalBackend(tmp_path))
    profile = profile_with(contradiction=decision_step())
    store.write_calibration(passing_record(profile, "contradiction", label_source="llm"))
    assert check_calibration(store, profile, "full")
    allowed = profile.model_copy(
        update={"calibration": profile.calibration.model_copy(update={"allow_provisional": True})}
    )
    assert check_calibration(store, allowed, "full") == []


def test_a_profile_with_stricter_targets_than_the_record_met_refuses_it(tmp_path: Path) -> None:
    store = Store(LocalBackend(tmp_path))
    profile = profile_with(contradiction=decision_step())
    store.write_calibration(passing_record(profile, "contradiction"))
    strict = profile.model_copy(
        update={"calibration": profile.calibration.model_copy(update={"targets": CalibrationTargets(kappa_min=0.9)})}
    )
    (problem,) = check_calibration(store, strict, "full")
    assert "does not meet the targets of the profile (kappa: 0.8 is below 0.9)" in problem


def test_the_checkpoints_that_the_records_name_are_listed_by_model(tmp_path: Path) -> None:
    store = Store(LocalBackend(tmp_path))
    profile = profile_with(contradiction=decision_step(), fact_coverage=decision_step(BIG, calibration="cal-2"))
    put_passing_records(store, profile, checkpoint=lambda model: f"checkpoint-of-{model}")
    assert expected_checkpoints(store, profile) == {E4B: {f"checkpoint-of-{E4B}"}, BIG: {f"checkpoint-of-{BIG}"}}
    assert expected_checkpoints(Store(LocalBackend(tmp_path / "empty")), profile) == {}


def test_the_models_of_the_decision_tier_are_scarce_when_the_profile_limits_them() -> None:
    judgements = profile_dict()["judgements"] | {
        "contradiction": {"llm": LLM, "decision": decision_step(), "second_opinion": {"model": BIG}}
    }
    profile = make_profile(
        judgements=judgements,
        gateway={"base_url": "http://x", "key_env": "K", "limits": {E4B: 1, BIG: 1, "judge-model": 4}},
    )
    assert scarce_models(profile) == sorted([BIG, E4B])


# ---- building the judges and the canary


def test_the_builder_gives_cascade_judges_only_when_a_judgement_has_a_decision_step(tmp_path: Path) -> None:
    store = build(tmp_path)
    gateway = GatewaySettings(base_url="http://127.0.0.1:9", key_env="K", key="k")
    plain = build_judges(make_profile(), gateway, store)
    assert type(plain.judges) is LlmJudges and plain.deciders == {}
    profile = profile_with(contradiction=decision_step(), correctness=decision_step(form="choice", levels=5))
    cascade = build_judges(profile, gateway, store)
    assert isinstance(cascade.judges, CascadeJudges) and set(cascade.deciders) == {E4B}
    assert set(decision_configs(profile)) == {"contradiction", "correctness"}
    assert cascade.judges.bundled_judgements == ("contradiction", "correctness")  # contact has no departments here
    assert departments_of(store, profile) == ["SYNTHETIC Department"]


def test_the_canary_waits_for_a_decider_that_is_starting_and_then_passes() -> None:
    server = FakeLiteLLM(key="k", models=(E4B,))
    url = server.start()
    try:
        server.fail_next(503, count=2)  # a decider that is scaled up: not ready for two tries
        decider = SystemOneDecisionModel(GatewaySettings(base_url=url, key_env="K", key="k", max_attempts=1), E4B)
        waited: list[float] = []

        async def sleep(seconds: float) -> None:
            waited.append(seconds)

        asyncio.run(decider_canary(decider, wait_s=600, interval_s=15, sleep=sleep))
        assert waited == [15, 15] and len(server.requests) == 3
    finally:
        server.stop()


def test_the_canary_gives_up_at_its_deadline_and_never_waits_for_a_wrong_answer_or_a_refused_key() -> None:
    server = FakeLiteLLM(key="k", models=(E4B,))
    url = server.start()
    try:
        settings = GatewaySettings(base_url=url, key_env="K", key="k", max_attempts=1)
        decider = SystemOneDecisionModel(settings, E4B)
        clock = iter([0.0, 100.0, 700.0, 900.0])
        server.fail_next(503, count=10)

        async def sleep(_: float) -> None:
            return None

        with pytest.raises(DeciderNotReady, match="did not answer within 600 seconds"):
            asyncio.run(decider_canary(decider, wait_s=600, sleep=sleep, monotonic=lambda: next(clock)))
        server.noul["canary"] = 0.02  # the model says that 2 + 2 is not 4
        with pytest.raises(DeciderNotReady, match="wrong answer"):
            asyncio.run(decider_canary(decider, wait_s=600, sleep=sleep))
        wrong = SystemOneDecisionModel(GatewaySettings(base_url=url, key_env="K", key="wrong", max_attempts=1), E4B)
        with pytest.raises(GatewayAuthError):
            asyncio.run(decider_canary(wrong, wait_s=600, sleep=sleep))
    finally:
        server.stop()


# ---- a judging run on the decision tier


def decision_run(tmp_path: Path, server: FakeLiteLLM, **override: Any) -> tuple[Store, Any, Any]:
    store = build(tmp_path)
    profile = profile_with(
        contradiction=decision_step(calibration="cal-contradiction"),
        fact_coverage=decision_step(calibration="cal-fact_coverage"),
        fact_support=decision_step(calibration="cal-fact_support"),
        correctness=decision_step(form="choice", levels=5, band=[0.0, 0.6], calibration="cal-correctness"),
        contact_routing=decision_step(form="choice", band=[0.0, 0.7], calibration="cal-contact_routing"),
    )
    # fmt: skip
    profile = profile.model_copy(update={"budgets": profile.budgets.model_copy(update=override.pop("budgets", {}))})
    put_passing_records(store, profile)
    gateway = GatewaySettings(
        base_url=server.url,
        key_env="K",
        key="k",
        max_attempts=1,
        retry_base_delay_s=0.0,  # type: ignore[attr-defined]
    )
    llm = metered()
    parts = build_judges(profile, gateway, store)
    parts.judges.model = llm  # type: ignore[assignment]  # a scripted LLM behind the cascade, so the run is offline
    manifest = asyncio.run(
        judge_runs(
            store=store, profile=profile, judge_run_id="d1", run_ids=[RUN], judges=parts.judges, models=[llm],
            decision_models=list(parts.deciders.values()), run_type="smoke", job_id="decision-job", **override,
        )
    )  # fmt: skip
    return store, manifest, llm


@pytest.fixture
def server() -> Any:
    fake = FakeLiteLLM(key="k", models=(E4B, BIG, "judge-model"))
    fake.url = fake.start()  # type: ignore[attr-defined]
    yield fake
    fake.stop()


def test_a_judging_run_on_the_decision_tier_stores_the_tier_and_the_path_of_every_verdict(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    server.noul.update({"contradiction": 0.02})  # sure; the coverage and support questions default to 0.93: sure
    server.choice["correctness"], server.top_p["correctness"] = "5", 0.9
    store, manifest, llm = decision_run(tmp_path, server)
    assert manifest.gate.status == "pass" and manifest.state == "finished" and manifest.warnings == []
    verdicts: list[Verdict] = [
        v for i in store.list_case_result_ids("d1", RUN) for v in store.read_case_result("d1", RUN, i).verdicts
    ]
    decided = [v for v in verdicts if v.tier == "decision"]
    assert decided and all(
        v.path and v.path[-1].tier == "decision" and v.path[-1].decided and v.rubric for v in decided
    )
    assert {v.judgement for v in decided} >= {"fact_support", "fact_coverage", "contradiction", "correctness"}
    assert llm.count("ContradictionOut") == 0 and llm.count("CorrectnessOut") == 0
    assert llm.count("ClaimsOut") >= 1  # faithfulness is not a decision judgement here: the LLM's
    used = {u.model_name: u.calls for u in manifest.models}
    assert used[E4B] > 0 and used["fake-judge"] > 0  # the usage of the decider is listed with the LLM's
    assert manifest.counts["estimated_decision_calls"] > 0


def test_the_cases_that_the_decider_is_unsure_of_go_to_the_llm_and_keep_both_steps_in_the_path(
    tmp_path: Path, server: FakeLiteLLM
) -> None:
    server.noul["contradiction"] = 0.5
    server.choice["correctness"], server.top_p["correctness"] = "5", 0.5
    store, manifest, llm = decision_run(tmp_path, server)
    results = [store.read_case_result("d1", RUN, i) for i in store.list_case_result_ids("d1", RUN)]
    escalated = [v for r in results for v in r.verdicts if v.judgement in ("contradiction", "correctness")]
    assert escalated and {v.tier for v in escalated} == {"llm"}
    assert all([(s.tier, s.decided) for s in v.path] == [("decision", False), ("llm", True)] for v in escalated)
    assert llm.count("ContradictionOut") > 0 and manifest.gate.status == "pass"


def test_the_decision_calls_budget_stops_the_run(tmp_path: Path, server: FakeLiteLLM) -> None:
    _, manifest, _ = decision_run(tmp_path, server, budgets={"decision_calls": 1}, batch_size=1)
    # the upper bound exceeds one call, so the preflight refuses before a single request
    assert manifest.stop_reason == "preflight_refused" and any("decision_calls" in w for w in manifest.warnings)
    assert [r["path"] for r in server.requests] == ["/v1/models"] or server.requests == []


def test_a_run_without_a_calibration_record_is_refused_before_any_call(tmp_path: Path, server: FakeLiteLLM) -> None:
    store = build(tmp_path)
    profile = profile_with(contradiction=decision_step())
    gateway = GatewaySettings(base_url=server.url, key_env="K", key="k")  # type: ignore[attr-defined]
    parts = build_judges(profile, gateway, store)
    manifest = asyncio.run(
        judge_runs(
            store=store, profile=profile, judge_run_id="d2", run_ids=[RUN], judges=parts.judges, models=[parts.llm_model],
            decision_models=list(parts.deciders.values()), run_type="smoke",
        )
    )  # fmt: skip
    assert manifest.gate.status == "unusable" and any("no calibration record cal-1" in w for w in manifest.warnings)
    assert server.requests == []


def test_the_example_names_are_unchanged() -> None:
    assert (NAME, VERSION) == ("hr-golden", "examples-1")
