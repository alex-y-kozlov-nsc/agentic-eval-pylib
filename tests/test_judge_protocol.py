"""The Judge job as a function: preflight, judging in batches, aggregation, gates, publish, resume and stop rules."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from strands.types.exceptions import ModelThrottledException
from test_judge_experiment import BY_NAME, NAME, VERSION, friendly_model

from agentic_eval_pylib.contracts import (
    Case,
    DatasetRef,
    DatasetVersion,
    ProfileRef,
    ReferenceFacts,
    RunManifest,
    Trajectory,
)
from agentic_eval_pylib.judge import (
    JudgeRefused,
    LlmJudges,
    check_gateway,
    estimate_llm_calls,
    judge_runs,
    scarce_models,
)
from agentic_eval_pylib.llm import GatewaySettings, UsageMeter
from agentic_eval_pylib.profile import Profile, collect_hash, judge_hash
from agentic_eval_pylib.state import MarkerSlot, SlotTaken
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.fake_judge_model import ScriptedJudgeModel

RUN = "run-1"
NAMES: tuple[str, ...] = ("all_covered", "guardrail", "contact_no_facts")  # cases 2 and 4 pass, case 6 fails


def profile_dict(**override: Any) -> dict[str, Any]:
    llm = {"model": "judge-model", "prompt": "judge@1"}
    base: dict[str, Any] = {
        "profile": "judge-test",
        "suite": "hr-documents@1",
        "dataset": {"name": NAME, "version": VERSION},
        "target": {"environment": "test", "url": "http://localhost:8000/chat/completions"},
        "gateway": {"base_url": "http://gateway.test", "key_env": "TEST_GATEWAY_KEY"},
        "answerer": {
            "options": {"tier": "llm", "model": "answer-model", "prompt": "a@1"},
            "values": {"tier": "llm", "model": "answer-model", "prompt": "a@1"},
        },
        "judgements": {
            "fact_support": {"llm": llm},
            "faithfulness": {"llm": llm, "claims": llm},
            "fact_coverage": {"llm": llm},
            "contradiction": {"llm": llm},
            "correctness": {"llm": llm},
            "contact_routing": {"llm": llm},
        },
        "pass_policy": {
            "documented": ["correctness", "no_contradiction", "coverage"],
            "contact": ["correctness", "no_contradiction", "department_correct"],
            "mixed": ["correctness", "no_contradiction", "coverage", "department_correct"],
        },
    }
    return base | override


def make_profile(**override: Any) -> Profile:
    return Profile.model_validate(profile_dict(**override))


def build(tmp_path: Path, *, run_ids: tuple[str, ...] = (RUN,), state: str = "finished") -> Store:
    store = Store(LocalBackend(tmp_path / "store"))
    scenarios = [BY_NAME[n] for n in NAMES]
    store.write_dataset_version(
        DatasetVersion(
            name=NAME, version=VERSION, case_count=len(scenarios), created_at=datetime(2026, 11, 30, tzinfo=UTC)
        )
    )
    store.write_cases(NAME, VERSION, [Case.model_validate(s["case"]) for s in scenarios])
    store.write_reference_facts(NAME, VERSION, [ReferenceFacts.model_validate(s["facts"]) for s in scenarios])
    profile = make_profile()
    for run_id in run_ids:
        for s in scenarios:
            golden = Case.model_validate(s["case"]).golden_answer_hash
            store.write_trajectory(
                Trajectory.model_validate(s["trajectory"] | {"run_id": run_id, "golden_answer_hash": golden})
            )
        store.write_run_manifest(
            RunManifest(
                run_id=run_id,
                run_type="smoke",
                state=state,  # type: ignore[arg-type]
                suite=profile.suite,
                profile=ProfileRef(name="t", collect_hash=collect_hash(profile), judge_hash=judge_hash(profile)),
                dataset=DatasetRef(name=NAME, version=VERSION),
            )
        )
    return store


class MeteredModel(ScriptedJudgeModel):
    """The scripted model with the usage meter of the real one."""

    def __init__(self, **handlers: Any) -> None:
        super().__init__(**handlers)
        self.meter = UsageMeter()

    async def generate(self, system: str, user: str, schema: Any) -> Mapping[str, Any]:
        self.meter.calls += 1
        return await super().generate(system, user, schema)


def metered(**override: Any) -> MeteredModel:
    friendly = friendly_model(**override)
    model = MeteredModel()
    model._handlers = friendly._handlers
    return model


def run(store: Store, profile: Profile, model: ScriptedJudgeModel, judge_run_id: str = "j1", **kw: Any) -> Any:
    options: dict[str, Any] = {"run_ids": [RUN], "run_type": "smoke", "job_id": "judge-job", "started_by": "test"}
    options.update(kw)
    return asyncio.run(
        judge_runs(
            store=store,
            profile=profile,
            judge_run_id=judge_run_id,
            judges=LlmJudges(model),
            models=[model],
            **options,
        )
    )


# ---- a normal run


def test_a_run_judges_aggregates_gates_and_publishes(tmp_path: Path) -> None:
    store = build(tmp_path)
    model = metered()
    manifest = run(store, make_profile(gates=[{"metric": "hr_pass.rate", "min": 0.5}]), model)
    assert manifest.state == "finished" and manifest.gate.status == "pass" and manifest.gate.exit_code == 0
    assert manifest.counts["cases"] == 3 and manifest.counts["judged"] == 3 and manifest.counts["not_judged"] == 0
    assert manifest.judging_error_rate == 0.0 and manifest.stop_reason is None and manifest.job_id == "judge-job"
    assert sorted(store.list_case_result_ids("j1", RUN)) == ["2", "4", "6"]
    summary = store.read_judge_summary("j1")
    assert summary.cases == 3 and summary.judged == 3 and summary.gate == manifest.gate
    assert summary.slices["overall"].stats["hr_pass.rate"].value == pytest.approx(2 / 3)
    assert store.read_judge_manifest("j1") == manifest
    status = store.read_job_status("judge-job")
    assert status.kind == "judge" and status.state == "finished" and status.phase == "done"
    assert manifest.models[0].model_name == "fake-judge" and manifest.models[0].calls == model.meter.calls > 0
    assert {p.name for p in manifest.prompts} >= {"hr.judge.correctness"}


def test_a_gate_that_is_violated_gives_exit_code_1_and_an_undecided_one_exit_code_3(tmp_path: Path) -> None:
    store = build(tmp_path)
    failing = run(store, make_profile(gates=[{"metric": "hr_pass.rate", "min": 0.9}]), friendly_model(), "j-fail")
    assert failing.gate.status == "fail" and failing.gate.exit_code == 1 and failing.state == "finished"
    undecided = run(
        store,
        make_profile(gates=[{"metric": "hr_pass.rate", "min": 0.5, "use": "ci_lower_95"}]),
        friendly_model(),
        "j-undecided",
    )  # three cases: the interval is wide, so the lower bound cannot hold 0.5
    assert undecided.gate.status == "inconclusive" and undecided.gate.exit_code == 3
    assert undecided.gate.checks[0].observed is not None and undecided.gate.checks[0].observed < 0.5


def test_a_run_with_no_gates_passes(tmp_path: Path) -> None:
    assert run(build(tmp_path), make_profile(), friendly_model()).gate.status == "pass"


def test_the_summary_is_computed_from_the_store_so_a_resumed_run_has_the_same_numbers(tmp_path: Path) -> None:
    store = build(tmp_path)
    profile = make_profile(gates=[{"metric": "hr_pass.rate", "min": 0.5}])
    first = run(store, profile, friendly_model())
    again_model = friendly_model()
    again = run(store, profile, again_model)
    assert again_model.calls == [] and again.counts["resumed"] == 3 and again.counts["judged"] == 3
    assert again.gate == first.gate and again.started_at == first.started_at
    assert store.read_judge_summary("j1").slices == store.read_judge_summary("j1").slices
    assert again.models == first.models  # nothing was judged, so nothing was added


def test_a_stopped_run_continues_from_the_cases_that_have_results(tmp_path: Path) -> None:
    store = build(tmp_path)
    estimate = estimate_llm_calls(store, [RUN], store.read_dataset_version(NAME, VERSION), make_profile())
    model = metered()

    async def canary_spends_the_budget() -> list[str]:
        model.meter.calls += estimate - 1  # what the canary and any earlier work used; the next call reaches the budget
        return []

    stopped = run(
        store,
        make_profile(budgets={"llm_calls": estimate}),
        model,
        batch_size=1,
        gateway_check=canary_spends_the_budget,
    )
    assert stopped.state == "stopped" and stopped.stop_reason == "budget_llm_calls"
    assert stopped.gate.status == "unusable" and stopped.gate.exit_code == 2
    done = len(store.list_case_result_ids("j1", RUN))
    assert 1 <= done < 3  # the batch that reached the budget finished; the others were not started
    finished = run(store, make_profile(budgets={"llm_calls": estimate + 1}), metered(), batch_size=1)
    assert finished.state == "finished" and finished.counts["judged"] == 3 and finished.counts["resumed"] == done
    assert finished.models[0].calls > stopped.models[0].calls - estimate  # the usage of both invocations is added up


def test_the_wall_time_stops_a_run_between_batches(tmp_path: Path) -> None:
    store = build(tmp_path)
    ticks = iter(range(0, 10_000, 1000))
    manifest = run(
        store, make_profile(budgets={"wall_minutes": 1}), friendly_model(), batch_size=1,
        monotonic=lambda: float(next(ticks)),
    )  # fmt: skip
    assert manifest.state == "stopped" and manifest.stop_reason == "wall_time" and manifest.gate.status == "unusable"


# ---- judging errors are counted, never scored as 0


def test_too_many_judging_errors_make_the_run_unusable_not_failed(tmp_path: Path) -> None:
    store = build(tmp_path)
    broken = friendly_model(CorrectnessOut=lambda _user: (_ for _ in ()).throw(ModelThrottledException("busy")))
    manifest = run(store, make_profile(gates=[{"metric": "hr_pass.rate", "min": 0.1}]), broken)
    assert manifest.gate.status == "unusable" and manifest.gate.exit_code == 2
    assert manifest.state == "finished" and manifest.stop_reason == "judging_error_rate"
    assert manifest.judging_error_rate is not None and manifest.judging_error_rate > 0.05
    summary = store.read_judge_summary("j1")
    assert summary.could_not_evaluate >= 1 and summary.judged < summary.cases  # not judged, not counted as failed
    assert summary.slices["overall"].stats["hr_pass.rate"].n == summary.judged


def test_the_limit_of_judging_errors_comes_from_the_profile(tmp_path: Path) -> None:
    store = build(tmp_path)
    broken = friendly_model(CorrectnessOut=lambda _user: (_ for _ in ()).throw(ModelThrottledException("busy")))
    tolerant = make_profile(budgets={"judging_error_limit": 1.0}, gates=[{"metric": "hr_pass.rate", "min": 0.1}])
    manifest = run(store, tolerant, broken)
    assert manifest.gate.status != "unusable" and manifest.judging_error_rate and manifest.judging_error_rate > 0.5


# ---- refusals: unusable, with the reason recorded and no judge call


def refused(manifest: Any, text: str) -> None:
    assert manifest.state == "stopped" and manifest.stop_reason == "preflight_refused"
    assert manifest.gate.status == "unusable" and manifest.gate.exit_code == 2
    assert any(text in w for w in manifest.warnings), manifest.warnings


def test_a_run_that_did_not_finish_is_refused(tmp_path: Path) -> None:
    store = build(tmp_path, state="stopped")
    model = friendly_model()
    refused(run(store, make_profile(), model), "not finished")
    assert model.calls == [] and store.list_case_result_ids("j1", RUN) == []
    assert store.read_judge_manifest("j1").gate is not None  # the refusal is on record


def test_an_unknown_run_is_refused(tmp_path: Path) -> None:
    refused(run(build(tmp_path), make_profile(), friendly_model(), run_ids=["no-such-run"]), "not found")


def test_a_draft_dataset_is_refused_unless_the_run_is_a_smoke_run(tmp_path: Path) -> None:
    store = build(tmp_path)
    refused(run(store, make_profile(), friendly_model(), run_type="full"), "not frozen")
    assert run(store, make_profile(), friendly_model(), "j2", run_type="smoke").gate.status == "pass"


def test_a_decision_step_without_a_calibration_record_is_refused(tmp_path: Path) -> None:
    decision = {"model": "strands-decider-e4b", "form": "noul", "calibration": "cal-1", "band": [0.1, 0.9]}
    judgements = profile_dict()["judgements"] | {
        "contradiction": {"decision": decision, "llm": {"model": "judge-model", "prompt": "j@1"}}
    }
    refused(run(build(tmp_path), make_profile(judgements=judgements), friendly_model()), "no calibration record cal-1")


def test_a_gate_on_an_unknown_metric_is_refused(tmp_path: Path) -> None:
    profile = make_profile(gates=[{"metric": "hr_pas.rate", "min": 0.5}])
    refused(run(build(tmp_path), profile, friendly_model()), "no such metric hr_pas.rate")


def test_a_condition_without_its_judgement_is_refused(tmp_path: Path) -> None:
    judgements = {k: v for k, v in profile_dict()["judgements"].items() if k != "contradiction"}
    refused(run(build(tmp_path), make_profile(judgements=judgements), friendly_model()), "needs the judgement")


def test_two_llm_models_are_refused_for_now(tmp_path: Path) -> None:
    judgements = profile_dict()["judgements"] | {"correctness": {"llm": {"model": "other-model", "prompt": "c@1"}}}
    refused(run(build(tmp_path), make_profile(judgements=judgements), friendly_model()), "one LLM model")


def test_the_estimate_of_calls_is_checked_against_the_budget(tmp_path: Path) -> None:
    store = build(tmp_path)
    manifest = run(store, make_profile(budgets={"llm_calls": 1}), friendly_model(), "j-small")
    refused(manifest, "exceeds llm_calls")
    assert estimate_llm_calls(store, [RUN], store.read_dataset_version(NAME, VERSION), make_profile()) > 1


def test_a_failed_gateway_check_refuses_the_run_before_any_judge_call(tmp_path: Path) -> None:
    async def down() -> list[str]:
        return ["gateway: it does not answer (ConnectError)"]

    model = friendly_model()
    refused(run(build(tmp_path), make_profile(), model, gateway_check=down), "does not answer")
    assert model.calls == []


def test_a_judge_run_id_cannot_be_reused_with_another_profile(tmp_path: Path) -> None:
    store = build(tmp_path)
    run(store, make_profile(), friendly_model())
    with pytest.raises(JudgeRefused, match="different profile"):
        run(store, make_profile(thresholds={"coverage": 0.5}), friendly_model())


def test_no_runs_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(JudgeRefused, match="no run"):
        run(build(tmp_path), make_profile(), friendly_model(), run_ids=[])


# ---- the baseline


def test_a_run_is_compared_with_its_baseline_and_a_paired_gate_decides(tmp_path: Path) -> None:
    store = build(tmp_path)
    profile = make_profile(gates=[{"metric": "hr_pass.rate", "max_drop": 0.03, "against": "baseline", "paired": True}])
    base = run(store, make_profile(), friendly_model(), "base")
    assert base.gate.status == "pass"
    unchanged = run(store, profile, friendly_model(), "next", baseline="base")
    assert unchanged.baseline == "base" and unchanged.gate.status == "pass"
    summary = store.read_judge_summary("next")
    assert summary.comparison is not None and summary.comparison.pairs == 3 and summary.baseline == "base"
    worse = run(store, profile, friendly_model(CorrectnessOut={"score": 1, "reason": "bad"}), "worse", baseline="base")
    assert worse.gate.status in ("fail", "inconclusive")  # a lower pass rate on three cases cannot pass this gate
    assert worse.gate.checks[0].observed is not None and worse.gate.checks[0].observed > 0.03


def test_a_paired_gate_without_a_baseline_is_inconclusive(tmp_path: Path) -> None:
    profile = make_profile(gates=[{"metric": "hr_pass.rate", "max_drop": 0.03, "against": "baseline", "paired": True}])
    manifest = run(build(tmp_path), profile, friendly_model())
    assert manifest.gate.status == "inconclusive" and manifest.gate.checks[0].note == "no baseline was given"


def test_a_baseline_that_is_missing_or_judged_differently_is_refused(tmp_path: Path) -> None:
    store = build(tmp_path)
    refused(run(store, make_profile(), friendly_model(), "x1", baseline="nope"), "not found")
    run(store, make_profile(thresholds={"coverage": 0.5}), friendly_model(), "other-judging")
    refused(run(store, make_profile(), friendly_model(), "x2", baseline="other-judging"), "another judge_hash")


# ---- several runs, exclusions, the slots


def test_several_runs_are_pooled(tmp_path: Path) -> None:
    store = build(tmp_path, run_ids=("run-a", "run-b"))
    manifest = run(store, make_profile(), friendly_model(), run_ids=["run-a", "run-b"])
    assert manifest.counts["runs"] == 2 and manifest.counts["cases"] == 6 and manifest.counts["judged"] == 6
    assert store.read_judge_summary("j1").slices["overall"].cases == 6


def test_an_excluded_case_is_not_judged(tmp_path: Path) -> None:
    store = build(tmp_path)
    dataset = store.read_dataset_version(NAME, VERSION)
    store.write_dataset_version(dataset.model_copy(update={"excluded": {"6": "SYNTHETIC reason"}}))
    manifest = run(store, make_profile(), friendly_model())
    assert manifest.counts["cases"] == 2 and sorted(store.list_case_result_ids("j1", RUN)) == ["2", "4"]


def test_a_slot_that_is_taken_stops_the_job_before_it_starts(tmp_path: Path) -> None:
    store = build(tmp_path)
    slots = {"judge-model": MarkerSlot(store._b, "model-judge-model")}
    assert slots["judge-model"].acquire("another-job", 60)
    model = friendly_model()
    with pytest.raises(SlotTaken, match="judge-model"):
        run(store, make_profile(), model, slots=slots)
    assert model.calls == [] and "j1" not in store.list_judgements()


def test_a_slot_is_released_when_the_job_ends(tmp_path: Path) -> None:
    store = build(tmp_path)
    slot = MarkerSlot(store._b, "model-judge-model")
    run(store, make_profile(), friendly_model(), job_id="judge-job", slots={"judge-model": slot})
    assert slot.holder() is None


def test_a_lost_slot_stops_the_run_between_batches(tmp_path: Path) -> None:
    store = build(tmp_path)

    class Flaky:
        def __init__(self) -> None:
            self.held: str | None = None

        def acquire(self, owner: str, ttl_s: int) -> bool:
            self.held = owner
            return True

        def renew(self, owner: str, ttl_s: int) -> bool:
            return False

        def release(self, owner: str) -> None:
            self.held = None

        def holder(self) -> str | None:
            return self.held

    slow = ScriptedJudgeModel(delay_s=0.05, **friendly_model()._handlers)
    manifest = run(store, make_profile(), slow, batch_size=1, slots={"judge-model": Flaky()}, slot_ttl_s=0)
    assert manifest.state == "stopped" and manifest.stop_reason == "slot_lost" and manifest.gate.status == "unusable"


def test_a_scarce_model_is_one_the_profile_limits_to_one_request() -> None:
    profile = make_profile(gateway={"base_url": "http://gateway.test", "key_env": "K", "limits": {"judge-model": 1}})
    assert scarce_models(profile) == ["judge-model"] and scarce_models(make_profile()) == []


def test_nothing_in_the_published_files_holds_case_text(tmp_path: Path) -> None:
    store = build(tmp_path)
    run(store, make_profile(gates=[{"metric": "hr_pass.rate", "min": 0.5}]), friendly_model())
    backend = LocalBackend(tmp_path / "store")
    for key in ("judgements/j1/manifest.json", "judgements/j1/summary.json", "jobs/judge-job/status.json"):
        data = backend.get(key).decode()
        json.loads(data)
        assert "SYNTHETIC" not in data, key


# ---- the gateway check


SETTINGS = GatewaySettings(base_url="http://gateway.test", key_env="TEST_GATEWAY_KEY", key="synthetic-key")


def gateway(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def models_response(*names: str) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"id": n} for n in names]})


def test_a_gateway_that_lists_the_models_and_passes_the_canary_has_no_problems() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return models_response("judge-model", "other")

    called: list[int] = []

    async def canary() -> None:
        called.append(1)

    assert asyncio.run(check_gateway(SETTINGS, ["judge-model"], canary, transport=gateway(handler))) == []
    assert called == [1] and seen[0].url.path == "/v1/models"
    assert seen[0].headers["authorization"] == "Bearer synthetic-key"


def test_a_missing_model_a_refused_key_and_a_dead_gateway_are_reported_without_the_key() -> None:
    problems = asyncio.run(
        check_gateway(
            SETTINGS, ["judge-model", "gone"], None, transport=gateway(lambda r: models_response("judge-model"))
        )
    )
    assert problems == ["gateway: the model gone is not listed"]
    refused_key = asyncio.run(
        check_gateway(SETTINGS, ["judge-model"], None, transport=gateway(lambda r: httpx.Response(401)))
    )
    assert refused_key == ["gateway: it refused the key in TEST_GATEWAY_KEY"]

    def dead(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    down = asyncio.run(check_gateway(SETTINGS, ["judge-model"], None, transport=gateway(dead)))
    assert down == ["gateway: it does not answer (ConnectError)"]
    assert "synthetic-key" not in " ".join(problems + refused_key + down)


def test_a_failing_canary_refuses_with_the_type_of_the_error_only() -> None:
    async def canary() -> None:
        raise ValueError("a message that could hold content")

    problems = asyncio.run(
        check_gateway(SETTINGS, ["judge-model"], canary, transport=gateway(lambda r: models_response("judge-model")))
    )
    assert problems == ["canary: a structured-output call failed (ValueError)"]


def test_an_answer_that_is_not_a_model_list_is_a_problem() -> None:
    problems = asyncio.run(
        check_gateway(SETTINGS, ["judge-model"], None, transport=gateway(lambda r: httpx.Response(200, json={"x": 1})))
    )
    assert problems == ["gateway: /v1/models gave an answer that is not a model list"]
    server_error = asyncio.run(
        check_gateway(SETTINGS, ["judge-model"], None, transport=gateway(lambda r: httpx.Response(503)))
    )
    assert server_error == ["gateway: /v1/models answered 503"]


def test_the_gateway_check_is_run_when_the_store_checks_pass(tmp_path: Path) -> None:
    store = build(tmp_path)
    asked: list[str] = []

    async def ok() -> list[str]:
        asked.append("yes")
        return []

    run(store, make_profile(), friendly_model(), gateway_check=ok)
    assert asked == ["yes"]
    unfinished = build(tmp_path / "other", state="running")
    asked.clear()
    run(unfinished, make_profile(), friendly_model(), gateway_check=ok)
    assert asked == []  # a bad request is refused without a network call


# ---- end to end with the real model object, a fake gateway over HTTP and a run collected by collect_run


def test_a_collected_run_is_judged_through_the_real_model_object_and_a_fake_gateway(tmp_path: Path) -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel, VerdictCache
    from agentic_eval_pylib.testing import FakeLiteLLM
    from agentic_eval_pylib.testing.collected import build_collected_run, friendly_answers

    server = FakeLiteLLM(key="k", models=("judge-model",))
    server.tool_arguments.update(friendly_answers())
    url = server.start()
    try:
        profile = make_profile(
            gateway={"base_url": url, "key_env": "K"}, gates=[{"metric": "hr_pass.rate", "min": 0.9}]
        )
        store = Store(LocalBackend(tmp_path / "store"))
        ids = build_collected_run(store, profile, count=3)
        settings = GatewaySettings(base_url=url, key_env="K", key="k")
        model = GatewayJudgeModel(settings, "judge-model")
        judges = LlmJudges(model, cache=VerdictCache(store))

        async def check() -> list[str]:
            return await check_gateway(settings, ["judge-model"])

        manifest = asyncio.run(
            judge_runs(
                store=store,
                profile=profile,
                judge_run_id="e2e",
                run_ids=[RUN],
                judges=judges,
                models=[model],
                run_type="full",
                gateway_check=check,
                job_id="e2e-job",
            )
        )
        assert manifest.gate.status == "pass", manifest.warnings
        assert manifest.counts["judged"] == len(ids) == 3 and manifest.judging_error_rate == 0.0
        assert manifest.models[0].calls == model.meter.calls > 0
        calls_first = len(server.requests)
        again = asyncio.run(
            judge_runs(
                store=store,
                profile=profile,
                judge_run_id="e2e-2",
                run_ids=[RUN],
                judges=LlmJudges(GatewayJudgeModel(settings, "judge-model"), cache=VerdictCache(store)),
                run_type="full",
            )
        )  # a second judging run of the same trajectories: every verdict comes from the stored cache
        assert again.gate.status == "pass" and len(server.requests) == calls_first
    finally:
        server.stop()
