"""Running many cases: selection, resume, stop rules, budgets, the manifest, the status and the slot."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fakeredis
import pytest

from agentic_eval_pylib.collect import (
    AuthError,
    CircuitBreaker,
    NoTraceError,
    RunRefused,
    Selection,
    TargetError,
    collect_run,
)
from agentic_eval_pylib.collect.target import TurnResult
from agentic_eval_pylib.contracts import Fact, ModelUse, PromptRef, ReferenceFacts
from agentic_eval_pylib.dataset import freeze, import_workbook
from agentic_eval_pylib.llm import GatewayAuthError
from agentic_eval_pylib.profile import Profile, collect_hash, load_profile
from agentic_eval_pylib.state import MarkerSlot, RedisSlot, SlotTaken
from agentic_eval_pylib.store import Backend, LocalBackend, Store
from agentic_eval_pylib.testing.scripted_target import ScriptedTarget, clarification_body, trace_body
from agentic_eval_pylib.testing.synthetic import write_synthetic_workbook

EXAMPLES = Path(__file__).parent.parent / "examples" / "profiles"
WHEN = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def profile_with(**collect: Any) -> Profile:
    base = load_profile(EXAMPLES / "smoke-llm-only.yaml", environ={}).profile
    update: dict[str, Any] = {}
    if "concurrency" in collect:
        update["collect"] = base.collect.model_copy(update={"concurrency": collect.pop("concurrency")})
    if "budgets" in collect:
        update["budgets"] = base.budgets.model_copy(update=collect.pop("budgets"))
    if "max_clarifications" in collect:
        update["target"] = base.target.model_copy(update={"max_clarifications": collect.pop("max_clarifications")})
    return base.model_copy(update=update)


def make_store(backend: Backend, tmp_path: Path, count: int = 6, name: str = "w.xlsx") -> Store:
    store = Store(backend)
    path = write_synthetic_workbook(tmp_path / name, count=count)
    import_workbook(store, path, name="hr-golden", version="examples-1", created_by="t", created_at=WHEN)
    return store


def freeze_it(store: Store) -> None:
    cases = store.read_cases("hr-golden", "examples-1")
    store.write_reference_facts(
        "hr-golden",
        "examples-1",
        [
            ReferenceFacts(
                case_id=c.id,
                golden_answer_hash=c.golden_answer_hash,
                answer_type="documented",
                facts=[Fact(id="f1", text="SYNTHETIC", review="accepted")],
                reviewed=True,
            )
            for c in cases
        ],
    )
    freeze(store, "hr-golden", "examples-1")


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return make_store(LocalBackend(tmp_path / "store"), tmp_path)


class NoUser:
    async def reply(self, case: Any, question: str, options: Any, history: Any) -> Any:
        raise AssertionError("no clarification is expected")


class CountingUser:
    """Replies with fixed text, and counts calls the way TieredUser does."""

    def __init__(self) -> None:
        self.decision_calls = 0
        self.llm_calls = 0

    async def reply(self, case: Any, question: str, options: Any, history: Any) -> Any:
        from agentic_eval_pylib.contracts.trajectory import SimulatedUserReply

        self.decision_calls += 1
        return SimulatedUserReply(kind="all", reply="All of them.")

    def usage(self) -> list[ModelUse]:
        return [
            ModelUse(
                model_name="fake-decider",
                upstream_model="fake-upstream",
                calls=self.decision_calls,
                input_tokens=10 * self.decision_calls,
                output_tokens=self.decision_calls,
            )
        ]


def answers(count: int = 6, **extra: Any) -> dict[str, list[dict[str, Any] | Exception]]:
    return {str(i): [trace_body(text=f"SYNTHETIC answer {i}", **extra)] for i in range(1, count + 1)}


def run(
    store: Store,
    target: Any,
    user: Any = None,
    *,
    profile: Profile | None = None,
    run_id: str = "run-1",
    run_type: str = "smoke",
    **kw: Any,
) -> Any:
    return asyncio.run(
        collect_run(
            store=store,
            profile=profile or profile_with(concurrency=1),
            run_id=run_id,
            run_type=run_type,  # type: ignore[arg-type]
            target=target,
            user=user or NoUser(),
            started_by="tester",
            clock=lambda: WHEN,
            status_interval_s=0.0,
            **kw,
        )
    )


# ---- a normal run and its manifest


def test_a_run_collects_every_case_and_writes_the_manifest(store: Store) -> None:
    prompt = PromptRef(name="hr.answerer", version=None, sha256="a" * 16, source="fallback")
    manifest = run(store, ScriptedTarget(answers()), prompts=[prompt], code_version="abc1234")
    assert manifest.state == "finished" and manifest.stop_reason is None
    assert store.list_trajectory_ids("run-1") == ["1", "2", "3", "4", "5", "6"]
    assert store.read_run_manifest("run-1") == manifest
    p = profile_with(concurrency=1)
    assert manifest.profile.name == "smoke-llm-only" and manifest.profile.collect_hash == collect_hash(p)
    assert (manifest.dataset.name, manifest.dataset.version) == ("hr-golden", "examples-1")
    assert (manifest.run_type, manifest.started_by, manifest.code_version) == ("smoke", "tester", "abc1234")
    assert manifest.suite == "hr-documents@1" and manifest.job_id is None
    assert manifest.target_url == p.target.url and manifest.environment == "test"
    assert manifest.prompts == [prompt] and manifest.app_versions == ["synthetic-1"]
    assert manifest.started_at == WHEN and manifest.ended_at == WHEN
    assert manifest.counts == {
        "cases": 6,
        "finished": 6,
        "skipped": 0,
        "collected": 6,
        "failed": 0,
        "retried": 0,
        "missing": 0,
        "target_error": 0,
        "no_trace": 0,
        "answerer_error": 0,
        "auth": 0,
    }


def test_the_manifest_records_models_and_warnings(store: Store) -> None:
    script = answers()
    script["2"] = [clarification_body("Q?", ["A"]), trace_body(text="SYNTHETIC final", state_source="request")]
    manifest = run(store, ScriptedTarget(script), CountingUser())
    assert [(m.model_name, m.calls, m.input_tokens) for m in manifest.models] == [("fake-decider", 1, 10)]
    assert manifest.warnings == ["1 trajectories have a state_source warning"]


def test_a_full_run_needs_a_frozen_dataset_and_a_matching_hash(store: Store, tmp_path: Path) -> None:
    with pytest.raises(RunRefused, match="not frozen"):
        run(store, ScriptedTarget(answers()), run_type="full")
    freeze_it(store)
    assert run(store, ScriptedTarget(answers()), run_type="full").state == "finished"
    cases = tmp_path / "store" / "datasets" / "hr-golden" / "examples-1" / "cases.jsonl"
    cases.write_text(cases.read_text().replace("SYNTHETIC question 1", "SYNTHETIC question one"))
    with pytest.raises(RunRefused, match="content hash"):
        run(store, ScriptedTarget(answers()), run_id="run-2", run_type="full")


def test_the_selection(store: Store) -> None:
    assert run(store, ScriptedTarget(answers()), selection=Selection(limit=2), run_id="a").counts["cases"] == 2
    assert store.list_trajectory_ids("a") == ["1", "2"]
    run(store, ScriptedTarget(answers()), selection=Selection(case_ids=("5", "3")), run_id="b")
    assert store.list_trajectory_ids("b") == ["3", "5"]
    run(store, ScriptedTarget(answers()), selection=Selection(sample=3, seed=7), run_id="c")
    run(store, ScriptedTarget(answers()), selection=Selection(sample=3, seed=7), run_id="d")
    assert store.list_trajectory_ids("c") == store.list_trajectory_ids("d") and len(store.list_trajectory_ids("c")) == 3
    with pytest.raises(RunRefused, match="not cases"):
        run(store, ScriptedTarget(answers()), selection=Selection(case_ids=("99",)), run_id="e")
    with pytest.raises(RunRefused, match="no cases"):
        run(store, ScriptedTarget(answers()), selection=Selection(limit=0), run_id="f")


def test_excluded_cases_are_not_collected(store: Store) -> None:
    from agentic_eval_pylib.dataset import exclude_cases

    exclude_cases(store, "hr-golden", "examples-1", {"2": "SYNTHETIC reason"})
    run(store, ScriptedTarget(answers()))
    assert store.list_trajectory_ids("run-1") == ["1", "3", "4", "5", "6"]


def test_repeats_other_than_one_are_refused(store: Store) -> None:
    p = profile_with()
    p = p.model_copy(update={"collect": p.collect.model_copy(update={"repeats": 2})})
    with pytest.raises(RunRefused, match="repeats"):
        run(store, ScriptedTarget(answers()), profile=p)


# ---- resume


@pytest.fixture
def any_store(backend: Backend, tmp_path: Path) -> Store:
    return make_store(backend, tmp_path)


def test_a_case_that_failed_is_collected_again_and_finished_cases_are_not(any_store: Store) -> None:
    script = answers()
    script["2"] = [TargetError("HTTP 500")]
    script["4"] = [NoTraceError("no frame")]
    first = run(any_store, ScriptedTarget(script))
    assert first.state == "finished" and first.counts["failed"] == 2 and first.counts["missing"] == 2
    assert (first.counts["target_error"], first.counts["no_trace"]) == (1, 1)
    assert any_store.list_trajectory_ids("run-1") == ["1", "3", "5", "6"]
    before = {i: any_store.read_trajectory("run-1", i).conversation_id for i in ("1", "3", "5", "6")}
    second_target = ScriptedTarget(
        {"2": [trace_body(text="SYNTHETIC answer 2")], "4": [trace_body(text="SYNTHETIC answer 4")]}
    )
    second = run(any_store, second_target)
    assert second.state == "finished" and len(second_target.requests) == 2
    assert second.counts["skipped"] == 4 and second.counts["collected"] == 2 and second.counts["retried"] == 2
    assert second.counts["finished"] == 6 and second.counts["missing"] == 0
    assert any_store.list_trajectory_ids("run-1") == ["1", "2", "3", "4", "5", "6"]
    assert {i: any_store.read_trajectory("run-1", i).conversation_id for i in before} == before  # written once


def test_stop_mid_run_then_rerun_runs_only_the_missing_cases(store: Store) -> None:
    script = answers()
    script["3"] = [AuthError("401")]
    stopped = run(store, ScriptedTarget(script))
    assert stopped.state == "stopped" and stopped.stop_reason == "auth" and stopped.counts["auth"] == 1
    assert store.list_trajectory_ids("run-1") == ["1", "2"]
    rest = ScriptedTarget({str(i): [trace_body(text=f"SYNTHETIC answer {i}")] for i in (3, 4, 5, 6)})
    final = run(store, rest)
    assert final.state == "finished" and len(rest.requests) == 4 and final.counts["finished"] == 6
    assert store.read_run_manifest("run-1").started_at == WHEN


def test_models_add_up_across_invocations(store: Store) -> None:
    script = answers()
    script["2"] = [clarification_body("Q?", []), trace_body()]
    user = CountingUser()
    first = run(store, ScriptedTarget(script), user, selection=Selection(limit=3))
    assert first.models[0].calls == 1
    more = {str(i): [clarification_body("Q?", []), trace_body()] for i in (4,)}
    second = run(store, ScriptedTarget({**answers(), **more}), user)
    assert second.models[0].model_name == "fake-decider" and second.models[0].calls >= 2


def test_a_run_id_cannot_change_its_profile_or_dataset(store: Store) -> None:
    run(store, ScriptedTarget(answers()), selection=Selection(limit=2))
    with pytest.raises(RunRefused, match="different collect profile"):
        run(store, ScriptedTarget(answers()), profile=profile_with(concurrency=1, max_clarifications=1))


# ---- stop rules


def test_a_missing_trace_on_the_first_case_stops_the_run_before_the_pool_starts(store: Store) -> None:
    script = answers()
    script["1"] = [NoTraceError("no frame")]
    target = ScriptedTarget(script)
    manifest = run(store, target, profile=profile_with(concurrency=3))
    assert manifest.state == "stopped" and manifest.stop_reason == "no_trace_on_first_case"
    assert len(target.requests) == 1 and store.list_trajectory_ids("run-1") == []


def test_a_missing_trace_later_does_not_stop_the_run(store: Store) -> None:
    script = answers()
    script["3"] = [NoTraceError("no frame")]
    manifest = run(store, ScriptedTarget(script))
    assert manifest.state == "finished" and manifest.counts["no_trace"] == 1


def test_a_refused_app_token_stops_the_run_and_the_other_cases_do_not_start(store: Store) -> None:
    script = answers()
    script["1"] = [AuthError("401")]
    target = ScriptedTarget(script)
    manifest = run(store, target, profile=profile_with(concurrency=3))
    assert manifest.stop_reason == "auth" and len(target.requests) == 1


def test_a_refused_gateway_key_stops_the_run(store: Store) -> None:
    class RefusedUser:
        async def reply(self, *a: Any) -> Any:
            raise GatewayAuthError("refused")

    script = answers()
    script["2"] = [clarification_body("Q?", [])]
    manifest = run(store, ScriptedTarget(script), RefusedUser())
    assert manifest.state == "stopped" and manifest.stop_reason == "auth"


def test_the_circuit_breaker_unit() -> None:
    breaker = CircuitBreaker(window=4, max_failure_share=0.5)
    assert [breaker.record(f) for f in (True, True, True)] == [False, False, False]  # the window is not full yet
    assert breaker.record(True) is True  # 4 of 4 failed
    steady = CircuitBreaker(window=4, max_failure_share=0.5)
    assert [steady.record(f) for f in (True, True, False, False)] == [False] * 4  # exactly half is not more
    assert steady.record(False) is False  # the window is now T F F F
    recovering = CircuitBreaker(window=4, max_failure_share=0.5)
    for failed in (True, True, True, False, False, False):  # old failures leave the window
        tripped = recovering.record(failed)
    assert tripped is False


def test_the_circuit_breaker_stops_a_run_that_keeps_failing(store: Store) -> None:
    script: dict[str, list[dict[str, Any] | Exception]] = {str(i): [TargetError("HTTP 500")] for i in range(1, 7)}
    script["1"] = [trace_body()]  # the first case passes, so the breaker (and not the canary) decides
    p = profile_with(concurrency=1, budgets={"breaker_window": 3, "breaker_failure_share": 0.5})
    target = ScriptedTarget(script)
    manifest = run(store, target, profile=p)
    assert manifest.state == "stopped" and manifest.stop_reason == "circuit_breaker"
    # window of 3: one pass then two failures is 2 of 3, which is more than half
    assert len(target.requests) == 3 and manifest.counts["target_error"] == 2
    assert manifest.counts["finished"] == 1


def test_budgets_stop_the_run(store: Store) -> None:
    def clarifying() -> dict[str, list[dict[str, Any] | Exception]]:
        return {str(i): [clarification_body("Q?", []), trace_body()] for i in range(1, 7)}

    user = CountingUser()
    manifest = run(
        store,
        ScriptedTarget(clarifying()),
        user,
        profile=profile_with(concurrency=1, budgets={"decision_calls": 2}),
        run_id="b1",
    )
    assert manifest.stop_reason == "budget_decision_calls" and manifest.counts["finished"] == 2

    class LlmCounting(CountingUser):
        async def reply(self, *a: Any) -> Any:
            self.llm_calls += 1
            return await super().reply(*a)

    llm_user = LlmCounting()
    manifest = run(
        store,
        ScriptedTarget(clarifying()),
        llm_user,
        profile=profile_with(concurrency=1, budgets={"llm_calls": 3}),
        run_id="b2",
    )
    assert manifest.stop_reason == "budget_llm_calls" and manifest.counts["finished"] == 3


def test_the_wall_time_budget_stops_the_run(store: Store) -> None:
    ticks = iter(range(0, 10_000, 30))  # every call to the clock is 30 seconds later
    manifest = run(
        store,
        ScriptedTarget(answers()),
        profile=profile_with(concurrency=1, budgets={"wall_minutes": 1}),
        monotonic=lambda: float(next(ticks)),
    )
    assert manifest.state == "stopped" and manifest.stop_reason == "wall_time" and manifest.counts["finished"] < 6


def test_an_unexpected_error_fails_the_run_and_is_raised(store: Store) -> None:
    script = answers()
    script["3"] = [RuntimeError("synthetic bug")]
    with pytest.raises(RuntimeError, match="synthetic bug"):
        run(store, ScriptedTarget(script), job_id="job-1")
    manifest = store.read_run_manifest("run-1")
    assert manifest.state == "failed"
    status = store.read_job_status("job-1")
    assert status.state == "failed" and status.error == "RuntimeError"


def test_cancelling_leaves_a_stopped_manifest(store: Store) -> None:
    class Slow(ScriptedTarget):
        async def send_turn(self, **kw: Any) -> TurnResult:
            await asyncio.sleep(5)
            return await super().send_turn(**kw)

    async def go() -> None:
        task = asyncio.create_task(
            collect_run(
                store=store,
                profile=profile_with(concurrency=1),
                run_id="run-1",
                run_type="smoke",
                target=Slow(answers()),
                user=NoUser(),
                started_by="t",
                clock=lambda: WHEN,
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    manifest = store.read_run_manifest("run-1")
    assert manifest.state == "stopped" and manifest.stop_reason == "cancelled"


def test_concurrency_is_bounded(store: Store) -> None:
    inflight = {"now": 0, "max": 0}

    class Tracking(ScriptedTarget):
        async def send_turn(self, **kw: Any) -> TurnResult:
            inflight["now"] += 1
            inflight["max"] = max(inflight["max"], inflight["now"])
            await asyncio.sleep(0.02)
            inflight["now"] -= 1
            return await super().send_turn(**kw)

    run(store, Tracking(answers()), profile=profile_with(concurrency=3))
    assert inflight["max"] == 3


# ---- status


def test_the_job_status_has_progress_and_never_a_token(store: Store) -> None:
    manifest = run(store, ScriptedTarget(answers()), job_id="job-7")
    assert manifest.job_id == "job-7"
    status = store.read_job_status("job-7")
    assert (status.kind, status.run_id, status.state, status.phase) == ("collect", "run-1", "finished", "collect")
    assert status.detail == "6/6 cases collected" and status.outputs == {"manifest": "runs/run-1/manifest.json"}
    assert status.error is None and manifest.state == "finished"


def test_a_stopped_run_reports_the_reason_in_the_status(store: Store) -> None:
    script = answers()
    script["2"] = [AuthError("401")]
    run(store, ScriptedTarget(script), job_id="job-8")
    status = store.read_job_status("job-8")
    assert status.state == "stopped" and status.error == "auth"


# ---- the slot


def redis_slot() -> RedisSlot:
    return RedisSlot(fakeredis.FakeRedis())


def test_a_taken_slot_stops_the_pod_before_any_conversation(store: Store) -> None:
    slot = redis_slot()
    assert slot.acquire("other-job", 60)
    target = ScriptedTarget(answers())
    with pytest.raises(SlotTaken, match="other-job"):
        run(store, target, slot=slot, job_id="job-1")
    assert target.requests == [] and store.list_runs() == []  # no conversation, and no manifest either
    assert slot.holder() == "other-job"


def test_the_slot_is_taken_during_the_run_and_released_after(store: Store) -> None:
    slot = redis_slot()
    seen: list[str | None] = []

    class Watching(ScriptedTarget):
        async def send_turn(self, **kw: Any) -> TurnResult:
            seen.append(slot.holder())
            return await super().send_turn(**kw)

    run(store, Watching(answers(2)), slot=slot, job_id="job-1", selection=Selection(limit=2))
    assert seen == ["job-1", "job-1"] and slot.holder() is None


def test_the_slot_is_released_when_the_run_fails(store: Store) -> None:
    slot = redis_slot()
    with pytest.raises(RuntimeError):
        run(store, ScriptedTarget({"1": [RuntimeError("synthetic")]}), slot=slot, job_id="job-1")
    assert slot.holder() is None


def test_the_lease_is_renewed_while_the_run_works(store: Store) -> None:
    slot = redis_slot()
    other: list[bool] = []

    class Slow(ScriptedTarget):
        async def send_turn(self, **kw: Any) -> TurnResult:
            await asyncio.sleep(1.3)  # longer than the 1 s lease
            other.append(slot.acquire("intruder", 5))
            return await super().send_turn(**kw)

    manifest = run(store, Slow(answers(1)), slot=slot, job_id="job-1", slot_ttl_s=1, selection=Selection(limit=1))
    assert other == [False] and manifest.state == "finished"


def test_a_lost_lease_stops_the_run(store: Store) -> None:
    class Losing:
        def __init__(self) -> None:
            self.released = False

        def acquire(self, owner: str, ttl_s: int) -> bool:
            return True

        def renew(self, owner: str, ttl_s: int) -> bool:
            return False

        def release(self, owner: str) -> None:
            self.released = True

        def holder(self) -> str | None:
            return None

    class Slow(ScriptedTarget):
        async def send_turn(self, **kw: Any) -> TurnResult:
            await asyncio.sleep(0.25)
            return await super().send_turn(**kw)

    slot = Losing()
    manifest = run(store, Slow(answers()), slot=slot, job_id="j", slot_ttl_s=0)  # renews every 50 ms
    assert manifest.state == "stopped" and manifest.stop_reason == "slot_lost" and slot.released


def test_the_marker_slot_also_guards_a_run(store: Store, tmp_path: Path) -> None:
    slot = MarkerSlot(LocalBackend(tmp_path / "locks"))
    assert slot.acquire("other", 60)
    with pytest.raises(SlotTaken):
        run(store, ScriptedTarget(answers()), slot=slot, job_id="job-1")


def test_messages_hold_no_case_text(store: Store) -> None:
    script = answers()
    script["2"] = [TargetError("HTTP 500")]
    manifest = run(store, ScriptedTarget(script))
    text = manifest.model_dump_json() + store.read_trajectory("run-1", "1").model_dump_json().split("emitted_text")[0]
    assert "golden answer" not in text.lower() and "SYNTHETIC question" not in manifest.model_dump_json()


def test_a_sigterm_leaves_a_stopped_manifest(store: Store) -> None:
    class Terminated(ScriptedTarget):
        async def send_turn(self, **kw: Any) -> TurnResult:
            raise SystemExit(143)  # what the job logger raises on SIGTERM

    with pytest.raises(SystemExit):
        run(store, Terminated(answers()), job_id="job-9")
    assert store.read_run_manifest("run-1").state == "stopped"
    assert store.read_run_manifest("run-1").stop_reason == "interrupted"
    assert store.read_job_status("job-9").state == "stopped"
