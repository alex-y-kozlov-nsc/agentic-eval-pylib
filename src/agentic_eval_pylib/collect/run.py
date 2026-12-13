"""Collecting many cases: safely, resumably, and without overloading the app or the decider.

``collect_run`` is the Test User's run phase. It takes the run slot, plans the cases, holds their conversations
``collect.concurrency`` at a time, writes each finished trajectory once, and writes the run manifest and the job status.

- **Resume.** A trajectory is written once under its run and case. A case that ended before the app reached an
  outcome (``no_trace``, ``target_error``, ``answerer_error``) is not a result: it is not stored, and the next
  invocation with the same run id collects it again. A resumed run must have the same ``collect_hash`` and dataset as
  the first invocation.
- **Stop rules.** A 401 from the app, or a refused gateway key, stops the run. The first case is collected alone, and
  a stream without a trace on it stops the run (the app's trace flag is off). A circuit breaker stops the run when too
  many of the last cases failed to collect. The budgets (decision calls, LLM calls, wall minutes) stop it too. A
  stopped run keeps what it has and is reported as ``stopped``, never as finished.
- **The slot.** The pod takes the slot first and renews it while it works. If another run holds it, ``SlotTaken`` is
  raised before any conversation.

Only one repeat per case is supported for now (``collect.repeats`` must be 1). Messages and the manifest hold ids,
counts and rule names, never case text or tokens.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from ..contracts import Case, DatasetVersion, JobStatus, ModelUse, PromptRef, RunManifest, Trajectory
from ..contracts.manifest import DatasetRef, ProfileRef, RunType
from ..dataset import verify_frozen
from ..llm import GatewayAuthError, merge_model_use
from ..profile import Profile, collect_hash, judge_hash
from ..sampling import select_sample
from ..state import RunSlot, SlotTaken
from ..store import NotFound, Store
from .conversation import run_case
from .target import AuthError, Target
from .user import SimulatedUser

SLOT_TTL_S: int = 90
FAILURE_CLASSES: tuple[str, ...] = ("target_error", "no_trace", "answerer_error")


class RunRefused(ValueError):
    """The run cannot start. Nothing was collected. The message names what is wrong, never content."""


@dataclass(frozen=True)
class Selection:
    """Which cases to collect: an explicit list, a seeded sample, and a limit, applied in that order."""

    case_ids: tuple[str, ...] | None = None
    sample: int | None = None
    seed: int = 7
    limit: int | None = None


class CircuitBreaker:
    """Trips when the last ``window`` cases had more than ``max_failure_share`` failures to collect."""

    def __init__(self, window: int, max_failure_share: float) -> None:
        self._window: int = window
        self._share: float = max_failure_share
        self._recent: list[bool] = []

    def record(self, failed: bool) -> bool:
        """Note one case. Returns ``True`` when the breaker has tripped."""

        self._recent.append(failed)
        del self._recent[: -self._window]
        return len(self._recent) == self._window and sum(self._recent) / self._window > self._share


def _select(cases: Sequence[Case], selection: Selection) -> list[Case]:
    chosen: list[Case] = list(cases)
    if selection.case_ids is not None:
        known: set[str] = {c.id for c in chosen}
        unknown: list[str] = sorted(set(selection.case_ids) - known)
        if unknown:
            raise RunRefused(f"not cases of the dataset: {', '.join(unknown[:10])}")
        wanted: set[str] = set(selection.case_ids)
        chosen = [c for c in chosen if c.id in wanted]
    if selection.sample is not None:
        keep: set[str] = set(select_sample((c.id for c in chosen), selection.sample, selection.seed))
        chosen = [c for c in chosen if c.id in keep]
    if selection.limit is not None:
        chosen = chosen[: max(selection.limit, 0)]
    return chosen


async def collect_run(
    *,
    store: Store,
    profile: Profile,
    run_id: str,
    run_type: RunType,
    target: Target,
    user: SimulatedUser,
    started_by: str,
    code_version: str = "",
    prompts: Sequence[PromptRef] = (),
    selection: Selection = Selection(),
    slot: RunSlot | None = None,
    job_id: str | None = None,
    slot_ttl_s: int = SLOT_TTL_S,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    monotonic: Callable[[], float] = time.monotonic,
    status_interval_s: float = 2.0,
) -> RunManifest:
    """Collect the cases of the profile's dataset into ``runs/<run id>/``. Returns the final manifest."""

    if profile.collect.repeats != 1:
        raise RunRefused("collect.repeats other than 1 is not supported yet")
    dataset: DatasetVersion = store.read_dataset_version(profile.dataset.name, profile.dataset.version)
    if run_type != "smoke":
        if dataset.status != "frozen":
            raise RunRefused("the dataset version is not frozen (only a smoke run may use a draft)")
        if not verify_frozen(store, dataset.name, dataset.version):
            raise RunRefused("the content hash of the dataset differs from the one recorded when it was frozen")
    owner: str = job_id or f"{run_id}-{uuid.uuid4().hex[:8]}"
    if slot is not None and not slot.acquire(owner, slot_ttl_s):
        holder: str = slot.holder() or "unknown holder"
        raise SlotTaken(f"another run holds the slot ({holder}); no conversation was started")
    renewer: asyncio.Task[None] | None = None
    lost: asyncio.Event = asyncio.Event()
    try:
        if slot is not None:
            renewer = asyncio.create_task(_keep_slot(slot, owner, slot_ttl_s, lost))
        return await _collect(
            store=store,
            profile=profile,
            dataset=dataset,
            run_id=run_id,
            run_type=run_type,
            target=target,
            user=user,
            started_by=started_by,
            code_version=code_version,
            prompts=prompts,
            selection=selection,
            job_id=job_id,
            clock=clock,
            monotonic=monotonic,
            status_interval_s=status_interval_s,
            slot_lost=lost,
        )
    finally:
        if renewer is not None:
            renewer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renewer
        if slot is not None:
            slot.release(owner)


async def _keep_slot(slot: RunSlot, owner: str, ttl_s: int, lost: asyncio.Event) -> None:
    while True:
        await asyncio.sleep(max(ttl_s / 3, 0.05))
        if not slot.renew(owner, ttl_s):
            lost.set()
            return


async def _collect(
    *,
    store: Store,
    profile: Profile,
    dataset: DatasetVersion,
    run_id: str,
    run_type: RunType,
    target: Target,
    user: SimulatedUser,
    started_by: str,
    code_version: str,
    prompts: Sequence[PromptRef],
    selection: Selection,
    job_id: str | None,
    clock: Callable[[], datetime],
    monotonic: Callable[[], float],
    status_interval_s: float,
    slot_lost: asyncio.Event,
) -> RunManifest:
    profile_ref: ProfileRef = ProfileRef(
        name=profile.profile, collect_hash=collect_hash(profile), judge_hash=judge_hash(profile)
    )
    dataset_ref: DatasetRef = DatasetRef(name=dataset.name, version=dataset.version, content_hash=dataset.content_hash)
    previous: RunManifest | None = None
    with contextlib.suppress(NotFound):
        previous = store.read_run_manifest(run_id)
    if previous is not None and (
        previous.profile.collect_hash != profile_ref.collect_hash or previous.dataset != dataset_ref
    ):
        raise RunRefused("the run id exists with a different collect profile or dataset; use a new run id")
    selected: list[Case] = _select(
        [c for c in store.read_cases(dataset.name, dataset.version) if c.id not in dataset.excluded], selection
    )
    if not selected:
        raise RunRefused("no cases to collect")
    stored_before: set[str] = {c.id for c in selected if store.has_trajectory(run_id, c.id)}
    todo: list[Case] = [c for c in selected if c.id not in stored_before]
    started_at: datetime = (previous.started_at if previous and previous.started_at else None) or clock()
    manifest: RunManifest = RunManifest(
        run_id=run_id,
        run_type=run_type,
        state="running",
        started_at=started_at,
        started_by=started_by,
        job_id=job_id,
        suite=profile.suite,
        profile=profile_ref,
        dataset=dataset_ref,
        code_version=code_version,
        target_url=profile.target.url,
        environment=profile.target.environment,
        prompts=list(prompts),
        models=previous.models if previous else [],
        counts=dict(previous.counts) if previous else {},
    )
    store.write_run_manifest(manifest)

    budgets = profile.budgets
    breaker: CircuitBreaker = CircuitBreaker(budgets.breaker_window, budgets.breaker_failure_share)
    started: float = monotonic()
    stop: dict[str, str] = {}
    failures: Counter[str] = Counter()
    collected: list[str] = []
    status = _Status(store, job_id, run_id, clock, status_interval_s)

    def over_budget() -> str | None:
        if slot_lost.is_set():
            return "slot_lost"
        if budgets.wall_minutes is not None and monotonic() - started > budgets.wall_minutes * 60:
            return "wall_time"
        if budgets.decision_calls is not None and getattr(user, "decision_calls", 0) >= budgets.decision_calls:
            return "budget_decision_calls"
        if budgets.llm_calls is not None and getattr(user, "llm_calls", 0) >= budgets.llm_calls:
            return "budget_llm_calls"
        return None

    async def one(case: Case) -> None:
        if stop:
            return
        blocked: str | None = over_budget()
        if blocked:
            stop.setdefault("reason", blocked)
            return
        try:
            trajectory: Trajectory = await run_case(
                case,
                run_id=run_id,
                target=target,
                user=user,
                max_clarifications=profile.target.max_clarifications,
                clock=clock,
            )
        except (AuthError, GatewayAuthError):
            failures["auth"] += 1
            stop.setdefault("reason", "auth")
            return
        if trajectory.needs_retry():
            failures[trajectory.stop_reason] += 1
            tripped: bool = breaker.record(True)
            if tripped:
                stop.setdefault("reason", "circuit_breaker")
        else:
            breaker.record(False)
            if store.write_trajectory(trajectory):
                collected.append(case.id)
        done: int = len(stored_before) + len(collected) + sum(failures.values())
        status.update("running", f"ran {done}/{len(selected)} cases")

    try:
        if todo and not stored_before:
            canary: Case = todo.pop(0)  # the first case alone: a missing trace stops the run before the pool starts
            await one(canary)
            if failures.get("no_trace") and not collected:
                stop.setdefault("reason", "no_trace_on_first_case")
        gate: asyncio.Semaphore = asyncio.Semaphore(profile.collect.concurrency)

        async def worker(case: Case) -> None:
            async with gate:
                await one(case)

        async with asyncio.TaskGroup() as group:
            for case in todo:
                group.create_task(worker(case))
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit) as interrupt:  # SIGTERM arrives as SystemExit
        reason_text: str = "cancelled" if isinstance(interrupt, asyncio.CancelledError) else "interrupted"
        _finish(
            store, manifest, previous, user, selected, stored_before, collected, failures, "stopped", reason_text, clock
        )
        status.update("stopped", reason_text, force=True, error=reason_text)
        raise
    except ExceptionGroup as group_error:  # an unexpected error in a worker: record it, then raise the first one
        _finish(store, manifest, previous, user, selected, stored_before, collected, failures, "failed", None, clock)
        first: BaseException = group_error.exceptions[0]
        status.update("failed", "failed", force=True, error=type(first).__name__)
        raise first from None
    except Exception as error:
        _finish(store, manifest, previous, user, selected, stored_before, collected, failures, "failed", None, clock)
        status.update("failed", "failed", force=True, error=type(error).__name__)
        raise
    reason: str | None = stop.get("reason")
    final: RunManifest = _finish(
        store,
        manifest,
        previous,
        user,
        selected,
        stored_before,
        collected,
        failures,
        "stopped" if reason else "finished",
        reason,
        clock,
    )
    status.update(final.state, _detail(final), force=True, error=reason)
    return final


def _detail(manifest: RunManifest) -> str:
    return f"{manifest.counts.get('finished', 0)}/{manifest.counts.get('cases', 0)} cases collected"


def _finish(
    store: Store,
    manifest: RunManifest,
    previous: RunManifest | None,
    user: SimulatedUser,
    selected: Sequence[Case],
    stored_before: set[str],
    collected: Sequence[str],
    failures: Counter[str],
    state: str,
    reason: str | None,
    clock: Callable[[], datetime],
) -> RunManifest:
    trajectories: list[Trajectory] = []
    for case in selected:
        with contextlib.suppress(NotFound):
            trajectories.append(store.read_trajectory(manifest.run_id, case.id))
    previous_failed: int = previous.counts.get("failed", 0) if previous else 0
    failed: int = sum(failures[c] for c in FAILURE_CLASSES)
    counts: dict[str, int] = {
        "cases": len(selected),
        "finished": len(trajectories),
        "skipped": len(stored_before),
        "collected": len(collected),
        "failed": failed,
        "retried": min(len(collected), previous_failed),
        "missing": len(selected) - len(trajectories),
        **{c: failures[c] for c in FAILURE_CLASSES},
        "auth": failures["auth"],
    }
    state_warnings: int = sum(1 for t in trajectories if any("state_source" in w for w in t.warnings))
    warnings: list[str] = []
    if state_warnings:
        warnings.append(f"{state_warnings} trajectories have a state_source warning")
    if failed:
        warnings.append(f"{failed} case(s) failed to collect and are retried on resume")
    usage: list[ModelUse] = list(user.usage()) if hasattr(user, "usage") else []
    final: RunManifest = RunManifest.model_validate(
        manifest.model_dump()
        | {
            "state": state,
            "ended_at": clock(),
            "stop_reason": reason,
            "counts": counts,
            "warnings": warnings,
            "app_versions": sorted({v for t in trajectories for v in t.app_versions()}),
            "models": [m.model_dump() for m in merge_model_use(previous.models if previous else [], usage)],
        }
    )
    store.write_run_manifest(final)
    return final


class _Status:
    """Writes ``jobs/<job id>/status.json`` at most every few seconds. It holds counts and a state, never content."""

    def __init__(
        self, store: Store, job_id: str | None, run_id: str, clock: Callable[[], datetime], interval_s: float
    ) -> None:
        self._store: Store = store
        self._job_id: str | None = job_id
        self._run_id: str = run_id
        self._clock: Callable[[], datetime] = clock
        self._interval_s: float = interval_s
        self._created: datetime = clock()
        self._last: float = 0.0

    def update(self, state: str, detail: str, *, force: bool = False, error: str | None = None) -> None:
        if self._job_id is None:
            return
        now: float = time.monotonic()
        if not force and now - self._last < self._interval_s:
            return
        self._last = now
        self._store.write_job_status(
            JobStatus.model_validate(
                {
                    "job_id": self._job_id,
                    "kind": "collect",
                    "run_id": self._run_id,
                    "state": state,
                    "phase": "collect",
                    "detail": detail,
                    "created_at": self._created,
                    "updated_at": self._clock(),
                    "error": error,
                    "outputs": {"manifest": f"runs/{self._run_id}/manifest.json"},
                }
            )
        )
