"""The Judge's preflight: every check that can refuse a judging run before the first judge call.

Each check returns a list of problems (empty when the check passes). A problem is one sentence that names ids, counts,
variable names and rules, never content. ``execution-protocol.md`` section 3 lists the checks; this module has those
that belong to the Judge: the profile, the dataset and the runs, the decision tier and calibration, the gateway and its
models, a canary call, the baseline and the budget.

What is not here yet: the decision tier (story 16) and its calibration records (story 17). A judgement with a decision
step is refused until they exist, which is the calibration check in its first form: no record, no decision tier.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

import httpx

from ..contracts import CalibrationRecord, DatasetVersion, JudgeManifest, ReferenceFacts, RunManifest, Trajectory
from ..contracts.calibration import target_misses
from ..contracts.manifest import RunType
from ..dataset import verify_frozen
from ..errors import SafeMessage
from ..llm import GatewaySettings
from ..metrics import PolicyError
from ..metrics.gates import unknown_gate_metrics
from ..metrics.policy import CONDITION_JUDGEMENT, PassPolicy
from ..profile import Profile, check_profile, judge_hash
from ..profile.models import DecisionStep
from ..rubric_versions import rubric_id
from ..store import NotFound, Store
from .llm_judges import FACT_SUPPORT_BATCH
from .orchestrate import JUDGEMENTS

# The judgement names of a profile and the name each has in the judge phase.
JUDGEMENT_OF: dict[str, str] = {
    "fact_support": "fact_support",
    "faithfulness": "faithfulness",
    "fact_coverage": "fact_coverage",
    "contradiction": "contradiction",
    "correctness": "correctness",
    "contact_routing": "contact",
}
# Calls one answered case needs at most per judgement (claims and claim support for faithfulness), retries not counted.
CALLS_PER_ANSWER: dict[str, int] = {
    "fact_coverage": 1,
    "contradiction": 1,
    "correctness": 1,
    "contact": 1,
    "faithfulness": 2,
}


@dataclass
class Preflight:
    """What the checks found. ``problems`` refuse the run; ``warnings`` are recorded in the manifest."""

    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    estimated_llm_calls: int = 0
    estimated_decision_calls: int = 0

    @property
    def refused(self) -> bool:
        return bool(self.problems)


def judgements_of(profile: Profile) -> list[str]:
    """The judge-phase judgements the profile asks for, in the order the judge phase runs them."""

    wanted: set[str] = {JUDGEMENT_OF[name] for name in profile.judgements}
    return [name for name in JUDGEMENTS if name in wanted]


def llm_models(profile: Profile) -> list[str]:
    """Every LLM ``model_name`` the judgements use, sorted."""

    names: set[str] = set()
    for judgement in profile.judgements.values():
        for step in (judgement.llm, judgement.claims):
            if step is not None:
                names.add(step.model)
    return sorted(names)


def decision_models(profile: Profile) -> list[str]:
    """Every decision model ``model_name`` the judgements use, with the second opinions, sorted."""

    names: set[str] = set()
    for judgement in profile.judgements.values():
        if judgement.decision is not None:
            names.add(judgement.decision.model)
            if judgement.second_opinion is not None:
                names.add(judgement.second_opinion.model)
    return sorted(names)


def scarce_models(profile: Profile) -> list[str]:
    """The models the profile limits to one request at a time. A Judge takes a slot for each."""

    return [m for m in sorted({*llm_models(profile), *decision_models(profile)}) if profile.gateway.limits.get(m) == 1]


# The question form each judgement can be asked in. A calibration holds for one form.
FORMS: dict[str, tuple[str, ...]] = {
    "fact_support": ("noul",),
    "fact_coverage": ("noul",),
    "contradiction": ("noul",),
    "faithfulness": ("noul",),
    "contact_routing": ("choice",),
    "correctness": ("scale", "choice"),
}


def check_decision_steps(profile: Profile) -> list[str]:
    problems: list[str] = []
    for name, judgement in profile.judgements.items():
        step = judgement.decision
        if step is None:
            continue
        if step.form not in FORMS[name]:
            problems.append(f"judgements.{name}.decision.form: use {' or '.join(FORMS[name])} for this judgement")
        if step.band is None:
            problems.append(f"judgements.{name}.decision.band: the band that decides what goes to the LLM is required")
        elif step.form == "noul" and not step.band[0] <= 0.5 <= step.band[1]:
            problems.append(f"judgements.{name}.decision.band: the band of a yes/no question must contain 0.5")
        if name == "correctness" and step.levels != 5:
            problems.append("judgements.correctness.decision.levels: the correctness scale has 5 levels")
        if judgement.second_opinion is not None and judgement.second_opinion.model == step.model:
            problems.append(f"judgements.{name}.second_opinion: ask a different model from the first")
    return problems


def match_problems(name: str, step: DecisionStep, record: CalibrationRecord, profile: Profile) -> list[str]:
    """Why a calibration record does not hold for a decision step. Empty means it does."""

    where: str = f"judgements.{name}.decision.calibration"
    found: list[str] = []
    if record.judgement != name:
        found.append(f"{where}: the record {record.id} is for {record.judgement}, not {name}")
    if record.model != step.model:
        found.append(f"{where}: the record {record.id} was made for {record.model}, the step names {step.model}")
    if record.form != step.form:
        found.append(f"{where}: the record {record.id} holds for the form {record.form}, the step uses {step.form}")
    if record.rubric != rubric_id(name):
        found.append(
            f"{where}: the record {record.id} is for rubric {record.rubric}, the current one is {rubric_id(name)}"
        )
    if step.band is not None and (record.band[0], record.band[1]) != (step.band[0], step.band[1]):
        found.append(
            f"{where}: the record {record.id} chose the band {list(record.band)}, the step uses {list(step.band)}"
        )
    if record.dataset.name != profile.dataset.name:
        found.append(f"{where}: the record {record.id} was made on the dataset {record.dataset.name}")
    if not record.passed:
        found.append(f"{where}: the record {record.id} did not pass its targets ({'; '.join(record.notes[:3])})")
    elif misses := target_misses(record.measures, profile.calibration.targets):
        found.append(
            f"{where}: the record {record.id} does not meet the targets of the profile ({'; '.join(misses[:3])})"
        )
    if record.label_source == "llm" and not profile.calibration.allow_provisional:
        found.append(f"{where}: the record {record.id} is made from the LLM's labels, not people's")
    return found


def check_calibration(store: Store, profile: Profile, run_type: RunType) -> list[str]:
    """A judgement may use the decision tier only with a calibration record that passed and matches the step: the model,
    the form, the rubric version, the band, the dataset and the targets of the profile. A calibration run is how one is
    made, so it checks nothing here. The checkpoint is checked when the decider answers its canary."""

    if run_type == "calibration":
        return []
    problems: list[str] = []
    for name, judgement in profile.judgements.items():
        step: DecisionStep | None = judgement.decision
        if step is None or not step.calibration:
            continue
        if not store.has_calibration(step.calibration):
            problems.append(
                f"judgements.{name}.decision.calibration: there is no calibration record "
                f"{step.calibration} in the store"
            )
            continue
        try:
            record: CalibrationRecord = store.read_calibration(step.calibration)
        except ValueError:
            problems.append(f"judgements.{name}.decision.calibration: the record {step.calibration} cannot be read")
            continue
        problems += match_problems(name, step, record, profile)
    return problems


def expected_checkpoints(store: Store, profile: Profile) -> dict[str, set[str]]:
    """The checkpoint each decision model must answer as, from the records the profile names (none without records)."""

    expected: dict[str, set[str]] = {}
    for judgement in profile.judgements.values():
        step: DecisionStep | None = judgement.decision
        if step is None or not step.calibration or not store.has_calibration(step.calibration):
            continue
        try:
            record: CalibrationRecord = store.read_calibration(step.calibration)
        except ValueError:
            continue
        if record.checkpoint:
            expected.setdefault(step.model, set()).add(record.checkpoint)
    return expected


def check_profile_for_judging(profile: Profile, run_type: RunType) -> list[str]:
    problems: list[str] = [f"{i.path}: {i.message}" for i in check_profile(profile, run_type=run_type)]
    problems += [f"gates: no such metric {name}" for name in unknown_gate_metrics(profile.gates)]
    if not profile.judgements:
        problems.append("the profile has no judgements")
    for name, judgement in profile.judgements.items():
        if judgement.llm is None:
            problems.append(f"judgements.{name}.llm: the LLM step is required")
        if name == "faithfulness" and judgement.claims is None:
            problems.append("judgements.faithfulness.claims: the step that extracts claims is required")
    problems += check_decision_steps(profile)
    judging = profile.judging
    if judging.judge != "ours":
        problems.append(
            "judging.judge: only the implementation 'ours' is available yet (the Langfuse judge is story 21)"
        )
    if judging.source != "s3":
        problems.append(
            "judging.source: reading trajectories from Langfuse is built with the monitor run (story 22); use s3"
        )
    if "langfuse" in judging.sinks and not profile.observability.langfuse.enabled:
        problems.append("judging.sinks: langfuse needs observability.langfuse.enabled, because scores go on the traces")
    for key, override in judging.overrides.items():
        if override.judge != "ours":
            problems.append(f"judging.overrides.{key}: only the implementation 'ours' is available yet")
    if len(llm_models(profile)) > 1:
        problems.append("judgements: use one LLM model for all judgements (one model per judge run is built so far)")
    try:
        PassPolicy.from_profile(profile)
    except PolicyError as error:
        problems.append(f"pass_policy: {error}")
    present: set[str] = set(profile.judgements)
    for answer_type, conditions in profile.pass_policy.items():
        for condition in conditions:
            needed: str = CONDITION_JUDGEMENT[condition]
            if needed not in present:
                problems.append(f"pass_policy.{answer_type}: the condition {condition} needs the judgement {needed}")
    return problems


def check_runs(
    store: Store, profile: Profile, run_ids: Sequence[str], run_type: RunType
) -> tuple[list[str], list[str], DatasetVersion | None]:
    """The dataset and the collect runs. Returns problems, warnings and the dataset version (if it was found)."""

    problems: list[str] = []
    warnings: list[str] = []
    try:
        dataset: DatasetVersion = store.read_dataset_version(profile.dataset.name, profile.dataset.version)
    except NotFound:
        return [f"dataset: {profile.dataset.name}@{profile.dataset.version} is not in the store"], warnings, None
    if run_type != "smoke":
        if dataset.status != "frozen":
            problems.append("dataset: the version is not frozen (only a smoke run may use a draft)")
        elif not verify_frozen(store, dataset.name, dataset.version):
            problems.append("dataset: the content hash differs from the one recorded when it was frozen")
    if len(set(run_ids)) != len(run_ids):
        problems.append("runs: a run id is listed twice")
    for run_id in run_ids:
        try:
            manifest: RunManifest = store.read_run_manifest(run_id)
        except NotFound:
            problems.append(f"run {run_id}: not found")
            continue
        if manifest.state != "finished":
            problems.append(f"run {run_id}: the state is {manifest.state}, not finished (collect it again first)")
        if (manifest.dataset.name, manifest.dataset.version) != (dataset.name, dataset.version):
            problems.append(f"run {run_id}: it was collected from another dataset version than the profile names")
        elif manifest.dataset.content_hash != dataset.content_hash:
            problems.append(f"run {run_id}: the dataset content hash differs from the one the run recorded")
        if not store.list_trajectory_ids(run_id):
            problems.append(f"run {run_id}: it has no trajectories")
        if manifest.suite and manifest.suite != profile.suite:
            warnings.append(f"run {run_id}: collected for suite {manifest.suite}, judged with {profile.suite}")
    return problems, warnings, dataset


def check_baseline(store: Store, profile: Profile, baseline: str | None) -> list[str]:
    """A baseline is comparable only when it was judged with the same ``judge_hash``."""

    if baseline is None:
        return []
    try:
        manifest: JudgeManifest = store.read_judge_manifest(baseline)
    except NotFound:
        return [f"baseline {baseline}: not found"]
    problems: list[str] = []
    if manifest.state != "finished" or manifest.gate is None or manifest.gate.status == "unusable":
        problems.append(f"baseline {baseline}: it did not finish with a usable result")
    if manifest.profile.judge_hash != judge_hash(profile):
        problems.append(f"baseline {baseline}: it was judged with another judge_hash, so its scores do not compare")
    return problems


def estimate_llm_calls(store: Store, run_ids: Sequence[str], dataset: DatasetVersion, profile: Profile) -> int:
    """An upper bound of the judge calls: no cache hits, every generation judge on every answered case.

    Fact support asks once per chunk and ``FACT_SUPPORT_BATCH`` facts.
    """

    try:
        facts: dict[str, ReferenceFacts] = {
            f.case_id: f for f in store.read_reference_facts(dataset.name, dataset.version)
        }
    except NotFound:
        facts = {}
    names: set[str] = {JUDGEMENT_OF[n] for n in profile.judgements}
    total: int = 0
    for run_id in run_ids:
        for case_id in store.list_trajectory_ids(run_id):
            if case_id in dataset.excluded:
                continue
            trajectory: Trajectory = store.read_trajectory(run_id, case_id)
            turn = trajectory.final_turn()
            if turn is None:
                continue
            reference: ReferenceFacts | None = facts.get(case_id)
            live: int = sum(1 for f in reference.facts if f.review != "deleted") if reference else 0
            if "fact_support" in names and live:
                chunks: int = len({c.key for c in turn.chunks})
                total += chunks * math.ceil(live / FACT_SUPPORT_BATCH)
            if turn.is_answered():
                total += sum(CALLS_PER_ANSWER.get(name, 0) for name in names)
    return total


def estimate_decision_calls(store: Store, run_ids: Sequence[str], dataset: DatasetVersion, profile: Profile) -> int:
    """An upper bound of the decider requests: a request per passage, six for the answer-level questions and the claims,
    twice that when a judgement has a second opinion."""

    answer_level: int = 6
    second: int = 2 if any(j.second_opinion for j in profile.judgements.values()) else 1
    total: int = 0
    for run_id in run_ids:
        for case_id in store.list_trajectory_ids(run_id):
            if case_id in dataset.excluded:
                continue
            turn = store.read_trajectory(run_id, case_id).final_turn()
            if turn is None:
                continue
            total += second * (len({c.key for c in turn.chunks}) + (answer_level if turn.is_answered() else 0))
    return total


async def check_gateway(
    settings: GatewaySettings,
    models: Sequence[str],
    canary: Callable[[], Awaitable[None]] | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[str]:
    """The proxy answers, the key is accepted, every model is listed, and one structured call works."""

    url: str = settings.base_url.rstrip("/") + "/v1/models"
    try:
        async with httpx.AsyncClient(transport=transport, timeout=settings.timeout_s) as client:
            response: httpx.Response = await client.get(url, headers={"Authorization": f"Bearer {settings.key}"})
    except httpx.HTTPError as error:
        return [f"gateway: it does not answer ({type(error).__name__})"]
    if response.status_code in (401, 403):
        return [f"gateway: it refused the key in {settings.key_env}"]
    if response.status_code != 200:
        return [f"gateway: /v1/models answered {response.status_code}"]
    try:
        listed: set[str] = {str(item["id"]) for item in response.json()["data"]}
    except (ValueError, KeyError, TypeError):
        return ["gateway: /v1/models gave an answer that is not a model list"]
    problems: list[str] = [f"gateway: the model {name} is not listed" for name in models if name not in listed]
    if problems or canary is None:
        return problems
    try:
        await canary()
    except Exception as error:  # noqa: BLE001 - any failure of the canary refuses the run
        if isinstance(error, SafeMessage):  # a message that is known to hold no content
            return [f"canary: {error}"]
        return [f"canary: a structured-output call failed ({type(error).__name__})"]
    return []


async def run_preflight(
    *,
    store: Store,
    profile: Profile,
    run_ids: Sequence[str],
    run_type: RunType,
    baseline: str | None = None,
    gateway: Callable[[], Awaitable[list[str]]] | None = None,
    extra_warnings: Sequence[str] = (),
    extra_problems: Sequence[str] = (),
) -> Preflight:
    """All the checks, store checks first so that a bad request is refused without a network call."""

    result: Preflight = Preflight(warnings=list(extra_warnings), problems=list(extra_problems))
    result.problems += check_profile_for_judging(profile, run_type)
    run_problems, run_warnings, dataset = check_runs(store, profile, run_ids, run_type)
    result.problems += run_problems
    result.warnings += run_warnings
    result.problems += check_baseline(store, profile, baseline)
    result.problems += check_calibration(store, profile, run_type)
    if result.problems:
        return result
    assert dataset is not None
    result.estimated_llm_calls = estimate_llm_calls(store, run_ids, dataset, profile)
    budget: int | None = profile.budgets.llm_calls
    if budget is not None and result.estimated_llm_calls > budget:
        result.problems.append(
            f"budget: an upper bound of {result.estimated_llm_calls} judge calls exceeds llm_calls {budget}"
        )
    if decision_models(profile):
        result.estimated_decision_calls = estimate_decision_calls(store, run_ids, dataset, profile)
        decision_budget: int | None = profile.budgets.decision_calls
        if decision_budget is not None and result.estimated_decision_calls > decision_budget:
            result.problems.append(
                f"budget: an upper bound of {result.estimated_decision_calls} decision calls exceeds "
                f"decision_calls {decision_budget}"
            )
    if result.problems or gateway is None:
        return result
    result.problems += await gateway()
    return result


__all__ = [
    "JUDGEMENT_OF",
    "Preflight",
    "check_baseline",
    "check_gateway",
    "check_profile_for_judging",
    "check_runs",
    "decision_models",
    "estimate_decision_calls",
    "expected_checkpoints",
    "match_problems",
    "estimate_llm_calls",
    "check_calibration",
    "check_decision_steps",
    "judgements_of",
    "llm_models",
    "run_preflight",
    "scarce_models",
]
