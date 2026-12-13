"""Run and judge manifests: what a run was, so that it can be compared, repeated and explained."""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, Field

from .base import Contract, Versioned
from .dataset import PromptRef

RunType = Literal["smoke", "full", "rejudge", "compare", "calibration", "monitor", "scheduled", "gate"]
RunState = Literal["planned", "running", "finished", "stopped", "failed"]
GateStatus = Literal["pass", "fail", "inconclusive", "unusable"]
Source = Literal["s3", "langfuse"]
Sink = Literal["s3", "langfuse"]
JudgeChoice = Literal["ours", "langfuse", "both"]

# The exit codes of a gate result (``execution-protocol.md``, section 7).
GATE_EXIT_CODES: dict[str, int] = {"pass": 0, "fail": 1, "unusable": 2, "inconclusive": 3}


def _default_sinks() -> list[Sink]:
    return ["s3"]


class ProfileRef(Contract):
    """Which profile a run used. The two hashes decide what is comparable: same ``judge_hash``, comparable scores."""

    name: str
    collect_hash: str
    judge_hash: str


class DatasetRef(Contract):
    name: str
    version: str
    content_hash: str | None = None


class ModelUse(Contract):
    """What one LiteLLM ``model_name`` did in a run. ``upstream_model`` is what the server reported."""

    model_name: str
    upstream_model: str | None = None
    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class RunManifest(Versioned):
    """``runs/<run id>/manifest.json``: written at plan time and completed when the Test User finishes."""

    run_id: str
    run_type: RunType
    state: RunState = "planned"
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    started_by: str = ""
    job_id: str | None = None
    suite: str = ""  # the suite and its version, from the profile
    profile: ProfileRef
    dataset: DatasetRef
    code_version: str = ""
    target_url: str = ""
    environment: str = ""
    app_versions: list[str] = Field(default_factory=list)
    prompts: list[PromptRef] = Field(default_factory=list)
    models: list[ModelUse] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)  # cases, finished, retried, and one count per failure class
    stop_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


class GateCheck(Contract):
    """One gate of the profile, evaluated after aggregation, with the interval bound it used."""

    metric: str
    comparison: Literal["min", "max", "max_drop"]
    threshold: float
    observed: float | None = None
    bound: Literal["point", "ci_lower_95", "ci_upper_95"] = "point"
    passed: bool | None = None  # None: inconclusive (the interval contains the threshold)
    note: str = ""  # why a check could not be decided (no baseline given, no cases): ids and counts, never content


class GateResult(Contract):
    status: GateStatus
    checks: list[GateCheck] = Field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return GATE_EXIT_CODES[self.status]


class JudgeManifest(Versioned):
    """``judgements/<judge run id>/manifest.json``: one judging run over one or more collect runs."""

    judge_run_id: str
    run_ids: list[str] = Field(min_length=1)
    state: RunState = "planned"
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    started_by: str = ""
    job_id: str | None = None
    profile: ProfileRef
    dataset: DatasetRef
    judge: JudgeChoice = "ours"
    source: Source = "s3"
    sinks: list[Sink] = Field(default_factory=_default_sinks)
    code_version: str = ""
    prompts: list[PromptRef] = Field(default_factory=list)
    models: list[ModelUse] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    judging_error_rate: float | None = Field(default=None, ge=0, le=1)
    stop_reason: str | None = None  # why the run stopped or was refused: a rule name, never content
    baseline: str | None = None  # the judge run id that paired gates compare with
    reports: list[str] = Field(default_factory=list)  # the files under reports/ that the run rendered
    gate: GateResult | None = None
    warnings: list[str] = Field(default_factory=list)


JobKind = Literal["collect", "judge"]


class JobStatus(Versioned):
    """``jobs/<job id>/status.json``: the progress of one Job. It never holds a token or any content."""

    job_id: str
    kind: JobKind
    run_id: str | None = None  # the collect run, or the first judged run
    state: RunState = "planned"
    phase: str = "queued"
    detail: str = ""  # for example "ran 12/144 cases"
    created_at: AwareDatetime
    updated_at: AwareDatetime
    error: str | None = None  # a short, content-free message
    outputs: dict[str, str] = Field(default_factory=dict)  # name -> store key
