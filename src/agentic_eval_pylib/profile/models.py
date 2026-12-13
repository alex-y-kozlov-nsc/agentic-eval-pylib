"""The evaluation profile: everything that makes a run, as validated configuration.

Thresholds, the pass policy, the judges and their models, the gates and the budgets live here, never in code. The shape
follows the example of ``configuration-and-data.md``. Secrets never appear in a profile, only the names of the
environment variables that hold them.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from ..contracts import AnswerType, CalibrationTargets, Contract, ProfileRef, Versioned
from .hashes import collect_hash, judge_hash

# name@version or name@label
PromptSpec = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+$")]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]*$")]
Band = tuple[float, float]

JudgementName = Literal[
    "fact_coverage", "fact_support", "contradiction", "correctness", "faithfulness", "contact_routing"
]
Form = Literal["noul", "choice", "scale"]
ConditionName = Literal[
    "correctness", "no_contradiction", "coverage", "department_correct", "retrieval", "faithfulness"
]
JudgeChoice = Literal["ours", "langfuse", "both"]
Source = Literal["s3", "langfuse"]
Sink = Literal["s3", "langfuse"]
Bound = Literal["point", "ci_lower_95", "ci_upper_95"]
Policy = dict[AnswerType, list[ConditionName]]


def _check_band(band: Band | None) -> Band | None:
    if band is not None and not (0.0 <= band[0] < band[1] <= 1.0):
        raise ValueError("a band is two probabilities with 0 <= low < high <= 1")
    return band


class DatasetSpec(Contract):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class TargetSpec(Contract):
    environment: str = Field(min_length=1)
    url: str = Field(pattern=r"^https?://\S+$")
    request_timeout_s: float = Field(default=300.0, gt=0)
    max_clarifications: int = Field(default=3, ge=0)


class CollectSpec(Contract):
    concurrency: int = Field(default=2, ge=1)
    trajectory_source: Literal["sse_eval_trace", "langfuse"] = "sse_eval_trace"
    repeats: int = Field(default=1, ge=1)


def _sinks() -> list[Sink]:
    return ["s3"]


class JudgeOverride(Contract):
    """Use another judge implementation for one judgement. A Langfuse judge needs the evaluator it should run."""

    judge: JudgeChoice
    evaluator: PromptSpec | None = None  # name@version of the Langfuse evaluator


class JudgingSpec(Contract):
    judge: JudgeChoice = "ours"
    source: Source = "s3"
    snapshot: bool = True  # copy what was read into S3 first, so that the input is frozen
    sinks: list[Sink] = Field(default_factory=_sinks, min_length=1)
    overrides: dict[str, JudgeOverride] = Field(default_factory=dict)


class GatewaySpec(Contract):
    base_url: str = Field(pattern=r"^https?://\S+$")
    key_env: EnvName
    limits: dict[str, int] = Field(default_factory=dict)  # LiteLLM model_name -> concurrent requests

    @field_validator("limits")
    @classmethod
    def _positive(cls, limits: dict[str, int]) -> dict[str, int]:
        if any(v < 1 for v in limits.values()):
            raise ValueError("a concurrency limit is at least 1")
        return limits


class DecisionStep(Contract):
    model: str = Field(min_length=1)
    form: Form
    levels: int | None = Field(default=None, ge=2, le=10)  # for a scale question
    calibration: str = ""  # the id of the calibration record that justifies using this model first
    band: Band | None = None

    _band = field_validator("band")(_check_band)

    @model_validator(mode="after")
    def _scale_has_levels(self) -> Self:
        if self.form == "scale" and self.levels is None:
            raise ValueError("a scale question needs levels")
        return self


class LlmStep(Contract):
    model: str = Field(min_length=1)
    prompt: PromptSpec


class SecondOpinion(Contract):
    model: str = Field(min_length=1)


class Judgement(Contract):
    decision: DecisionStep | None = None
    llm: LlmStep | None = None
    second_opinion: SecondOpinion | None = None
    claims: LlmStep | None = None  # faithfulness: the step that extracts the claims of the answer

    @model_validator(mode="after")
    def _has_a_judge(self) -> Self:
        if self.decision is None and self.llm is None:
            raise ValueError("a judgement needs a decision step, an llm step, or both")
        if self.second_opinion is not None and self.decision is None:
            raise ValueError("a second opinion needs a decision step")
        return self


class AnswererStep(Contract):
    tier: Literal["decision", "llm"]
    model: str = Field(min_length=1)
    band: Band | None = None
    prompt: PromptSpec | None = None

    _band = field_validator("band")(_check_band)

    @model_validator(mode="after")
    def _tier_rules(self) -> Self:
        if self.tier == "llm" and self.prompt is None:
            raise ValueError("an llm step needs a prompt")
        return self


class AnswererSpec(Contract):
    """The simulated user: a decider picks among offered options, an LLM writes a short value."""

    options: AnswererStep
    values: AnswererStep


class Thresholds(Contract):
    correctness_pass_level: int = Field(default=4, ge=1, le=5)
    coverage: float = Field(default=0.8, ge=0, le=1)
    retrieval_fact_recall_at_ctx: float | None = Field(default=None, ge=0, le=1)
    faithfulness_supported_share: float | None = Field(default=None, ge=0, le=1)


class Gate(Contract):
    """One condition on an aggregated metric. Exactly one of ``min``, ``max`` and ``max_drop`` is set."""

    metric: str = Field(pattern=r"^[a-z][a-z0-9_.]*$")
    min: float | None = None
    max: float | None = None
    max_drop: float | None = Field(default=None, ge=0)
    use: Bound = "point"
    against: Literal["baseline"] | None = None
    paired: bool = False

    @model_validator(mode="after")
    def _one_condition(self) -> Self:
        set_count: int = sum(v is not None for v in (self.min, self.max, self.max_drop))
        if set_count != 1:
            raise ValueError("a gate sets exactly one of min, max and max_drop")
        if self.max_drop is not None and self.against != "baseline":
            raise ValueError("a max_drop gate compares against the baseline")
        return self


class Budgets(Contract):
    llm_calls: int | None = Field(default=None, ge=0)
    decision_calls: int | None = Field(default=None, ge=0)
    wall_minutes: int | None = Field(default=None, ge=1)
    # The circuit breaker of the Test User: stop when more than this share of the last N cases failed to collect.
    breaker_window: int = Field(default=20, ge=2)
    breaker_failure_share: float = Field(default=0.2, gt=0, le=1)
    # The Judge: a run with a larger share of cases that could not be judged is unusable, not failed.
    judging_error_limit: float = Field(default=0.05, ge=0, le=1)


class LangfuseSettings(Contract):
    enabled: bool = False
    host_env: EnvName = "LANGFUSE_HOST"
    project: str | None = None


class ObservabilitySpec(Contract):
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    datadog_metrics: bool = False


class PromptsSpec(Contract):
    """Where the nine managed prompts come from, and which versions a run used.

    ``source: packaged`` uses the copies in the image (offline, tests). ``source: langfuse`` fetches each prompt by
    ``label``, or by the version in ``pins``, and falls back to the image copy when Langfuse cannot serve it and
    ``fallback`` is true. ``pins`` and ``hashes`` are filled by the plan step from what the run actually used, so that
    the profile in a manifest says which text it was; a hash that does not match the text refuses the run.
    """

    source: Literal["packaged", "langfuse"] = "packaged"
    label: str = Field(default="production", min_length=1)
    fallback: bool = True
    pins: dict[str, int] = Field(default_factory=dict)  # prompt name -> Langfuse version
    hashes: dict[str, str] = Field(default_factory=dict)  # prompt name -> sha256 of the text used

    @field_validator("pins")
    @classmethod
    def _positive_versions(cls, pins: dict[str, int]) -> dict[str, int]:
        if any(v < 1 for v in pins.values()):
            raise ValueError("a prompt version is at least 1")
        return pins


class CalibrationSpec(Contract):
    """When a decision model may be used, and when it is taken off again. Not part of either hash."""

    targets: CalibrationTargets = Field(default_factory=CalibrationTargets)
    allow_provisional: bool = False  # accept a record made from the LLM's labels instead of people's
    drift_min_agreement: float = Field(default=0.9, ge=0, le=1)  # the audited decisions that must agree with the LLM


class ReportSpec(Contract):
    """What the reports compare with. Not part of either hash: a report is a view of verdicts, not a verdict."""

    accuracy_target: float = Field(default=0.85, ge=0, le=1)  # the business report's target for the pass rate


class Profile(Versioned):
    """A run, fully described. Two hashes decide what is comparable (see ``hashes.py``)."""

    profile: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    suite: str = Field(pattern=r"^[A-Za-z0-9_.-]+@[0-9]+$")
    dataset: DatasetSpec
    target: TargetSpec
    collect: CollectSpec = Field(default_factory=CollectSpec)
    judging: JudgingSpec = Field(default_factory=JudgingSpec)
    gateway: GatewaySpec
    answerer: AnswererSpec
    judgements: dict[JudgementName, Judgement] = Field(default_factory=dict)
    extras: list[str] = Field(default_factory=list)  # names of extra quality judgements, for example helpfulness
    audit_sample: float = Field(default=0.0, ge=0, le=1)  # share of decision-tier verdicts that an LLM also judges
    thresholds: Thresholds = Field(default_factory=Thresholds)
    pass_policy: dict[AnswerType, list[ConditionName]]
    slices: list[str] = Field(default_factory=lambda: ["overall"])
    gates: list[Gate] = Field(default_factory=list)
    budgets: Budgets = Field(default_factory=Budgets)
    observability: ObservabilitySpec = Field(default_factory=ObservabilitySpec)
    prompts: PromptsSpec = Field(default_factory=PromptsSpec)
    report: ReportSpec = Field(default_factory=ReportSpec)
    calibration: CalibrationSpec = Field(default_factory=CalibrationSpec)

    @field_validator("pass_policy")
    @classmethod
    def _policy_is_complete(cls, policy: Policy) -> Policy:
        missing: list[str] = [t for t in ("documented", "contact", "mixed") if not policy.get(t)]
        if missing:
            raise ValueError(f"the pass policy needs conditions for: {', '.join(missing)}")
        return policy

    @property
    def collect_hash(self) -> str:
        return collect_hash(self)

    @property
    def judge_hash(self) -> str:
        return judge_hash(self)

    def ref(self) -> ProfileRef:
        return ProfileRef(name=self.profile, collect_hash=self.collect_hash, judge_hash=self.judge_hash)
