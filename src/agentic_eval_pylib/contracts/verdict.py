"""Verdicts and case results: what the judges decided, whichever implementation decided it."""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, Field

from .base import Contract, Versioned
from .dataset import CaseId, PromptRef

Tier = Literal["deterministic", "decision", "llm", "human"]
JudgeImpl = Literal["ours", "langfuse"]
VerdictStatus = Literal["ok", "not_applicable", "could_not_evaluate"]
Scalar = bool | int | float | str


class PathStep(Contract):
    """One step of the path a question took through the tiers (``judging.md``, section 4)."""

    tier: Tier
    model: str | None = None
    probability: float | None = Field(default=None, ge=0, le=1)
    band: tuple[float, float] | None = None
    decided: bool = True  # False: this step was unsure and the question went to the next tier
    reason: Literal["in_band", "disagreement", "no_calibration", "generative", "unavailable"] | None = None


class Verdict(Contract):
    """One decision about one subject (a case, a fact, a claim). ``reason`` and ``quote`` can hold HR text."""

    judgement: str  # for example fact_coverage, contradiction, correctness, contact_routing
    subject: str | None = None  # a fact id, a claim index, or None for the whole answer
    status: VerdictStatus = "ok"
    value: Scalar | None = None
    probability: float | None = Field(default=None, ge=0, le=1)
    tier: Tier
    model: str | None = None
    impl: JudgeImpl = "ours"
    path: list[PathStep] = Field(default_factory=list)
    prompt: PromptRef | None = None
    rubric: str | None = None  # the version of a decision-model rubric
    reason: str | None = None
    quote: str | None = None
    source: str | None = None  # the chunk key or file the verdict relies on (a supporting chunk of a fact or claim)
    error: str | None = None  # a short, content-free message when status is could_not_evaluate


class CaseResult(Versioned):
    """``judgements/<judge run id>/cases/<run id>/<case id>.json``: all verdicts and metrics of one case."""

    judge_run_id: str
    run_id: str
    case_id: CaseId
    verdicts: list[Verdict] = Field(default_factory=list)
    metrics: dict[str, Scalar | None] = Field(default_factory=dict)  # None: not applicable to this case
    pass_conditions: dict[str, bool] = Field(default_factory=dict)  # the named conditions of the pass policy
    passed: bool | None = None  # None: the case could not be judged
    could_not_evaluate: list[str] = Field(default_factory=list)  # judgements that failed to produce a verdict


class VerdictCacheEntry(Versioned):
    """``verdicts/<first 2 hex>/<key>.json``: the verdicts one judge call produced, stored under the hash of its inputs.

    The key is the content hash of everything that decides the answer: the judgement, the normalized inputs, the model,
    the question form and the hash of the prompt or rubric. The same inputs therefore always find the same entry.
    """

    key: str
    verdicts: list[Verdict] = Field(default_factory=list)
    created_at: AwareDatetime
