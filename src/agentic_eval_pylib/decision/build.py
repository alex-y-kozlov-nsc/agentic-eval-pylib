"""Building the judges of a profile: the LLM judges, or the cascade when a judgement has a decision step.

``build_judges`` is what an app calls. It reads the profile, makes one model object per model name with one limiter
shared by all (so ``gateway.limits`` holds across judgements), and returns the judges with the model objects whose usage
the run records. ``decider_canary`` is the preflight check of a decision model: a fixed question with a known answer,
repeated while the model starts (the deciders run on a schedule, and a cold start takes about five minutes).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

from strands.decisions import Question

from ..errors import SafeMessage
from ..judge import GatewayJudgeModel, LlmJudges, Prompts, VerdictCache
from ..judge.preflight import llm_models
from ..llm import ConcurrencyLimiter, GatewayAuthError, GatewaySettings, SystemOneDecisionModel
from ..profile import Profile
from ..store import NotFound, Store
from .cascade import DecisionConfig
from .judges import PROFILE_NAME, UNAVAILABLE, CascadeJudges, Decider

NEVER: tuple[float, float] = (-1.0, -1.0)  # a band that no probability is in: nothing escalates
CANARY_STATE: str = "Arithmetic."
CANARY_QUESTION: dict[str, Question] = {"canary": {"question": "Is 2 + 2 equal to 4?", "choices": "boolean"}}


class DeciderNotReady(SafeMessage, RuntimeError):
    """The decision model did not answer the canary in time, or answered it wrongly."""


@dataclass
class JudgeParts:
    judges: LlmJudges
    llm_model: GatewayJudgeModel
    deciders: dict[str, SystemOneDecisionModel] = field(default_factory=dict)


def decision_configs(profile: Profile) -> dict[str, DecisionConfig]:
    """The decision step of every judgement that has one, by its name in the profile."""

    return {
        name: config
        for name, judgement in profile.judgements.items()
        if (config := DecisionConfig.of(judgement)) is not None
    }


def departments_of(store: Store, profile: Profile) -> list[str]:
    """The departments that the dataset's contact and mixed answers expect: the options of the routing question."""

    try:
        facts = store.read_reference_facts(profile.dataset.name, profile.dataset.version)
    except NotFound:
        return []
    return sorted({f.expected_department for f in facts if f.expected_department})


def raw_configs(configs: dict[str, DecisionConfig]) -> dict[str, DecisionConfig]:
    """The same decision steps with bands that never escalate and no second opinion: a calibration wants every decider's
    own probabilities, and the LLM's verdict next to each (the audit)."""

    return {name: replace(config, band=NEVER, second_opinion=None) for name, config in configs.items()}


def build_judges(
    profile: Profile,
    gateway: GatewaySettings,
    store: Store,
    *,
    departments: list[str] | None = None,
    calibration: bool = False,
    prompts: Prompts | None = None,
) -> JudgeParts:
    """One LLM model serves every judgement (the preflight refuses a profile with two). Deciders are by LiteLLM name."""

    names: list[str] = llm_models(profile)
    limiter: ConcurrencyLimiter = ConcurrencyLimiter(gateway.limits)
    model: GatewayJudgeModel = GatewayJudgeModel(gateway, names[0] if names else "unset", limiter=limiter)
    cache: VerdictCache = VerdictCache(store)
    width: int = gateway.limits.get(model.model_name) or 8
    configs: dict[str, DecisionConfig] = decision_configs(profile)
    if calibration:
        configs = raw_configs(configs)
    if not configs:
        return JudgeParts(LlmJudges(model, prompts, cache=cache, concurrency=width), model)
    wanted: set[str] = {c.model for c in configs.values()} | {
        c.second_opinion for c in configs.values() if c.second_opinion
    }
    deciders: dict[str, SystemOneDecisionModel] = {
        name: SystemOneDecisionModel(gateway, name, limiter=limiter) for name in sorted(wanted)
    }
    judges: CascadeJudges = CascadeJudges(
        model, deciders, configs, departments=departments_of(store, profile) if departments is None else departments,
        cache=cache, concurrency=width, audit_sample=1.0 if calibration else profile.audit_sample,
        prompts=prompts,
    )  # fmt: skip
    return JudgeParts(judges, model, deciders)


def verify_checkpoint(model: str, answered: str, expected: set[str]) -> None:
    """A decision model must answer as the checkpoint that its calibration names.

    Another checkpoint is another model, and the calibration does not hold for it. Raises ``DeciderNotReady``.
    Nothing is checked when no record names a checkpoint.
    """

    if expected and answered not in expected:
        raise DeciderNotReady(
            f"{model} answered as the checkpoint {answered or 'unknown'}; "
            f"its calibration names {', '.join(sorted(expected))}"
        )


async def decider_canary(
    decider: Decider,
    *,
    wait_s: float = 600.0,
    interval_s: float = 15.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> str:
    """Ask a question with a known answer until the decider answers it. Raises ``DeciderNotReady``.

    A decider that is starting (or scaled to zero outside its schedule) fails the request: the canary tries again every
    ``interval_s`` seconds for up to ``wait_s``. A refused key raises ``GatewayAuthError`` at once. A decider that
    answers "no" to the arithmetic question is not the model that the calibration names, and fails at once. Returns the
    checkpoint that answered, as the response reports it.
    """

    deadline: float = monotonic() + wait_s
    while True:
        answer: Any = None
        try:
            answer = await decider.ask(CANARY_STATE, CANARY_QUESTION)
        except GatewayAuthError:
            raise
        except UNAVAILABLE:
            if monotonic() >= deadline:
                raise DeciderNotReady(f"{decider.model} did not answer within {wait_s:.0f} seconds") from None
            await sleep(interval_s)
            continue
        if answer.answers.get("canary") is not True:
            raise DeciderNotReady(f"{decider.model} gave a wrong answer to the canary question")
        return str(answer.metadata.model_id or "")  # the checkpoint that answered


__all__ = [
    "DeciderNotReady",
    "JudgeParts",
    "PROFILE_NAME",
    "build_judges",
    "decider_canary",
    "verify_checkpoint",
    "decision_configs",
    "departments_of",
]
