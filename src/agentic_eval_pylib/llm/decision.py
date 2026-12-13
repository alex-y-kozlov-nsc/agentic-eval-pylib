"""``SystemOneDecisionModel``: a Strands ``DecisionModel`` that asks the Strands Decider through LiteLLM.

LiteLLM serves ``POST /v1/systemone`` and routes by the ``model`` field to a decider (``strands-decider-e4b``, ...).
This class implements only the public ``DecisionModel`` base, with its own transport, so it does not depend on a
private Strands module. The wire format is the one of the System One API: a boolean question is a ``noul`` question
(an answer is a probability), a question with choices is a ``choice`` question. A scale is asked as choices
(``"0"``..``"4"``) and the caller computes the expected level from the probabilities, as ``TypedRubricEvaluator``
does.

Errors map onto Strands' own exceptions so that Strands Evals handles them as usual: throttling (429, 503, 529)
retries, 413 is a context overflow, a malformed answer is a ``StructuredOutputException``. A refused key is
``GatewayAuthError``. No message holds the key, the state or an answer.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx
from strands.decisions import DecisionInput, DecisionMetadata, DecisionModel, DecisionResult, Question, Uncertain
from strands.types.event_loop import Usage
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
    StructuredOutputException,
)

from .errors import GatewayAuthError, GatewayError
from .limits import ConcurrencyLimiter
from .retry import retry_async
from .settings import GatewaySettings
from .usage import UsageMeter

PROVIDER_NAME: str = "litellm"
_THROTTLED: frozenset[int] = frozenset({429, 503, 529})
_PROBABILITY_TOLERANCE: float = 1e-6
_ROUNDING_TOLERANCE: float = 5e-5  # the decider rounds each probability to 4 decimals


class SystemOneDecisionModel(DecisionModel):
    def __init__(
        self,
        settings: GatewaySettings,
        model: str,
        *,
        limiter: ConcurrencyLimiter | None = None,
        default_min_confidence: float = 0.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a LiteLLM model name")
        self._settings: GatewaySettings = settings
        self._model: str = model
        self._limiter: ConcurrencyLimiter = limiter or ConcurrencyLimiter(settings.limits)
        self._default_min_confidence: float = default_min_confidence
        self._client: httpx.AsyncClient | None = client
        self.meter: UsageMeter = UsageMeter()

    @property
    def model(self) -> str:
        return self._model

    @property
    def model_name(self) -> str:
        """The LiteLLM name, under the name the usage of every model is listed by."""

        return self._model

    async def _ask(self, state: DecisionInput, questions: dict[str, Question], **kwargs: Any) -> DecisionResult:
        started: float = time.perf_counter()
        self.meter.calls += 1
        payload: dict[str, Any] = await self._request(state, _to_wire(questions))
        parsed = _parse(payload, questions, self._default_min_confidence)
        self._count(parsed.usage, parsed.model_id)
        return DecisionResult(
            answers=parsed.answers,
            usage=parsed.usage,
            metadata=DecisionMetadata(
                latency_ms=round((time.perf_counter() - started) * 1000),
                provider_name=PROVIDER_NAME,
                model_id=parsed.model_id,
                probabilities=parsed.probabilities,
                confidence=parsed.confidence,
            ),
        )

    def _count(self, usage: Usage | None, upstream_model: str) -> None:
        self.meter.add(
            input_tokens=usage["inputTokens"] if usage else 0,
            output_tokens=usage["outputTokens"] if usage else 0,
            upstream_model=upstream_model,
        )

    async def ask_scale(self, state: DecisionInput, instructions: str, levels: list[str]) -> ScaleResult:
        """Ask one scale question with the decider's native ``score`` type.

        ``levels`` are the labels from lowest to highest. The decider returns the expected level (a position, from 0 to
        ``len(levels) - 1``) and the probability of each label. Strands' ``Question`` cannot express a scale, so this is
        a method of its own.
        """

        if len(levels) < 2 or len(set(levels)) != len(levels) or not all(level.strip() for level in levels):
            raise ValueError("a scale needs at least two distinct, non-empty levels")
        started: float = time.perf_counter()
        self.meter.calls += 1
        wire: dict[str, dict[str, Any]] = {"scale": {"type": "score", "instructions": instructions, "criteria": levels}}
        payload: dict[str, Any] = await self._request(state, wire)
        result: ScaleResult = _parse_scale(payload, levels)
        self._count(result.usage, result.model_id)
        result.latency_ms = round((time.perf_counter() - started) * 1000)
        return result

    async def _request(self, state: DecisionInput, wire: dict[str, dict[str, Any]]) -> dict[str, Any]:
        body: str = json.dumps(
            {"model": self._model, "state": state, "questions": wire},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        async with self._limiter.slot(self._model):
            return await retry_async(
                lambda: self._post(body),
                attempts=self._settings.max_attempts,
                retry_on=(ModelThrottledException, httpx.TransportError),
                base_delay_s=self._settings.retry_base_delay_s,
            )

    async def _post(self, body: str) -> dict[str, Any]:
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._settings.key}",
            "Content-Type": "application/json",
        }
        if self._client is not None:
            response: httpx.Response = await self._client.post(
                self._settings.system_one_url, headers=headers, content=body, timeout=self._settings.timeout_s
            )
        else:  # created per call: a client kept across calls breaks when it is reused over separate event loops
            async with httpx.AsyncClient(timeout=self._settings.timeout_s) as client:
                response = await client.post(self._settings.system_one_url, headers=headers, content=body)
        return self._read(response)

    def _read(self, response: httpx.Response) -> dict[str, Any]:
        status: int = response.status_code
        where: str = f"{self._model} through the gateway"
        if status in (401, 403):
            raise GatewayAuthError(
                f"the gateway refused the key for {where} (HTTP {status}); check the key in {self._settings.key_env}"
            )
        if status in _THROTTLED:
            raise ModelThrottledException(f"{where} is busy or unavailable (HTTP {status})")
        if status == 413:
            raise ContextWindowOverflowException(f"the state is too long for {where} (HTTP 413)")
        if not response.is_success:
            raise GatewayError(f"decision request to {where} failed (HTTP {status})")
        try:
            payload: Any = json.loads(response.text, parse_constant=_reject_constant)
        except ValueError as exc:
            raise StructuredOutputException(f"{where} returned a response that is not JSON") from exc
        if not isinstance(payload, dict):
            raise StructuredOutputException(f"{where} returned a response that is not an object")
        return payload


@dataclass
class ScaleResult:
    """The answer to a scale question: the expected level (a position in ``levels``) and how sure the decider is."""

    score: float
    confidence: float
    probabilities: dict[str, float]
    model_id: str
    usage: Usage | None
    latency_ms: int = 0


def _parse_scale(payload: dict[str, Any], levels: list[str]) -> ScaleResult:
    model: Any = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise StructuredOutputException("the decision response has no model")
    answers: Any = payload.get("answers")
    answer: Any = answers.get("scale") if isinstance(answers, dict) else None
    if not isinstance(answer, dict) or answer.get("type") != "score":
        raise StructuredOutputException("the decision response has no score answer")
    score: Any = answer.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise StructuredOutputException("the score must be a finite number")
    if not -_PROBABILITY_TOLERANCE <= score <= len(levels) - 1 + _PROBABILITY_TOLERANCE:
        raise StructuredOutputException("the score is outside the scale")
    raw: Any = answer.get("probabilities")
    if not isinstance(raw, dict) or set(raw) != set(levels):
        raise StructuredOutputException("the probabilities of the scale must name exactly the levels")
    probabilities: dict[str, float] = {level: _probability(raw[level], "probability of a level") for level in levels}
    if abs(sum(probabilities.values()) - 1) > _PROBABILITY_TOLERANCE + len(levels) * _ROUNDING_TOLERANCE:
        raise StructuredOutputException("the probabilities of the scale must sum to 1")
    return ScaleResult(
        score=float(score),
        confidence=_probability(answer.get("confidence"), "confidence of the scale"),
        probabilities=probabilities,
        model_id=model,
        usage=_usage(payload.get("usage")),
    )


def _reject_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _to_wire(questions: dict[str, Question]) -> dict[str, dict[str, Any]]:
    wire: dict[str, dict[str, Any]] = {}
    for question_id, question in questions.items():
        choices: Any = question["choices"]
        if choices == "boolean":
            wire[question_id] = {"type": "noul", "instructions": question["question"]}
        else:
            wire[question_id] = {
                "type": "choice",
                "instructions": question["question"],
                "criteria": {c: None for c in choices},
            }
    return wire


class _Parsed:
    def __init__(self) -> None:
        self.model_id: str = ""
        self.answers: dict[str, bool | str | Uncertain] = {}
        self.probabilities: dict[str, dict[str, float]] = {}
        self.confidence: dict[str, float] = {}
        self.usage: Usage | None = None


def _parse(payload: dict[str, Any], questions: dict[str, Question], default_min_confidence: float) -> _Parsed:
    out: _Parsed = _Parsed()
    model: Any = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise StructuredOutputException("the decision response has no model")
    out.model_id = model
    raw: Any = payload.get("answers")
    if not isinstance(raw, dict):
        raise StructuredOutputException("the decision response has no answers")
    for question_id, question in questions.items():
        if question_id not in raw or not isinstance(raw[question_id], dict):
            raise StructuredOutputException(f"the decision response has no answer for question {question_id}")
        answer: bool | str
        probabilities: dict[str, float]
        confidence: float
        if question["choices"] == "boolean":
            answer, probabilities, confidence = _noul(raw[question_id], question_id)
        else:
            answer, probabilities, confidence = _choice(raw[question_id], list(question["choices"]), question_id)
        unsure: bool = confidence < _min_confidence(question, default_min_confidence)
        out.answers[question_id] = Uncertain() if unsure else answer
        out.probabilities[question_id] = probabilities
        out.confidence[question_id] = confidence
    out.usage = _usage(payload.get("usage"))
    return out


def _min_confidence(question: Question, default: float) -> float:
    uncertainty: Any = question.get("uncertainty")
    if uncertainty is False:
        return 0.0
    if isinstance(uncertainty, dict) and uncertainty.get("min_confidence") is not None:
        return float(uncertainty["min_confidence"])
    return default


def _probability(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StructuredOutputException(f"{what} must be a probability between 0 and 1")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise StructuredOutputException(f"{what} must be a probability between 0 and 1")
    return float(value)


def _noul(answer: dict[str, Any], question_id: str) -> tuple[bool, dict[str, float], float]:
    if answer.get("type") != "noul":
        raise StructuredOutputException(f"the answer to boolean question {question_id} must have type noul")
    p: float = _probability(answer.get("noul"), f"noul of question {question_id}")
    return p >= 0.5, {"true": p, "false": 1 - p}, abs(2 * p - 1)


def _choice(answer: dict[str, Any], choices: list[str], question_id: str) -> tuple[str, dict[str, float], float]:
    if answer.get("type") != "choice":
        raise StructuredOutputException(f"the answer to choice question {question_id} must have type choice")
    selected: Any = answer.get("choice")
    if not isinstance(selected, str) or selected not in choices:
        raise StructuredOutputException(f"the answer to question {question_id} selected an unknown choice")
    raw: Any = answer.get("probabilities")
    if not isinstance(raw, dict) or set(raw) != set(choices):
        raise StructuredOutputException(f"the probabilities of question {question_id} must name exactly the choices")
    what: str = f"probability of question {question_id}"
    probabilities: dict[str, float] = {c: _probability(raw[c], what) for c in choices}
    tolerance: float = _PROBABILITY_TOLERANCE + len(choices) * _ROUNDING_TOLERANCE
    if abs(sum(probabilities.values()) - 1) > tolerance:
        raise StructuredOutputException(f"the probabilities of question {question_id} must sum to 1")
    if probabilities[selected] + _PROBABILITY_TOLERANCE < max(probabilities.values()):
        raise StructuredOutputException(f"the choice of question {question_id} must have the highest probability")
    return selected, probabilities, _probability(answer.get("confidence"), f"confidence of question {question_id}")


def _usage(value: Any) -> Usage | None:
    if not isinstance(value, dict):
        return None
    inputs: Any = value.get("input_tokens")
    outputs: Any = value.get("output_tokens")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (inputs, outputs)):
        return None
    return Usage(inputTokens=inputs, outputTokens=outputs, totalTokens=inputs + outputs)
