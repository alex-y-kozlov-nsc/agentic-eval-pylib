"""A scripted decision model for tests and notebooks: probabilities from a function, with no network.

It satisfies what the cascade needs of a decider (``decision.judges.Decider``): ``model``, ``ask`` and ``ask_scale``.
The function gets the state text and the question id and returns P(true); a choice question gets its first option
with the probability that ``top`` returns. It counts its requests like the real client.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from strands.decisions import DecisionMetadata, DecisionResult, Question
from strands.types.exceptions import ModelThrottledException

from ..llm import UsageMeter


class ScriptedDecider:
    def __init__(
        self,
        model: str,
        noul: Callable[[str, str], float],
        *,
        checkpoint: str | None = None,
        top: Callable[[str, str], float] | None = None,
    ) -> None:
        self._model: str = model
        self._noul: Callable[[str, str], float] = noul
        self._top: Callable[[str, str], float] = top or (lambda _state, _qid: 0.8)
        self._checkpoint: str = checkpoint or f"scripted-checkpoint-of-{model}"
        self.meter: UsageMeter = UsageMeter()
        self.requests: list[tuple[str, tuple[str, ...]]] = []  # the state's first line and the question ids
        self.unavailable: bool = False

    @property
    def model(self) -> str:
        return self._model

    @property
    def model_name(self) -> str:
        return self._model

    async def ask(self, state: str, questions: dict[str, Question]) -> DecisionResult:
        if self.unavailable:
            raise ModelThrottledException("the scripted decider is switched off")
        self.meter.calls += 1
        self.requests.append((state.splitlines()[0], tuple(questions)))
        answers: dict[str, Any] = {}
        probabilities: dict[str, dict[str, float]] = {}
        confidence: dict[str, float] = {}
        for qid, question in questions.items():
            choices: Any = question["choices"]
            if choices == "boolean":
                p: float = self._noul(state, qid)
                answers[qid], probabilities[qid], confidence[qid] = (
                    p >= 0.5,
                    {"true": p, "false": 1 - p},
                    abs(2 * p - 1),
                )
            else:
                names: list[str] = list(choices)
                top: float = self._top(state, qid)
                rest: float = (1 - top) / max(len(names) - 1, 1)
                probabilities[qid] = {n: (top if n == names[0] else rest) for n in names}
                answers[qid], confidence[qid] = names[0], top
        return DecisionResult(
            answers=answers,
            metadata=DecisionMetadata(
                latency_ms=1, provider_name="scripted", model_id=self._checkpoint, probabilities=probabilities,
                confidence=confidence,
            ),
        )  # fmt: skip

    async def ask_scale(self, state: str, instructions: str, levels: list[str]) -> Any:
        raise NotImplementedError("the scripted decider has no native scale")
