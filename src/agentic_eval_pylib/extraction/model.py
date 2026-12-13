"""The model behind fact extraction: a small protocol, and an implementation through the LiteLLM gateway.

``FactModel`` is what the extractor needs: a system prompt and a user message in, a raw dict with ``facts``,
``answer_type`` and ``expected_department`` out. Tests and offline notebooks use a fake. ``GatewayFactModel`` calls a
model through the gateway with Strands structured output (a forced tool call, which works for the Claude and Gemma
models on our proxy). Needs the ``strands`` extra.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .guards import ExtractionInvalid


class FactModel(Protocol):
    model_name: str

    async def extract(self, system: str, user: str) -> Mapping[str, Any]:
        """The raw ``facts``, ``answer_type`` and ``expected_department``; may raise ``ExtractionInvalid``."""


class ExtractionSchema(BaseModel):
    """The structure the model is asked to fill in."""

    facts: list[str] = Field(description="The golden answer as atomic statements, one claim each.")
    answer_type: Literal["documented", "contact", "mixed"]
    expected_department: str | None = Field(default=None, description="For contact and mixed answers; else null.")


class GatewayFactModel:
    def __init__(self, settings: Any, model_name: str, *, limiter: Any = None, temperature: float = 0.0) -> None:
        from ..llm import ConcurrencyLimiter  # imported here so that the guards work without the strands extra

        self.model_name: str = model_name
        self._settings: Any = settings
        self._limiter: Any = limiter or ConcurrencyLimiter(settings.limits)
        self._temperature: float = temperature

    async def extract(self, system: str, user: str) -> Mapping[str, Any]:
        from strands import Agent
        from strands.types.exceptions import StructuredOutputException

        from ..llm import make_model
        from ..llm.transport import STRUCTURED_OUTPUT_LIMITS, call_gateway

        async def attempt() -> Any:
            agent: Agent = Agent(
                model=make_model(
                    self._settings,
                    self.model_name,
                    temperature=self._temperature,
                    tool_choice={"type": "function", "function": {"name": ExtractionSchema.__name__}},  # force the call
                ),
                system_prompt=system,
                callback_handler=None,
            )  # a new Agent for every attempt: a failed one keeps its history
            async with self._limiter.slot(self.model_name):
                return await agent.invoke_async(
                    user,
                    structured_output_model=ExtractionSchema,
                    limits=STRUCTURED_OUTPUT_LIMITS,  # type: ignore[arg-type]
                )

        try:
            result: Any = await call_gateway(self._settings, self.model_name, attempt)
        except StructuredOutputException as exc:
            raise ExtractionInvalid("the model returned no structured output") from exc
        output: Any = result.structured_output
        if not isinstance(output, ExtractionSchema):
            raise ExtractionInvalid("the model returned no structured output")
        return output.model_dump()
