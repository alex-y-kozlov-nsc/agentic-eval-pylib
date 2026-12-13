"""Structured output from an LLM through the gateway: a system prompt and a user message in, a dict that fits a schema.

``StructuredModel`` is the small protocol that components depend on (the simulated user, later the judges), so tests
can pass a scripted fake. ``GatewayStructuredModel`` implements it with Strands structured output, a forced tool call
that works for the Claude and Gemma models on our proxy.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import BaseModel

from .limits import ConcurrencyLimiter
from .model import make_model
from .settings import GatewaySettings
from .transport import STRUCTURED_OUTPUT_LIMITS, call_gateway
from .usage import UsageMeter


class StructuredModel(Protocol):
    model_name: str

    async def generate(self, system: str, user: str) -> Mapping[str, Any]:
        """The model's answer as a dict. Raises ``StructuredOutputException`` when it gives no valid structure."""


class GatewayStructuredModel:
    def __init__(
        self,
        settings: GatewaySettings,
        model_name: str,
        schema: type[BaseModel],
        *,
        limiter: ConcurrencyLimiter | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model_name: str = model_name
        self._settings: GatewaySettings = settings
        self._schema: type[BaseModel] = schema
        self._limiter: ConcurrencyLimiter = limiter or ConcurrencyLimiter(settings.limits)
        self._temperature: float = temperature
        self.meter: UsageMeter = UsageMeter()

    async def generate(self, system: str, user: str) -> Mapping[str, Any]:
        from strands import Agent
        from strands.types.exceptions import StructuredOutputException

        async def attempt() -> Any:
            agent: Agent = Agent(
                model=make_model(
                    self._settings,
                    self.model_name,
                    temperature=self._temperature,
                    tool_choice={"type": "function", "function": {"name": self._schema.__name__}},  # force the call
                ),
                system_prompt=system,
                callback_handler=None,
            )  # a new Agent for every attempt: a failed one keeps its history
            self.meter.calls += 1
            async with self._limiter.slot(self.model_name):
                return await agent.invoke_async(
                    user,
                    structured_output_model=self._schema,
                    limits=STRUCTURED_OUTPUT_LIMITS,  # type: ignore[arg-type]
                )

        result: Any = await call_gateway(self._settings, self.model_name, attempt)
        usage: Any = getattr(getattr(result, "metrics", None), "accumulated_usage", None) or {}
        self.meter.add(input_tokens=int(usage.get("inputTokens", 0)), output_tokens=int(usage.get("outputTokens", 0)))
        output: Any = result.structured_output
        if not isinstance(output, self._schema):
            raise StructuredOutputException("the model returned no structured output")
        return output.model_dump()
