"""The model behind the LLM judges: a protocol, the structured outputs the judges ask for, and the gateway version.

``JudgeModel`` takes a system prompt, a user message and a pydantic schema and returns a dict that fits it. Tests pass
a scripted fake. ``GatewayJudgeModel`` calls a model through LiteLLM with Strands structured output (a forced tool
call). It makes one Agent per call (an Agent refuses concurrent calls and keeps its history) and always sets
``callback_handler=None``: without it Strands prints the streamed text, HR content included, to stdout.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, Field

from ..llm import ConcurrencyLimiter, GatewaySettings, UsageMeter, make_model
from ..llm.transport import STRUCTURED_OUTPUT_LIMITS, call_gateway


class JudgeModel(Protocol):
    model_name: str

    async def generate(self, system: str, user: str, schema: type[BaseModel]) -> Mapping[str, Any]:
        """The answer as a dict that fits ``schema``. Raises ``StructuredOutputException`` when it does not."""


class SupportItem(BaseModel):
    chunk: int
    fact_id: str
    quote: str


class _SupportOut(BaseModel):
    supports: list[SupportItem]


class _ClaimsOut(BaseModel):
    claims: list[str]


class ClaimVerdictItem(BaseModel):
    claim_index: int
    supported: bool
    chunk: int | None = None
    quote: str | None = None


class _ClaimSupportOut(BaseModel):
    verdicts: list[ClaimVerdictItem]


class CoverageItem(BaseModel):
    fact_id: str
    covered: bool
    quote: str | None = None


class _CoverageOut(BaseModel):
    verdicts: list[CoverageItem]


class _ContradictionOut(BaseModel):
    contradicts: bool
    details: list[str]


class _CorrectnessOut(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str


class _ContactOut(BaseModel):
    routed: bool
    department_correct: bool
    sensibility: int = Field(ge=1, le=5)
    reason: str


def _tool(model: type[BaseModel], key: str, name: str, description: str) -> type[BaseModel]:
    """The schema as Strands turns it into the structured-output tool: named and described like the old tool.

    Strands names the tool after the class and describes it with the docstring. The old prompts say ``Call
    submit_score with ...``, and a reworded prompt changed the verdicts (the new correctness judge agreed with the old
    on 9 of 10 cases instead of 10 of 10), so the prompts are kept word for word and the tool carries the name and
    description they refer to.
    """

    namespace: dict[str, Any] = {
        "__doc__": description,
        "__module__": __name__,
        "__annotations__": {"schema_key": ClassVar[str]},
        "schema_key": key,
    }
    return type(name, (model,), namespace)


SupportOut: Any = _tool(_SupportOut, "SupportOut", "submit_support", "Submit the supported (chunk, fact) pairs.")
ClaimsOut: Any = _tool(_ClaimsOut, "ClaimsOut", "submit_claims", "Submit the answer's atomic claims.")
ClaimSupportOut: Any = _tool(_ClaimSupportOut, "ClaimSupportOut", "submit_verdicts", "Submit one verdict per claim.")
CoverageOut: Any = _tool(_CoverageOut, "CoverageOut", "submit_coverage", "Submit one coverage verdict per fact.")
ContradictionOut: Any = _tool(
    _ContradictionOut,
    "ContradictionOut",
    "submit_contradiction",
    "Submit whether the answer contradicts the golden answer.",
)
CorrectnessOut: Any = _tool(_CorrectnessOut, "CorrectnessOut", "submit_score", "Submit the 1-5 correctness score.")
ContactOut: Any = _tool(_ContactOut, "ContactOut", "submit_contact", "Submit the routing verdict.")


class GatewayJudgeModel:
    def __init__(
        self,
        settings: GatewaySettings,
        model_name: str,
        *,
        limiter: ConcurrencyLimiter | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model_name: str = model_name
        self._settings: GatewaySettings = settings
        self._limiter: ConcurrencyLimiter = limiter or ConcurrencyLimiter(settings.limits)
        self._temperature: float = temperature
        self.meter: UsageMeter = UsageMeter()

    async def generate(self, system: str, user: str, schema: type[BaseModel]) -> Mapping[str, Any]:
        from strands import Agent
        from strands.types.exceptions import StructuredOutputException

        async def attempt() -> Any:
            agent: Agent = Agent(
                model=make_model(
                    self._settings,
                    self.model_name,
                    temperature=self._temperature,
                    # Without this the model may write reasoning text first, which changes what it extracts.
                    tool_choice={"type": "function", "function": {"name": schema.__name__}},
                ),
                system_prompt=system,
                callback_handler=None,
            )  # a new Agent for every attempt: a failed one keeps its history
            self.meter.calls += 1
            async with self._limiter.slot(self.model_name):
                return await agent.invoke_async(
                    user,
                    structured_output_model=schema,
                    limits=STRUCTURED_OUTPUT_LIMITS,  # type: ignore[arg-type]
                )

        result: Any = await call_gateway(self._settings, self.model_name, attempt)
        usage: Any = getattr(getattr(result, "metrics", None), "accumulated_usage", None) or {}
        self.meter.add(input_tokens=int(usage.get("inputTokens", 0)), output_tokens=int(usage.get("outputTokens", 0)))
        output: Any = result.structured_output
        if not isinstance(output, schema):
            raise StructuredOutputException("the model returned no structured output")
        return output.model_dump()
