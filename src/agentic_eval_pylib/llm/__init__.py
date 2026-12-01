"""Model access through the LiteLLM gateway. Needs the ``strands`` extra.

One way to call every model by its LiteLLM name: ``make_model`` for LLMs (a Strands ``OpenAIModel``),
``SystemOneDecisionModel`` for the Strands Deciders, with per-model concurrency limits, a lowered retry and errors
that never hold content or the key.
"""

from .decision import ScaleResult, SystemOneDecisionModel
from .errors import GatewayAuthError, GatewayError, MissingKey
from .limits import ConcurrencyLimiter
from .model import make_model
from .retry import retry_async
from .settings import GatewaySettings

__all__ = [
    "ConcurrencyLimiter", "GatewayAuthError", "GatewayError", "GatewaySettings", "MissingKey", "ScaleResult",
    "SystemOneDecisionModel", "make_model", "retry_async",
]
