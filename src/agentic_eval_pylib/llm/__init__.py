"""Model access through the LiteLLM gateway. Needs the ``strands`` extra.

One way to call every model by its LiteLLM name: ``make_model`` for LLMs (a Strands ``OpenAIModel``),
``SystemOneDecisionModel`` for the Strands Deciders, ``GatewayEmbedder`` and ``GatewayReranker`` for
embeddings and reranking, with per-model concurrency limits, a lowered retry and errors
that never hold content or the key.
"""

from .decision import ScaleResult, SystemOneDecisionModel
from .embedding import EMBEDDING_MODEL, RERANK_MODEL, Embeddings, GatewayEmbedder, GatewayReranker, RerankHit
from .errors import GatewayAuthError, GatewayError, MissingKey
from .limits import ConcurrencyLimiter
from .model import make_model
from .retry import retry_async
from .settings import GatewaySettings
from .structured import GatewayStructuredModel, StructuredModel
from .usage import UsageMeter, merge_model_use

__all__ = [
    "EMBEDDING_MODEL",
    "RERANK_MODEL",
    "ConcurrencyLimiter",
    "Embeddings",
    "GatewayEmbedder",
    "GatewayReranker",
    "RerankHit",
    "GatewayAuthError",
    "GatewayError",
    "GatewaySettings",
    "GatewayStructuredModel",
    "MissingKey",
    "ScaleResult",
    "StructuredModel",
    "SystemOneDecisionModel",
    "UsageMeter",
    "make_model",
    "merge_model_use",
    "retry_async",
]
