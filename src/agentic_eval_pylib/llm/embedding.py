"""Embeddings and reranking through the model gateway (LiteLLM): ``POST /v1/embeddings`` and ``POST /v1/rerank``.

``GatewayEmbedder`` embeds a list of texts in batches, with the retry and the error rules of the other gateway
clients, and is a Strands ``Embedder`` (``embed(text)``), because Strands' own embedders are Bedrock only.
``GatewayReranker`` scores passages for a query. Both read what they need from the response and hard-code nothing
about the model: the size of a vector and the model's name are taken from the answer, and a response that does not fit
the request (a count that differs, vectors of different sizes, a number that is not finite, an index out of range) is
an error.

Errors name the model and the status, never the key and never a text: a refused key is ``GatewayAuthError``, a
transient failure (connection, timeout, 429, 5xx) is retried ``GatewaySettings.max_attempts`` times and then a
``GatewayError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from strands.storage.search import Embedder

from .errors import GatewayAuthError, GatewayError
from .limits import ConcurrencyLimiter
from .retry import retry_async
from .settings import GatewaySettings

EMBEDDING_MODEL: str = "qwen3-embedding-8b"
RERANK_MODEL: str = "qwen3-reranker-4b"
_TRANSIENT_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504, 529})


class _Transient(Exception):
    """A failure that is worth another attempt. It never leaves this module."""


@dataclass(frozen=True)
class Embeddings:
    vectors: list[list[float]]  # in the order of the input texts
    model: str  # as the response names it
    dimensions: int  # the size of a vector, as the response shows it
    tokens: int  # prompt tokens, when the response reports them (else 0)


@dataclass(frozen=True)
class RerankHit:
    index: int  # the position of the passage in the input
    score: float  # a relevance score; for Qwen3-Reranker a probability from 0 to 1


async def _post(
    settings: GatewaySettings, client: httpx.AsyncClient | None, path: str, body: dict[str, Any], model: str
) -> Any:
    """One POST to the gateway with the retry; returns the decoded JSON."""

    async def attempt() -> Any:
        owned: httpx.AsyncClient = client or httpx.AsyncClient(timeout=settings.timeout_s)
        try:
            response: httpx.Response = await owned.post(
                settings.base_url.rstrip("/") + path,
                json=body,
                headers={"Authorization": f"Bearer {settings.key}"},
                timeout=settings.timeout_s,
            )
        except httpx.TransportError:
            raise _Transient from None
        finally:
            if client is None:
                await owned.aclose()
        if response.status_code in (401, 403):
            raise GatewayAuthError(f"the gateway refused the key for {model}; check the key in {settings.key_env}")
        if response.status_code in _TRANSIENT_STATUS:
            raise _Transient
        if response.status_code != 200:
            raise GatewayError(f"the call to {model} through the gateway failed (HTTP {response.status_code})")
        try:
            return response.json()
        except ValueError:
            raise GatewayError(f"the gateway's answer for {model} is not JSON") from None

    try:
        return await retry_async(
            attempt, attempts=settings.max_attempts, retry_on=(_Transient,), base_delay_s=settings.retry_base_delay_s
        )
    except _Transient:
        raise GatewayError(
            f"the call to {model} through the gateway failed after {settings.max_attempts} attempts"
        ) from None


def _finite(values: Sequence[Any]) -> bool:
    return all(isinstance(v, int | float) and math.isfinite(v) for v in values)


class GatewayEmbedder(Embedder):
    def __init__(
        self,
        settings: GatewaySettings,
        model: str = EMBEDDING_MODEL,
        *,
        batch_size: int = 32,
        limiter: ConcurrencyLimiter | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a LiteLLM model name")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._settings: GatewaySettings = settings
        self.model: str = model
        self._batch_size: int = batch_size
        self._limiter: ConcurrencyLimiter = limiter or ConcurrencyLimiter(settings.limits)
        self._client: httpx.AsyncClient | None = client

    async def embed(self, text: str) -> list[float]:
        """One text (the Strands ``Embedder`` interface)."""

        return (await self.embed_many([text])).vectors[0]

    async def embed_many(self, texts: Sequence[str]) -> Embeddings:
        """All texts, in batches that run one after the other, so that the vectors stay in order."""

        if not texts:
            raise ValueError("texts must not be empty")
        vectors: list[list[float]] = []
        tokens: int = 0
        model: str = self.model
        for start in range(0, len(texts), self._batch_size):
            batch: list[str] = list(texts[start : start + self._batch_size])
            async with self._limiter.slot(self.model):
                data: Any = await _post(
                    self._settings, self._client, "/v1/embeddings", {"model": self.model, "input": batch}, self.model
                )
            got, model, used = self._read(data, len(batch))
            vectors += got
            tokens += used
        sizes: set[int] = {len(v) for v in vectors}
        if len(sizes) != 1:
            raise GatewayError(f"the vectors of {self.model} have different sizes")
        return Embeddings(vectors=vectors, model=model, dimensions=sizes.pop(), tokens=tokens)

    def _read(self, data: Any, expected: int) -> tuple[list[list[float]], str, int]:
        items: Any = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or len(items) != expected:
            raise GatewayError(f"the answer of {self.model} does not have {expected} embeddings")
        ordered: list[Any] = sorted(items, key=lambda i: i.get("index", 0) if isinstance(i, dict) else 0)
        vectors: list[list[float]] = []
        for item in ordered:
            vector: Any = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vector, list) or not vector or not _finite(vector):
                raise GatewayError(f"the answer of {self.model} has an embedding that is not a list of numbers")
            vectors.append([float(v) for v in vector])
        usage: Any = data.get("usage") or {}
        return vectors, str(data.get("model") or self.model), int(usage.get("prompt_tokens") or 0)


class GatewayReranker:
    def __init__(
        self,
        settings: GatewaySettings,
        model: str = RERANK_MODEL,
        *,
        limiter: ConcurrencyLimiter | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a LiteLLM model name")
        self._settings: GatewaySettings = settings
        self.model: str = model
        self._limiter: ConcurrencyLimiter = limiter or ConcurrencyLimiter(settings.limits)
        self._client: httpx.AsyncClient | None = client

    async def rerank(self, query: str, passages: Sequence[str], top_n: int | None = None) -> list[RerankHit]:
        """Score ``passages`` against ``query``; the hits come as the gateway orders them (best first)."""

        if not passages:
            return []
        body: dict[str, Any] = {"model": self.model, "query": query, "documents": list(passages)}
        if top_n is not None:
            body["top_n"] = top_n
        async with self._limiter.slot(self.model):
            data: Any = await _post(self._settings, self._client, "/v1/rerank", body, self.model)
        results: Any = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise GatewayError(f"the answer of {self.model} has no results")
        hits: list[RerankHit] = []
        for item in results:
            index: Any = item.get("index") if isinstance(item, dict) else None
            score: Any = item.get("relevance_score") if isinstance(item, dict) else None
            if not isinstance(index, int) or not 0 <= index < len(passages) or not isinstance(score, int | float):
                raise GatewayError(f"the answer of {self.model} has a result that does not fit the request")
            if not math.isfinite(score):
                raise GatewayError(f"the answer of {self.model} has a score that is not a number")
            hits.append(RerankHit(index=index, score=float(score)))
        return hits
