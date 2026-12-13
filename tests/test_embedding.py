"""The embedding and rerank clients against the fake gateway: batching, order, what is read from the response, the errors."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterator

import httpx
import pytest

from agentic_eval_pylib.llm import (
    ConcurrencyLimiter,
    GatewayAuthError,
    GatewayEmbedder,
    GatewayError,
    GatewayReranker,
    GatewaySettings,
)
from agentic_eval_pylib.testing import FakeLiteLLM

URLS: dict[int, str] = {}


@pytest.fixture
def fake() -> Iterator[FakeLiteLLM]:
    server = FakeLiteLLM(key="k", models=("qwen3-embedding-8b", "qwen3-reranker-4b"))
    URLS[id(server)] = server.start()
    yield server
    server.stop()


def settings_for(fake: FakeLiteLLM, **kw: object) -> GatewaySettings:
    return GatewaySettings(base_url=URLS[id(fake)], key_env="K", key="k", **kw)  # type: ignore[arg-type]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


def test_embeddings_keep_the_order_across_batches_and_the_size_is_read_from_the_answer(fake: FakeLiteLLM) -> None:
    fake.embedding_dims = 48
    embedder = GatewayEmbedder(settings_for(fake), batch_size=2)
    texts = [
        "annual leave policy",
        "remote work equipment",
        "sick leave certificate",
        "dress code",
        "leave request form",
    ]
    result = asyncio.run(embedder.embed_many(texts))
    assert len(result.vectors) == 5 and result.dimensions == 48 and result.model == "qwen3-embedding-8b"
    assert result.tokens > 0 and [r["body"]["input"] for r in fake.requests if r["path"] == "/v1/embeddings"] == [
        texts[0:2],
        texts[2:4],
        texts[4:5],
    ]  # three requests of at most two texts each
    again = asyncio.run(GatewayEmbedder(settings_for(fake), batch_size=5).embed_many(texts))
    assert again.vectors == result.vectors  # the batch size does not change the vectors or their order
    assert cosine(result.vectors[0], result.vectors[2]) > cosine(result.vectors[0], result.vectors[3])  # shared words


def test_one_text_is_the_strands_embedder_interface(fake: FakeLiteLLM) -> None:
    vector = asyncio.run(GatewayEmbedder(settings_for(fake)).embed("annual leave"))
    assert isinstance(vector, list) and len(vector) == 64 and all(isinstance(v, float) for v in vector)
    from strands.storage.search import Embedder

    assert isinstance(GatewayEmbedder(settings_for(fake)), Embedder)


def test_a_rerank_scores_the_passages_and_the_best_comes_first(fake: FakeLiteLLM) -> None:
    passages = ["the office parking rules", "paid vacation days per year", "how to resign from the company"]
    hits = asyncio.run(GatewayReranker(settings_for(fake)).rerank("how many vacation days per year", passages))
    assert hits[0].index == 1 and hits[0].score > hits[1].score >= hits[2].score
    assert len(asyncio.run(GatewayReranker(settings_for(fake)).rerank("vacation", passages, top_n=1))) == 1
    assert asyncio.run(GatewayReranker(settings_for(fake)).rerank("vacation", [])) == []


def test_a_refused_key_is_an_auth_error_that_names_the_variable_and_not_the_key(fake: FakeLiteLLM) -> None:
    bad = GatewaySettings(base_url=URLS[id(fake)], key_env="MY_KEY", key="wrong-key-value")
    with pytest.raises(GatewayAuthError) as caught:
        asyncio.run(GatewayEmbedder(bad).embed_many(["text"]))
    assert "MY_KEY" in str(caught.value) and "wrong-key-value" not in str(caught.value)


def test_a_transient_failure_is_retried_and_a_persistent_one_is_an_error_without_the_text(fake: FakeLiteLLM) -> None:
    fake.fail_next(503)
    fast = settings_for(fake, max_attempts=2, retry_base_delay_s=0.01)
    assert asyncio.run(GatewayEmbedder(fast).embed_many(["a secret sentence"])).dimensions == 64  # the second try works
    fake.fail_next(503, count=2)
    with pytest.raises(GatewayError) as caught:
        asyncio.run(GatewayEmbedder(fast).embed_many(["a secret sentence"]))
    assert "after 2 attempts" in str(caught.value) and "secret" not in str(caught.value)
    fake.fail_next(400)
    with pytest.raises(GatewayError, match="HTTP 400"):  # a bad request is not retried
        asyncio.run(GatewayReranker(fast).rerank("q", ["p"]))


def test_an_answer_that_does_not_fit_the_request_is_refused() -> None:
    def serve(payload: dict[str, object]) -> httpx.AsyncClient:
        body = json.dumps(payload)  # allow_nan: a server that writes NaN is one of the cases
        return httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=body, headers={"content-type": "application/json"})
            )
        )

    settings = GatewaySettings(base_url="http://gateway.test", key_env="K", key="k")
    cases: list[tuple[dict[str, object], str]] = [
        ({"data": []}, "does not have 2 embeddings"),
        ({"data": [{"index": 0, "embedding": [1.0, 2.0]}, {"index": 1, "embedding": [1.0]}]}, "different sizes"),
        (
            {"data": [{"index": 0, "embedding": [1.0, "x"]}, {"index": 1, "embedding": [1.0, 2.0]}]},
            "not a list of numbers",
        ),
        (
            {"data": [{"index": 0, "embedding": [1.0, float("nan")]}, {"index": 1, "embedding": [1.0, 2.0]}]},
            "list of numbers",
        ),
    ]
    for payload, message in cases:
        with pytest.raises(GatewayError, match=message):
            asyncio.run(GatewayEmbedder(settings, client=serve(payload)).embed_many(["a", "b"]))
    for payload, message in [
        ({}, "no results"),
        ({"results": [{"index": 5, "relevance_score": 0.5}]}, "does not fit the request"),
        ({"results": [{"index": 0, "relevance_score": "high"}]}, "does not fit the request"),
    ]:
        with pytest.raises(GatewayError, match=message):
            asyncio.run(GatewayReranker(settings, client=serve(payload)).rerank("q", ["p"]))


def test_the_limiter_caps_the_calls_of_a_model(fake: FakeLiteLLM) -> None:
    fake.delay_s = 0.05
    embedder = GatewayEmbedder(settings_for(fake), batch_size=1, limiter=ConcurrencyLimiter({"qwen3-embedding-8b": 1}))

    async def go() -> None:
        await asyncio.gather(*(embedder.embed_many([f"text {i}"]) for i in range(4)))

    asyncio.run(go())
    assert fake.max_in_flight_by_path["/v1/embeddings"] == 1
