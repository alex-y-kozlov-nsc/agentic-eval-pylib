# Embeddings and reranking through the gateway

`agentic_eval_pylib.llm` has two clients for the models that LiteLLM serves for retrieval: `GatewayEmbedder` (`POST /v1/embeddings`,
`qwen3-embedding-8b`) and `GatewayReranker` (`POST /v1/rerank`, `qwen3-reranker-4b`). They are used by ingestion, retrieval, memory
and tool routing of `agentic-eval-agent`. The models and their serving: `nsc-kb-docs/model-hosting/llm-models/embedding-rerank.md`.
Needs the `strands` extra (the embedder is a Strands `Embedder`, because Strands' own embedders are Bedrock only).

```python
settings = GatewaySettings.from_env(base_url=url, key_env="LITELLM_KEY")
embedder = GatewayEmbedder(settings)                  # batch_size=32, a limiter by model name, retries from the settings
result = await embedder.embed_many(texts)             # Embeddings(vectors, model, dimensions, tokens), in the order of the texts
vector = await embedder.embed("one text")             # the Strands Embedder interface
hits = await GatewayReranker(settings).rerank(query, passages, top_n=5)   # [RerankHit(index, score)], best first
```

- **Read from the response, not assumed:** the size of a vector (`dimensions`) and the model's name come from the answer. A count
  that differs from the request, vectors of different sizes, a value that is not a finite number, an index out of range are errors.
- **Batches** run one after the other, so the order is kept; the batch size does not change the vectors.
- **Errors** name the model and the status and never the key or a text. A refused key (401 or 403) is `GatewayAuthError` and names the
  variable; a transient failure (connection, timeout, 429, 5xx) is retried `max_attempts` times (`GatewaySettings`, default 2, because
  LiteLLM retries too) and then a `GatewayError`; anything else (400, 404) is not retried.
- **Tests:** `FakeLiteLLM` answers `/v1/embeddings` (deterministic: the words of a text are hashed into `embedding_dims` numbers, so texts
  with common words are close) and `/v1/rerank` (the score is the share of the query's words that a passage has), so ingestion and
  retrieval can be tested with no model (`tests/test_embedding.py`).
- **Live:** `scripts/embedding_smoke.py` against the real gateway. On 2026-12-02: `qwen3-embedding-8b` returned vectors of **4096**
  numbers (1.8 s for four texts, 51 prompt tokens), and `qwen3-reranker-4b` scored three passages for a vacation question 0.653, 0.000
  and 0.000, the right one first (0.9 s).
