"""By hand, against the real gateway: embed a few synthetic texts and rerank passages. Prints numbers and names, never the text.

    LITELLM_BASE_URL=... LITELLM_KEY=... .venv/bin/python scripts/embedding_smoke.py

Never in CI. The output is pasted in issue M4-3 of agentic-eval-agent.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

from agentic_eval_pylib.llm import GatewayEmbedder, GatewayReranker, GatewaySettings

TEXTS = [
    "Employees accrue paid vacation days each month of service.",
    "To resign, give written notice to your manager and to HR.",
    "Remote workers must secure their home network and use the company VPN.",
]
QUERY = "How many days of paid vacation do I get?"


async def main() -> int:
    settings = GatewaySettings.from_env(base_url=os.environ["LITELLM_BASE_URL"], key_env="LITELLM_KEY", timeout_s=60)
    embedder, reranker = GatewayEmbedder(settings), GatewayReranker(settings)
    started = time.monotonic()
    result = await embedder.embed_many(TEXTS + [QUERY])
    sys.stdout.write(
        f"embeddings: model={result.model} vectors={len(result.vectors)} dimensions={result.dimensions} "
        f"tokens={result.tokens} in {time.monotonic() - started:.2f} s\n"
    )
    started = time.monotonic()
    hits = await reranker.rerank(QUERY, TEXTS)
    sys.stdout.write(f"rerank: model={reranker.model} in {time.monotonic() - started:.2f} s\n")
    for hit in hits:
        sys.stdout.write(f"  passage {hit.index}: score {hit.score:.3f}\n")
    ok = hits[0].index == 0
    sys.stdout.write("OK: the vacation passage ranks first\n" if ok else "NOT OK: the vacation passage is not first\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
