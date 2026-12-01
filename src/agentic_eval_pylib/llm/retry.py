"""A small async retry with exponential backoff, for transient gateway failures only.

LiteLLM retries on its own, so the default here is two attempts. Authentication errors, bad requests and malformed
responses are never retried: repeating them only hides the problem.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable


async def retry_async[T](
    call: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    retry_on: tuple[type[BaseException], ...],
    base_delay_s: float = 1.0,
    max_delay_s: float = 20.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Call ``call`` up to ``attempts`` times, waiting longer after each failure of a type in ``retry_on``."""

    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(1, attempts + 1):
        try:
            return await call()
        except retry_on:
            if attempt == attempts:
                raise
            delay: float = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            await sleep(delay * (0.5 + random.random() / 2))
    raise AssertionError("unreachable")  # pragma: no cover
