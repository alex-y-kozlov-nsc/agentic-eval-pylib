"""Per-model concurrency limits. The E4B decider answers one request at a time, so its limit is 1.

The semaphores are created on first use inside the running event loop, because an ``asyncio.Semaphore`` belongs to one
loop. A model without a limit is not limited.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager


class ConcurrencyLimiter:
    def __init__(self, limits: Mapping[str, int] | None = None) -> None:
        self._limits: dict[str, int] = dict(limits or {})
        self._semaphores: dict[tuple[int, str], asyncio.Semaphore] = {}
        for model, limit in self._limits.items():
            if limit < 1:
                raise ValueError(f"the concurrency limit of {model} must be at least 1")

    def limit_of(self, model: str) -> int | None:
        return self._limits.get(model)

    @asynccontextmanager
    async def slot(self, model: str) -> AsyncIterator[None]:
        limit: int | None = self._limits.get(model)
        if limit is None:
            yield
            return
        key: tuple[int, str] = (id(asyncio.get_running_loop()), model)
        semaphore: asyncio.Semaphore = self._semaphores.setdefault(key, asyncio.Semaphore(limit))
        async with semaphore:
            yield
