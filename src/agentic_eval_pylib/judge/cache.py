"""The verdict cache: content-addressed, with single flight.

The key is the hash of everything that decides the answer (the judgement, the normalized inputs, the model and the
hash of the prompt), so the same inputs always find the same entry and an edited fact, answer or prompt finds a
different one. Entries are stored write-once through ``Store`` (``verdicts/<first 2 hex>/<key>.json``).

Single flight: while one caller computes a key, any other caller of the same key waits for that result instead of
calling the model again. This holds inside one process. Across pods the design adds a short Redis lock
(``lock:verdict:<hash>``); two pods that miss at the same moment then both compute, and the write-once store keeps the
first entry. Verdicts that are not ``ok`` (a failed or not-applicable judgement) are never stored, so a transient
failure is tried again.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

from ..contracts import Verdict, VerdictCacheEntry
from ..contracts.base import content_hash
from ..store import Store


def cache_key(*parts: object) -> str:
    """The key of one judge call: the hash of its parts (judgement, inputs, model, prompt hash)."""

    return content_hash(list(parts))


class VerdictCache:
    def __init__(
        self, store: Store | None = None, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    ) -> None:
        self._store: Store | None = store
        self._clock: Callable[[], datetime] = clock
        self._memory: dict[str, list[Verdict]] = {}
        self._flying: dict[str, asyncio.Future[list[Verdict]]] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.shared: int = 0  # callers that waited for a call already in flight

    def _lookup(self, key: str) -> list[Verdict] | None:
        if key in self._memory:
            return self._memory[key]
        if self._store is not None:
            entry: VerdictCacheEntry | None = self._store.get_verdicts(key)
            if entry is not None:
                self._memory[key] = entry.verdicts
                return entry.verdicts
        return None

    def _remember(self, key: str, verdicts: list[Verdict]) -> None:
        if not verdicts or any(v.status != "ok" for v in verdicts):
            return
        self._memory[key] = verdicts
        if self._store is not None:
            self._store.put_verdicts(VerdictCacheEntry(key=key, verdicts=verdicts, created_at=self._clock()))

    async def resolve(
        self, keys: Sequence[str], compute: Callable[[list[int]], Awaitable[dict[int, list[Verdict]]]]
    ) -> list[list[Verdict]]:
        """The verdicts for each key. ``compute`` is called once with the positions of the keys not yet computed."""

        found: dict[int, list[Verdict]] = {}
        waiting: dict[int, asyncio.Future[list[Verdict]]] = {}
        mine: list[int] = []
        loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
        for position, key in enumerate(keys):
            cached: list[Verdict] | None = self._lookup(key)
            if cached is not None:
                self.hits += 1
                found[position] = cached
            elif key in self._flying:
                self.shared += 1
                waiting[position] = self._flying[key]
            else:
                self.misses += 1
                self._flying[key] = loop.create_future()
                mine.append(position)
        if mine:
            try:
                computed: dict[int, list[Verdict]] = await compute(mine)
            except BaseException as error:
                for position in mine:
                    future: asyncio.Future[list[Verdict]] = self._flying.pop(keys[position])
                    if not future.done():
                        future.set_exception(error)
                        future.exception()  # mark as retrieved: nobody may be waiting
                raise
            for position in mine:
                verdicts: list[Verdict] = computed.get(position, [])
                self._remember(keys[position], verdicts)
                future = self._flying.pop(keys[position])
                future.set_result(verdicts)
                found[position] = verdicts
        for position, future in waiting.items():
            found[position] = await future
        return [found[position] for position in range(len(keys))]

    async def get_or_compute(self, key: str, compute: Callable[[], Awaitable[list[Verdict]]]) -> list[Verdict]:
        async def one(_: list[int]) -> dict[int, list[Verdict]]:
            return {0: await compute()}

        return (await self.resolve([key], one))[0]
