"""Holding several slots at once, and keeping them while the work runs.

The Judge takes one slot per scarce model (a decider answers one request at a time, so two jobs must not both use it).
``hold_slots`` takes them all or none, renews them in the background, and yields an event that is set if a renewal
fails, so the work can stop at its next safe point. A slot that is taken raises ``SlotTaken`` before any work.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from .slot import RunSlot, SlotTaken

DEFAULT_TTL_S: int = 90


async def _keep(slots: Mapping[str, RunSlot], owner: str, ttl_s: int, lost: asyncio.Event) -> None:
    while True:
        await asyncio.sleep(max(ttl_s / 3, 0.05))
        if not all(slot.renew(owner, ttl_s) for slot in slots.values()):
            lost.set()
            return


@asynccontextmanager
async def hold_slots(
    slots: Mapping[str, RunSlot], owner: str, *, ttl_s: int = DEFAULT_TTL_S
) -> AsyncIterator[asyncio.Event]:
    """Take every slot (by name) for ``owner``. Yields an event that is set when a lease is lost."""

    taken: dict[str, RunSlot] = {}
    try:
        for name, slot in slots.items():
            if not slot.acquire(owner, ttl_s):
                raise SlotTaken(f"the slot of {name} is held by {slot.holder() or 'another job'}; nothing was started")
            taken[name] = slot
        lost: asyncio.Event = asyncio.Event()
        renewer: asyncio.Task[None] | None = asyncio.create_task(_keep(taken, owner, ttl_s, lost)) if taken else None
        try:
            yield lost
        finally:
            if renewer is not None:
                renewer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await renewer
    finally:
        for slot in taken.values():
            slot.release(owner)
