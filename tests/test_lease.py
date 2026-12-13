"""Holding several slots: all or none, renewed while held, released at the end, a lost lease is signalled."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agentic_eval_pylib.state import MarkerSlot, SlotTaken, hold_slots
from agentic_eval_pylib.store import LocalBackend


def slots(tmp_path: Path, *names: str) -> dict[str, MarkerSlot]:
    backend = LocalBackend(tmp_path)
    return {name: MarkerSlot(backend, f"model-{name}") for name in names}


def test_every_slot_is_held_inside_and_released_after(tmp_path: Path) -> None:
    held = slots(tmp_path, "a", "b")

    async def work() -> None:
        async with hold_slots(held, "job-1", ttl_s=30) as lost:
            assert [s.holder() for s in held.values()] == ["job-1", "job-1"] and not lost.is_set()

    asyncio.run(work())
    assert [s.holder() for s in held.values()] == [None, None]


def test_when_one_slot_is_taken_none_is_kept(tmp_path: Path) -> None:
    held = slots(tmp_path, "a", "b")
    assert held["b"].acquire("other-job", 30)

    async def work() -> None:
        async with hold_slots(held, "job-1", ttl_s=30):
            raise AssertionError("the body must not run")

    with pytest.raises(SlotTaken, match="the slot of b is held by other-job"):
        asyncio.run(work())
    assert held["a"].holder() is None and held["b"].holder() == "other-job"


def test_the_slots_are_released_when_the_work_raises(tmp_path: Path) -> None:
    held = slots(tmp_path, "a")

    async def work() -> None:
        async with hold_slots(held, "job-1", ttl_s=30):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        asyncio.run(work())
    assert held["a"].holder() is None


def test_a_lease_that_cannot_be_renewed_is_signalled(tmp_path: Path) -> None:
    held = slots(tmp_path, "a")

    async def work() -> bool:
        async with hold_slots(held, "job-1", ttl_s=0) as lost:
            held["a"].release("job-1")  # someone else may take it now
            assert held["a"].acquire("intruder", 30)
            await asyncio.wait_for(lost.wait(), timeout=2)
            return lost.is_set()

    assert asyncio.run(work())
    assert held["a"].holder() == "intruder"  # the intruder's lease is not released by us


def test_no_slots_is_a_plain_context(tmp_path: Path) -> None:
    async def work() -> bool:
        async with hold_slots({}, "job-1") as lost:
            return lost.is_set()

    assert asyncio.run(work()) is False
