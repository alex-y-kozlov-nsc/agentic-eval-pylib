"""Small shared state: the run slot. ``RedisSlot`` needs the ``redis`` extra; ``MarkerSlot`` needs only the store."""

from .lease import hold_slots
from .slot import COLLECT_RESOURCE, MarkerSlot, RedisSlot, RunSlot, SlotTaken

__all__ = ["COLLECT_RESOURCE", "MarkerSlot", "RedisSlot", "RunSlot", "SlotTaken", "hold_slots"]
