"""The run slot: one Test User run at a time, taken by the pod itself.

Kubernetes has no "one at a time", and the E4B decider answers one request at a time, so the package enforces it. A
pod takes the slot when it starts. If the slot is taken it exits with a clear message and creates no conversation. The
slot is a lease that the pod renews while it works, so a pod that dies frees it when the lease expires.

``RedisSlot`` is the real thing: ``SET key owner NX EX ttl``, with renew and release that check the owner.
``MarkerSlot`` is the fallback when there is no Redis yet: a marker object with an expiry time in the store, created
write-once. Its takeover of an expired marker is not atomic (two pods that find the same expired marker can both
overwrite it; each reads it back and only the last writer keeps the slot), so it suits one operator at a time, which
is what the first phase has.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, Protocol

from ..store import layout
from ..store.backend import AlreadyExists, Backend, NotFound

KEY_PREFIX: str = "hr-eval:slot:"
COLLECT_RESOURCE: str = "collect"


class SlotTaken(RuntimeError):
    """Another run holds the slot. The message names the holder (a job id), never a secret."""


class RunSlot(Protocol):
    def acquire(self, owner: str, ttl_s: int) -> bool:
        """Take the slot for ``ttl_s`` seconds. ``False`` if another owner holds it."""

    def renew(self, owner: str, ttl_s: int) -> bool:
        """Extend the lease. ``False`` if ``owner`` no longer holds the slot."""

    def release(self, owner: str) -> None:
        """Give the slot back. A call from an owner that does not hold it changes nothing."""

    def holder(self) -> str | None:
        """The owner now holding the slot, or ``None``."""


_ACQUIRE: str = """
if redis.call('set', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) then
  return 1
end
if redis.call('get', KEYS[1]) == ARGV[1] then
  redis.call('expire', KEYS[1], ARGV[2])
  return 1
end
return 0
"""
_RENEW: str = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('expire', KEYS[1], ARGV[2])
end
return 0
"""
_RELEASE: str = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""


class RedisSlot:
    def __init__(self, client: Any, resource: str = COLLECT_RESOURCE) -> None:
        """``client`` is a ``redis.Redis``: Redis, Valkey, or fakeredis with the ``lua`` extra."""

        self._client: Any = client
        self._key: str = f"{KEY_PREFIX}{layout.check_id('slot resource', resource)}"

    def acquire(self, owner: str, ttl_s: int) -> bool:
        """Take the slot. The owner that already holds it (a restarted container) gets its lease extended."""

        return bool(self._client.eval(_ACQUIRE, 1, self._key, owner, ttl_s))

    def renew(self, owner: str, ttl_s: int) -> bool:
        return bool(self._client.eval(_RENEW, 1, self._key, owner, ttl_s))

    def release(self, owner: str) -> None:
        self._client.eval(_RELEASE, 1, self._key, owner)

    def holder(self) -> str | None:
        value: Any = self._client.get(self._key)
        if value is None:
            return None
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)


class MarkerSlot:
    def __init__(
        self, backend: Backend, resource: str = COLLECT_RESOURCE, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._backend: Backend = backend
        self._key: str = layout.lock_key(resource)
        self._clock: Callable[[], float] = clock

    def _read(self) -> dict[str, Any] | None:
        try:
            data: Any = json.loads(self._backend.get(self._key))
        except NotFound:
            return None
        except ValueError:
            return {"owner": "", "expires_at": 0.0}  # an unreadable marker counts as expired
        return data if isinstance(data, dict) else {"owner": "", "expires_at": 0.0}

    def _body(self, owner: str, ttl_s: int) -> bytes:
        return json.dumps({"owner": owner, "expires_at": self._clock() + ttl_s}).encode("utf-8")

    def acquire(self, owner: str, ttl_s: int) -> bool:
        try:
            self._backend.put(self._key, self._body(owner, ttl_s), overwrite=False)
            return True
        except AlreadyExists:
            pass
        current: dict[str, Any] | None = self._read()
        if current is not None and current.get("owner") == owner:
            self._backend.put(self._key, self._body(owner, ttl_s))
            return True
        if current is not None and float(current.get("expires_at", 0.0)) > self._clock():
            return False
        self._backend.put(self._key, self._body(owner, ttl_s))  # an expired marker: take it over, then read it back
        after: dict[str, Any] | None = self._read()
        return after is not None and after.get("owner") == owner

    def renew(self, owner: str, ttl_s: int) -> bool:
        current: dict[str, Any] | None = self._read()
        if current is None or current.get("owner") != owner:
            return False
        self._backend.put(self._key, self._body(owner, ttl_s))
        return True

    def release(self, owner: str) -> None:
        current: dict[str, Any] | None = self._read()
        if current is not None and current.get("owner") == owner:
            self._backend.delete_many([self._key])

    def holder(self) -> str | None:
        current: dict[str, Any] | None = self._read()
        if current is None or float(current.get("expires_at", 0.0)) <= self._clock():
            return None
        owner: Any = current.get("owner")
        return str(owner) if owner else None
