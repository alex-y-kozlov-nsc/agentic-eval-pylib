"""The run slot against a real Valkey (or Redis). Skipped unless a server is given.

Run it against Valkey in k3s: in `agentic-eval`, `make k3s-up`, then

    kubectl -n agentic-eval-test port-forward svc/valkey 6390:6379
    AGENTIC_EVAL_TEST_REDIS_URL=redis://localhost:6390/0 make test

Each test uses a resource name of its own and removes its key, so a shared server is left as it was found.
"""

from __future__ import annotations

import multiprocessing
import os
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import redis

from agentic_eval_pylib.state import RedisSlot

URL = os.environ.get("AGENTIC_EVAL_TEST_REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set AGENTIC_EVAL_TEST_REDIS_URL to a Valkey or Redis server")


@pytest.fixture
def resource() -> Iterator[str]:
    name = f"test-{uuid.uuid4().hex[:10]}"
    yield name
    redis.Redis.from_url(URL or "").delete(f"hr-eval:slot:{name}")


def slot(resource: str) -> RedisSlot:
    return RedisSlot(redis.Redis.from_url(URL or ""), resource)


def test_one_owner_at_a_time(resource: str) -> None:
    first, second = slot(resource), slot(resource)
    assert first.acquire("job-a", 60) is True and second.acquire("job-b", 60) is False
    assert second.holder() == "job-a"


def test_release_and_renew_check_the_owner(resource: str) -> None:
    s = slot(resource)
    assert s.renew("job-a", 60) is False  # nothing held yet
    s.acquire("job-a", 60)
    assert s.renew("job-b", 60) is False and s.renew("job-a", 60) is True
    s.release("job-b")
    assert s.holder() == "job-a"
    s.release("job-a")
    assert s.holder() is None and slot(resource).acquire("job-b", 60) is True


def test_the_owner_can_take_its_own_slot_again(resource: str) -> None:
    s = slot(resource)
    assert s.acquire("job-a", 60) and s.acquire("job-a", 60)


def test_the_lease_expires(resource: str) -> None:
    s = slot(resource)
    assert s.acquire("job-a", 1)
    time.sleep(1.5)
    assert s.holder() is None and slot(resource).acquire("job-b", 60) is True


def test_the_ttl_is_set_and_renewal_extends_it(resource: str) -> None:
    client = redis.Redis.from_url(URL or "")
    s = RedisSlot(client, resource)
    s.acquire("job-a", 30)
    assert 0 < client.ttl(f"hr-eval:slot:{resource}") <= 30
    s.renew("job-a", 300)
    assert 30 < client.ttl(f"hr-eval:slot:{resource}") <= 300


def _compete(url: str, resource_name: str, owner: str, barrier: Any, results: Any) -> None:
    s = RedisSlot(redis.Redis.from_url(url), resource_name)
    barrier.wait(timeout=30)
    results.put((owner, s.acquire(owner, 60)))


def test_four_processes_race_and_exactly_one_wins(resource: str) -> None:
    ctx = multiprocessing.get_context("spawn")
    barrier, results = ctx.Barrier(4), ctx.Queue()
    processes = [ctx.Process(target=_compete, args=(URL, resource, f"pod-{i}", barrier, results)) for i in range(4)]
    for p in processes:
        p.start()
    got = [results.get(timeout=60) for _ in range(4)]
    for p in processes:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert sorted(ok for _, ok in got) == [False, False, False, True]
    assert slot(resource).holder() == next(owner for owner, ok in got if ok)
