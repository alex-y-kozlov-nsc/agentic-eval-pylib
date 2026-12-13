"""The run slot: semantics on Redis and on the store marker, expiry, and two real processes competing."""

from __future__ import annotations

import multiprocessing
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import fakeredis
import pytest
import redis
from fakeredis import TcpFakeServer

from agentic_eval_pylib.state import MarkerSlot, RedisSlot, RunSlot
from agentic_eval_pylib.store import Backend, LocalBackend


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(params=["redis", "marker"])
def make_slot(request: pytest.FixtureRequest, backend: Backend) -> Callable[..., RunSlot]:
    """A factory of slots that share one resource: fakeredis in process, or a marker on each store backend."""

    shared = fakeredis.FakeServer()

    def factory(clock: Callable[[], float] | None = None) -> RunSlot:
        if request.param == "redis":
            return RedisSlot(fakeredis.FakeRedis(server=shared))
        return MarkerSlot(backend, clock=clock or time.time)

    return factory


def test_one_owner_at_a_time(make_slot: Callable[..., RunSlot]) -> None:
    first, second = make_slot(), make_slot()
    assert first.acquire("job-a", 60) is True
    assert second.acquire("job-b", 60) is False
    assert second.holder() == "job-a" and first.holder() == "job-a"


def test_release_frees_the_slot_and_only_for_its_owner(make_slot: Callable[..., RunSlot]) -> None:
    slot = make_slot()
    slot.acquire("job-a", 60)
    slot.release("job-b")  # not the holder: nothing changes
    assert slot.holder() == "job-a"
    slot.release("job-a")
    assert slot.holder() is None
    assert make_slot().acquire("job-b", 60) is True


def test_renew_extends_the_lease_for_the_holder_only(make_slot: Callable[..., RunSlot]) -> None:
    slot = make_slot()
    assert slot.renew("job-a", 60) is False  # nothing to renew
    slot.acquire("job-a", 60)
    assert slot.renew("job-a", 60) is True
    assert slot.renew("job-b", 60) is False


def test_the_owner_can_take_its_own_slot_again(make_slot: Callable[..., RunSlot]) -> None:
    slot = make_slot()
    assert slot.acquire("job-a", 60) and slot.acquire("job-a", 60)


def test_an_expired_lease_frees_the_slot_on_redis() -> None:
    server = fakeredis.FakeServer()
    slot = RedisSlot(fakeredis.FakeRedis(server=server))
    assert slot.acquire("job-a", 1)
    time.sleep(1.2)
    assert slot.holder() is None and slot.acquire("job-b", 60) is True


def test_an_expired_marker_is_taken_over(backend: Backend) -> None:
    clock = Clock()
    slot = MarkerSlot(backend, clock=clock)
    assert slot.acquire("job-a", 30)
    clock.now += 10
    assert MarkerSlot(backend, clock=clock).acquire("job-b", 30) is False  # still leased
    clock.now += 25  # 35 s after the start: expired
    assert slot.holder() is None
    other = MarkerSlot(backend, clock=clock)
    assert other.acquire("job-b", 30) is True and other.holder() == "job-b"
    assert slot.renew("job-a", 30) is False  # the old owner has lost it


def test_an_unreadable_marker_counts_as_expired(backend: Backend) -> None:
    backend.put("locks/collect.json", b"not json")
    assert MarkerSlot(backend).acquire("job-a", 30) is True


def test_a_resource_name_is_checked() -> None:
    with pytest.raises(ValueError):
        RedisSlot(fakeredis.FakeRedis(), "../escape")
    with pytest.raises(ValueError):
        MarkerSlot(LocalBackend(Path("/tmp/unused-slot-test")), "../escape")


def test_the_resources_are_independent(backend: Backend) -> None:
    assert MarkerSlot(backend, "collect").acquire("job-a", 30)
    assert MarkerSlot(backend, "decider-e4b").acquire("job-b", 30)


# ---- two processes


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _compete_marker(folder: str, owner: str, barrier: Any, results: Any) -> None:
    slot = MarkerSlot(LocalBackend(Path(folder)))
    barrier.wait(timeout=30)
    results.put((owner, slot.acquire(owner, 60)))


def _compete_redis(port: int, owner: str, barrier: Any, results: Any) -> None:
    slot = RedisSlot(redis.Redis(port=port))
    barrier.wait(timeout=30)
    results.put((owner, slot.acquire(owner, 60)))


def _race(target: Callable[..., None], arg: Any, count: int = 4) -> list[tuple[str, bool]]:
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(count)
    results = ctx.Queue()
    processes = [ctx.Process(target=target, args=(arg, f"pod-{i}", barrier, results)) for i in range(count)]
    for p in processes:
        p.start()
    got = [results.get(timeout=60) for _ in range(count)]
    for p in processes:
        p.join(timeout=30)
        assert p.exitcode == 0
    return got


def test_two_processes_cannot_both_take_the_marker_slot(tmp_path: Path) -> None:
    got = _race(_compete_marker, str(tmp_path / "locks"))
    assert sorted(ok for _, ok in got) == [False, False, False, True]


@pytest.fixture
def redis_port() -> Iterator[int]:
    port = _free_port()
    server = TcpFakeServer(("127.0.0.1", port), server_type="redis")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()
    server.server_close()


def test_two_processes_cannot_both_take_the_redis_slot(redis_port: int) -> None:
    got = _race(_compete_redis, redis_port)
    assert sorted(ok for _, ok in got) == [False, False, False, True]
    winner = next(owner for owner, ok in got if ok)
    assert RedisSlot(redis.Redis(port=redis_port)).holder() == winner
