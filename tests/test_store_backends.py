"""The backend contract, on every backend; and what only S3 can show: tags, encryption, conditional writes."""

from __future__ import annotations

import pytest
from conftest import S3Factory

from agentic_eval_pylib.store import AlreadyExists, Backend, NotFound, S3Backend, StoreError

# ---------------------------------------------------------------- the contract, on local, moto and moto server


def test_put_get_exists_round_trip(backend: Backend) -> None:
    assert not backend.exists("a/b/c.json")
    backend.put("a/b/c.json", b'{"x": 1}')
    assert backend.exists("a/b/c.json")
    assert backend.get("a/b/c.json") == b'{"x": 1}'


def test_a_missing_key_raises_not_found(backend: Backend) -> None:
    with pytest.raises(NotFound):
        backend.get("nothing/here.json")
    assert not backend.exists("nothing/here.json")


def test_overwrite_is_allowed_by_default(backend: Backend) -> None:
    backend.put("k.json", b"one")
    backend.put("k.json", b"two")
    assert backend.get("k.json") == b"two"


def test_write_once_refuses_a_second_write_and_keeps_the_first(backend: Backend) -> None:
    backend.put("once.json", b"first", overwrite=False)
    with pytest.raises(AlreadyExists):
        backend.put("once.json", b"second", overwrite=False)
    assert backend.get("once.json") == b"first"


def test_listing_paginates_past_1000_keys_and_lists_prefixes(backend: Backend) -> None:
    for i in range(1205):
        backend.put(f"judgements/j1/cases/r1/case-{i:04d}.json", b"{}")
    backend.put("runs/r1/manifest.json", b"{}")
    keys = backend.list_keys("judgements/j1/cases/r1/")
    assert len(keys) == 1205 and keys == sorted(keys)
    assert keys[0] == "judgements/j1/cases/r1/case-0000.json"
    assert backend.list_prefixes("") == ["judgements/", "runs/"]
    assert backend.list_prefixes("judgements/j1/") == ["judgements/j1/cases/"]
    assert backend.list_keys("nothing/") == []


def test_delete_many_removes_more_than_1000_objects(backend: Backend) -> None:
    keys = [f"tmp/{i:04d}.json" for i in range(1100)]
    for key in keys:
        backend.put(key, b"x")
    backend.put("keep/me.json", b"x")
    backend.delete_many(keys)
    assert backend.list_keys("tmp/") == []
    assert backend.exists("keep/me.json")


def test_a_large_object_round_trips(backend: Backend) -> None:
    payload = b"0123456789abcdef" * (20_000_000 // 16)
    backend.put("big/blob.bin", payload)
    assert backend.get("big/blob.bin") == payload


@pytest.mark.parametrize("bad", ["", "/abs/key", "../up.json", "a/../b.json", "a//b.json", "a\\b.json", "a/./b.json"])
def test_unsafe_keys_are_refused(backend: Backend, bad: str) -> None:
    with pytest.raises(ValueError, match="not a valid store key"):
        backend.put(bad, b"x")


# ---------------------------------------------------------------- S3 only: tags, encryption, errors


def test_every_object_carries_the_retention_tag(s3_factory: S3Factory) -> None:
    backend = s3_factory()
    backend.put("runs/r1/manifest.json", b"{}")
    backend.put("runs/r1/trajectories/1.json", b"{}", overwrite=False)
    backend.put("verdicts/ab/abcdef0123456789.json", b"{}", overwrite=False)
    for key in backend.list_keys(""):
        assert backend.tags(key) == {"hr-eval-retention": "90d"}, key


def test_the_retention_tag_can_be_changed_or_turned_off(s3_factory: S3Factory) -> None:
    custom = s3_factory(retention_tag="hr-eval-retention=30d")
    custom.put("k.json", b"{}")
    assert custom.tags("k.json") == {"hr-eval-retention": "30d"}
    plain = s3_factory(retention_tag=None)
    plain.put("k.json", b"{}")
    assert plain.tags("k.json") == {}


def test_server_side_encryption_is_sent_when_on_and_omitted_when_off(s3_factory: S3Factory) -> None:
    encrypted = s3_factory()  # the default is AES256
    encrypted.put("k.json", b"{}")
    assert encrypted.encryption("k.json") == "AES256"
    plain = s3_factory(sse=None)  # SeaweedFS rejects the header, so it must be possible to leave it out
    plain.put("k.json", b"{}")
    assert plain.encryption("k.json") is None


def test_write_once_sends_a_conditional_write_that_the_server_enforces(s3_factory: S3Factory) -> None:
    backend = s3_factory()
    backend.put("once.json", b"first", overwrite=False)
    with pytest.raises(AlreadyExists):
        backend.put("once.json", b"second", overwrite=False)
    assert backend.tags("once.json") == {"hr-eval-retention": "90d"}


def test_a_prefix_keeps_everything_under_it(s3_factory: S3Factory) -> None:
    base = s3_factory()
    scoped = S3Backend("ignored", client=base._client, prefix="team-a")  # noqa: SLF001 - same client, same bucket below
    scoped._bucket = base._bucket  # noqa: SLF001
    scoped.put("runs/r1/manifest.json", b"{}")
    assert base.list_keys("") == ["team-a/runs/r1/manifest.json"]
    assert scoped.list_keys("") == ["runs/r1/manifest.json"]
    assert scoped.list_prefixes("") == ["runs/"]


def test_a_failed_write_names_the_key_and_the_error_code_only(s3_factory: S3Factory) -> None:
    backend = s3_factory()
    broken = S3Backend("no-such-bucket-at-all", client=backend._client)  # noqa: SLF001
    with pytest.raises(StoreError) as info:
        broken.put("runs/r1/manifest.json", b"SYNTHETIC-SECRET-BODY")
    assert "runs/r1/manifest.json" in str(info.value)
    assert "SYNTHETIC-SECRET-BODY" not in str(info.value)
