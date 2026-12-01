"""The storage interface that the store needs, and the errors it raises."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class StoreError(Exception):
    """A store operation failed. Messages hold keys, never object content."""


class NotFound(StoreError, LookupError):
    """The key does not exist."""


class AlreadyExists(StoreError):
    """A write-once write found the key already there."""


def check_key(key: str) -> str:
    """A key is a relative path of safe segments. Raises ``ValueError`` for anything else."""

    parts: list[str] = key.split("/")
    if not key or key.startswith("/") or any(p in ("", ".", "..") for p in parts[:-1]) or parts[-1] in (".", ".."):
        raise ValueError("not a valid store key")
    if "\\" in key or "\x00" in key:
        raise ValueError("not a valid store key")
    return key


class Backend(Protocol):
    """Where the bytes live: a local folder, or an S3 bucket."""

    def put(self, key: str, data: bytes, *, overwrite: bool = True) -> None:
        """Write an object. With ``overwrite=False`` an existing key raises ``AlreadyExists`` and is left unchanged."""

    def get(self, key: str) -> bytes:
        """Read an object. A missing key raises ``NotFound``."""

    def exists(self, key: str) -> bool: ...

    def list_keys(self, prefix: str = "") -> list[str]:
        """All keys that start with ``prefix``, sorted, however many there are."""

    def list_prefixes(self, prefix: str = "") -> list[str]:
        """The next path level below ``prefix``, as full prefixes ending in ``/``, sorted."""

    def delete_many(self, keys: Sequence[str]) -> None: ...
