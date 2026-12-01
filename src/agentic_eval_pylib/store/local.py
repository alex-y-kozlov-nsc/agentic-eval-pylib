"""A backend on a local folder, for development, notebooks and tests that need no S3 at all."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .backend import AlreadyExists, NotFound, check_key


class LocalBackend:
    """Objects are files under ``root``. Writes are atomic: a reader never sees a half-written file."""

    def __init__(self, root: Path) -> None:
        self._root: Path = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self._root / check_key(key)

    def put(self, key: str, data: bytes, *, overwrite: bool = True) -> None:
        path: Path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            if overwrite:
                os.replace(temporary, path)
            else:
                try:
                    os.link(temporary, path)  # fails if the key exists: the write-once guarantee
                except FileExistsError:
                    raise AlreadyExists(key) from None
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def get(self, key: str) -> bytes:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            raise NotFound(key) from None

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_keys(self, prefix: str = "") -> list[str]:
        keys: list[str] = []
        for path in self._root.rglob("*"):
            if path.is_file() and not path.name.startswith(".tmp-"):
                key: str = path.relative_to(self._root).as_posix()
                if key.startswith(prefix):
                    keys.append(key)
        return sorted(keys)

    def list_prefixes(self, prefix: str = "") -> list[str]:
        found: set[str] = set()
        for key in self.list_keys(prefix):
            rest: str = key[len(prefix) :]
            if "/" in rest:
                found.add(prefix + rest.split("/", 1)[0] + "/")
        return sorted(found)

    def delete_many(self, keys: Sequence[str]) -> None:
        for key in keys:
            self._path(key).unlink(missing_ok=True)
