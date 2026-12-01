"""Base of the contracts: strict models, a schema version, canonical JSON and content hashes.

Every stored object is a ``Versioned`` contract. A reader refuses a ``schema_version`` it does not know, with a message
that names both versions, and it never includes the offending value (values can be HR content).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


class UnsupportedSchemaVersion(ValueError):
    """A stored object has a ``schema_version`` this library does not read."""


class Contract(BaseModel):
    """A strict model: an unknown field is an error, so a typo in a stored file is found when it is read."""

    model_config = ConfigDict(extra="forbid")


class Tolerant(BaseModel):
    """A model for data that comes from another system (the RAG app): unknown fields are dropped at the boundary."""

    model_config = ConfigDict(extra="ignore")


class Versioned(Contract):
    """A top-level stored object. ``SCHEMA_VERSION`` is the one version of the class that this library reads."""

    SCHEMA_VERSION: ClassVar[int] = 1
    schema_version: int = 1

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != cls.SCHEMA_VERSION:
            raise ValueError(f"schema_version {value} is not supported (this library reads {cls.SCHEMA_VERSION})")
        return value


def read_json[V: Versioned](model: type[V], text: str) -> V:
    """Parse and validate a stored object. An unknown ``schema_version`` raises ``UnsupportedSchemaVersion``."""

    payload: Any = json.loads(text)
    if isinstance(payload, dict):
        found: Any = payload.get("schema_version")
        if found is not None and found != model.SCHEMA_VERSION:
            raise UnsupportedSchemaVersion(
                f"{model.__name__}: schema_version {found!r} is not supported "
                f"(this library reads {model.SCHEMA_VERSION})"
            )
    return model.model_validate(payload)


def safe_errors(exc: ValidationError) -> str:
    """The location and message of each validation error, without the input values (which can be HR content).

    Pydantic keeps the offending input in a separate field of the error (left out here) and its messages never repeat
    it, so ``msg`` is safe to show: it is either a generic text or the constant text of one of our own validators.
    """

    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors(include_input=False, include_url=False)
    )


def canonical_json(value: Any) -> str:
    """Stable JSON: sorted keys, no spaces, UTF-8 characters kept. The same value always gives the same text."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(value: Any) -> str:
    """SHA-256 (hex) of the canonical JSON of a model or of plain data."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    """The 16-character text hash that today's tool stores as ``golden_answer_hash`` (kept for compatibility)."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
