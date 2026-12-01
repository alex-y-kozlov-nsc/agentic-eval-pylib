"""The guards of fact extraction: what makes a model's output a valid set of facts.

They are the guards of today's ``annotate``: facts are deduplicated and numbered ``f1``..``fn``; ``contact`` and
``mixed`` answers need an expected department; ``documented`` and ``mixed`` answers need at least one fact;
``documented`` answers have no department. Messages name the rule and never repeat the model's output, because the
output is derived from HR content.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from ..contracts import Fact
from ..contracts.dataset import AnswerType
from ..text import normalize

ANSWER_TYPES: tuple[str, ...] = ("documented", "contact", "mixed")


class ExtractionInvalid(ValueError):
    """The model's output is not a valid extraction. The message names the broken rule, not the content."""


@dataclass(frozen=True)
class Extraction:
    answer_type: AnswerType
    expected_department: str | None
    facts: list[Fact]


def dedupe_facts(texts: Sequence[str]) -> list[Fact]:
    """Number the distinct facts ``f1``..``fn`` in order. Texts that differ only in case or edge punctuation are one."""

    seen: set[str] = set()
    facts: list[Fact] = []
    for text in texts:
        cleaned: str = " ".join(str(text).split())
        key: str = normalize(cleaned)
        if not key or key in seen:
            continue
        seen.add(key)
        facts.append(Fact(id=f"f{len(facts) + 1}", text=cleaned))
    return facts


def validate_extraction(raw: Mapping[str, Any]) -> Extraction:
    """Turn the model's raw output into an ``Extraction`` or raise ``ExtractionInvalid``."""

    answer_type: object = raw.get("answer_type")
    if answer_type not in ANSWER_TYPES:
        raise ExtractionInvalid(f"answer_type must be one of {', '.join(ANSWER_TYPES)}")
    department: str = " ".join(str(raw.get("expected_department") or "").split())
    if answer_type in ("contact", "mixed") and not department:
        raise ExtractionInvalid(f"answer_type {answer_type} needs expected_department")
    raw_facts: object = raw.get("facts")
    if not isinstance(raw_facts, list):
        raise ExtractionInvalid("facts must be a list")
    facts: list[Fact] = dedupe_facts([str(fact) for fact in raw_facts])
    if answer_type != "contact" and not facts:
        raise ExtractionInvalid(f"answer_type {answer_type} needs at least one fact")
    return Extraction(
        answer_type=cast(AnswerType, answer_type),
        expected_department=(department or None) if answer_type != "documented" else None,
        facts=facts,
    )
