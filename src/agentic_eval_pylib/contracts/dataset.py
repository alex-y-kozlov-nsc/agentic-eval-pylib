"""Cases, reference facts and dataset versions: what a run is measured against."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, field_validator, model_validator

from .base import Contract, Versioned, text_hash

Persona = Literal["executive", "manager", "professional", "craft"]
Role = Literal["user", "assistant"]
AnswerType = Literal["documented", "contact", "mixed"]
FactReview = Literal["proposed", "accepted", "edited", "deleted"]
DatasetStatus = Literal["draft", "reviewed", "frozen"]
ChangeKind = Literal["added", "removed", "changed"]

CaseId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$", max_length=80)]
FactId = Annotated[str, StringConstraints(pattern=r"^f[0-9]+$")]


class Message(Contract):
    """One message of a conversation, as sent to the app."""

    role: Role
    content: str


class PromptRef(Contract):
    """A prompt as used by a run: its name in Langfuse, the pinned version, and the hash of the text that was used."""

    name: str
    version: int | None = None  # None when the packaged fallback copy was used
    sha256: str
    source: Literal["langfuse", "fallback"] = "langfuse"


class Case(Versioned):
    """One golden question with its golden answer. A row of the golden sheet."""

    id: CaseId
    persona: Persona
    user_query: str = Field(min_length=1)
    golden_answer: str = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    topic: str | None = None
    prior_turns: list[Message] = Field(default_factory=list)

    @property
    def golden_answer_hash(self) -> str:
        return text_hash(self.golden_answer)


class Fact(Contract):
    """An atomic statement taken from a golden answer. Its id stays when a neighbour is deleted in review."""

    id: FactId
    text: str = Field(min_length=1)
    review: FactReview = "proposed"


class ReferenceFacts(Versioned):
    """What fact extraction produced for one case, and the review state. Only scoring uses it."""

    case_id: CaseId
    golden_answer_hash: str
    answer_type: AnswerType
    expected_department: str | None = None
    facts: list[Fact] = Field(default_factory=list)
    reviewed: bool = False
    extracted_with: PromptRef | None = None
    model: str = ""
    reviewed_by: str | None = None
    reviewed_at: AwareDatetime | None = None

    @field_validator("facts")
    @classmethod
    def _unique_fact_ids(cls, facts: list[Fact]) -> list[Fact]:
        ids: list[str] = [f.id for f in facts]
        if len(ids) != len(set(ids)):
            raise ValueError("fact ids must be unique")
        return facts

    @model_validator(mode="after")
    def _answer_type_rules(self) -> Self:
        live: list[Fact] = [f for f in self.facts if f.review != "deleted"]
        if self.answer_type in ("contact", "mixed") and not (self.expected_department or "").strip():
            raise ValueError(f"answer_type {self.answer_type} needs an expected_department")
        if self.answer_type == "documented" and not live:
            raise ValueError("a documented answer needs at least one fact")
        return self


class CaseChange(Versioned):
    """One line of ``changes.jsonl``: what changed in a case against the parent version, and why."""

    case_id: CaseId
    kind: ChangeKind
    reason: str = ""


class DatasetVersion(Versioned):
    """``dataset.json``: one immutable version of a golden dataset once it is frozen."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    status: DatasetStatus = "draft"
    parent_version: str | None = None
    content_hash: str | None = None
    case_count: int = Field(ge=0)
    created_at: AwareDatetime
    created_by: str = ""
    source_sha256: str | None = None  # the workbook this version was imported from
    # Cases left out of runs, with the reason. A version can be frozen when every other case is reviewed.
    excluded: dict[CaseId, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _frozen_has_hash(self) -> Self:
        if self.status == "frozen" and not self.content_hash:
            raise ValueError("a frozen dataset version needs a content_hash")
        return self
