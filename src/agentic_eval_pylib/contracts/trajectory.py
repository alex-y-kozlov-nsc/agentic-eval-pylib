"""The trajectory: the recorded conversation of one case. Written once by the Test User, read by every judge."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AwareDatetime, Field

from .base import Contract, Tolerant, Versioned
from .dataset import CaseId, Message

Outcome = Literal["answer", "clarification", "route_to_contact", "guardrail", "error"]
StopReason = Literal[
    "answer",
    "route_to_contact",
    "guardrail",
    "error",
    "clarification_cap",
    "no_trace",
    "answerer_error",
    "target_error",
]
ReplyKind = Literal["option", "value", "all", "not_sure"]

# A conversation that ended before the app reached an outcome of its own. A resumed run collects these cases again.
RETRY_STOP_REASONS: frozenset[str] = frozenset({"no_trace", "target_error", "answerer_error"})
ANSWERED_OUTCOMES: frozenset[str] = frozenset({"answer", "route_to_contact"})


class Hit(Tolerant):
    round_id: int
    query_id: int
    rank: int | None = None
    raw_score: float | None = None


class Chunk(Tolerant):
    """A passage the app retrieved. ``text`` is HR content: it is stored, never logged."""

    rank: int
    key: str
    text: str
    source_file_name: str = ""
    page_number: int | None = None
    index: str = ""
    indices: list[str] = Field(default_factory=list)
    relevance: float | None = None
    hits: list[Hit] = Field(default_factory=list)


class Query(Tolerant):
    query_id: int
    round_id: int
    query: str
    hit_count: int = 0


class Clarification(Tolerant):
    question: str
    options: list[str] = Field(default_factory=list)
    dimension: str = ""
    thread_clarifications: int | None = None
    thread_dimensions: list[str] = Field(default_factory=list)


class SimulatedUserReply(Contract):
    """What the simulated user chose to answer a clarification, and the reply text that was sent to the app."""

    kind: ReplyKind
    option_index: int | None = None
    value: str | None = None
    rationale: str = ""
    reply: str
    model: str | None = None


class Turn(Contract):
    """One request and response. The app's own trace of the turn is flattened into the fields below."""

    index: int = Field(ge=0)
    message_id: str
    messages: list[Message]  # the whole history that was sent
    content_text: str  # the text as streamed, status lines removed
    emitted_text: str  # the text the app stored as the assistant message
    outcome: Outcome
    state_source: str = "none"
    clarification: Clarification | None = None
    deflection: dict[str, Any] | None = None
    resolved_query: str | None = None
    slots: dict[str, Any] = Field(default_factory=dict)
    chunks: list[Chunk] = Field(default_factory=list)
    finalize_context_count: int | None = None
    queries: list[Query] = Field(default_factory=list)
    references: list[dict[str, Any]] = Field(default_factory=list)
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float  # measured by the Test User, from the request to the end of the stream
    app_latency_ms: float | None = None  # reported by the app in its trace
    app_version: str | None = None
    reply: SimulatedUserReply | None = None  # set on a turn where the app asked a question

    def context_chunks(self) -> list[Chunk]:
        """What the answer prompt read: the top ``finalize_context_count`` chunks, or none if it did not run."""

        if self.finalize_context_count is None:
            return []
        return self.chunks[: self.finalize_context_count]

    def is_answered(self) -> bool:
        """The turn gave the employee an answer: the outcome is an answer or a contact, and the text is not empty."""

        return self.outcome in ANSWERED_OUTCOMES and bool(self.emitted_text.strip())


class Trajectory(Versioned):
    """``trajectories/<case id>.json``: the conversation of one case in one run."""

    run_id: str
    case_id: CaseId
    conversation_id: str
    golden_answer_hash: str
    turns: list[Turn] = Field(default_factory=list)
    stop_reason: StopReason
    error: str | None = None  # a short, content-free message
    warnings: list[str] = Field(default_factory=list)
    started_at: AwareDatetime
    ended_at: AwareDatetime
    wall_ms: float = Field(ge=0)

    def final_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def is_answered(self) -> bool:
        final: Turn | None = self.final_turn()
        return final is not None and final.is_answered()

    def needs_retry(self) -> bool:
        return self.stop_reason in RETRY_STOP_REASONS

    def app_versions(self) -> list[str]:
        return sorted({t.app_version for t in self.turns if t.app_version})
