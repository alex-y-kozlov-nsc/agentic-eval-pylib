"""Turn an ``hr.eval_trace`` frame (schema 1) of the RAG app into a ``Turn`` of the trajectory.

The frame is the only contract with the app. Unknown fields in it are dropped at this boundary, so a newer app does not
break an older eval. A different ``schema_version`` is refused. Error messages name fields and types, never values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from .base import safe_errors
from .dataset import Message
from .trajectory import Chunk, Clarification, Outcome, Query, SimulatedUserReply, Turn

FRAME_OBJECT: str = "hr.eval_trace"
SUPPORTED_FRAME_SCHEMA: int = 1
_OUTCOMES: frozenset[str] = frozenset({"answer", "clarification", "route_to_contact", "guardrail", "error"})


class InvalidFrame(ValueError):
    """The app sent an ``hr.eval_trace`` frame that cannot be read."""


class UnsupportedFrameSchema(InvalidFrame):
    """The frame has a ``schema_version`` this library does not read."""


def frame_ids(frame: Mapping[str, Any]) -> tuple[str, str]:
    """The ``(conversation_id, message_id)`` of a frame."""

    conversation: Any = frame.get("conversation_id")
    message: Any = frame.get("message_id")
    if not isinstance(conversation, str) or not isinstance(message, str):
        raise InvalidFrame("frame has no conversation_id or message_id")
    return conversation, message


def turn_from_frame(
    frame: Mapping[str, Any],
    *,
    index: int,
    messages: Sequence[Message],
    content_text: str,
    latency_ms: float,
    reply: SimulatedUserReply | None = None,
) -> Turn:
    """Build the ``Turn`` of a frame. ``messages`` is the history sent, ``latency_ms`` is measured by the caller."""

    version: Any = frame.get("schema_version")
    if version != SUPPORTED_FRAME_SCHEMA:
        raise UnsupportedFrameSchema(
            f"hr.eval_trace schema_version {version!r} is not supported (this library reads {SUPPORTED_FRAME_SCHEMA})"
        )
    kind: Any = frame.get("object", FRAME_OBJECT)
    if kind != FRAME_OBJECT:
        raise InvalidFrame(f"frame object is not {FRAME_OBJECT}")
    _, message_id = frame_ids(frame)
    trace: Any = frame.get("trace")
    if not isinstance(trace, Mapping):
        raise InvalidFrame("frame has no trace")
    outcome: Any = trace.get("outcome")
    if outcome not in _OUTCOMES:
        raise InvalidFrame("trace has an unknown or missing outcome")
    emitted: Any = trace.get("emitted_text")
    if not isinstance(emitted, str):
        raise InvalidFrame("trace has no emitted_text")
    try:
        clarification: Any = trace.get("clarification")
        return Turn(
            index=index,
            message_id=message_id,
            messages=list(messages),
            content_text=content_text,
            emitted_text=emitted,
            outcome=_as_outcome(outcome),
            state_source=str(trace.get("state_source") or "none"),
            clarification=Clarification.model_validate(clarification) if clarification else None,
            deflection=trace.get("deflection"),
            resolved_query=trace.get("resolved_query"),
            slots=dict(trace.get("slots") or {}),
            chunks=[Chunk.model_validate(c) for c in trace.get("chunks") or []],
            finalize_context_count=trace.get("finalize_context_count"),
            queries=[Query.model_validate(q) for q in trace.get("queries") or []],
            references=list(trace.get("references") or []),
            llm_calls=list(trace.get("llm_calls") or []),
            events=list(trace.get("events") or []),
            latency_ms=latency_ms,
            app_latency_ms=trace.get("latency_ms"),
            app_version=trace.get("app_version"),
            reply=reply,
        )
    except ValidationError as exc:
        raise InvalidFrame(f"frame does not match schema_version {SUPPORTED_FRAME_SCHEMA}: {safe_errors(exc)}") from exc


def _as_outcome(value: str) -> Outcome:
    return value  # type: ignore[return-value]  # checked against _OUTCOMES by the caller
