"""A scripted RAG app for tests: a list of steps per case id, each a trace body (a dict) or an exception to raise.

A trace body is wrapped in a schema-1 ``hr.eval_trace`` frame that carries the request's ids, and the streamed text is
the body's ``emitted_text`` unless ``content_override`` replaces it. Every request is recorded. Standard library only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..collect.target import TargetError, TurnResult, request_body
from ..contracts import Case, Message


def trace_body(outcome: str = "answer", text: str = "SYNTHETIC answer", **extra: Any) -> dict[str, Any]:
    """A minimal trace body for a turn. ``extra`` overrides or adds fields (``state_source``, ...)."""

    body: dict[str, Any] = {
        "outcome": outcome,
        "emitted_text": text,
        "state_source": "store",
        "resolved_query": "SYNTHETIC query",
        "slots": {},
        "chunks": [],
        "finalize_context_count": 0,
        "queries": [],
        "references": [],
        "llm_calls": [],
        "events": [],
        "latency_ms": 12.5,
        "app_version": "synthetic-1",
    }
    body.update(extra)
    return body


def clarification_body(
    question: str = "SYNTHETIC question?", options: Sequence[str] = (), **extra: Any
) -> dict[str, Any]:
    return trace_body(
        "clarification", f"{question}", clarification={"question": question, "options": list(options)}, **extra
    )


@dataclass
class ScriptedTarget:
    script: dict[str, list[dict[str, Any] | Exception]] = field(default_factory=dict)
    content_override: dict[str, str] = field(default_factory=dict)  # case id -> streamed text that differs from emitted
    requests: list[dict[str, Any]] = field(default_factory=list)

    async def send_turn(
        self, *, case: Case, conversation_id: str, message_id: str, messages: Sequence[Message]
    ) -> TurnResult:
        self.requests.append(request_body(case, conversation_id, message_id, messages))
        steps: list[dict[str, Any] | Exception] = self.script.get(case.id) or []
        if not steps:
            raise TargetError("the scripted app has no more turns for this case")
        step: dict[str, Any] | Exception = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        frame: dict[str, Any] = {
            "object": "hr.eval_trace",
            "schema_version": 1,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "trace": step,
        }
        text: str = self.content_override.get(case.id, step["emitted_text"])
        return TurnResult(content_text=text, frame=frame, latency_ms=10.0)
