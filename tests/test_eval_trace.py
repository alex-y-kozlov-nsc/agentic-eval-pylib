"""Frames of the RAG app (``hr.eval_trace``, schema 1) become turns. All frames here are synthetic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_eval_pylib.contracts import (
    InvalidFrame,
    Message,
    SimulatedUserReply,
    UnsupportedFrameSchema,
    frame_ids,
    turn_from_frame,
)

FIXTURES: Path = Path(__file__).parent / "fixtures" / "frames"
HISTORY: list[Message] = [Message(role="user", content="SYNTHETIC question")]


def frame(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return data


def convert(name: str, **kw: Any) -> Any:
    return turn_from_frame(
        frame(name), index=0, messages=HISTORY, content_text="SYNTHETIC streamed", latency_ms=50.0, **kw
    )


def test_an_answer_frame_becomes_a_turn_with_everything_the_judges_need() -> None:
    t = convert("answer")
    assert (t.outcome, t.state_source, t.message_id) == ("answer", "store", "msg-synthetic-0001")
    assert [c.key for c in t.chunks] == ["doc-a#1", "doc-b#4"]
    assert t.chunks[0].page_number == 3 and t.chunks[0].hits[0].raw_score == 0.8
    assert [c.key for c in t.context_chunks()] == ["doc-a#1"]
    assert t.queries[0].hit_count == 2 and t.references == [{"key": "doc-a#1"}]
    assert t.latency_ms == 50.0 and t.app_latency_ms == 812.5 and t.app_version == "synthetic-1"
    assert t.content_text == "SYNTHETIC streamed" and t.messages == HISTORY
    assert t.is_answered()


def test_unknown_fields_of_a_newer_app_are_dropped_at_the_boundary() -> None:
    t = convert("answer")
    dumped = t.model_dump()
    assert "future_chunk_field" not in json.dumps(dumped) and "future_frame_field" not in json.dumps(dumped)


def test_a_clarification_frame_keeps_the_question_and_the_options() -> None:
    reply = SimulatedUserReply(kind="option", option_index=1, reply="Non-agreement", model="synthetic")
    t = convert("clarification", reply=reply)
    assert t.outcome == "clarification" and not t.is_answered()
    assert t.clarification is not None and t.clarification.options == ["Agreement", "Non-agreement"]
    assert t.clarification.thread_clarifications == 1 and t.reply == reply


def test_a_contact_frame_keeps_the_deflection() -> None:
    t = convert("route_to_contact")
    assert t.outcome == "route_to_contact" and t.is_answered()
    assert t.deflection == {"department": "Benefits Service Center"}


def test_an_error_frame_is_a_turn_that_is_not_answered() -> None:
    t = convert("error")
    assert t.outcome == "error" and t.emitted_text == "" and not t.is_answered()


def test_a_different_schema_version_is_refused() -> None:
    with pytest.raises(UnsupportedFrameSchema, match="reads 1"):
        convert("wrong_version")


def test_a_frame_without_a_trace_is_refused() -> None:
    with pytest.raises(InvalidFrame, match="no trace"):
        convert("missing_trace")


def test_ids_are_required() -> None:
    assert frame_ids(frame("answer")) == ("eval-synthetic-0001", "msg-synthetic-0001")
    with pytest.raises(InvalidFrame):
        frame_ids({"conversation_id": "x"})


def test_an_unknown_outcome_is_refused() -> None:
    bad = frame("answer")
    bad["trace"]["outcome"] = "maybe"
    with pytest.raises(InvalidFrame, match="outcome"):
        turn_from_frame(bad, index=0, messages=HISTORY, content_text="", latency_ms=1.0)


def test_error_messages_name_fields_and_never_echo_content() -> None:
    with pytest.raises(InvalidFrame) as info:
        convert("bad_type")
    message = str(info.value)
    assert "rank" in message
    assert "SYNTHETIC-SECRET-TEXT-123" not in message
