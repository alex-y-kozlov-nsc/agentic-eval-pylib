"""The RAG app as a black box: send one turn, read the stream, return the text and the ``hr.eval_trace`` frame.

``HttpTarget`` talks to a deployed ``/chat/completions`` with ``Accept: text/event-stream`` and the header that turns
the trace frame on. It retries a failed turn once. The frame is returned as a raw dict and turned into a ``Turn`` by
``turn_from_frame``. Error messages name the status and never the response body, which could echo content. The token
is read by the caller from the environment the profile names; it is never logged and never in a message.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from ..contracts import Case, Message
from ..contracts.eval_trace import FRAME_OBJECT

EVAL_TRACE_HEADER: str = "X-NSIQ-Eval-Trace"
_STATUS_LINE: re.Pattern[str] = re.compile(r"^__status__:[^\n]*(?:\n|$)", re.MULTILINE)


class TargetError(RuntimeError):
    """The turn could not be completed (server error, timeout, bad response)."""


class AuthError(TargetError):
    """The app rejected the token (401). The run stops and is resumed with a fresh token."""


class NoTraceError(TargetError):
    """The stream ended without an ``hr.eval_trace`` frame (usually the app flag is off)."""


@dataclass(frozen=True)
class TurnResult:
    content_text: str  # the streamed text, status lines removed
    frame: Mapping[str, Any]  # the ``hr.eval_trace`` frame as sent
    latency_ms: float  # from the request to the end of the stream


class Target(Protocol):
    async def send_turn(
        self, *, case: Case, conversation_id: str, message_id: str, messages: Sequence[Message]
    ) -> TurnResult: ...


def request_body(case: Case, conversation_id: str, message_id: str, messages: Sequence[Message]) -> dict[str, Any]:
    return {
        "conversationId": conversation_id,
        "messageId": message_id,
        "use_case": "hr_documents",
        "persona": case.persona,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
    }


def parse_stream(lines: Sequence[str]) -> tuple[str, dict[str, Any] | None]:
    """The content text (status lines removed) and the trace frame, from SSE ``data:`` lines."""

    parts: list[str] = []
    frame: dict[str, Any] | None = None
    for line in lines:
        if not line.startswith("data:"):
            continue
        data: str = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload: object = json.loads(data)
        except ValueError:
            continue  # a stream line that is not JSON is skipped; the frame check below catches a broken stream
        if not isinstance(payload, dict):
            continue
        kind: object = payload.get("object")
        if kind == FRAME_OBJECT:
            frame = payload
        elif kind == "chat.completion.chunk":
            for choice in payload.get("choices") or []:
                content: object = (choice.get("delta") or {}).get("content")
                if isinstance(content, str):
                    parts.append(content)
    return _STATUS_LINE.sub("", "".join(parts)), frame


class HttpTarget:
    def __init__(
        self,
        url: str,
        token: str,
        *,
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delay_s: float = 5.0,
    ) -> None:
        if not token.strip():
            raise ValueError("the app token is empty")
        self._url: str = url
        self._token: str = token
        self._timeout_s: float = timeout_s
        self._retry_delay_s: float = retry_delay_s
        self._client: httpx.AsyncClient = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=30.0), transport=transport
        )

    def __repr__(self) -> str:
        return f"HttpTarget(url={self._url!r})"  # never the token

    async def aclose(self) -> None:
        await self._client.aclose()

    async def send_turn(
        self, *, case: Case, conversation_id: str, message_id: str, messages: Sequence[Message]
    ) -> TurnResult:
        body: dict[str, Any] = request_body(case, conversation_id, message_id, messages)
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            EVAL_TRACE_HEADER: "1",
        }
        last_error: str = ""
        for attempt in (1, 2):
            started: float = time.perf_counter()
            try:
                # httpx's timeout bounds each read only, so a stream that keeps trickling needs a limit of its own.
                async with asyncio.timeout(self._timeout_s):
                    async with self._client.stream("POST", self._url, json=body, headers=headers) as response:
                        if response.status_code == 401:
                            raise AuthError("the app rejected the bearer token (401); refresh it and resume the run")
                        if response.status_code >= 500:
                            last_error = f"HTTP {response.status_code}"
                        elif response.status_code >= 400:
                            raise TargetError(f"the app answered HTTP {response.status_code}")
                        else:
                            lines: list[str] = [line async for line in response.aiter_lines()]
                            latency_ms: float = (time.perf_counter() - started) * 1000.0
                            text, frame = parse_stream(lines)
                            if frame is None:
                                raise NoTraceError(
                                    "no hr.eval_trace frame in the stream: is the trace flag on in the app?"
                                )
                            return TurnResult(content_text=text, frame=frame, latency_ms=latency_ms)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = type(exc).__name__
            except TimeoutError:
                last_error = f"no complete reply within {self._timeout_s:g} s"
            if attempt == 1:
                await asyncio.sleep(self._retry_delay_s)
        raise TargetError(f"the turn failed after a retry ({last_error})")
