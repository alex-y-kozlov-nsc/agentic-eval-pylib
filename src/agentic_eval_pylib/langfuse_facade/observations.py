"""Reading observations back, and waiting until ingestion has delivered them.

Uses the SDK (``iter_observation_pages``, which calls ``GET /api/public/v2/observations``). On our Langfuse the v1
trace and observation endpoints return 404 for data sent over OTLP with ingestion version 4, so every read goes
through v2. Ingestion is asynchronous: spans become readable 2 to 9 seconds after the request, so a reader waits.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langfuse import Langfuse

DEFAULT_FIELDS: str = "core,basic,io,metadata"


def read_observations(
    client: Langfuse,
    *,
    trace_id: str | None = None,
    session_id: str | None = None,
    fields: str = DEFAULT_FIELDS,
    page_size: int = 1000,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    """All observations of a trace or a session, as plain dicts (``None`` values dropped), across pages."""

    if trace_id is None and session_id is None:
        raise ValueError("give a trace_id or a session_id")
    rows: list[dict[str, Any]] = []
    for page in client.iter_observation_pages(
        trace_id=trace_id, session_id=session_id, fields=fields, limit=page_size, max_items=max_items
    ):
        rows.extend(item.model_dump(mode="json", exclude_none=True) for item in page.data)
    return rows


@dataclass(frozen=True)
class IngestionWait:
    complete: bool
    observations: list[dict[str, Any]]
    waited_s: float
    polls: int


def wait_for_ingestion(
    client: Langfuse,
    *,
    trace_id: str,
    expected: int | None = None,
    is_complete: Callable[[list[dict[str, Any]]], bool] | None = None,
    timeout_s: float = 60.0,
    poll_s: float = 2.0,
    fields: str = DEFAULT_FIELDS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> IngestionWait:
    """Poll until the trace has ``expected`` observations (or ``is_complete`` accepts them), within ``timeout_s``.

    Returns what it has when the time is up, with ``complete=False``: the caller marks the case ``incomplete`` and
    does not judge it. At least one poll always happens.
    """

    if expected is None and is_complete is None:
        raise ValueError("give the number of expected observations or an is_complete check")
    started: float = clock()
    polls: int = 0
    rows: list[dict[str, Any]] = []
    while True:
        rows = read_observations(client, trace_id=trace_id, fields=fields)
        polls += 1
        done: bool = is_complete(rows) if is_complete is not None else len(rows) >= (expected or 0)
        waited: float = clock() - started
        if done:
            return IngestionWait(True, rows, waited, polls)
        if waited + poll_s > timeout_s:
            return IngestionWait(False, rows, waited, polls)
        sleep(poll_s)
