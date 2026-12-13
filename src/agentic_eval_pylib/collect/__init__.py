"""Collecting one conversation: the app client, the simulated user and the conversation loop.

Needs ``httpx`` and ``strands``.

``run_case`` holds the conversation of one case with the RAG app and returns a ``Trajectory``. ``HttpTarget`` is the app
client, ``TieredUser`` is the simulated user (options through the decider, values through the LLM, with the leak guard).
Running many cases, resuming and the run manifest are story 10.
"""

from .conversation import run_case
from .prompt import ANSWERER_PROMPT_NAME, packaged_answerer_prompt
from .run import CircuitBreaker, RunRefused, Selection, collect_run
from .target import (
    EVAL_TRACE_HEADER,
    AuthError,
    HttpTarget,
    NoTraceError,
    Target,
    TargetError,
    TurnResult,
    parse_stream,
    request_body,
)
from .user import (
    AnswererError,
    Exchange,
    ReplySchema,
    SimulatedUser,
    TieredUser,
    llm_prompt,
    render_reply,
)

__all__ = [
    "ANSWERER_PROMPT_NAME",
    "CircuitBreaker",
    "RunRefused",
    "Selection",
    "collect_run",
    "EVAL_TRACE_HEADER",
    "AnswererError",
    "AuthError",
    "Exchange",
    "HttpTarget",
    "NoTraceError",
    "ReplySchema",
    "SimulatedUser",
    "Target",
    "TargetError",
    "TieredUser",
    "TurnResult",
    "llm_prompt",
    "packaged_answerer_prompt",
    "parse_stream",
    "render_reply",
    "request_body",
    "run_case",
]
