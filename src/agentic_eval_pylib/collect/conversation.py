"""One case as a conversation: send, read the trace, answer clarifications, repeat, and record a ``Trajectory``.

Stop reasons: the app's own outcome (``answer``, ``route_to_contact``, ``guardrail``, ``error``) when it ends the
conversation; ``clarification_cap`` when the app asks more clarifications than the profile allows; and the three that
mean the conversation ended before the app reached an outcome (``no_trace``, ``target_error``, ``answerer_error``),
which a resumed run collects again. Only ``AuthError`` (and a refused gateway key) escape: the run must stop on those.

``warnings`` record two things the judges should know: a later turn whose ``state_source`` is not ``store`` (the
echoed history did not match the app's saved state), and a streamed text that differs from the text the app stored.
Neither holds content.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from ..contracts import Case, Message, Trajectory, Turn
from ..contracts.eval_trace import InvalidFrame, turn_from_frame
from ..contracts.trajectory import SimulatedUserReply, StopReason
from .target import AuthError, NoTraceError, Target, TargetError, TurnResult
from .user import AnswererError, Exchange, SimulatedUser


async def run_case(
    case: Case,
    *,
    run_id: str,
    target: Target,
    user: SimulatedUser,
    max_clarifications: int,
    new_id: Callable[[], str] = lambda: str(uuid.uuid4()),
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Trajectory:
    """Drive the conversation to a stop and return its trajectory."""

    conversation_id: str = f"eval-{new_id()}"
    started_at: datetime = clock()
    started: float = time.perf_counter()
    messages: list[Message] = [*case.prior_turns, Message(role="user", content=case.user_query)]
    turns: list[Turn] = []
    exchanges: list[Exchange] = []
    warnings: list[str] = []
    stop_reason: StopReason
    error: str | None = None

    while True:
        message_id: str = f"msg-{new_id()}"
        try:
            result: TurnResult = await target.send_turn(
                case=case, conversation_id=conversation_id, message_id=message_id, messages=list(messages)
            )
            turn: Turn = turn_from_frame(
                result.frame,
                index=len(turns),
                messages=messages,
                content_text=result.content_text,
                latency_ms=result.latency_ms,
            )
        except AuthError:
            raise
        except (NoTraceError, InvalidFrame) as exc:
            stop_reason, error = "no_trace", str(exc)
            break
        except TargetError as exc:
            stop_reason, error = "target_error", str(exc)
            break
        turns.append(turn)
        if turn.index > 0 and turn.state_source != "store":
            warnings.append(f"turn {turn.index}: state_source={turn.state_source}")
        if turn.content_text != turn.emitted_text:
            warnings.append(f"turn {turn.index}: streamed text differs from emitted_text")
        if turn.outcome != "clarification":
            stop_reason = turn.outcome
            break
        asked: int = sum(1 for t in turns if t.outcome == "clarification")
        if turn.clarification is None:
            stop_reason, error = "error", "clarification outcome without a clarification"
            break
        if asked > max_clarifications:
            stop_reason = "clarification_cap"
            break
        options: tuple[str, ...] = tuple(turn.clarification.options)
        try:
            reply: SimulatedUserReply = await user.reply(case, turn.clarification.question, options, list(exchanges))
        except AnswererError as exc:
            stop_reason, error = "answerer_error", str(exc)
            break
        turns[-1] = turn.model_copy(update={"reply": reply})
        exchanges.append(Exchange(question=turn.clarification.question, options=options, reply=reply.reply))
        # The emitted text goes back verbatim: it is how the app finds this conversation's state.
        messages = [
            *messages,
            Message(role="assistant", content=turn.emitted_text),
            Message(role="user", content=reply.reply),
        ]

    return Trajectory(
        run_id=run_id,
        case_id=case.id,
        conversation_id=conversation_id,
        golden_answer_hash=case.golden_answer_hash,
        turns=turns,
        stop_reason=stop_reason,
        error=error,
        warnings=warnings,
        started_at=started_at,
        ended_at=clock(),
        wall_ms=round((time.perf_counter() - started) * 1000.0, 1),
    )
