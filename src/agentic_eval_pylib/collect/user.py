"""The simulated user: the only component that reads the golden answer during a conversation.

When the app asks a clarification question the simulated user replies in two steps, a cascade:

1. **Options, through the decider.** If the app offered options, a decision model picks the one that fits the employee's
   situation as the golden answer describes it, or "none of these fit". The reply sent to the app is the option text
   itself, so no golden-answer wording can reach the app. If the decider is confident (its top probability is above
   the band) the reply is final.
2. **Values, through the LLM.** If there are no options, no option fits, or the decider is unsure or unavailable, an LLM
   chooses a ``kind`` (an option, a short value, "all of them", "not sure"). The reply is rendered by code from that
   choice. A value has at most 12 words and is checked by the **leak guard**: it may not share a run of words with the
   golden answer.

The model's output is validated and rendered by code (``render_reply``), so the guard does not depend on the model's
good behaviour. A second attempt tells the model which rule it broke. Messages never repeat the golden answer or the
reply.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel
from strands.decisions import Question, Uncertain
from strands.types.exceptions import ModelThrottledException, StructuredOutputException

from ..contracts import Case
from ..contracts.manifest import ModelUse
from ..contracts.trajectory import SimulatedUserReply
from ..llm import GatewayAuthError, GatewayError, StructuredModel, SystemOneDecisionModel
from ..text import shares_span, words

MAX_VALUE_WORDS: int = 12
GOLDEN_SPAN_WORDS: int = 8
MIN_GOLDEN_SPAN_WORDS: int = 3
CANNED_REPLIES: dict[str, str] = {"all": "All of them.", "not_sure": "I'm not sure."}
NONE_FITS: str = "none of these fit"


class AnswererError(RuntimeError):
    """The simulated user could not produce a valid reply. A resumed run collects the case again."""


class ReplySchema(BaseModel):
    """What the LLM fills in. The reply text is rendered from it by ``render_reply``."""

    kind: Literal["option", "value", "all", "not_sure"]
    option_index: int | None = None
    value: str | None = None
    rationale: str = ""


@dataclass(frozen=True)
class Exchange:
    """An earlier clarification of this conversation and the reply that was sent."""

    question: str
    options: tuple[str, ...]
    reply: str


class SimulatedUser(Protocol):
    async def reply(
        self, case: Case, question: str, options: Sequence[str], history: Sequence[Exchange]
    ) -> SimulatedUserReply: ...


def render_reply(
    raw: Mapping[str, Any], *, options: Sequence[str], golden_answer: str, model: str | None = None
) -> SimulatedUserReply:
    """Check the model's choice and render the reply. Raises ``ValueError`` that names the rule that was broken."""

    kind: object = raw.get("kind")
    rationale: str = " ".join(str(raw.get("rationale") or "").split())
    if kind == "option":
        index: object = raw.get("option_index")
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(options):
            raise ValueError(f"option_index must be one of 0..{len(options) - 1}")
        return SimulatedUserReply(
            kind="option", option_index=index, rationale=rationale, reply=options[index], model=model
        )
    if kind == "value":
        value: str = " ".join(str(raw.get("value") or "").split())
        if not value:
            raise ValueError("kind=value needs a non-empty value")
        if len(words(value)) > MAX_VALUE_WORDS:
            raise ValueError(f"value has more than {MAX_VALUE_WORDS} words")
        # A short golden answer is guarded by shorter runs, so most of it cannot be copied either.
        span: int = min(GOLDEN_SPAN_WORDS, max(MIN_GOLDEN_SPAN_WORDS, len(words(golden_answer)) // 2))
        if shares_span(value, golden_answer, span):
            raise ValueError("value copies wording from the golden answer")
        return SimulatedUserReply(kind="value", value=value, rationale=rationale, reply=value, model=model)
    if kind in CANNED_REPLIES:
        return SimulatedUserReply(
            kind=kind,  # type: ignore[arg-type]
            rationale=rationale,
            reply=CANNED_REPLIES[str(kind)],
            model=model,
        )
    raise ValueError("kind must be option, value, all or not_sure")


def _situation(case: Case, question: str, history: Sequence[Exchange]) -> str:
    sections: list[str] = [
        f"Employee's original question:\n{case.user_query}",
        f"Clarification question:\n{question}",
    ]
    if history:
        sections.append(
            "Your earlier replies in this conversation:\n"
            + "\n".join(f"- Q: {item.question}\n  You replied: {item.reply}" for item in history)
        )
    return "\n\n".join(sections)


def llm_prompt(case: Case, question: str, options: Sequence[str], history: Sequence[Exchange]) -> str:
    listing: str = "\n".join(f"{i}. {option}" for i, option in enumerate(options)) if options else "(none offered)"
    return (
        f"{_situation(case, question, history)}\n\nOptions:\n{listing}\n\n"
        f"Golden answer (never reveal it):\n{case.golden_answer}"
    )


class TieredUser:
    """Options through the decider, values through the LLM. Without a ``decider`` the LLM does everything."""

    def __init__(
        self,
        *,
        llm: StructuredModel,
        system_prompt: str,
        decider: SystemOneDecisionModel | None = None,
        band: tuple[float, float] | None = None,
        attempts: int = 2,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._llm: StructuredModel = llm
        self._system: str = system_prompt
        self._decider: SystemOneDecisionModel | None = decider
        self._band: tuple[float, float] | None = band
        self._attempts: int = attempts

    @property
    def decision_calls(self) -> int:
        return self._decider.meter.calls if self._decider is not None else 0

    @property
    def llm_calls(self) -> int:
        meter: Any = getattr(self._llm, "meter", None)
        return int(meter.calls) if meter is not None else 0

    def usage(self) -> list[ModelUse]:
        """What the two models did so far, for the run manifest."""

        uses: list[ModelUse] = []
        if self._decider is not None:
            uses.append(self._decider.meter.to_model_use(self._decider.model))
        meter: Any = getattr(self._llm, "meter", None)
        if meter is not None:
            uses.append(meter.to_model_use(self._llm.model_name))
        return uses

    async def reply(
        self, case: Case, question: str, options: Sequence[str], history: Sequence[Exchange]
    ) -> SimulatedUserReply:
        if options and self._decider is not None:
            chosen: SimulatedUserReply | None = await self._by_decider(case, question, options, history)
            if chosen is not None:
                return chosen
        return await self._by_llm(case, question, options, history)

    async def _by_decider(
        self, case: Case, question: str, options: Sequence[str], history: Sequence[Exchange]
    ) -> SimulatedUserReply | None:
        assert self._decider is not None
        labels: list[str] = [f"{i}. {option}" for i, option in enumerate(options)] + [NONE_FITS]
        golden: str = f"Golden answer (describes the employee):\n{case.golden_answer}"
        state: str = f"{_situation(case, question, history)}\n\n{golden}"
        asked: dict[str, Question] = {
            "reply": {
                "question": "Which option fits this employee's situation, as the golden answer describes it?",
                "choices": labels,
            }
        }
        try:
            result: Any = await self._decider.ask(state, asked)
        except GatewayAuthError:
            raise
        except (ModelThrottledException, StructuredOutputException, GatewayError):
            return None  # the decider is unavailable (it runs only in office hours): the LLM takes over
        answer: Any = result.answers.get("reply")
        if isinstance(answer, Uncertain) or answer not in labels or answer == NONE_FITS:
            return None
        top: float = float(result.metadata.probabilities["reply"][answer])
        if self._band is not None and top <= self._band[1]:
            return None  # not sure enough: the LLM decides
        index: int = labels.index(answer)
        return SimulatedUserReply(
            kind="option",
            option_index=index,
            rationale=f"the decider chose it with probability {top:.2f}",
            reply=options[index],
            model=self._decider.model,
        )

    async def _by_llm(
        self, case: Case, question: str, options: Sequence[str], history: Sequence[Exchange]
    ) -> SimulatedUserReply:
        user: str = llm_prompt(case, question, options, history)
        problem: str = ""
        for _ in range(self._attempts):
            prompt: str = user if not problem else f"{user}\n\nYour previous reply was invalid: {problem}. Try again."
            try:
                raw: Mapping[str, Any] = await self._llm.generate(self._system, prompt)
                return render_reply(raw, options=options, golden_answer=case.golden_answer, model=self._llm.model_name)
            except ValueError as exc:
                problem = str(exc)
            except StructuredOutputException:
                problem = "no structured output"
            except GatewayAuthError:
                raise
            except (ModelThrottledException, GatewayError) as exc:
                raise AnswererError(f"case {case.id}: the model was unavailable ({type(exc).__name__})") from None
        raise AnswererError(f"case {case.id}: no valid clarification reply ({problem})")
