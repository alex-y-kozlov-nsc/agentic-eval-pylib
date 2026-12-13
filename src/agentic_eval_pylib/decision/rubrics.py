"""The questions of the decision tier, per judgement: the state each request carries and the closed questions on it.

A decision model sees a state (text) and answers closed questions about it with probabilities. Every question of one
state goes in one request, because the state is encoded once. The wording below is the rubric: a calibration holds for
one rubric version, so any change to a question or its form raises ``RUBRIC_VERSION`` and needs a new calibration.

Question ids: ``s_<fact>`` (a fact supported by a passage), ``c_<fact>`` (a fact stated by the answer),
``contradiction``, ``correctness``, ``department`` and ``k_<claim>`` (a claim supported by the passages).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from strands.decisions import Question

from ..contracts import Chunk, Fact
from ..rubric_versions import RUBRIC_VERSION, rubric_id

__all__ = ["RUBRIC_VERSION", "rubric_id"]  # re-exported: the versions live in rubric_versions

CORRECTNESS_LEVELS: tuple[str, ...] = ("1", "2", "3", "4", "5")
NO_DEPARTMENT: str = "none"
CORRECTNESS_INSTRUCTIONS: str = (
    "Grade the assistant's answer against the golden answer for the employee's question. 5: gives the golden answer's "
    "substance correctly, nothing important missing or wrong. 4: correct and useful, misses minor details. 3: partly "
    "correct, misses or blurs something the employee needs. 2: mostly unhelpful or misses the main point. 1: wrong, "
    "contradicts the golden answer, or does not answer. Extra correct detail and sensible caveats do not lower the "
    "grade."
)


def _facts_block(facts: Sequence[Fact]) -> str:
    return "\n".join(f"[{fact.id}] {fact.text}" for fact in facts)


def support_questions(facts: Sequence[Fact]) -> dict[str, Question]:
    return {
        f"s_{fact.id}": {
            "question": (
                "Does the passage itself state this fact, or something that directly entails it, with the same "
                f"numbers, dates and conditions? Mentioning the topic is not enough. Fact: {fact.text}"
            ),
            "choices": "boolean",
        }
        for fact in facts
    }


def support_state(chunk: Chunk) -> str:
    return f"Passage:\n{chunk.text}"


def claim_questions(claims: Sequence[str]) -> dict[str, Question]:
    return {
        f"k_c{number}": {
            "question": (
                f"Is this claim supported by the passages, stated by one of them or directly entailed? Claim: {claim}"
            ),
            "choices": "boolean",
        }
        for number, claim in enumerate(claims, start=1)
    }


def claim_state(context: Sequence[Chunk]) -> str:
    return "Passages the assistant was given:\n" + "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(context))


def answer_state(
    question: str,
    golden: str,
    answer: str,
    facts: Sequence[Fact],
    departments: Sequence[str],
    deflection: Mapping[str, Any] | None,
) -> str:
    """The one state of the answer-level questions of a case."""

    parts: list[str] = [f"Question:\n{question}", f"Golden answer:\n{golden}", f"Assistant's answer:\n{answer}"]
    if facts:
        parts.append(f"Golden facts:\n{_facts_block(facts)}")
    if departments:
        routing: str = json.dumps(deflection, ensure_ascii=False) if deflection else "none"
        parts.append(f"Departments: {'; '.join(departments)}\n\nAssistant's routing decision:\n{routing}")
    return "\n\n".join(parts)


def coverage_questions(facts: Sequence[Fact]) -> dict[str, Question]:
    return {
        f"c_{fact.id}": {
            "question": (
                "Does the assistant's answer state this golden fact, or something that clearly means the same, with "
                "the same numbers, dates and conditions? Mentioning the topic is not enough. "
                f"Fact [{fact.id}]: {fact.text}"
            ),
            "choices": "boolean",
        }
        for fact in facts
    }


def contradiction_question() -> dict[str, Question]:
    return {
        "contradiction": {
            "question": (
                "Does the assistant's answer contradict the golden answer: a different amount, date, eligibility rule, "
                "procedure or contact for the same situation? Leaving things out, extra detail that does not conflict "
                "and extra caveats are not contradictions."
            ),
            "choices": "boolean",
        }
    }


def correctness_question() -> dict[str, Question]:
    return {"correctness": {"question": CORRECTNESS_INSTRUCTIONS, "choices": list(CORRECTNESS_LEVELS)}}


def department_question(departments: Sequence[str]) -> dict[str, Question]:
    return {
        "department": {
            "question": (
                "Which department, team or line does the assistant's answer send the employee to? Choose "
                f"{NO_DEPARTMENT} when it names none."
            ),
            "choices": [*departments, NO_DEPARTMENT],
        }
    }
