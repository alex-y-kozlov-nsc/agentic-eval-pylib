"""The Langfuse judge's evaluators, built from code: request bodies for ``POST /api/public/v2/evaluators``.

An evaluator is made from the managed prompt of the judgement (``hr.judge.<name>``), so that the prompt has one
source. Its description records the managed prompt name, version and hash, which is what the drift check compares.

Two kinds, both named after the score they write, ``hr.<judgement>.langfuse``:

* ``llm_as_judge``: the managed prompt as the system message, then the conversation, the answer and the golden answer
  in the variables ``{{input}}``, ``{{output}}``, ``{{expected_output}}`` and ``{{context}}``; one structured output
  (a number or a yes/no) with the reasoning.
* ``decision_model``: closed questions for a System One decider. Needs the connection of the decider in the project.

Enable one evaluator per judgement: both write the same score name, as the two implementations of one judgement.
Verified on Langfuse 4.90.0: the llm body is accepted (the evaluator is created paused until the project has a default
evaluation model); the decision-model body passes validation and the server then asks for a connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..prompts.catalog import CATALOG
from ..prompts.resolve import UsedPrompt

Kind = Literal["llm", "decision"]
DataType = Literal["NUMERIC", "BOOLEAN"]
SUFFIX: str = "langfuse"
DEFAULT_DECIDER: str = "strands-decider-e4b"
DEFAULT_DECIDER_PROVIDER: str = "litellm-decider"  # the provider of a model config is the NAME of the connection


@dataclass(frozen=True)
class EvaluatorDef:
    judgement: str  # the judgement of the score name: hr.<judgement>.langfuse
    prompt: str  # the managed prompt it is made from
    data_type: DataType
    variables: tuple[str, ...]
    question: str  # what the evaluator is asked, in the user message
    low: float | None = None
    high: float | None = None
    decider_question: str | None = None  # set when a decision-model evaluator exists for the judgement

    @property
    def score_name(self) -> str:
        return f"hr.{self.judgement}.{SUFFIX}"


EVALUATORS: dict[str, EvaluatorDef] = {
    e.judgement: e
    for e in (
        EvaluatorDef(
            "correctness", "hr.judge.correctness", "NUMERIC", ("input", "output", "expected_output"),
            "Rate how correct the answer is, from 1 to 5, against the golden answer.", 1, 5,
        ),
        EvaluatorDef(
            "contradiction", "hr.judge.contradiction", "BOOLEAN", ("output", "expected_output"),
            "Does the answer contradict the golden answer? True when it does.",
            decider_question="Does the answer contradict the golden answer?",
        ),
        EvaluatorDef(
            "fact_coverage", "hr.judge.coverage", "NUMERIC", ("output", "expected_output"),
            "The golden answer's facts are listed in the golden answer data. Give the share of them that the answer "
            "states, from 0 to 1.", 0, 1,
        ),
        EvaluatorDef(
            "contact_routing", "hr.judge.contact", "BOOLEAN", ("input", "output", "expected_output"),
            "The answer routes the employee to a department. Is it the expected department? True when it is.",
        ),
    )
}  # fmt: skip

_TEMPLATES: dict[str, str] = {
    "input": "Conversation (the employee's question):\n{{input}}",
    "output": "Answer to judge:\n{{output}}",
    "expected_output": "Golden answer and its facts (JSON):\n{{expected_output}}",
    "context": "Chunks the answer was written from:\n{{context}}",
}


def _mapping(variables: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in variables:
        if name == "context":
            out.append({"variable": "context", "source": "metadata", "jsonPath": "$.context"})
        else:
            out.append({"variable": name, "source": name})
    return out


def managed_note(used: UsedPrompt) -> str:
    """What the description of an evaluator says about the managed prompt it was made from."""

    ref = used.ref
    return f"managed {ref.name} version {ref.version if ref.version is not None else 'copy'} sha256 {ref.sha256}"


def _output(definition: EvaluatorDef) -> dict[str, Any]:
    output: dict[str, Any] = {
        "dataType": definition.data_type,
        "scoreReasoningInstructions": "Say in one or two sentences why, quoting the answer where it matters.",
    }
    if definition.data_type == "NUMERIC":
        output.update({"minValue": definition.low, "maxValue": definition.high})
    return output


def llm_body(
    definition: EvaluatorDef, used: UsedPrompt, *, provider: str | None = None, model: str | None = None
) -> dict[str, Any]:
    """The ``llm_as_judge`` request; without ``provider`` and ``model`` it uses the project's default model."""

    user: str = "\n\n".join([*(_TEMPLATES[v] for v in definition.variables), definition.question])
    body: dict[str, Any] = {
        "name": definition.score_name,
        "description": managed_note(used),
        "type": "llm_as_judge",
        "prompt": [{"role": "system", "content": used.text}, {"role": "user", "content": user}],
        "variableMapping": _mapping(definition.variables),
        "outputDefinition": _output(definition),
    }
    if provider and model:
        body["modelConfig"] = {"provider": provider, "model": model}
    return body


def decision_body(
    definition: EvaluatorDef,
    used: UsedPrompt,
    *,
    provider: str = DEFAULT_DECIDER_PROVIDER,
    model: str = DEFAULT_DECIDER,
) -> dict[str, Any]:
    """The ``decision_model`` request: one boolean question. Raises ``ValueError`` for a judgement without one."""

    if definition.decider_question is None:
        raise ValueError(f"{definition.judgement} has no decision-model question")
    variables: tuple[str, ...] = definition.variables
    text: str = "\n\n".join([*(_TEMPLATES[v] for v in variables), definition.decider_question])
    return {
        "name": f"{definition.score_name}.decision",
        "description": managed_note(used),
        "type": "decision_model",
        "modelConfig": {"provider": provider, "model": model},
        "variableMapping": _mapping(variables),
        "questions": [
            {"type": "boolean", "id": definition.judgement, "scoreName": definition.score_name, "instructions": text}
        ],
    }


def rule_body(
    name: str, evaluator_ids: list[str], *, sampling: float = 1.0, dataset_ids: list[str] | None = None,
    enabled: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """A rule for ``POST /api/public/v2/evaluation-rules``: experiment items of the datasets (or root observations)."""

    filters: list[dict[str, Any]] = []
    if dataset_ids:
        filters = [
            {"type": "boolean", "column": "isExperimentItemRootSpan", "operator": "=", "value": True},
            {"type": "stringOptions", "column": "datasetId", "operator": "any of", "value": dataset_ids},
        ]
    else:
        # both traces of a case have a root observation; only the conversation's (`execute_case`) has input and output
        filters = [
            {"type": "boolean", "column": "isRootObservation", "operator": "=", "value": True},
            {"type": "stringOptions", "column": "name", "operator": "any of", "value": ["execute_case"]},
        ]
    return {
        "name": name, "enabled": enabled, "sampling": sampling, "filter": filters,
        "evaluatorAssignments": [{"evaluatorId": i} for i in evaluator_ids],
    }  # fmt: skip


def managed_prompts() -> list[str]:
    return sorted({e.prompt for e in EVALUATORS.values()} & set(CATALOG))
