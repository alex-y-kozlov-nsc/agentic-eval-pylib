"""Creating the Langfuse judge's evaluators in a project, idempotently, and checking them against the managed prompts.

``setup_evaluators`` looks at the evaluators that exist, by name: one with the same description (the managed prompt
name, version and hash) is left alone, one with another description is updated, a missing one is created. So running
it again after nobody edited a prompt changes nothing, and running it after an edit moves the evaluators to the new
text. ``check_evaluators`` only reads: it says which evaluators were made from an older text than the managed
``production`` prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..langfuse_facade.rest import LangfuseRest
from ..prompts.resolve import PromptSet
from .evaluators import EVALUATORS, decision_body, llm_body, managed_note

Action = Literal["created", "updated", "unchanged", "would_create", "would_update"]
EvaluatorState = Literal["current", "stale", "missing"]


@dataclass(frozen=True)
class SetupResult:
    name: str
    action: Action
    evaluator_id: str | None = None


@dataclass(frozen=True)
class EvaluatorCheck:
    name: str
    state: EvaluatorState
    made_from: str | None = None  # the description of the evaluator
    managed: str | None = None  # what the description should say now


def bodies(
    used: PromptSet, *, provider: str | None = None, model: str | None = None, decision: bool = False,
    decider: str | None = None, decider_provider: str | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    """The requests for every evaluator of the catalog, from the prompts in ``used``."""

    out: list[dict[str, Any]] = []
    for definition in EVALUATORS.values():
        item = used.items[definition.prompt]
        out.append(llm_body(definition, item, provider=provider, model=model))
        if decision and definition.decider_question is not None:
            extra: dict[str, str] = {}
            if decider:
                extra["model"] = decider
            if decider_provider:
                extra["provider"] = decider_provider
            out.append(decision_body(definition, item, **extra))
    return out


def _existing(rest: LangfuseRest) -> dict[str, dict[str, Any]]:
    return {str(e["name"]): e for e in rest.list_evaluators()}


def setup_evaluators(rest: LangfuseRest, requests: list[dict[str, Any]], *, apply: bool = False) -> list[SetupResult]:
    """Create or update the evaluators. Without ``apply`` it only reports what it would do."""

    existing: dict[str, dict[str, Any]] = _existing(rest)
    results: list[SetupResult] = []
    for body in requests:
        found: dict[str, Any] | None = existing.get(str(body["name"]))
        if found is None:
            if not apply:
                results.append(SetupResult(str(body["name"]), "would_create"))
                continue
            created: dict[str, Any] = rest.create_evaluator(body)
            results.append(SetupResult(str(body["name"]), "created", str(created.get("id"))))
        elif found.get("description") == body.get("description"):
            results.append(SetupResult(str(body["name"]), "unchanged", str(found.get("id"))))
        elif not apply:
            results.append(SetupResult(str(body["name"]), "would_update", str(found.get("id"))))
        else:
            rest.update_evaluator(
                str(found["id"]), {k: v for k, v in body.items() if k != "type"} | {"type": body["type"]}
            )
            results.append(SetupResult(str(body["name"]), "updated", str(found["id"])))
    return results


def check_evaluators(rest: LangfuseRest, used: PromptSet) -> list[EvaluatorCheck]:
    """For each evaluator of the catalog: made from the current managed prompt, from an older one, or not there."""

    existing: dict[str, dict[str, Any]] = _existing(rest)
    checks: list[EvaluatorCheck] = []
    for definition in EVALUATORS.values():
        wanted: str = managed_note(used.items[definition.prompt])
        found: dict[str, Any] | None = existing.get(definition.score_name)
        if found is None:
            checks.append(EvaluatorCheck(definition.score_name, "missing", None, wanted))
        else:
            current: bool = found.get("description") == wanted
            checks.append(
                EvaluatorCheck(
                    definition.score_name, "current" if current else "stale", found.get("description"), wanted
                )
            )
    return checks
