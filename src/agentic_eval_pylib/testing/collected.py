"""A synthetic collected run, a profile and a judge that is kind to it. For the tests and notebooks; no network.

``build_collected_run`` writes a frozen dataset of invented cases with reviewed facts, collects a run of it from a
scripted app (so the trajectories and the run manifest are exactly what the Test User writes), and returns the case ids.
``synthetic_profile`` is a profile that fits it and ``friendly_judge_model`` a scripted judge model that is as kind.
``friendly_answers`` are the arguments the judges' tools get from ``FakeLiteLLM.tool_arguments``: every answer is
correct, covered, supported and routed. Everything is marked SYNTHETIC.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..collect import Selection, collect_run
from ..contracts import Case, DatasetVersion, Fact, ReferenceFacts
from ..dataset import freeze
from ..profile import Profile
from ..store import Store
from .fake_judge_model import ScriptedJudgeModel
from .scripted_target import ScriptedTarget, trace_body

WHEN: datetime = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
CHUNK_TEXT: str = "SYNTHETIC chunk text about the policy"


class _NoUser:
    async def reply(self, case: Any, question: str, options: Any, history: Any) -> Any:
        raise AssertionError("a synthetic run has no clarification")


async def build_collected_run_async(
    store: Store, profile: Profile, *, run_id: str = "run-1", count: int = 4, frozen: bool = True
) -> list[str]:
    """Write the dataset of the profile and one finished collect run of it. Returns the case ids."""

    name, version = profile.dataset.name, profile.dataset.version
    cases: list[Case] = [
        Case(
            id=str(i),
            persona="professional",
            user_query=f"SYNTHETIC question {i}?",
            golden_answer=f"SYNTHETIC golden answer {i}.",
            expected_sources=["policy-a.pdf"],
            topic="Benefits",
        )
        for i in range(1, count + 1)
    ]
    store.write_dataset_version(DatasetVersion(name=name, version=version, case_count=count, created_at=WHEN))
    store.write_cases(name, version, cases)
    store.write_reference_facts(
        name,
        version,
        [
            ReferenceFacts(
                case_id=c.id,
                golden_answer_hash=c.golden_answer_hash,
                answer_type="documented",
                facts=[Fact(id="f1", text=f"SYNTHETIC fact {c.id}", review="accepted")],
                reviewed=True,
            )
            for c in cases
        ],
    )
    if frozen:
        freeze(store, name, version)
    chunks: list[dict[str, Any]] = [
        {"rank": 1, "key": "policy-a.pdf#1", "text": CHUNK_TEXT, "source_file_name": "policy-a.pdf", "page_number": 1},
        {"rank": 2, "key": "policy-a.pdf#2", "text": CHUNK_TEXT + " (more)", "source_file_name": "policy-a.pdf"},
    ]
    target: ScriptedTarget = ScriptedTarget(
        script={
            c.id: [trace_body(text=f"SYNTHETIC answer {c.id}", chunks=chunks, finalize_context_count=2)] for c in cases
        }
    )
    await collect_run(
        store=store,
        profile=profile,
        run_id=run_id,
        run_type="full" if frozen else "smoke",
        target=target,
        user=_NoUser(),
        started_by="synthetic",
        selection=Selection(),
    )
    return [c.id for c in cases]


def build_collected_run(
    store: Store, profile: Profile, *, run_id: str = "run-1", count: int = 4, frozen: bool = True
) -> list[str]:
    """The same, for code that is not in an event loop (a test). A notebook awaits ``build_collected_run_async``."""

    return asyncio.run(build_collected_run_async(store, profile, run_id=run_id, count=count, frozen=frozen))


def _user_text(request: dict[str, Any]) -> str:
    for message in reversed(request.get("messages") or []):
        if message.get("role") == "user":
            content: Any = message.get("content")
            if isinstance(content, list):
                return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            return str(content)
    return ""


def _coverage(request: dict[str, Any]) -> dict[str, Any]:
    ids: list[str] = [line[1 : line.index("]")] for line in _user_text(request).splitlines() if line.startswith("[f")]
    return {"verdicts": [{"fact_id": i, "covered": True, "quote": "SYNTHETIC answer"} for i in ids]}


def _support(request: dict[str, Any]) -> dict[str, Any]:
    ids: list[str] = [line[1 : line.index("]")] for line in _user_text(request).splitlines() if line.startswith("[f")]
    return {"supports": [{"chunk": 0, "fact_id": i, "quote": "SYNTHETIC chunk text"} for i in ids]}


def friendly_answers() -> dict[str, dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]]:
    """Tool name -> arguments, for ``FakeLiteLLM.tool_arguments``."""

    return {
        "submit_support": _support,
        "submit_claims": {"claims": ["SYNTHETIC answer"]},
        "submit_verdicts": {
            "verdicts": [{"claim_index": 0, "supported": True, "chunk": 0, "quote": "SYNTHETIC chunk"}]
        },
        "submit_coverage": _coverage,
        "submit_contradiction": {"contradicts": False, "details": []},
        "submit_score": {"score": 5, "reason": "SYNTHETIC ok"},
        "submit_contact": {"routed": True, "department_correct": True, "sensibility": 5, "reason": "SYNTHETIC ok"},
        "Canary": {"ok": True},
    }


def synthetic_profile(**override: Any) -> Profile:
    """A profile for the synthetic run: LLM judges only, the usual pass policy. ``override`` replaces top-level keys."""

    model: dict[str, str] = {"model": "judge-model", "prompt": "judge@1"}
    data: dict[str, Any] = {
        "profile": "synthetic",
        "suite": "hr-documents@1",
        "dataset": {"name": "hr-golden", "version": "examples-1"},
        "target": {"environment": "test", "url": "http://localhost:8000/chat/completions"},
        "gateway": {"base_url": "http://gateway.invalid", "key_env": "SYNTHETIC_GATEWAY_KEY"},
        "answerer": {
            "options": {"tier": "llm", "model": "answer-model", "prompt": "a@1"},
            "values": {"tier": "llm", "model": "answer-model", "prompt": "a@1"},
        },
        "judgements": {
            "fact_support": {"llm": model},
            "faithfulness": {"llm": model, "claims": model},
            "fact_coverage": {"llm": model},
            "contradiction": {"llm": model},
            "correctness": {"llm": model},
            "contact_routing": {"llm": model},
        },
        "pass_policy": {
            "documented": ["correctness", "no_contradiction", "coverage"],
            "contact": ["correctness", "no_contradiction", "department_correct"],
            "mixed": ["correctness", "no_contradiction", "coverage", "department_correct"],
        },
    }
    return Profile.model_validate(data | override)


def friendly_judge_model(**override: Any) -> ScriptedJudgeModel:
    """A scripted judge model with the answers of ``friendly_answers``; ``override`` replaces one schema's handler."""

    def coverage(user: str) -> dict[str, Any]:
        ids = [line[1 : line.index("]")] for line in user.splitlines() if line.startswith("[f")]
        return {"verdicts": [{"fact_id": i, "covered": True, "quote": "SYNTHETIC answer"} for i in ids]}

    def support(user: str) -> dict[str, Any]:
        ids = [line[1 : line.index("]")] for line in user.splitlines() if line.startswith("[f")]
        return {"supports": [{"chunk": 0, "fact_id": i, "quote": "SYNTHETIC chunk text"} for i in ids]}

    handlers: dict[str, Any] = {
        "SupportOut": support,
        "ClaimsOut": {"claims": ["SYNTHETIC answer"]},
        "ClaimSupportOut": {
            "verdicts": [{"claim_index": 0, "supported": True, "chunk": 0, "quote": "SYNTHETIC chunk"}]
        },
        "CoverageOut": coverage,
        "ContradictionOut": {"contradicts": False, "details": []},
        "CorrectnessOut": {"score": 5, "reason": "SYNTHETIC ok"},
        "ContactOut": {"routed": True, "department_correct": True, "sensibility": 5, "reason": "SYNTHETIC ok"},
    }
    handlers.update(override)
    return ScriptedJudgeModel(**handlers)
