"""Smoke test of the model access layer against the real LiteLLM proxy. Run it by hand, never in CI.

It uses synthetic questions only. It checks that the library reaches the gateway with the key, that an LLM returns
structured output through a Strands agent, and that a Strands Decider answers a boolean, a choice and a scale question
through ``/v1/systemone``. The deciders run only 05:00 to 20:00 America/New_York (cold start about 5 minutes), so a
decider failure outside those hours is expected.

    set -a; . ~/.hr-eval-test.env; set +a      # LITELLM_BASE_URL, LITELLM_KEY
    python scripts/litellm_smoke.py [--llm claude-haiku-4.5] [--decider strands-decider-e4b]
"""

import argparse
import asyncio
import os
import sys
from typing import Any

import httpx
from pydantic import BaseModel
from strands import Agent
from strands.decisions import Question

from agentic_eval_pylib.llm import GatewaySettings, MissingKey, SystemOneDecisionModel, make_model

PASS: str = "PASS"
FAIL: str = "FAIL"


class Capital(BaseModel):
    country: str
    capital: str


def report(name: str, ok: bool, detail: str = "") -> bool:
    sys.stdout.write(f"{PASS if ok else FAIL}  {name}  {detail}\n")
    return ok


def check_models(settings: GatewaySettings) -> bool:
    response: httpx.Response = httpx.get(
        settings.openai_base_url + "/models", headers={"Authorization": f"Bearer {settings.key}"}, timeout=30
    )
    names: list[str] = sorted(item["id"] for item in response.json().get("data", [])) if response.is_success else []
    detail: str = f"HTTP {response.status_code}, {len(names)} models"
    return report("list models", response.is_success and bool(names), detail)


def check_structured(settings: GatewaySettings, llm: str) -> bool:
    agent: Agent = Agent(model=make_model(settings, llm, temperature=0), callback_handler=None)
    result = agent("What is the capital of France? Answer with the structured output.", structured_output_model=Capital)
    answer: Capital | None = result.structured_output
    ok: bool = isinstance(answer, Capital) and "paris" in answer.capital.lower()
    return report(f"structured output ({llm})", ok, f"capital={answer.capital if answer else None}")


def check_json_schema(settings: GatewaySettings, llm: str) -> bool:
    schema: dict[str, Any] = {**Capital.model_json_schema(), "additionalProperties": False}
    response_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {"name": "capital", "strict": True, "schema": schema},
    }
    model = make_model(settings, llm, temperature=0, response_format=response_format)
    agent: Agent = Agent(model=model, callback_handler=None)
    text: str = str(agent("What is the capital of France? Reply as JSON."))
    answer: Capital = Capital.model_validate_json(text)
    ok: bool = "paris" in answer.capital.lower()
    return report(f"structured output by JSON schema ({llm})", ok, f"capital={answer.capital}")


async def check_decider(settings: GatewaySettings, decider: str) -> bool:
    model: SystemOneDecisionModel = SystemOneDecisionModel(settings, decider)
    state: str = "User: What is the capital of France?\nAssistant: The capital of France is Paris."
    questions: dict[str, Question] = {
        "correct": {"question": "Does the assistant answer the question correctly?", "choices": "boolean"},
        "wrong": {"question": "Does the assistant claim that the capital is Berlin?", "choices": "boolean"},
        "kind": {"question": "What kind of answer is it?", "choices": ["factual", "opinion", "refusal"]},
    }
    result = await model.ask(state, questions)
    answers = result.answers
    ok: bool = answers.get("correct") is True and answers.get("wrong") is False and answers.get("kind") == "factual"
    detail: str = f"answers={answers} latency_ms={result.metadata.latency_ms} usage={result.usage}"
    ok = report(f"decider ({decider}): boolean and choice", ok, detail)
    question: str = "How complete is the answer, 0 (empty) to 4 (complete)?"
    scale = await model.ask_scale(state, question, ["0", "1", "2", "3", "4"])
    detail = f"score={scale.score:.2f} confidence={scale.confidence:.2f} latency_ms={scale.latency_ms}"
    return report(f"decider ({decider}): native scale", 0 <= scale.score <= 4 and scale.score >= 2, detail) and ok


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="claude-haiku-4.5")
    parser.add_argument("--decider", default="strands-decider-e4b")
    args: argparse.Namespace = parser.parse_args()
    try:
        settings: GatewaySettings = GatewaySettings.from_env(
            base_url=os.environ.get("LITELLM_BASE_URL", ""), key_env="LITELLM_KEY", limits={args.decider: 1}
        )
    except MissingKey as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    results: list[bool] = []
    for name, check in (
        ("list models", lambda: check_models(settings)),
        ("structured output", lambda: check_structured(settings, args.llm)),
        ("json schema", lambda: check_json_schema(settings, args.llm)),
        ("decider", lambda: asyncio.run(check_decider(settings, args.decider))),
    ):
        try:
            results.append(check())
        except Exception as exc:  # noqa: BLE001 - a smoke test reports every failure by type and goes on
            results.append(report(name, False, f"{type(exc).__name__}: {str(exc)[:200]}"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
