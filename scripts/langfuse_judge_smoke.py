"""Live check of the Langfuse judge: a decision-model evaluator and an LLM evaluator score a synthetic trace. By hand, never
in CI. Synthetic data only; the evaluators and the rule have ``zz-`` names and are deleted at the end.

The rule is created and enabled first, then one synthetic conversation trace is sent (a rule scores observations that arrive
after it is enabled), then the scores are read back through ``/api/public/v3/scores``.

    set -a; . ~/.hr-eval-test.env; set +a      # LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
    python scripts/langfuse_judge_smoke.py [--llm-provider litellm-llm --llm-model claude-sonnet-4.5] \\
        [--decider-provider litellm-decider --decider strands-decider-e4b]
"""

import argparse
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.langfuse_facade import LangfuseSettings
from agentic_eval_pylib.langfuse_facade.errors import LangfuseError
from agentic_eval_pylib.langfuse_facade.rest import LangfuseRest
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.collected import build_collected_run, synthetic_profile
from agentic_eval_pylib.tracing import Tracing, trace_conversation


def say(ok: bool, name: str, detail: str = "") -> bool:
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}\n")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm-provider", default="litellm-llm")
    parser.add_argument("--llm-model", default="claude-sonnet-4.5")
    parser.add_argument("--decider-provider", default="litellm-decider")
    parser.add_argument("--decider", default="strands-decider-e4b")
    parser.add_argument("--wait", type=int, default=240)
    args = parser.parse_args()
    try:
        settings = LangfuseSettings.from_env(environment="hr-eval")
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    rest = LangfuseRest(settings)
    run_id = f"zz-judge-{uuid.uuid4().hex[:8]}"
    mapping = [{"variable": "output", "source": "output"}]
    text = "Answer to judge:\n{{output}}\n\nIs the answer written politely? True when it is."
    llm = {
        "name": f"zz-llm-{run_id}", "type": "llm_as_judge", "prompt": [{"role": "user", "content": text}],
        "modelConfig": {"provider": args.llm_provider, "model": args.llm_model}, "variableMapping": mapping,
        "outputDefinition": {"dataType": "BOOLEAN", "scoreReasoningInstructions": "One sentence."},
    }  # fmt: skip
    decision = {
        "name": f"zz-decision-{run_id}", "type": "decision_model",
        "modelConfig": {"provider": args.decider_provider, "model": args.decider}, "variableMapping": mapping,
        "questions": [{"type": "boolean", "id": "polite", "scoreName": f"zz-decision-{run_id}", "instructions": text}],
    }  # fmt: skip
    made: list[str] = []
    rule_id: str | None = None
    results: list[bool] = []
    try:
        for body in (llm, decision):
            created: dict[str, Any] = rest.create_evaluator(body)
            made.append(str(created["id"]))
            results.append(
                say(
                    created.get("status") == "active",
                    f"{body['type']} evaluator created",
                    f"status {created.get('status')}",
                )
            )
        rule = rest.create_rule({
            "name": f"zz-rule-{run_id}", "enabled": True, "sampling": 1.0,
            "filter": [
                {"type": "boolean", "column": "isRootObservation", "operator": "=", "value": True},
                {"type": "stringOptions", "column": "name", "operator": "any of", "value": ["execute_case"]},
            ],
            "evaluatorAssignments": [{"evaluatorId": i} for i in made],
        })  # fmt: skip
        rule_id = str(rule["id"])
        results.append(say(bool(rule.get("enabled")), "rule enabled", f"id {rule_id}"))

        profile = synthetic_profile(dataset={"name": "zz-judge-smoke", "version": "1"})
        with tempfile.TemporaryDirectory() as folder:
            store = Store(LocalBackend(Path(folder)))
            build_collected_run(store, profile, run_id=run_id, count=1)
            case = store.read_cases("zz-judge-smoke", "1")[0]
            trajectory = store.read_trajectory(run_id, case.id)
        tracing = Tracing.to_langfuse(settings)
        trace = trace_conversation(tracing, trajectory, case, dataset_version="1", include_content=True)
        tracing.shutdown()
        trace_id = f"{trace.trace_id:032x}"
        deadline = time.monotonic() + args.wait
        found: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            time.sleep(10)
            found = rest.list_scores(name=f"{llm['name']},{decision['name']}")
            if {s["name"] for s in found} >= {llm["name"], decision["name"]}:
                break
        names = {s["name"]: s for s in found}
        for evaluator in (llm, decision):
            score = names.get(evaluator["name"])
            results.append(
                say(
                    score is not None,
                    f"{evaluator['type']} score on the trace",
                    f"value {score['value'] if score else None}, source {score.get('source') if score else None}",
                )
            )
        sys.stdout.write(f"      scores on the trace: {sorted(names)}\n")
    except LangfuseError as exc:
        sys.stdout.write(f"FAIL  {exc}\n")
        results.append(False)
    finally:
        if rule_id:
            try:
                rest.delete_rule(rule_id)
            except LangfuseError as exc:
                sys.stdout.write(f"      rule not deleted: {exc}\n")
        for evaluator_id in made:
            try:
                rest.delete_evaluator(evaluator_id)
            except LangfuseError as exc:
                sys.stdout.write(f"      evaluator not deleted: {exc}\n")
    sys.stdout.write(f"run id {run_id}; the trace stays (delete in the UI or by the API)\n")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
