"""Live check: a rule on experiment items gives an evaluator the expected output of the dataset item. By hand, never in CI.
Synthetic data only; the dataset, evaluators and rule have ``zz-`` names, and the evaluators and the rule are deleted at the end.

The dataset item is mirrored first (its Langfuse id is needed), the rule is enabled, then one conversation trace is sent whose
root observation carries the experiment attributes (``tracing.ExperimentItem``). The scores are read back, with their
variables.

    set -a; . ~/.hr-eval-test.env; set +a
    python scripts/langfuse_experiment_smoke.py [--wait 240]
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
from agentic_eval_pylib.langfuse_sink.datasets import item_of, mirror_dataset
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.collected import build_collected_run, synthetic_profile
from agentic_eval_pylib.tracing import ExperimentItem, Tracing, trace_conversation


def say(ok: bool, name: str, detail: str = "") -> bool:
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}\n")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=240)
    args = parser.parse_args()
    try:
        settings = LangfuseSettings.from_env(environment="hr-eval")
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    rest = LangfuseRest(settings)
    tag = uuid.uuid4().hex[:8]
    run_id = f"zz-exp-{tag}"
    dataset = "zz-exp-smoke"
    profile = synthetic_profile(dataset={"name": dataset, "version": "1"})
    made: list[str] = []
    rule_id: str | None = None
    results: list[bool] = []
    try:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(LocalBackend(Path(folder)))
            build_collected_run(store, profile, run_id=run_id, count=1)
            mirror_dataset(rest, store, dataset, "1")
            case = store.read_cases(dataset, "1")[0]
            facts = store.read_reference_facts(dataset, "1")[0]
            trajectory = store.read_trajectory(run_id, case.id)
        dataset_id = str(rest.upsert_dataset(f"{dataset}/1", "", {})["id"])
        item = item_of(case, facts, dataset=f"{dataset}/1", version="1")
        mapping = [
            {"variable": "output", "source": "output"},
            {"variable": "expected_output", "source": "expected_output"},
        ]
        text = "Answer:\n{{output}}\n\nGolden answer (JSON):\n{{expected_output}}\n\nDoes the answer contradict the golden answer?"
        llm = {
            "name": f"zz-exp-llm-{tag}", "type": "llm_as_judge", "prompt": [{"role": "user", "content": text}],
            "modelConfig": {"provider": "litellm-llm", "model": "claude-sonnet-4.5"}, "variableMapping": mapping,
            "outputDefinition": {"dataType": "BOOLEAN", "scoreReasoningInstructions": "One sentence."},
        }  # fmt: skip
        decision = {
            "name": f"zz-exp-decision-{tag}", "type": "decision_model",
            "modelConfig": {"provider": "litellm-decider", "model": "strands-decider-e4b"}, "variableMapping": mapping,
            "questions": [{"type": "boolean", "id": "c", "scoreName": f"zz-exp-decision-{tag}", "instructions": text}],
        }  # fmt: skip
        for body in (llm, decision):
            made.append(str(rest.create_evaluator(body)["id"]))
        rule = rest.create_rule({
            "name": f"zz-exp-rule-{tag}", "enabled": True, "sampling": 1.0,
            "filter": [
                {"type": "boolean", "column": "isExperimentItemRootSpan", "operator": "=", "value": True},
                {"type": "stringOptions", "column": "datasetId", "operator": "any of", "value": [dataset_id]},
            ],
            "evaluatorAssignments": [{"evaluatorId": i} for i in made],
        })  # fmt: skip
        rule_id = str(rule["id"])
        results.append(
            say(bool(rule.get("enabled")), "rule on the experiment items enabled", f"dataset id {dataset_id}")
        )
        tracing = Tracing.to_langfuse(settings)
        trace = trace_conversation(
            tracing, trajectory, case, dataset_version="1", include_content=True,
            experiment=ExperimentItem(run_id, run_id, dataset_id, item["id"], item["expectedOutput"]),
        )  # fmt: skip
        tracing.shutdown()
        trace_id = f"{trace.trace_id:032x}"
        names = {llm["name"], decision["name"]}
        deadline = time.monotonic() + args.wait
        found: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            time.sleep(10)
            found = rest.list_scores(name=",".join(sorted(names)))
            if {s["name"] for s in found} >= names:
                break
        by_name = {s["name"]: s for s in found}
        for name in sorted(names):
            score = by_name.get(name)
            results.append(say(score is not None, f"score {name}", f"value {score['value'] if score else None}"))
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
    sys.stdout.write(f"run id {run_id}; dataset {dataset}/1 and the trace stay\n")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
