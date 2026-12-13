"""Parity of the new LLM judges with today's, on a recorded run. By hand; needs the old repository's source. Prints counts only.

It judges the SAME recorded run four times through the real LiteLLM: the new judges twice (a, b) and the old judges
twice (a, b). Two runs of one LLM judge never agree on everything, so the new judges are "within judge noise" when
they agree with the old about as well as the old agree with themselves (and the new with themselves). Nothing but
agreement figures is printed: no case text.

    set -a; . ~/.hr-eval-test.env; set +a                      # LITELLM_BASE_URL, LITELLM_KEY
    HR_EVAL_OLD_SRC=/path/to/nsiq-hr-eval/src .venv/bin/python scripts/judge_parity.py \\
        --store-dir .local-runs/examples --run-id examples-parity-1

The store comes from ``scripts/record_examples_run.py``. The model for both implementations is ``--model`` (default
claude-sonnet-4.5).
"""

import argparse
import asyncio
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

from agentic_eval_pylib.contracts import Case, ReferenceFacts, Trajectory, Verdict
from agentic_eval_pylib.convert import verdicts_from_old
from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.judge import GatewayJudgeModel, LlmJudges, VerdictCache, run_judging
from agentic_eval_pylib.judge.parity import Agreement, agreement, pass_agreement, within_noise
from agentic_eval_pylib.llm import ConcurrencyLimiter, GatewaySettings
from agentic_eval_pylib.metrics import CaseRow, PassPolicy, judge_case, live_facts
from agentic_eval_pylib.store import LocalBackend, Store

NAME = "hr-golden"
VERSION = "examples-1"
POLICY = PassPolicy(
    conditions={
        "documented": ("correctness", "no_contradiction", "coverage"),
        "contact": ("correctness", "no_contradiction", "department_correct"),
        "mixed": ("correctness", "no_contradiction", "coverage", "department_correct"),
    }
)


class LiteLLMToolClient:
    """The old ``ModelClient``, over LiteLLM: a forced function call, temperature 0. Errors carry no content."""

    def __init__(self, settings: GatewaySettings, model_error: type[Exception]) -> None:
        self._settings = settings
        self._error = model_error

    async def call_tool(self, *, model: str, system: str, user: str, tool: Any) -> dict[str, Any]:
        body = {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": tool.name, "description": tool.description, "parameters": tool.input_schema},
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": tool.name}},
        }
        async with httpx.AsyncClient(timeout=180) as client:
            response = await client.post(
                self._settings.openai_base_url + "/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self._settings.key}"},
            )
        if not response.is_success:
            raise self._error(f"the gateway answered HTTP {response.status_code}")
        try:
            calls = response.json()["choices"][0]["message"]["tool_calls"]
            return dict(json.loads(calls[0]["function"]["arguments"]))
        except (KeyError, IndexError, TypeError, ValueError):
            raise self._error("the model did not return the forced tool's input") from None


def load_old(src: str) -> Any:
    sys.path.insert(0, src)
    names = ("annotate", "bedrock", "cache", "cases", "driver", "judges", "trace")
    return type("Old", (), {n: importlib.import_module(f"hr_eval.{n}") for n in names})


def old_objects(old: Any, trajectory: Trajectory, case: Case, facts: ReferenceFacts) -> tuple[Any, Any]:
    old_case = old.cases.Case(
        id=case.id,
        persona=case.persona,
        user_query=case.user_query,
        golden_answer=case.golden_answer,
        expected_sources=case.expected_sources,
    )
    turns = []
    for t in trajectory.turns:
        trace = old.trace.TurnTrace.model_validate(
            {
                "outcome": t.outcome,
                "emitted_text": t.emitted_text,
                "state_source": t.state_source,
                "clarification": t.clarification.model_dump() if t.clarification else None,
                "deflection": t.deflection,
                "resolved_query": t.resolved_query,
                "slots": t.slots,
                "chunks": [c.model_dump() for c in t.chunks],
                "finalize_context_count": t.finalize_context_count,
                "queries": [q.model_dump() for q in t.queries],
                "references": t.references,
                "llm_calls": t.llm_calls,
                "latency_ms": t.app_latency_ms,
                "app_version": t.app_version,
                "events": t.events,
            }
        )
        turns.append(
            old.driver.TurnRecord(
                index=t.index,
                message_id=t.message_id,
                messages=[m.model_dump() for m in t.messages],
                content_text=t.content_text,
                latency_ms=t.latency_ms,
                trace=trace,
            )
        )
    run = old.driver.CaseRun(
        case=old_case,
        conversation_id=trajectory.conversation_id,
        turns=turns,
        stop_reason=trajectory.stop_reason,
        started_at=trajectory.started_at.isoformat(),
        ended_at=trajectory.ended_at.isoformat(),
        wall_ms=trajectory.wall_ms,
    )
    annotation = old.annotate.Annotation(
        case_id=case.id,
        golden_answer_hash=case.golden_answer_hash,
        answer_type=facts.answer_type,
        expected_department=facts.expected_department,
        facts=[old.annotate.Fact(id=f.id, text=f.text) for f in live_facts(facts)],
        reviewed=True,
    )
    return run, annotation


def stored_rows(store: Store, judge_run_id: str, run_id: str) -> list[CaseRow] | None:
    """The rows of an earlier judging run of this script, or ``None`` if it is not complete."""

    done = store.list_case_result_ids(judge_run_id, run_id)
    if not done or sorted(done) != sorted(store.list_trajectory_ids(run_id)):
        return None
    cases = {c.id: c for c in store.read_cases(NAME, VERSION)}
    facts = {f.case_id: f for f in store.read_reference_facts(NAME, VERSION)}
    return [
        judge_case(
            judge_run_id=judge_run_id,
            trajectory=store.read_trajectory(run_id, i),
            case=cases[i],
            facts=facts[i],
            verdicts=store.read_case_result(judge_run_id, run_id, i).verdicts,
            policy=POLICY,
        )
        for i in sorted(done)
    ]


async def judge_new(store: Store, settings: GatewaySettings, model: str, tag: str, run_id: str) -> list[CaseRow]:
    if (earlier := stored_rows(store, f"parity-new-{tag}", run_id)) is not None:
        return earlier
    limiter = ConcurrencyLimiter({model: 6})
    judges = LlmJudges(GatewayJudgeModel(settings, model, limiter=limiter), cache=VerdictCache())
    result = await run_judging(
        store=store,
        judge_run_id=f"parity-new-{tag}",
        run_id=run_id,
        dataset_name=NAME,
        dataset_version=VERSION,
        judges=judges,
        policy=POLICY,
        concurrency=4,
    )
    if result.errors:
        sys.stdout.write(f"  new-{tag}: cases not judged: {sorted(result.errors)}\n")
    return result.rows


async def judge_old(
    old: Any, store: Store, settings: GatewaySettings, model: str, run_id: str, tag: str
) -> list[CaseRow]:
    if (earlier := stored_rows(store, f"parity-old-{tag}", run_id)) is not None:
        return earlier
    client = LiteLLMToolClient(settings, old.bedrock.ModelError)
    rows: list[CaseRow] = []
    with tempfile.TemporaryDirectory() as folder:  # a cache of its own: the two old runs must not share answers
        judge = old.judges.Judge(client=client, model=model, cache=old.cache.Cache(Path(folder)), concurrency=6)
        cases = {c.id: c for c in store.read_cases(NAME, VERSION)}
        facts = {f.case_id: f for f in store.read_reference_facts(NAME, VERSION)}
        for case_id in store.list_trajectory_ids(run_id):
            trajectory = store.read_trajectory(run_id, case_id)
            run, annotation = old_objects(old, trajectory, cases[case_id], facts[case_id])
            judgements = await old.judges.judge_case(run, annotation, judge)
            final = trajectory.final_turn()
            verdicts = verdicts_from_old(
                judgements.model_dump(mode="json"), facts[case_id], final.chunks if final else []
            )
            row = judge_case(
                judge_run_id=f"parity-old-{tag}",
                trajectory=trajectory,
                case=cases[case_id],
                facts=facts[case_id],
                verdicts=verdicts,
                policy=POLICY,
            )
            store.write_case_result(row.result)  # kept, so that the differences can be analysed without another run
            rows.append(row)
    return rows


def by_case(rows: list[CaseRow]) -> dict[str, list[Verdict]]:
    return {r.case_id: r.result.verdicts for r in rows}


def show(title: str, found: dict[str, Agreement]) -> None:
    sys.stdout.write(f"{title}\n")
    for name in ("fact_support", "fact_coverage", "faithfulness", "contradiction", "correctness", "contact_routing"):
        a = found.get(name)
        if a is None:
            continue
        diff = f"{a.mean_abs_diff:.2f}" if a.mean_abs_diff is not None else "-"
        sys.stdout.write(
            f"  {name:<16} n={a.n:<4} same={a.same / a.n:>4.0%}  within1={a.near / a.n:>4.0%}  mean|diff|={diff}\n"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store-dir", type=Path, default=Path(".local-runs/examples"))
    parser.add_argument("--run-id", default="examples-parity-1")
    parser.add_argument("--model", default="claude-sonnet-4.5")
    args = parser.parse_args()
    if "HR_EVAL_OLD_SRC" not in os.environ:
        sys.stderr.write("set HR_EVAL_OLD_SRC to the source folder of the old repository\n")
        return 2
    try:
        settings = GatewaySettings.from_env(base_url=os.environ.get("LITELLM_BASE_URL", ""), key_env="LITELLM_KEY")
    except MissingKey as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    old = load_old(os.environ["HR_EVAL_OLD_SRC"])
    store = Store(LocalBackend(args.store_dir))

    async def everything() -> dict[str, list[CaseRow]]:
        out: dict[str, list[CaseRow]] = {}
        for tag in ("a", "b"):
            out[f"new-{tag}"] = await judge_new(store, settings, args.model, tag, args.run_id)
            out[f"old-{tag}"] = await judge_old(old, store, settings, args.model, args.run_id, tag)
        return out

    rows = asyncio.run(everything())
    sys.stdout.write(f"model {args.model}; cases judged: " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()) + "\n")
    for name, group in rows.items():
        errors = sum(1 for r in group if r.result.could_not_evaluate)
        passes = sum(1 for r in group if r.passed)
        sys.stdout.write(
            f"  {name}: pass {passes} of {len(group)}, cases with a judgement that could not be evaluated: {errors}\n"
        )
    noise_new = agreement(by_case(rows["new-a"]), by_case(rows["new-b"]))
    noise_old = agreement(by_case(rows["old-a"]), by_case(rows["old-b"]))
    cross = agreement(by_case(rows["old-a"]), by_case(rows["new-a"]))
    cross_b = agreement(by_case(rows["old-b"]), by_case(rows["new-b"]))
    show("new against new (the new judges' own noise)", noise_new)
    show("old against old (the old judges' own noise)", noise_old)
    show("old against new (the parity)", cross)
    sys.stdout.write("pass verdict agreement (same share): ")
    sys.stdout.write(
        f"new-new {pass_agreement(rows['new-a'], rows['new-b']).share_same}, old-old "
        f"{pass_agreement(rows['old-a'], rows['old-b']).share_same}, old-new {pass_agreement(rows['old-a'], rows['new-a']).share_same}\n"
    )
    ok = True
    sys.stdout.write("within judge noise (cross agreement not lower than the lower self-agreement minus 0.10):\n")
    for name in cross:
        flag = within_noise(cross[name], [noise_new.get(name), noise_old.get(name)])
        flag_b = within_noise(cross_b.get(name), [noise_new.get(name), noise_old.get(name)])
        sys.stdout.write(f"  {name:<16} a: {flag}   b: {flag_b}\n")
        ok = ok and bool(flag) and bool(flag_b is not False)
    sys.stdout.write(f"{'PASS' if ok else 'REVIEW'}  parity with the old judges\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
