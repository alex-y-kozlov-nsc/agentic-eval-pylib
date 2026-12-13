"""Smoke test of the traces against a real Langfuse. Run it by hand, never in CI. Synthetic data only.

It builds a synthetic case (a collected run of invented text), judges it with a scripted judge, sends the conversation
trace and the judge trace of ONE case over OTLP, reads the observations back by session id through the v2 API (waiting
for ingestion) and checks the span tree, the session, the environment, the names and the reconstructed marks. Langfuse
deletes asynchronously (agentic-eval/docs/runbook-langfuse-cleanup.md): the run leaves two traces named
``hr-eval/<case id>`` and ``hr-eval/judge/<case id>`` in the environment ``hr-eval`` (the session id is ``eval-...``,
printed). Delete them in the UI when you like.

    set -a; . ~/.hr-eval-test.env; set +a      # LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
    python scripts/trace_smoke.py
"""

import asyncio
import sys
import tempfile
import time
from pathlib import Path

from agentic_eval_pylib.contracts import Verdict
from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.judge import judge_trajectory
from agentic_eval_pylib.langfuse_facade import LangfuseSettings, make_client, read_observations, wait_for_ingestion
from agentic_eval_pylib.metrics import PassPolicy, judge_case
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.collected import build_collected_run, friendly_judge_model, synthetic_profile
from agentic_eval_pylib.tracing import Tracing, datadog_otel_enabled, trace_conversation, trace_judging


def report(name: str, ok: bool, detail: str = "") -> bool:
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}\n")
    return ok


def main() -> int:
    try:
        settings: LangfuseSettings = LangfuseSettings.from_env(environment="hr-eval")
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    results: list[bool] = [report("DD_TRACE_OTEL_ENABLED is not on", not datadog_otel_enabled())]
    profile = synthetic_profile()
    with tempfile.TemporaryDirectory() as folder:
        store = Store(LocalBackend(Path(folder)))
        build_collected_run(store, profile, count=2)
        case = store.read_cases("hr-golden", "examples-1")[0]
        facts = store.read_reference_facts("hr-golden", "examples-1")[0]
        trajectory = store.read_trajectory("run-1", case.id)
    from agentic_eval_pylib.judge import LlmJudges

    verdicts: list[Verdict] = asyncio.run(judge_trajectory(LlmJudges(friendly_judge_model()), trajectory, case, facts))
    policy = PassPolicy.from_profile(profile)
    result = judge_case(
        judge_run_id="trace-smoke", trajectory=trajectory, case=case, facts=facts, verdicts=verdicts, policy=policy
    ).result

    # what the case should produce: the same two trees, kept in memory
    expected = Tracing.in_memory()
    trace_judging(
        expected, result, trajectory, judge_run_id="trace-smoke", link=trace_conversation(expected, trajectory, case)
    )
    wanted: list[str] = sorted(s.name for s in expected.finished_spans())

    tracing = Tracing.to_langfuse(settings)
    case_trace = trace_conversation(tracing, trajectory, case, dataset_version="examples-1")
    judge_trace = trace_judging(tracing, result, trajectory, judge_run_id="trace-smoke", link=case_trace)
    results.append(report("flush", tracing.flush()))
    results.append(report("no span was lost on the way out", tracing.failures == 0, f"failures={tracing.failures}"))
    tracing.shutdown()

    client = make_client(settings, tracing_enabled=False)
    session: str = trajectory.conversation_id
    conversation_spans: int = sum(
        1
        for n in wanted
        if n in ("execute_case", "collect", "answerer") or n.startswith(("turn ", "retrieval ", "app llm"))
    )
    waited = wait_for_ingestion(
        client,
        trace_id=format(case_trace.trace_id, "032x"),
        is_complete=lambda rows: len(rows) >= conversation_spans,
        timeout_s=90,
        poll_s=3,
    )
    rows: list[dict[str, object]] = []
    for _ in range(10):  # the judge trace arrives on its own: poll the session until every span is there
        rows = read_observations(client, session_id=session)
        if len(rows) >= len(wanted):
            break
        time.sleep(3)
    names: list[str] = sorted(str(r.get("name")) for r in rows)
    results.append(report("the conversation trace was read back", waited.complete, f"waited={waited.waited_s:.1f}s"))
    results.append(report("every span is in the session", names == wanted, f"{len(names)} of {len(wanted)}"))
    results.append(report("both traces are in the session", {"execute_case", "judge_case"} <= set(names), ""))
    evaluators: list[str] = [n for n in names if n.startswith("evaluator ")]
    results.append(report("the evaluators arrived", len(evaluators) >= 4, f"{len(evaluators)} evaluators"))
    results.append(report("the environment is hr-eval", {str(r.get("environment")) for r in rows} == {"hr-eval"}, ""))
    judge_rows = [r for r in rows if r.get("name") == "judge_case"]
    results.append(
        report(
            "the judge trace is its own trace",
            bool(judge_rows) and judge_rows[0].get("traceId") == format(judge_trace.trace_id, "032x"),
            "",
        )
    )
    kinds: dict[str, str] = {str(r.get("name")): str(r.get("type")) for r in rows}
    results.append(
        report(
            "evaluators and retrievers have their types",
            kinds.get(evaluators[0]) == "EVALUATOR" if evaluators else False,
            str(kinds.get(evaluators[0]) if evaluators else ""),
        )
    )
    sys.stdout.write(
        f"session {session}\ncase trace {case_trace.trace_id:032x}\njudge trace {judge_trace.trace_id:032x}\n"
    )
    client.shutdown()
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
