"""Smoke test of the Langfuse sink against a real Langfuse. Run it by hand, never in CI. Synthetic data only.

It judges a synthetic run (scripted judge model, no gateway), sends the traces, the scores, the dataset mirror and the
dataset run to Langfuse, and reads them back: the scores through ``/api/public/v3/scores`` (the read that 4.90.0 has),
the dataset items, the dataset run. It mirrors a second time and checks that nothing was added. The dataset is named
``zz-sink-smoke/1`` and the run id is unique per call, so nothing of the real ``hr-golden`` datasets is touched.

    set -a; . ~/.hr-eval-test.env; set +a      # LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
    python scripts/sink_smoke.py              # write and read back
    python scripts/sink_smoke.py --cleanup    # also try to delete what it wrote, and report what each delete did

What the API can and cannot delete is in ``agentic-eval/docs/runbook-langfuse-cleanup.md``.
"""

import asyncio
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.judge import LlmJudges, judge_runs
from agentic_eval_pylib.langfuse_facade import LangfuseSettings
from agentic_eval_pylib.langfuse_facade.errors import LangfuseError
from agentic_eval_pylib.langfuse_facade.rest import LangfuseRest
from agentic_eval_pylib.langfuse_sink import LangfuseSink, mirror_dataset
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.collected import build_collected_run, friendly_judge_model, synthetic_profile
from agentic_eval_pylib.tracing import Tracing, datadog_otel_enabled

DATASET = "zz-sink-smoke"
VERSION = "1"


def report(name: str, ok: bool, detail: str = "") -> bool:
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}\n")
    return ok


def attempt(label: str, rest: LangfuseRest, method: str, path: str) -> str:
    try:
        rest.request(method, path)
        return f"{label}: HTTP ok"
    except LangfuseError as exc:
        return f"{label}: {exc}"


def wait_for(read: Any, ready: Any, seconds: float = 60.0) -> Any:
    deadline: float = time.monotonic() + seconds
    value: Any = read()
    while not ready(value) and time.monotonic() < deadline:
        time.sleep(2.0)
        value = read()
    return value


def main() -> int:
    cleanup: bool = "--cleanup" in sys.argv
    try:
        settings: LangfuseSettings = LangfuseSettings.from_env(environment="hr-eval")
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    results: list[bool] = [report("DD_TRACE_OTEL_ENABLED is not on", not datadog_otel_enabled())]
    run_id: str = f"zz-smoke-{uuid.uuid4().hex[:8]}"
    rest: LangfuseRest = LangfuseRest(settings)
    profile = synthetic_profile(
        dataset={"name": DATASET, "version": VERSION},
        observability={"langfuse": {"enabled": True}},
        judging={"sinks": ["s3", "langfuse"]},
    )
    with tempfile.TemporaryDirectory() as folder:
        store = Store(LocalBackend(Path(folder)))
        case_ids: list[str] = build_collected_run(store, profile, run_id=run_id, count=3)
        tracing = Tracing.to_langfuse(settings)
        sink = LangfuseSink(rest, environment="hr-eval")
        model = friendly_judge_model()
        manifest = asyncio.run(
            judge_runs(
                store=store, profile=profile, judge_run_id=f"{run_id}-j", run_ids=[run_id], judges=LlmJudges(model),
                models=[model], run_type="smoke", job_id="sink-smoke", started_by="sink_smoke", tracing=tracing,
                sink=sink,
            )
        )  # fmt: skip
        tracing.shutdown()
        results.append(report("the run finished", manifest.state == "finished", f"gate={manifest.gate.status}"))
        counts = {k: v for k, v in manifest.counts.items() if k.startswith(("langfuse_", "traced"))}
        results.append(report("no warning", manifest.warnings == [], f"{manifest.warnings}"))
        sys.stdout.write(f"      counts: {counts}\n")
        index = store.read_trace_index(manifest.judge_run_id)
        results.append(report("the trace index lists every case", index is not None and len(index.entries) == 3))
        assert index is not None

        # scores, read back through the API
        wanted: set[str] = {f"hr.{j}.ours" for j in ("pass", "correctness", "fact_coverage", "contradiction")}
        for entry in index.entries:
            read = wait_for(
                lambda e=entry: rest.list_scores(traceId=e.conversation_trace_id),  # type: ignore[misc]
                lambda scores: wanted <= {s["name"] for s in scores},
            )
            result = store.read_case_result(manifest.judge_run_id, entry.run_id, entry.case_id)
            by_name = {s["name"]: s for s in read}
            ok: bool = wanted <= set(by_name) and by_name["hr.pass.ours"]["value"] == result.passed
            results.append(
                report(f"scores of case {entry.case_id} read back", ok, f"{len(read)} scores, {sorted(by_name)[:3]}...")
            )
            meta = (by_name.get("hr.correctness.ours") or {}).get("metadata") or {}
            results.append(
                report(
                    "  metadata has tiers, models and the judge run", {"tiers", "models", "judge_run_id"} <= set(meta)
                )
            )
        # the dataset
        items = wait_for(
            lambda: rest.request(
                "GET", "/api/public/dataset-items", params={"datasetName": f"{DATASET}/{VERSION}", "limit": 50}
            ),
            lambda r: len(r.get("data", [])) >= 3,
        )
        ids = sorted(i["id"] for i in items["data"])
        results.append(report("the mirror has one item per case", ids == sorted(case_ids), f"{len(ids)} items"))
        again = mirror_dataset(rest, store, DATASET, VERSION)
        items2 = rest.request(
            "GET", "/api/public/dataset-items", params={"datasetName": f"{DATASET}/{VERSION}", "limit": 50}
        )
        results.append(report("mirroring again adds nothing", again == 3 and len(items2["data"]) == len(ids)))
        # the dataset run: 4.90.0 has no read for dataset runs or their items (every GET path answers 404), so the
        # run is checked through its run-level scores, whose subject is the run ("experiment")
        run_scores = wait_for(
            lambda: [
                s
                for s in rest.list_scores(name="hr.pass_rate.ours")
                if s["metadata"].get("judge_run_id") == manifest.judge_run_id
            ],
            lambda found: bool(found),
        )
        results.append(
            report(
                "run-level scores read back, attached to a dataset run",
                bool(run_scores) and run_scores[0]["subject"]["kind"] == "experiment",
                f"{len(run_scores)} score(s), run id {run_scores[0]['subject']['id'] if run_scores else '-'}",
            )
        )
        run_db_id: str = run_scores[0]["subject"]["id"] if run_scores else ""
        every = rest.list_scores(experimentId=run_db_id) if run_db_id else []
        results.append(
            report(
                "all the run's scores are found by experimentId",
                {"hr.pass_rate_low.ours", "hr.pass_rate_high.ours"} <= {s["name"] for s in every},
                f"{len(every)} scores",
            )
        )

        if cleanup:
            sys.stdout.write("cleanup (what each delete does on this server):\n")
            for line in _cleanup(rest, run_id, index, ids):
                sys.stdout.write(f"      {line}\n")
    sys.stdout.write(f"run id {run_id}; dataset {DATASET}/{VERSION}\n")
    return 0 if all(results) else 1


def _cleanup(rest: LangfuseRest, run_id: str, index: Any, item_ids: list[str]) -> list[str]:
    """Try each delete on one object of each kind and say what the server did. Nothing here is a promise."""

    out: list[str] = []
    entry = index.entries[0]

    def seen(trace: str) -> int:
        return len(rest.request("GET", "/api/public/v2/observations", params={"traceId": trace, "limit": 100})["data"])

    before: int = seen(entry.conversation_trace_id)
    out.append(attempt("DELETE a trace", rest, "DELETE", f"/api/public/traces/{entry.conversation_trace_id}"))
    after_now: int = seen(entry.conversation_trace_id)
    time.sleep(10)
    out.append(
        f"observations of the deleted trace: {before} before, {after_now} at once, {seen(entry.conversation_trace_id)} "
        "10 s later"
    )
    out.append(f"observations of its judge trace (not deleted): {seen(entry.judge_trace_id)}")
    scores = rest.list_scores(traceId=entry.judge_trace_id) + rest.list_scores(traceId=entry.conversation_trace_id)
    if scores:
        out.append(attempt("DELETE a score", rest, "DELETE", f"/api/public/scores/{scores[0]['id']}"))
    out.append(attempt("DELETE a dataset item", rest, "DELETE", f"/api/public/dataset-items/{item_ids[0]}"))
    out.append(
        attempt("DELETE the dataset run", rest, "DELETE", f"/api/public/datasets/{DATASET}%2F{VERSION}/runs/{run_id}")
    )
    out.append(attempt("DELETE the dataset", rest, "DELETE", f"/api/public/v2/datasets/{DATASET}%2F{VERSION}"))
    time.sleep(8)
    left = rest.request("GET", "/api/public/dataset-items", params={"datasetName": f"{DATASET}/{VERSION}", "limit": 50})
    out.append(f"dataset items listed afterwards: {len(left.get('data', []))} of {len(item_ids)}")
    out.append(
        f"scores of the first case listed afterwards: {len(rest.list_scores(traceId=entry.conversation_trace_id))}"
    )
    again = [i for i in left.get("data", []) if i["id"] == item_ids[0]]
    out.append(f"the deleted item is still listed: {bool(again)}")
    try:
        rest.upsert_dataset_item({"datasetName": f"{DATASET}/{VERSION}", "id": item_ids[0], "input": {"q": "again"}})
        out.append("an item with the deleted id can be created again: yes")
    except LangfuseError as exc:
        out.append(f"an item with the deleted id can be created again: no ({exc})")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
