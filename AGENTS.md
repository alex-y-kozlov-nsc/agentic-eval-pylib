# AGENTS.md (agentic-eval-pylib)

Shared Python library of agentic-eval: the contracts, the store, state, model and Langfuse access, and the statistics. The
tester and the judge apps depend on it. Work is tracked as issues in
[agentic-eval](https://github.com/alex-y-kozlov-nsc/agentic-eval/issues); the design is in
`nsc-kb-docs/nsiq/hr-eval/`.

## Commands

```bash
make setup          # mise + uv, creates .venv and uv.lock on a clean checkout
make lint           # ruff + mypy --strict (must be clean)
make lint-logs      # no print(), lazy logging only (the library never configures logging)
make test           # pytest; includes a built-wheel test (needs uv)
make build          # wheel and sdist into dist/
make lock-check     # strict: uv.lock must match pyproject.toml
```

Run from the repository root. Prefer `make` over ad-hoc commands.

## Rules

- Explicit type annotations everywhere (parameters, returns, locals, attributes), `mypy --strict` clean. No bare `except`.
  No swallowed exceptions.
- The library never configures logging and never calls `print()`. It uses `logging.getLogger(__name__)` with lazy arguments
  (`%s`, no f-strings). The apps own the log events, with `agentic-logging` and their own catalog.
- Nothing from a prompt, an answer, a golden answer or a chunk goes into a log line or an exception message.
- The core depends only on `pydantic`. Anything that talks to a service sits behind an extra (`s3`, `redis`, `otel`,
  `langfuse`, `strands`), and `import agentic_eval_pylib` must import no third-party module (a test checks it).
- Contracts are versioned. A change to a stored model needs: a `schema_version` decision, the regenerated JSON Schema, a
  test, and the design page in `nsc-kb-docs/nsiq/hr-eval/` updated, all in the same change.
- No secrets, tokens, personal data or HR content in code, tests or fixtures. Fixtures are synthetic.
- Unit tests use `moto` (S3) and `fakeredis` (Redis), never a real service. Anything against a real service is a script that
  a person runs by hand, and its recorded result goes in the issue.
- A path source in `pyproject.toml` is for development only. `make check-no-path-deps` finds it.
- **Cluster tests use k3s only.** Use the sandbox k3s of the Podman VM (`KUBECONFIG=~/.kube/k3s-podman.yaml`; start it with
  `podman start k3s-server`). Never create, change or delete anything in a shared EKS cluster while developing. Calling the
  shared services from outside (LiteLLM, Langfuse, the RAG app) is fine. Valkey and S3 for tests run in k3s (`agentic-eval/k3s/`),
  reached by `kubectl port-forward`.
- Do not commit or push unless asked.
- The shared document rules are in `/Users/e3ito/program/repos/alex-y-kozlov-nsc/nsc-kb-docs/how-agents-should-work/` (its
  `README.md` says which file applies). Read them before writing or restructuring a document.

## Map

| Path | Role |
|------|------|
| `src/agentic_eval_pylib/` | the package (modules arrive with the stories of the milestones) |
| `src/agentic_eval_pylib/contracts/` | the typed, versioned models; `schemas/` holds their JSON Schemas (`make schemas`) |
| `src/agentic_eval_pylib/testing/` | fakes for the apps' tests: `FakeLiteLLM` (tool calls as a stream), a scripted judge model, a scripted app, a synthetic collected run and profile |
| `src/agentic_eval_pylib/store/` | the S3 layout behind one API: `layout`, `LocalBackend`, `S3Backend`, `Store` |
| `src/agentic_eval_pylib/profile/` | the evaluation profile: models, YAML loader with layers, hashes, combination checks |
| `src/agentic_eval_pylib/llm/` | model access through LiteLLM: settings, limiter, retry, `make_model`, `GatewayEmbedder` and `GatewayReranker` (`docs/embedding-rerank.md`), `call_gateway` (retries transient failures, maps errors, caps structured-output attempts), `SystemOneDecisionModel` |
| `src/agentic_eval_pylib/judge/` | the LLM judges (`llm_judges`), which judge runs on a case (`orchestrate`), the Strands experiment with the store overlay (`experiment`), the verdict cache with single flight (`cache`), parity agreement (`parity`), the Judge job's preflight (`preflight`), protocol (`protocol`) and stored rows (`rows`); `docs/judges.md`, `docs/gates.md` |
| `src/agentic_eval_pylib/decision/` | the decision tier: `rubrics` (the questions), `cascade` (the band rule), `judges` (`CascadeJudges`), `build` (`build_judges`, the canary); `docs/decision-tier.md` |
| `src/agentic_eval_pylib/tracing/` | `setup` (`Tracing`: OTLP to Langfuse, flush, failures counted), `spans` (`trace_conversation`, `trace_judging`), `publish` (`publish_traces`); `docs/tracing.md` (a live request is traced by the application, through the Langfuse SDK) |
| `src/agentic_eval_pylib/langfuse_sink/` | `scores` (`score_name`, `case_scores`), `datasets` (`mirror_dataset`, `link_runs`), `sink` (`LangfuseSink`: never raises, `export_scores`); `docs/sinks.md` |
| `src/agentic_eval_pylib/prompts/` | prompt machinery (the catalog of nine prompts is moving to the applications: `docs/prompts.md`): `catalog`, `resolve` (`resolve_prompts`, `check_compatibility`, `pin`), `manage` (`publish_all`, `check_drift`, `export_managed`), `job` (`resolve_for_job`); the packaged `*.md` copies; `docs/prompts.md` |
| `src/agentic_eval_pylib/langfuse_judge/` | `evaluators` (request bodies for the Langfuse judge), `setup` (create, update, check), `compare` (`compare_judges`); `docs/langfuse-judge.md` |
| `src/agentic_eval_pylib/calibration/` | `measures` (kappa, ECE, the band), `items`, `labels` (the Excel workflow), `record` (`calibrate`), `noise`; `docs/calibration.md`. The drift audit is `metrics/drift.py` |
| `src/agentic_eval_pylib/convert.py` | the old `results.jsonl` and annotations to trajectories, facts and verdicts |
| `src/agentic_eval_pylib/metrics/` | per-case metrics and the pass policy (`case`, `policy`), aggregation with intervals (`aggregate`), the paired comparison (`compare`), gates (`gates`); `docs/metrics.md` |
| `src/agentic_eval_pylib/report/` | reports from the store: `data`, pure `tables`, `html`, `xlsx`, `render` (`publish_reports`); `docs/reports.md` |
| `src/agentic_eval_pylib/stats.py` | Wilson, bootstrap, exact McNemar, percentile (standard library only) |
| `src/agentic_eval_pylib/collect/` | one conversation (app client, simulated user with the leak guard, `run_case`) and many (`collect_run`: resume, stop rules, budgets, manifest, status) |
| `src/agentic_eval_pylib/state/` | the run slot: `RedisSlot` and the store-marker `MarkerSlot`; `hold_slots` holds several (one per scarce model) |
| `src/agentic_eval_pylib/extraction/` | fact extraction (guards, extractor, plan) and the Excel review loop |
| `src/agentic_eval_pylib/prompts/` | packaged copies of the prompts (`facts.md`, `answerer.md`), the fallback for Langfuse |
| `src/agentic_eval_pylib/dataset/` | golden workbooks to dataset versions: loader, import, diff, review status, freeze, hash |
| `src/agentic_eval_pylib/langfuse_facade/` | Langfuse over the SDK: settings, client and filter, prompt resolver, v2 reads, REST helper |
| `src/agentic_eval_pylib/testing/` | fakes for tests that apps may import (`FakeLiteLLM`, `FakeLangfuse`, `ScriptedFactModel`, `ScriptedTarget`, `ScriptedJudgeModel`, synthetic workbooks) |
| `src/agentic_eval_pylib/cli.py` | `agentic-eval profile validate` |
| `examples/profiles/` | example profiles that the tests load |
| `tests/test_slot_valkey.py` | the slot against a real Valkey or Redis; skipped unless `AGENTIC_EVAL_TEST_REDIS_URL` is set (k3s, port-forward) |
| `tests/` | pytest; `test_wheel.py` builds the wheel and checks it in an empty virtualenv |
| `scripts/s3_smoke.py` | by hand, against a real dev bucket; never in CI |
| `scripts/record_examples_run.py`, `scripts/judge_parity.py` | by hand: record a run of the real examples sheet into `.local-runs/` (git-ignored), then judge it with the old and the new judges; counts only |
| `scripts/record_metrics_fixtures.py` | by hand, needs the old repository: records the old metrics code's outputs as fixtures |
| `scripts/litellm_smoke.py` | by hand, against the real proxy; never in CI |
| `scripts/extraction_smoke.py` | by hand, fact extraction through the real proxy; counts only |
| `scripts/collect_smoke.py` | by hand, the live app (needs a user token); counts only |
| `scripts/langfuse_smoke.py` | by hand, against a real Langfuse; never in CI |
| `.github/workflows/` | `ci.yml` on `main` and pull requests, `release.yml` on a `v*` tag |
