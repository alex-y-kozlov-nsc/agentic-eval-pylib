# agentic-eval-pylib

Shared library of agentic-eval, the evaluation of the NSIQ RAG app's answers. It holds what the tester and the judge apps
share: the typed contracts, the S3 store, Redis state, model access through LiteLLM, the Langfuse facade, and the
statistics. Design: `nsc-kb-docs/nsiq/hr-eval/components-and-deployment.md`. Plan and progress: the issues of
[agentic-eval](https://github.com/alex-y-kozlov-nsc/agentic-eval/issues).

Status: contracts, the store, profiles, model access, the Langfuse facade, dataset versions and fact extraction with
review, the conversation engine, run orchestration, the deterministic metrics, the LLM judges, and the Judge's preflight,
gates and protocol, the reports, the decision tier and its calibration, and the traces (stories 2 to 18).

<!-- toc -->

## Contents

- [Contracts](#contracts)
- [Store](#store)
- [Profiles](#profiles)
- [Using the modules](#using-the-modules)
- [Install](#install)
- [Develop](#develop)
- [Release](#release)

<!-- /toc -->

## Contracts

`agentic_eval_pylib.contracts` holds the typed models that every component shares. Rules are in
[docs/schema-versioning.md](docs/schema-versioning.md); the JSON Schemas are in `schemas/` (`make schemas`).

| Model | Stored as |
|---|---|
| `Case`, `ReferenceFacts`, `CaseChange`, `DatasetVersion` | `datasets/<name>/<version>/` |
| `Trajectory` (with `Turn`, `Chunk`, `SimulatedUserReply`) | `runs/<run id>/trajectories/<case id>.json` |
| `Verdict`, `CaseResult` | `judgements/<judge run id>/cases/...` |
| `RunManifest`, `JudgeManifest` (with `ProfileRef`, `GateResult`) | `runs/<run id>/manifest.json`, `judgements/<judge run id>/manifest.json` |
| `VerdictCacheEntry`, `JobStatus` | `verdicts/<2 hex>/<hash>.json`, `jobs/<job id>/status.json` |
| `Profile` (a file, not stored with runs) | `ProfileRef` in the manifests holds its name and the two hashes |
| `turn_from_frame` | converts an `hr.eval_trace` frame (schema 1) of the RAG app into a `Turn` |

## Store

`agentic_eval_pylib.store` is the S3 layout behind one API: `Store(backend)` reads and writes datasets, runs, trajectories,
judgements, the verdict cache and job status as the contracts above.

```python
from agentic_eval_pylib.store import LocalBackend, S3Backend, Store

store = Store(LocalBackend(Path("local-store")))                      # development, notebooks
store = Store(S3Backend("my-bucket", prefix="evals"))                 # AWS: retention tag and AES256 on every write
store = Store(S3Backend("b", endpoint_url="http://localhost:5000", sse=None))   # a local S3 server (moto, SeaweedFS)
```

- Trajectories, case results and verdict cache entries are **write-once** (a conditional write on S3): writing again returns
  `False` and changes nothing, which is what lets a resumed run skip finished work. Run and judge manifests and job status can
  be overwritten. A frozen dataset version refuses every write.
- Every S3 write carries the tag `hr-eval-retention=90d`, which the bucket's lifecycle rule expires. Server-side encryption is a
  setting: `sse="AES256"` on AWS, `sse=None` for SeaweedFS, which rejects the header.
- Tests run on a local folder, on `moto` in process and on `moto` as a server (`tests/conftest.py`), so no S3 is needed. Against a
  real bucket, run `scripts/s3_smoke.py` by hand (`AGENTIC_EVAL_SMOKE_BUCKET=<dev bucket>`).

## Profiles

`agentic_eval_pylib.profile` loads and validates the evaluation profile (needs the `profile` extra). A profile fully describes
a run: the dataset, the target, the judges and their models, thresholds, the pass policy, gates and budgets. Secrets are only
ever the names of environment variables.

```bash
agentic-eval profile validate examples/profiles/hr-full.yaml              # exit 0 when valid, 1 when not
agentic-eval profile validate my.yaml --run-type calibration --sources    # which layer set each value
```

- Layers: built-in defaults, the file, then four environment overrides (`AGENTIC_EVAL_TARGET_URL`, `AGENTIC_EVAL_ENVIRONMENT`,
  `AGENTIC_EVAL_DATASET_VERSION`, `AGENTIC_EVAL_GATEWAY_BASE_URL`).
- `collect_hash` covers what shapes the conversations, `judge_hash` what shapes the verdicts. Scores of two runs are compared
  only when `judge_hash` is equal. Gates, budgets, slices, sinks and the gateway address are in neither.
- Error messages name the field and the problem and never repeat a value.

## Using the modules

Examples and rules for each module are in [docs/usage.md](docs/usage.md):

| Module | Does | Extra |
|---|---|---|
| `llm` | model access through LiteLLM: LLMs, the Strands Deciders, limits and retries | `strands` |
| `langfuse_facade` | the Langfuse SDK layer: client, prompts, v2 reads, REST | `langfuse` |
| `dataset` | golden workbooks to immutable, versioned datasets | `excel` |
| `extraction` | facts from golden answers, and the review loop with the HR experts | `excel`, `strands` |
| `judge`, `convert` | the seven LLM judges with a verdict cache and a Strands experiment (store overlay, error rows); converting an old run (see [docs/judges.md](docs/judges.md)) | `strands` |
| `metrics`, `stats` | per-case metrics, the pass policy, intervals, the paired comparison and the gates (no model; see [docs/metrics.md](docs/metrics.md)) | none |
| `tracing` | the conversation trace and the judge trace of a case for Langfuse, from stored data; flush and the Datadog guard (see [docs/tracing.md](docs/tracing.md)) | `otel`, `langfuse` |
| `langfuse_sink` | the verdicts as Langfuse scores, the dataset mirror and the dataset runs; never fails a run (see [docs/sinks.md](docs/sinks.md)) | `langfuse` |
| `prompts` | the machinery for managed prompts (the inventory of the nine prompts is moving to the applications, see [docs/prompts.md](docs/prompts.md)): fetch by label or pin, compatibility check, fallback copies, publish / check / export (see [docs/prompts.md](docs/prompts.md)) | `langfuse` |
| `langfuse_judge` | the Langfuse judge as a second implementation: evaluators from the managed prompts, rules, and the comparison with our verdicts (see [docs/langfuse-judge.md](docs/langfuse-judge.md)) | `langfuse` |
| `calibration` | the label workflow, the measures and the band, the records that open the decision tier, the drift audit and the LLM noise (see [docs/calibration.md](docs/calibration.md)) | `excel`, `strands` |
| `decision` | the decision tier: closed questions to a Strands Decider first, escalated to the LLM when unsure; the second opinion; the canary (see [docs/decision-tier.md](docs/decision-tier.md)) | `strands` |
| `report` | `report.xlsx`, `report.html`, the business report and the comparison of two runs, from what is stored (see [docs/reports.md](docs/reports.md)) | `excel` for the workbook |
| `judge.protocol`, `judge.preflight` | the Judge job as a function: preflight, batches, aggregation, gates, publish, resume, stop rules (see [docs/gates.md](docs/gates.md)) | `strands` |
| `collect` | one conversation with the RAG app, as a `Trajectory`; many cases with resume, stop rules and the run slot | `strands`, `redis` |

## Install

The repository is private and the package is not on an index. Apps install it from a git tag:

```toml
[tool.uv.sources]
agentic-eval-pylib = { git = "https://github.com/alex-y-kozlov-nsc/agentic-eval-pylib", tag = "v0.1.0" }
```

During development an app uses `{ path = "../agentic-eval-pylib", editable = true }` instead. Inside a Docker build, the token
comes from a BuildKit secret (`dev-env/docs/09-containerization-standards.md`).

| Extra | Adds | For |
|-------|------|-----|
| (none) | `pydantic` | the contracts and the pure functions |
| `agentic-eval-pylib[s3]` | `boto3` | the S3 store |
| `agentic-eval-pylib[redis]` | `redis` | job state, the run slot, locks |
| `agentic-eval-pylib[otel]` | OpenTelemetry SDK and OTLP exporter | traces |
| `agentic-eval-pylib[excel]` | `openpyxl` | the workbook importer |
| `agentic-eval-pylib[langfuse]` | `langfuse` 5.x | the Langfuse facade |
| `agentic-eval-pylib[strands]` | `strands-agents`, `strands-agents-evals` | the LLM access layer and the judges |

## Develop

```bash
mise install
bash scripts/bootstrap.sh
make doctor
make lint
make test
```

`uv.lock` is committed with `pyproject.toml`. Unit tests use `moto` and `fakeredis`, so they need no service.

## Release

Tag `vX.Y.Z` on `main`, where `X.Y.Z` equals the version in `pyproject.toml`. `release.yml` repeats the lock check, lint and
tests, builds the wheel and sdist, and creates the GitHub Release.
