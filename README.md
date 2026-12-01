# agentic-eval-pylib

Shared library of agentic-eval, the evaluation of the NSIQ RAG app's answers. It holds what the tester and the judge apps
share: the typed contracts, the S3 store, Redis state, model access through LiteLLM, the Langfuse facade, and the
statistics. Design: `nsc-kb-docs/nsiq/hr-eval/components-and-deployment.md`. Plan and progress: the issues of
[agentic-eval](https://github.com/alex-y-kozlov-nsc/agentic-eval/issues).

Status: contracts, the store, profiles, model access, the Langfuse facade, dataset versions and fact extraction with
review (stories 2 to 8).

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

## Model access

`agentic_eval_pylib.llm` (needs the `strands` extra) calls every model through the LiteLLM proxy by its `model_name`.

```python
from agentic_eval_pylib.llm import GatewaySettings, SystemOneDecisionModel, make_model

settings = GatewaySettings.from_env(
    base_url="http://nsiq-llm-proxy.nsiq-feature2.svc.cluster.local:4000", key_env="LITELLM_KEY",
    limits={"strands-decider-e4b": 1},                      # the E4B answers one request at a time
)
llm = make_model(settings, "claude-haiku-4.5", temperature=0)        # a Strands OpenAIModel; pass it to an Agent
decider = SystemOneDecisionModel(settings, "strands-decider-e4b")    # a Strands DecisionModel
result = await decider.ask(state, {"q": {"question": "Is it grounded?", "choices": "boolean"}})
scale = await decider.ask_scale(state, "How complete is the answer?", ["0", "1", "2", "3", "4"])   # native score
```

- The key comes from the environment variable the profile names (`gateway.key_env`), never from a file. A missing variable
  raises `MissingKey` that names the variable only. A refused key raises `GatewayAuthError`, which names the variable too.
- `ConcurrencyLimiter` holds the per-model limits. Share one limiter between instances to share a limit.
- Retries: two attempts, for throttling (429, 503, 529) and transport errors only. LiteLLM retries on its side as well, and
  the OpenAI client of `make_model` has its own retries off, so the three do not multiply.
- Errors use Strands' own types (`ModelThrottledException`, `ContextWindowOverflowException`, `StructuredOutputException`).
  No message holds the key, the state or an answer.
- `agentic_eval_pylib.testing.FakeLiteLLM` is a standard-library fake of the proxy for tests (key check, scripted failures,
  scripted decider answers, the highest number of requests in flight).
- `scripts/litellm_smoke.py` runs by hand against the real proxy, with synthetic questions.

## Langfuse

`agentic_eval_pylib.langfuse_facade` (needs the `langfuse` extra, pinned to SDK 5.2.x) is a thin layer over the Langfuse
SDK. The host is a setting, so one code path serves the local port-forward and the shared instance.

```python
from agentic_eval_pylib.langfuse_facade import (
    LangfuseSettings, PromptResolver, make_client, shutdown_client, wait_for_ingestion,
)

settings = LangfuseSettings.from_env(host="http://localhost:3000")      # keys from LANGFUSE_PUBLIC_KEY / _SECRET_KEY
client = make_client(settings, tracer_provider=provider)                 # share a provider with Strands or OTLP
prompts = PromptResolver(client, fallbacks={"hr.judge.coverage": PACKAGED_TEXT})
pinned = prompts.pin("hr.judge.coverage")                                # plan time: label -> version (needs Langfuse)
prompt = prompts.resolve("hr.judge.coverage", version=pinned.version)    # run time; falls back to the copy if unreachable
manifest_ref = prompt.ref()                                              # PromptRef(name, version, sha256, source)
text = prompt.render(question=question)
...
got = wait_for_ingestion(client, trace_id=trace_id, expected=12)         # v2 read, polls until the spans arrive
shutdown_client(client, provider)                                        # flush the provider, flush and close the client
```

| Need | Through |
|---|---|
| client, tracer provider, span filter, flush and shutdown | SDK |
| prompts: get, create, label | SDK |
| scores | SDK (`client.create_score`) |
| reading observations (v2), waiting for ingestion | SDK (`iter_observation_pages`) |
| `decision_model` evaluators, System One connections, anything the SDK lacks | REST (`LangfuseRest`) |

- The SDK keeps one client per public key in a process. Build the client once per job.
- A prompt that Langfuse cannot serve is replaced by the packaged copy, and `source` says `fallback` (`version` is `None`).
  `pin` never accepts a copy: the plan step fails when Langfuse is unreachable.
- `LangfuseRest` paths start with `/api/public/`. Errors name the call and the status, never the body or a key.
- `agentic_eval_pylib.testing.fake_langfuse.FakeLangfuse` is a stub of the API with an in-memory span exporter, for tests.
- `scripts/langfuse_smoke.py` runs by hand against a real Langfuse with synthetic text. It leaves one prompt
  (`zz-agentic-eval-smoke`) and one trace (`smoke-case`) behind; delete them in the UI.

## Datasets

`agentic_eval_pylib.dataset` (needs the `excel` extra) turns golden workbooks into immutable, versioned datasets.

```python
from agentic_eval_pylib.dataset import freeze, import_workbook, review_status, diff_versions

import_workbook(store, Path("golden.xlsx"), name="hr-golden", version="2026-11-full", created_by="me")   # a draft
review_status(store, "hr-golden", "2026-11-full")        # which cases still need reviewed facts (story 8 fills them)
freeze(store, "hr-golden", "2026-11-full")               # every case reviewed or excluded; fixes the content hash
import_workbook(store, Path("corrected.xlsx"), name="hr-golden", version="2026-11-20-corrected", created_by="me",
                parent_version="2026-11-full", change_log_sheet="Change Log")   # the log is checked against the diff
```

- The workbook contract is today's: columns `user query`, `persona`, `golden answer` (required), `id`, `expected sources`
  (`;`-separated), `topic`. A case without an id is `row-<n>`. A bad row fails the whole import and the message names the
  row and column, never a cell.
- A frozen version refuses every write; `verify_frozen` recomputes the content hash from what is stored.
- A parent must be frozen. A version is never overwritten.
- `agentic_eval_pylib.testing.synthetic` writes synthetic workbooks (every text says `SYNTHETIC`).
- `AGENTIC_EVAL_REAL_WORKBOOKS=<folder> make test` also checks the real workbooks, by counts only (10, 144 and 144 cases, 24
  change-log rows, 23 changed and 121 unchanged cases). Without the variable that test is skipped.

## Fact extraction and review

`agentic_eval_pylib.extraction` (needs the `excel` extra; `GatewayFactModel` also the `strands` extra) extracts facts, an
answer type and an expected department from each golden answer, and runs the review loop with the HR experts.

```python
from agentic_eval_pylib.extraction import (
    FactExtractor, GatewayFactModel, accept_cases, export_review_sheet, extract_version, import_review_sheet,
    packaged_facts_prompt,
)

text, ref = packaged_facts_prompt()                       # or the managed prompt: resolver.resolve("hr.facts")
extractor = FactExtractor(GatewayFactModel(settings, "claude-sonnet-4.5"), text, ref)
await extract_version(store, "hr-golden", "v1", extractor, concurrency=4)     # only new or changed cases
export_review_sheet(store, "hr-golden", "v1", Path("review.xlsx"), sample=20, seed=7)   # to the experts
import_review_sheet(store, "hr-golden", "v1", Path("reviewed.xlsx"), reviewer="Name")   # all or nothing
accept_cases(store, "hr-golden", "v1", ids, reviewer="Name")   # an explicit decision for cases nobody opened
```

- **Guards** (those of today's `annotate`): facts are deduplicated and numbered `f1`..`fn`; `contact` and `mixed` need an
  expected department; `documented` and `mixed` need a fact. A second attempt tells the model which rule it broke. A case
  that fails twice is listed in `failed` and picked up by the next run; the others are written.
- **Only what changed**: a reviewed entry is never regenerated. An unchanged case (same golden answer) copies its facts, or
  its exclusion, from the parent version. `plan_extraction` shows the decision without calling the model.
- **Review sheet**: one row per live fact. The expert edits, marks `delete`, adds a row (blank `fact id`), or changes the
  answer type and department. On import each fact becomes `accepted`, `edited` or `deleted` (deleted facts stay, so ids are
  stable), and the case is `reviewed` with the reviewer's name and time. The golden answer in the sheet must match the
  dataset: a correction of the answer is a new workbook and a new version. The rows of a case must agree on the answer
  type and department. Error messages name case ids and columns, never cell text.
- `scripts/extraction_smoke.py` runs extraction through the real proxy and prints counts only.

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
