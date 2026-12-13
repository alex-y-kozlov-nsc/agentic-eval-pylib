# Using the modules of agentic-eval-pylib

Examples and rules for each module. The overview, the install and the development commands are in the
[README](../README.md).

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

## Collecting a conversation

`agentic_eval_pylib.collect` (needs `httpx` and the `strands` extra) holds the conversation of one case with the RAG app and
returns a `Trajectory`.

```python
from agentic_eval_pylib.collect import HttpTarget, ReplySchema, TieredUser, packaged_answerer_prompt, run_case

text, ref = packaged_answerer_prompt()                    # or the managed prompt: resolver.resolve("hr.answerer")
user = TieredUser(
    llm=GatewayStructuredModel(settings, "claude-haiku-4.5", ReplySchema),
    system_prompt=text,
    decider=SystemOneDecisionModel(settings, "strands-decider-e4b"), band=(0.3, 0.7),
)
target = HttpTarget("http://localhost:8000/chat/completions", token)          # the token comes from the environment
trajectory = await run_case(case, run_id="run-1", target=target, user=user, max_clarifications=3)
```

- **The app client** sends the body and headers of the design (`use_case`, `persona`, the whole history, `X-NSIQ-Eval-Trace`),
  reads the SSE stream to its end, and retries a failed turn once. A 401 is `AuthError`; a stream without a trace frame is
  `NoTraceError`. Messages name the status and never the body or the token.
- **The simulated user** is a cascade. If the app offered options, the decider picks one (or "none of these fit"); the reply
  is the option text, so no golden-answer wording reaches the app. Its answer is final when its top probability is above the
  band's upper edge. Otherwise, and when there are no options or the decider is unavailable, an LLM chooses a kind (option,
  value, all, not sure) and code renders the reply. A value has at most 12 words and may not share a run of words with the
  golden answer (the leak guard); a second attempt names the broken rule.
- **Stop reasons**: the app's outcome (`answer`, `route_to_contact`, `guardrail`, `error`), `clarification_cap`, and the three
  that a resumed run collects again (`no_trace`, `target_error`, `answerer_error`). Only `AuthError` and a refused gateway key
  escape `run_case`.
- `warnings` record a later turn whose `state_source` is not `store`, and a streamed text that differs from the stored one.
- `scripts/collect_smoke.py` collects from the live app (needs a user token) and prints counts only.

## Running many cases

`agentic_eval_pylib.collect.collect_run` is the Test User's run phase. `agentic_eval_pylib.state` holds the run slot.

```python
from agentic_eval_pylib.collect import Selection, collect_run
from agentic_eval_pylib.state import RedisSlot

manifest = await collect_run(
    store=store, profile=profile, run_id="run-2026-12-01", run_type="full", target=target, user=user,
    started_by="me", code_version="abc1234", prompts=[answerer_ref],
    selection=Selection(limit=20),            # or case_ids=(...), or sample=20 with seed=7
    slot=RedisSlot(redis_client), job_id="collect-7",
)
```

- **Resume.** A trajectory is written once. A case that ended before the app reached an outcome (`no_trace`,
  `target_error`, `answerer_error`) is not stored and is collected again by the next call with the same run id. A resumed
  run must have the same `collect_hash` and dataset, or it is refused.
- **Stop rules.** A 401 from the app or a refused gateway key stops the run (`auth`). The first case is collected alone,
  and a stream without a trace stops the run (`no_trace_on_first_case`). The circuit breaker stops it when more than
  `budgets.breaker_failure_share` of the last `budgets.breaker_window` cases failed to collect. `budgets.wall_minutes`,
  `decision_calls` and `llm_calls` stop it too. A stopped run is `stopped`, never `finished`.
- **The slot.** The pod takes the slot first and renews its lease; if another run holds it, `SlotTaken` is raised before any
  conversation and no manifest is written. `RedisSlot` is the real one (Redis or Valkey). `MarkerSlot` is the fallback with a
  marker object in the store; it is not atomic when it takes over an expired marker, so it suits one operator at a time.
  `RedisSlot` is also tested against a real Valkey 8.1.12 in k3s (`tests/test_slot_valkey.py`, six tests including four processes
  racing for the lease); set `AGENTIC_EVAL_TEST_REDIS_URL` to run them, else they are skipped.
- **The manifest** (`runs/<run id>/manifest.json`) holds the run type and id, job id, operator, times, suite, profile name and
  both hashes, dataset version and content hash, code version, target URL and environment, the app versions seen in traces,
  the prompts used, per-model calls and tokens (summed over invocations), counts, the stop reason and warnings.
- **The status** (`jobs/<job id>/status.json`) has the state, the phase and `ran 12/144 cases`, never a token or content.
- One repeat per case only; `collect.repeats` other than 1 is refused for now.
