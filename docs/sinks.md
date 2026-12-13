# The Langfuse sink: scores, dataset mirror, dataset runs

`agentic_eval_pylib.langfuse_sink` writes the verdicts of a judging run to Langfuse as scores on the traces they judge, mirrors the
dataset version as a Langfuse dataset, and links the conversation traces to it as a dataset run. S3 stays the complete record; the
sink is a view. Design: `nsc-kb-docs/nsiq/hr-eval/observability.md`, sections 4 and 11. It uses the REST API only
(`langfuse_facade.rest.LangfuseRest`), so it needs no SDK client.

<!-- toc -->

## Contents

- [1. Switches](#1-switches)
- [2. Scores](#2-scores)
- [3. The dataset mirror](#3-the-dataset-mirror)
- [4. Dataset runs](#4-dataset-runs)
- [5. Langfuse down](#5-langfuse-down)
- [6. What Langfuse 4.90.0 does](#6-what-langfuse-4900-does)
- [7. Use](#7-use)

<!-- /toc -->

## 1. Switches

| Profile key | Value | Effect |
|---|---|---|
| `judging.sinks` | `[s3]` (default) | nothing is sent to Langfuse by the sink; the run works with Langfuse down |
| `judging.sinks` | `[s3, langfuse]` | after the traces, the sink writes scores, the mirror and the dataset runs; needs `observability.langfuse.enabled` (the scores go on the traces, so the traces must be sent) |
| `judging.judge` | `ours` | the only implementation until the Langfuse judge (story 21) |
| `judging.source` | `s3` | `langfuse` (judging trajectories read from Langfuse) is refused by the preflight: it comes with the monitor run (story 22) |

## 2. Scores

`case_scores(result)` gives one score per judgement that has a value, plus `hr.pass.<implementation>`:

| Name | Type | From |
|---|---|---|
| `hr.correctness.ours` | numeric | the correctness level |
| `hr.contradiction.ours` | boolean | the answer contradicts the golden answer |
| `hr.fact_coverage.ours` | numeric | the share of live facts stated |
| `hr.faithfulness.ours` | numeric | the share of supported claims |
| `hr.contact_routing.ours` | boolean | the department is correct |
| `hr.contact_sensibility.ours` | numeric | how sensible the routing is |
| `hr.pass.ours` | boolean | the pass verdict; the comment names the failed conditions |

The name rule is `hr.<judgement>.<ours|langfuse>`; `score_name` refuses anything else, so a typo cannot start a new series. A
case with no value for a judgement (not applicable, or could not be evaluated) has no score for it, never a 0.

Metadata of a score: `judge_run_id`, `run_id`, `case_id`, `implementation`, `tiers` (verdicts per tier), `models`, `band` (the
probability band of the decision step), `rubric`, `escalated` (a step passed the question on), `verdicts`. For `hr.pass` the
named conditions. The comment is the reason of the whole-answer verdict, cut to 500 characters, and only when text may be sent
(`include_text`).

The score id is a hash of judging run, conversation run, case and name. Writing a score again overwrites it. The scores go on the
**conversation** trace, the one that people open to read the case; the judge trace is next to it in the same session.

## 3. The dataset mirror

`mirror_dataset(rest, store, name, version)` creates the dataset `<name>/<version>` (for example `hr-golden/v3`; Langfuse shows
the slash as a folder) and one item per case.

- Item id: `<dataset name>.<version>.<case id>` (`item_id`). Langfuse item ids are unique in the **whole project**, not in one dataset: with the case id alone, the same case of another dataset or version answers HTTP 409 (found 2026-12-01). Mirroring again overwrites the same items; nothing is added. A changed case changes its item.
- Input: `persona`, `prior_turns`, `query`. Expected output: `golden_answer` and the live facts (a fact a reviewer deleted is not
 there). Metadata: `case_id`, `answer_type`, `topic`, `expected_department`, `dataset_version`. The dataset's own metadata has the
 version status and its content hash.

**Experiment attributes.** With `sinks: [s3, langfuse]` the Judge mirrors the dataset *before* the traces are sent, and the root observation of each conversation trace (`execute_case`) carries `langfuse.experiment.id` (the run id), `.name`, `.dataset.id` (the dataset's Langfuse id), `.item.id` (the item's id), `.item.expected_output` (`{"golden_answer": ..., "facts": [{id, text}]}`) and `.item.root_observation_id`. That makes the root an experiment item, so that a rule on experiment items can give an evaluator `{{expected_output}}` (`$.golden_answer` or `$.facts` with a JSONPath). The judge trace never carries them. Without the sink, or when Langfuse cannot be reached, the traces are plain.

## 4. Dataset runs

`link_runs` makes one dataset run per conversation run, named by the run id. Each case is a run item that points at the case's
conversation trace. The run carries run-level scores, on the run and not on a trace:

`hr.pass_rate.ours`, `hr.correctness_mean.ours`, `hr.fact_coverage_mean.ours`, `hr.faithfulness_mean.ours`, each with `_low` and
`_high` for the 95 % interval (`hr.pass_rate_low.ours`, ...). The numbers are the `overall` slice of that run, from the stored
case results.

## 5. Langfuse down

`LangfuseSink.publish` never raises. The first error stops the sink (an unreachable server would make every further call wait for
its timeout) and becomes a warning of the manifest: `langfuse sink: stopped after an error (<type>: <message>); S3 has everything`.
The counts `langfuse_scores`, `langfuse_dataset_items`, `langfuse_run_items`, `langfuse_run_scores` say what was written. The gate
and the exit code do not depend on the sink. The messages of `LangfuseError` name the method, the path and the status, never a
response body.

The judge app builds the sink from the profile and the environment (`runner.sink_for`): the keys come from `LANGFUSE_PUBLIC_KEY`
and `LANGFUSE_SECRET_KEY`, the host from `LANGFUSE_HOST`. Missing keys refuse the run before any call.

## 6. What Langfuse 4.90.0 does

Checked 2026-12-01 against the shared instance with synthetic data (`scripts/sink_smoke.py`):

| Question | Answer |
|---|---|
| Read scores | `GET /api/public/v3/scores` only (`fields=details,subject`, cursor paging). **v1 and v2 answer 404**, although the story text says v2. `traceId`, `name`, `experimentId` filter. `experimentId` is the dataset run id |
| Write a score twice with the same id | one score, the second values win |
| Create a dataset | `POST /api/public/v2/datasets` is an upsert by name |
| Create an item with an existing id | overwrites it (`updatedAt` moves) |
| Create a dataset run item | `POST /api/public/dataset-run-items` works (the SDK 5.2.0 has no call for it). The answer has `datasetRunId` |
| Score on a dataset run | `datasetRunId` in the score body; read back with subject kind `experiment` |
| Read a dataset run or its items | **no endpoint**: `GET .../runs/<name>`, `.../runs`, `/dataset-run-items` and `/experiments` give 404 or nothing. The link is checked in the UI |
| Delete | see `agentic-eval/docs/runbook-langfuse-cleanup.md` |

## 7. Use

```python
from agentic_eval_pylib.langfuse_facade import LangfuseSettings
from agentic_eval_pylib.langfuse_facade.rest import LangfuseRest
from agentic_eval_pylib.langfuse_sink import LangfuseSink

sink = LangfuseSink(LangfuseRest(LangfuseSettings.from_env(environment="hr-eval")), environment="hr-eval")
await judge_runs(..., tracing=tracing, sink=sink)      # in a job: both come from the profile
sink.publish(store, manifest)                          # again, later: the same scores, no additions
sink.export_scores(store, judge_run_id)                # the Langfuse judge's scores to langfuse-scores.json in S3
```

`export_scores` copies the scores named `hr.*.langfuse` on the traces of the run into `judgements/<id>/langfuse-scores.json`
(`ScoreExport`). Nothing writes such scores until the Langfuse judge exists (story 21); the copy is tested with scores posted by
hand.
