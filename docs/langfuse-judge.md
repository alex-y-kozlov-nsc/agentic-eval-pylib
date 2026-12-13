# The Langfuse judge

`agentic_eval_pylib.langfuse_judge` makes Langfuse a second judge of the same conversations: it builds the evaluators from the
managed prompts, creates them in a project, and compares what they score with our verdicts. Design:
`nsc-kb-docs/nsiq/hr-eval/judging.md`, section 8, and `observability.md`, sections 4 and 11.

**Status (2026-12-01):** working. The two connections exist, the five evaluators are created, and a rule scores live traces for both LLM and decision-model evaluators (10 seconds). Rules did not run at first because the Langfuse worker lacked the `LANGFUSE_S3_*_SSE` variables (`nsc-kb-docs/nsiq/hr-eval/langfuse-support-case.md`).

<!-- toc -->

## Contents

- [1. What it does](#1-what-it-does)
- [2. The evaluators](#2-the-evaluators)
- [3. The judging view](#3-the-judging-view)
- [4. Commands](#4-commands)
- [5. The comparison](#5-the-comparison)
- [6. What Langfuse 4.90.0 does](#6-what-langfuse-4900-does)
- [7. Still to do, by someone with the keys](#7-still-to-do-by-someone-with-the-keys)

<!-- /toc -->

## 1. What it does

1. `agentic-eval langfuse-judge setup` builds one evaluator per judgement from the managed prompt (`hr.judge.<name>`) and creates
   or updates it in the project. Its description names the managed prompt, version and hash.
2. A rule tells Langfuse which observations to score. Make it in the UI today (the evaluators show Inactive until a rule is attached); `rule_body` builds the API
   request, which has not been tried again since the worker was fixed. A rule selects: the experiment items of a dataset (golden set), or root
   observations (monitoring, story 22). Rules are created disabled.
3. The evaluators write scores `hr.<judgement>.langfuse` on the traces. `LangfuseSink.export_scores` copies them to S3
   (`langfuse-scores.json`), and `compare_judges` sets them against our case results.

Which judge a run uses is `judging.judge` (`ours`, `langfuse`, `both`) and per judgement `judging.overrides`; the preflight still
refuses `langfuse` and `both` in a profile for a Judge Job: the Langfuse judge runs inside Langfuse, not in our job, so a run
that uses it is a set of traces, a rule and an export, not a Job.

## 2. The evaluators

| Judgement | Score | Type | Variables | Decision-model version |
|---|---|---|---|---|
| `correctness` | `hr.correctness.langfuse` | number 1 to 5 | input, output, expected output | |
| `contradiction` | `hr.contradiction.langfuse` | yes/no | output, expected output | yes (one boolean question) |
| `fact_coverage` | `hr.fact_coverage.langfuse` | number 0 to 1 | output, expected output | |
| `contact_routing` | `hr.contact_routing.langfuse` | yes/no | input, output, expected output | |

An LLM evaluator has the managed prompt as the system message, then the question and the variables as the user message, and one
structured output with the reasoning. `expected_output` is the dataset item's: the golden answer and its facts. A decision-model
evaluator has the same variables and one question with an id and a score name. Enable one evaluator per judgement: both write the
same score name. The managed prompts were written for tool calls (`submit_coverage` and so on), and an evaluator answers with a
score and a reason, so the two judges do not read the prompt in exactly the same way; that is what the comparison measures.

Not covered by an evaluator: `fact_support` and `faithfulness` (they need the chunks and a list of claims per case), and
`contact_sensibility`.

## 3. The judging view

An observation-level evaluator sees one observation. So the root observation of the conversation trace (`execute_case`, written
when content may be sent) carries what the judge reads: input (the question), output (the final answer), and metadata `outcome`,
`app_version` and `context` (the texts of the chunks the answer was written from, as JSON). The golden answer and facts are not
on the trace: they come from the dataset item (`expected_output`) in an experiment, which is why golden-set judging uses a dataset
run and a rule on experiment items.

## 4. Commands

```bash
set -a; . ~/.hr-eval-test.env; set +a
agentic-eval langfuse-judge setup                       # a dry run: what would be created or updated
agentic-eval langfuse-judge setup --apply [--provider P --model M] [--decision --decider strands-decider-e4b]
agentic-eval langfuse-judge check                       # current / stale / missing, against the production prompts
```

`setup` is idempotent: an evaluator with the same description is left alone, one with another description is updated (so after a
prompt edit it moves to the new text), a missing one is created. `check` exits 1 when anything is stale or missing.
Without `--provider` and `--model` the evaluators use the project's default evaluation model.

## 5. The comparison

`compare_judges(store, judge_run_id)` pairs each exported Langfuse score with our metric for the same case and says, per
judgement: the pairs, the agreement (yes/no: equal; number: within half a level), Cohen's kappa for yes/no, the mean and the
largest difference (Langfuse minus ours), and the ids of the cases that disagree. The notebook `agentic-eval/notebooks/05_compare_judges.ipynb`
runs it on synthetic conversations with a stand-in for the Langfuse scores.

## 6. What Langfuse 4.90.0 does

Checked 2026-12-01 against the shared instance with `zz-` objects that were deleted afterwards:

| Question | Answer |
|---|---|
| Create an LLM evaluator without a connection | works (201). It is `paused` with `DEFAULT_EVAL_MODEL_MISSING` until the project has a default evaluation model |
| Body of an LLM evaluator | `name`, `description`, `type: llm_as_judge`, `prompt` (a list of `role` and `content`), `variableMapping` (a `variable` and a `source`, with a `jsonPath` for metadata), `outputDefinition` (`dataType`, `minValue`, `maxValue`, `scoreReasoningInstructions`), optional `modelConfig` |
| Body of a decision-model evaluator | `type: decision_model`, `modelConfig` (`provider`, `model`), a non-empty `variableMapping`, and `questions`, each with `type` (`boolean`, `choice` or `score`), `id`, `scoreName` and `instructions`. The body passes validation; the server then answers 412: no connection for the provider in the project |
| Which connections are accepted for decision models | the message names "an OpenAI connection with `gpt-6-luna`, a Google AI Studio connection with `gemini-decision-1`, or a TypeSafe connection". Whether a System One connection is the "TypeSafe" one is **[verify]** once the project owner adds it |
| What `provider` of a `modelConfig` is | **the name of the connection**, not the adapter: `litellm-llm` and `litellm-decider` resolve; `openai`, `systemone` and `typesafe` give 412 "API key for provider ... not found". Connections made at organisation level are used by the project, although `GET /api/public/llm-connections` lists none of them (0 on 2026-12-01 with both present) |
| Decision models on the OpenAI connection | refused: `Model "strands-decider-e4b" is not supported for decision models. Use gpt-6-luna.` A decider needs the System One connection (`litellm-decider`), where the same body creates an active evaluator |
| Testing an evaluator in the UI | **works for both kinds (2026-12-01, tried by the project owner on sample observations).** The LLM evaluator `hr.contact_routing.langfuse` answered through `litellm-llm` in 2.9 s with a boolean and a reason. The decision-model evaluator answered through `litellm-decider` in 127 ms: score `hr.contradiction.langfuse` = 0.8123 (`P(true)`), comment `P(true)=0.81`, model `strands-decider-E4B-gemma4-v2-2611`, question type `predicate` sent to the server. So the connections, the TypeSafe adapter and the System One route are confirmed |
| What an evaluator reads | the variables come from the observation chosen. `execute_case` has `input` and `output`; `judge_case` has neither, and a live observation has no `expected_output` (it exists only on experiment items). With empty inputs the decider still answered 0.81, so an evaluator must never run on an observation without content. The rule for live traces therefore filters on the name `execute_case` (`rule_body` does) |
| Where an evaluator finds the golden answer | **in the observation's metadata** (found 2026-12-01). Langfuse 4.90.0 kept the `langfuse.experiment.*` attributes of an OTLP span as plain metadata (`attributes.langfuse.experiment.item.expected_output`), not as experiment fields, so a rule on experiment items is not needed and `{{expected_output}}` does not come from the "Expected output" source. The root observation (`execute_case`) therefore also carries the metadata keys `expected_output` (JSON `{golden_answer, facts}`), `golden_answer` (text) and `facts` (JSON list), written only when the Judge sends traces with the Langfuse sink (or `trace_conversation(..., experiment=...)`). Map `expected_output` to **Metadata** with the JSONPath `$.expected_output`, `$.golden_answer` or `$.facts` |
| Experiment items | the root observation of a conversation trace carries `langfuse.experiment.*` attributes (`tracing.ExperimentItem`: experiment id and name, the dataset's Langfuse id, the item id, the expected output) so that a rule on experiment items (`isExperimentItemRootSpan` and `datasetId`) can give an evaluator `{{expected_output}}`. Whether Langfuse then runs it is **[verify]** (next row) |
| A rule scoring a live trace | **works (2026-12-01 08:25).** A rule on `execute_case` gave an LLM evaluator, two decision-model evaluators and a control evaluator their scores in 10 seconds. The first four tries failed because the worker could not write to S3 (missing `LANGFUSE_S3_*_SSE` variables); see `langfuse-support-case.md`. `scripts/langfuse_judge_smoke.py` repeats the test and cleans up |
| Update an evaluator | `PATCH /api/public/v2/evaluators/<id>` with the full body; a change of the description only keeps version 1 |
| Delete an evaluator | `DELETE /api/public/v2/evaluators/<id>` works |
| Create a rule | `POST /api/public/v2/evaluation-rules` with `enabled: false` and evaluator ids works |

## 7. Still to do, by someone with the keys

- Add the two connections under Settings, LLM Connections, with exactly the values of the table in
  `nsc-kb-docs/nsiq/hr-eval/judging.md`, section 10 ("Langfuse configuration": connections, evaluators, rules): `litellm-llm` (adapter OpenAI, base URL
  `http://nsiq-llm-proxy.nsiq-feature2.svc.cluster.local:4000/v1`, custom models `claude-sonnet-4.5`, `claude-haiku-4.5`, ...) and
  `litellm-decider` (adapter TypeSafe (System One), Custom upstream, the same base URL, custom models `strands-decider-e4b`, ...),
  both with one dedicated LiteLLM key; a decision-model evaluator against `strands-decider-e4b` needs the second one
  and can only be tested from 05:00 to 20:00 New York time.
- Run `agentic-eval langfuse-judge setup --apply --provider <the connection's provider> --model <its model>`, enable a rule on a
  dataset's experiment items, and let Langfuse's save-time structured-output test run on one evaluator.
- Score a test dataset run (the sink's dataset mirror and dataset runs are the experiment items), run `export_scores`, then
  `compare_judges` or the notebook on those scores.
