# Gates, preflight and the Judge protocol

How a judging run is checked before it starts, how its result is decided, and what it publishes. The code is
`agentic_eval_pylib.metrics.gates`, `agentic_eval_pylib.judge.preflight` and `agentic_eval_pylib.judge.protocol`. The Judge
app (`agentic-eval-judge`) only builds the parts and maps the result to an exit code. Design:
`nsc-kb-docs/nsiq/hr-eval/execution-protocol.md`, sections 3, 5, 7 and 8.

<!-- toc -->

## Contents

- [1. The protocol](#1-the-protocol)
- [2. Gates](#2-gates)
- [3. Preflight](#3-preflight)
- [4. Stop rules, resume and the slots](#4-stop-rules-resume-and-the-slots)
- [5. What a run publishes](#5-what-a-run-publishes)
- [6. Exit codes](#6-exit-codes)
- [7. What is not built yet](#7-what-is-not-built-yet)

<!-- /toc -->

## 1. The protocol

`judge_runs(...)` is the whole Judge job as a function:

1. **Slots.** Take a slot for every model the profile limits to one request at a time (`gateway.limits`), all or none.
2. **Preflight.** Every check of section 3. A refusal is written as a manifest (`stopped`, gate `unusable`) and no judge call
   is made.
3. **Judge.** The trajectories of every run, in batches (`batch_size`, default 20), through `run_judging`. A case that has a
   stored result is skipped.
4. **Aggregate.** The rows are read back from the store, never taken from memory, so a resumed run gives the numbers of an
   uninterrupted one. Several runs are pooled into one set of rows.
5. **Gate.** `evaluate_gates` on the overall slice, with the paired comparison against the baseline when there is one.
6. **Publish.** `summary.json`, the manifest and the job status.

## 2. Gates

A gate of the profile is `min`, `max` or `max_drop` on a metric of the overall slice (`hr_pass.rate`, `correctness.mean`,
`contradiction.rate`, ...: the names `aggregate` produces, listed in `GATE_METRICS`; `stop.<reason>` is also accepted).
`use` names the number that must hold: `point`, `ci_lower_95` or `ci_upper_95`. Every check has one of three outcomes:

| Outcome | `passed` | Meaning |
|---|---|---|
| held | `true` | the number named by `use` is on the right side of the threshold (at the threshold counts as held) |
| violated with confidence | `false` | even the most favourable end of the interval is on the wrong side |
| undecided | `null` | the named number is on the wrong side, but the interval still holds values on the right side; or there is no baseline, no interval, no cases, or no such metric. `note` says which |

A gate on the point value has no interval to wait for: it is held or violated. The result is `fail` if any check is violated,
else `inconclusive` if any is undecided, else `pass`; no gates is `pass`. `unusable` is set by the protocol (section 4), not by
a gate.

Example, `min: 0.85, use: ci_lower_95` with 3 of 3 cases passed: Wilson 95 % is 0.44 to 1.0. The lower bound is below 0.85, the
top is not, so the result is `inconclusive`: three cases cannot show that the rate is at least 0.85. With 100 of 100 it is
0.96 to 1.0 and the gate holds.

**Against a baseline.** `max_drop: 0.03, against: baseline, paired: true` reads the paired difference per case between the
baseline judging run and this one (`compare_runs`). The drop is the negative of the difference. The check is held when even
the upper end of the drop's bootstrap interval is within 0.03, violated when even the lower end is above it, and undecided
otherwise. With `paired: false` the two aggregate points are compared. A paired gate without a baseline is undecided with the
note `no baseline was given`. A baseline must have been judged with the same `judge_hash`, or the run is refused.

## 3. Preflight

All checks run before the first judge call and every problem is listed in the manifest as `refused: <sentence>`. A problem
names ids, counts, variables and rules, never content.

| Check | Refuses the run when |
|---|---|
| profile | `check_profile` finds an issue; a gate names an unknown metric; there are no judgements; a pass condition needs a judgement the profile lacks; a judgement uses two LLM models; the judge, the source or an override is not `ours`/`s3` |
| decision tier | a judgement has a `decision` step (the decision tier and its calibration records are not built yet) |
| dataset | the version is not in the store; not frozen (except `smoke`); its content hash differs from the recorded one |
| runs | a run is missing, not `finished`, listed twice, collected from another dataset version or hash, or has no trajectories |
| baseline | it is missing, did not finish usably, or has another `judge_hash` |
| budget | an upper bound of the judge calls (no cache hits, every judge on every answered case) exceeds `budgets.llm_calls` |
| gateway | the proxy does not answer, refuses the key, or does not list a model of the profile |
| canary | one structured-output call to the judge model fails |

The store checks run first, so a bad request is refused without a network call.

## 4. Stop rules, resume and the slots

- Between two batches the run checks the budget (`budgets.llm_calls`, counted from the model's usage meter, canary
  included), the wall time (`budgets.wall_minutes`) and the slots. Any of them stops the run: state `stopped`, `stop_reason`
  `budget_llm_calls`, `wall_time` or `slot_lost`, gate `unusable`. A stop can overshoot the budget by one batch.
- A run with a share of cases that could not be judged above `budgets.judging_error_limit` (default 0.05) ends `finished` with
  `stop_reason: judging_error_rate` and gate `unusable`. A case counts as an error when a judgement could not be evaluated
  or the case was not judged (a stale trajectory, a judge that did not finish). It is never scored as a failure.
- SIGTERM or cancellation writes the manifest as `stopped` (`interrupted`) and re-raises.
- **Resume.** Running the same judge run id again judges only the cases without a result. The verdict cache, stored write-once
  under `verdicts/`, means a second judge run of the same inputs makes no judge call: a rejudge of an unchanged run costs
  the canary. The cache key holds the model name and the prompt hash, so another model gives new verdicts. A judge run id
  with another `judge_hash` or other run ids is refused.
- **Slots.** One slot per scarce model, `hr-eval:slot:model-<name>` on Redis or `locks/model-<name>.json` in the store,
  leased for 90 seconds and renewed. A slot that is taken is `SlotTaken` before anything starts (exit 2).

## 5. What a run publishes

| Key under `judgements/<judge run id>/` | Content |
|---|---|
| `cases/<run id>/<case id>.json` | the `CaseResult`: verdicts, metrics, pass conditions (write-once) |
| `summary.json` | `JudgeSummary`: counts, the judging-error rate, the aggregates per slice with intervals, the comparison with the baseline, the gate with every check |
| `manifest.json` | `JudgeManifest`: state, stop reason, hashes, prompts, model usage, counts, the gate |

Also `jobs/<job id>/status.json`. None holds case text. Rendering reports and diffs is story 15; the sinks other than S3 are
stories 18 and 19, and a profile that asks for them gets a manifest warning for now.

## 6. Exit codes

The numbers are `GATE_EXIT_CODES` plus two of the app. They are set by `agentic-eval-judge` (`main.py`):

| Code | Result |
|---|---|
| 0 | `pass` |
| 1 | `fail`: a gate is violated with confidence |
| 2 | `unusable`: refused, stopped, or too many judging errors; also a bad configuration, a missing secret, a slot taken |
| 3 | `inconclusive`: an interval contains a threshold |
| 70 | an unexpected error (not 1, so that a crash is not read as a failed gate) |
| 143 | SIGTERM |

## 7. What is not built yet

- The decision tier and calibration (stories 16 and 17): the profile must say `decision: null`.
- More than one LLM model per judging run, prompts from Langfuse (story 20), the Langfuse judge, source and sink
  (stories 18, 19 and 21).
- Gates on slices other than `overall`, and on a cost or a latency budget per run beyond `llm_calls`.
