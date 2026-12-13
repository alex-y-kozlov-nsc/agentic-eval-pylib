# Metrics, the pass policy and the statistics

What `agentic_eval_pylib.metrics` computes from a trajectory, the reference facts and the verdicts of the judges, and how it
aggregates. Nothing here calls a model. The numbers equal those of the old `metrics.py` on recorded synthetic scenarios
(`tests/test_metrics_parity.py`); the deliberate differences are in section 6.

<!-- toc -->

## Contents

- [1. What goes in](#1-what-goes-in)
- [2. Per-case metrics](#2-per-case-metrics)
- [3. The pass policy](#3-the-pass-policy)
- [4. Aggregation](#4-aggregation)
- [5. Comparing two runs](#5-comparing-two-runs)
- [6. Differences from the old tool](#6-differences-from-the-old-tool)
- [7. The recorded fixtures](#7-the-recorded-fixtures)

<!-- /toc -->

## 1. What goes in

`judge_case(judge_run_id=..., trajectory=..., case=..., facts=..., verdicts=..., policy=...)` returns a `CaseRow`: the
`CaseResult` (metrics, named conditions, `passed`, the judgements that could not be evaluated) and what the aggregation needs
(persona, answer type, topic, single or multi turn, stop reason, turn latencies).

The judges give verdicts in these conventions:

| Judgement | `subject` | `value` | other field |
|---|---|---|---|
| `fact_coverage` | a fact id | the answer states the fact (bool) | |
| `fact_support` | a fact id | the chunk supports the fact (bool) | `source`: the chunk key |
| `faithfulness` | a claim id | the claim is supported (bool) | `source`: the file of the supporting chunk |
| `contradiction` | none | the answer contradicts the golden answer (bool) | |
| `correctness` | none | the level, 1 to 5 | |
| `contact_routing` | none | the department is correct (bool) | |
| `contact_sensibility` | none | how sensible the routing is (a number) | |

A verdict with `status` `not_applicable` is skipped. One with `could_not_evaluate` leaves its metric empty and is listed in
`could_not_evaluate`; it is never a 0. Facts a reviewer deleted are not counted. A fact needs a `fact_coverage` verdict, or the
coverage of the case is empty and listed.

## 2. Per-case metrics

`None` means "does not apply to this case" (or could not be computed); it is left out of every `n`. The names are the keys of
`CaseResult.metrics`.

| Metric | Definition | Applies when |
|---|---|---|
| `correctness` | the level of the correctness verdict | a correctness verdict exists |
| `contradiction` | 1 if the answer contradicts the golden answer, else 0 | a contradiction verdict exists |
| `fact_coverage` | golden facts the answer states, over live facts | every live fact has a coverage verdict |
| `faithfulness` | supported claims over claims | the answer has claims |
| `reference_support` | references of the answer whose file backs a supported claim, over references | the answer has references and claims |
| `contact.department_correct` | 1 if the routing is to the expected department | contact and mixed cases |
| `contact.sensibility` | the sensibility number | the verdict exists |
| `retrieval.fact_recall_at_K` | live facts supported by a chunk in the top K of the final store, over live facts | the final turn has live facts and support was judged (or nothing was retrieved: all zero) |
| `retrieval.precision_at_K` | top-K chunks that support some fact, over `min(K, chunks)` | as above |
| `retrieval.hit_at_K` | 1 if any top-K chunk supports a fact | as above |
| `retrieval.ndcg_at_K` | DCG over ideal DCG, the gain of a chunk being the number of facts it supports | as above |
| `retrieval.source_recall_at_K` | expected source files found among the top-K chunks | the case has expected sources |
| `retrieval.mrr` | 1 over the rank of the first supporting chunk, else 0 | as above |
| `retrieval.store_fact_recall` | live facts supported by any retrieved chunk, over live facts | as above |
| `retrieval.useless_query_rate` | queries none of whose hits support a fact, over queries | the turn has queries |
| `retrieval.chunks`, `retrieval.context` | the number of chunks, and `finalize_context_count` | as above; the context is empty when finalize did not run |
| `attribution.covered`, `.retrieval`, `.selection`, `.generation`, `.unanswered`, `.facts` | the facts of the case by where each was lost, and their number | as above, with coverage judged or the case unanswered |
| `conversation.clarifications`, `.replied`, `.unnecessary`, `.off_target` | clarification turns; those the simulated user answered; replies of kind `all` or `not_sure`; value replies to a question that had options | always |
| `cost.latency_ms`, `cost.input_tokens`, `cost.output_tokens` | the sum over the turns of the latency measured by the Test User, and of the app's LLM tokens | always |

`K` is 5, 10, 20 and `ctx`, the number of chunks the answer prompt read. A fact's attribution is `covered` when the answer states
it; else `unanswered` when the turn gave no answer; else `retrieval` (no retrieved chunk supports it), `selection` (retrieved,
but not in the context), or `generation` (in the context, but not stated).

## 3. The pass policy

The profile names, per answer type, the conditions a case must meet (`pass_policy`) and the thresholds they use
(`thresholds`). `PassPolicy.from_profile(profile)` reads both.

| Condition | Met when |
|---|---|
| `correctness` | the level is at least `thresholds.correctness_pass_level` (default 4) |
| `no_contradiction` | the answer does not contradict the golden answer |
| `coverage` | `fact_coverage` is at least `thresholds.coverage` (default 0.8) |
| `department_correct` | the routing is to the expected department |
| `retrieval` | `retrieval.fact_recall_at_ctx` is at least `thresholds.retrieval_fact_recall_at_ctx` (needed if named) |
| `faithfulness` | `faithfulness` is at least `thresholds.faithfulness_supported_share` (needed if named) |

Each required condition is **met, failed, skipped or blocked**:

- A case the app did not answer (the outcome is not an answer or a route to a contact, or the text is empty) fails every
  condition and `passed` is `False`.
- **Skipped (NOT_APPLICABLE).** There is nothing to measure: no golden facts for `coverage` or `retrieval`, no context for
  `retrieval`, or the judge returned `not_applicable`. The condition is left out of the decision.
- **Blocked.** The judgement failed (`could_not_evaluate`) or never ran. The case gets `passed = None`: it is not judged, not
  failed, and it is counted in the judging-error rate.
- With nothing applicable the verdict is also `None`.

## 4. Aggregation

`aggregate(rows, slices)` gives, for each slice, `SliceStats(cases, judged, could_not_evaluate, stats)`; every stat has `value`,
`n`, a 95 % interval where there is one, and `small` (fewer than 30 cases). The slices come from the profile: `overall`,
`single_turn`, `multi_turn`, and one slice per value of `persona`, `answer_type` and `topic` (a case without a topic is in no
topic slice).

| Stat name | What | Interval |
|---|---|---|
| `hr_pass.rate` | cases that pass, over cases that were judged | Wilson |
| `<metric>.rate` for `contradiction`, `contact.department_correct`, `retrieval.hit_at_K` | yes/no metrics | Wilson |
| `<metric>.mean` for the scores, `retrieval.*`, tokens, `conversation.clarifications` | the mean over cases where it applies | bootstrap over cases (1000 resamples, seed 7) |
| `conversation.clarification_rate` | cases with a clarification | Wilson |
| `conversation.unnecessary_rate`, `.off_target_rate` | pooled over replies | Wilson, `n` = replies |
| `attribution.<x>_share`, `attribution.<x>_count` | pooled over facts | Wilson for the share |
| `stop.<reason>` | the share of cases that ended with that stop reason | Wilson |
| `cost.latency_p50_ms`, `_p95_ms`, `cost.turn_latency_p50_ms`, `_p95_ms` | percentiles over cases, and over turns | none |

Verdicts whose judgement starts with `audit.` are the drift audit's check of a decision verdict (`calibration.md`): they are stored
with the case but no metric, no condition and no failure list reads them.

A report shows every number with its `n` and interval. `judging_error_rate(rows)` is the share of cases with a judgement that
could not be evaluated; a profile limit on it makes a run `unusable`, not `failed` (story 14).

## 5. Comparing two runs

`compare_runs(first, second)` pairs the cases by id and keeps those judged in both runs. It gives the pass counts of the pairs
(both pass, both fail, only first, only second), the **exact McNemar** p-value of the discordant pairs, the mean paired change of
the pass rate, and for each metric the mean of `second - first` over the pairs where both have it, each with a paired bootstrap
interval. A change whose interval holds 0, with a McNemar p-value of 0.05 or more, is "no measurable change"
(`Comparison.no_measurable_change`). Whether the runs may be compared at all (equal `judge_hash`) is the caller's check, from
the manifests.

## 6. Differences from the old tool

| Old tool | Here |
|---|---|
| A missing or failed judgement counted as a failed condition | The case is not judged (`passed = None`) and is counted as a judging error |
| Retrieval and attribution metrics were zero when support had not been judged | They are empty, unless nothing was retrieved (then zero, as before) |
| Deleted facts did not exist | A deleted fact is kept in the reference facts and not counted |
| Per-fact rows and the lists of unsupported claims and useless queries in the metrics | Only counts are metrics; the texts stay in the verdicts and the trajectory (the report, story 15) |
| `new_facts_per_round` | Not carried over |
| `accuracy`, `mean_correctness`, `fact_recall@5` | `hr_pass.rate`, `correctness.mean`, `retrieval.fact_recall_at_5.mean`: dotted names that a gate can address |
| Only values and `n` | Intervals, the small-sample flag, slices from the profile, and the paired comparison |

## 7. The recorded fixtures

`scripts/record_metrics_fixtures.py` builds eight synthetic scenarios in the old representation, runs the old `case_metrics`
and `aggregate` on them, converts them to the new contracts, and writes both to `tests/fixtures/metrics/scenarios.json`. It
needs the old repository's source (`HR_EVAL_OLD_SRC`), so it is run by hand; the test needs neither the old code nor a model.
The scenarios cover retrieval and selection gaps, full coverage, a contradiction, a contact answer without facts, a mixed answer
with an option reply and an off-target value reply, a guardrail, the clarification cap and an answer with no chunks. Every text
in them is synthetic.
