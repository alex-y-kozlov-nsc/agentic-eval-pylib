# The LLM judges

`agentic_eval_pylib.judge` (needs the `strands` extra, and `strands-agents-evals` for the experiment) holds the seven LLM judges
of the old tool, rebuilt on Strands. They give **verdicts** in the conventions of [metrics.md](metrics.md); the pass policy and the
numbers come from there. Decision-model judges are story 16.

<!-- toc -->

## Contents

- [1. The judges](#1-the-judges)
- [2. Which judge runs on a case](#2-which-judge-runs-on-a-case)
- [3. The judge phase: a Strands experiment with a store overlay](#3-the-judge-phase-a-strands-experiment-with-a-store-overlay)
- [4. Errors are not scores](#4-errors-are-not-scores)
- [5. The verdict cache](#5-the-verdict-cache)
- [6. Strands behaviours the code relies on](#6-strands-behaviours-the-code-relies-on)
- [7. Converting an old run](#7-converting-an-old-run)
- [8. The parity check](#8-the-parity-check)

<!-- /toc -->

## 1. The judges

| Judge | Prompt | Gives | Checks |
|---|---|---|---|
| fact support | `hr.judge.fact_support` | per chunk and fact: the chunk supports the fact (`source` = the chunk key) | the model's quote must occur in the chunk; chunks go in batches of 10 |
| claims | `hr.judge.claims` | the checkable claims of the answer (an input of the next judge) | |
| claim support | `hr.judge.claim_support` | `faithfulness`: per claim, supported by the chunks the answer prompt read (`source` = the file) | the quote must occur in the chunk it names |
| coverage | `hr.judge.coverage` | `fact_coverage`: per fact, the answer states it | the quote must occur in the answer |
| contradiction | `hr.judge.contradiction` | whether the answer contradicts the golden answer | |
| correctness | `hr.judge.correctness` | the level 1 to 5 | |
| contact | `hr.judge.contact` | `contact_routing` and `contact_sensibility` | |

A quote is compared ignoring case, whitespace and punctuation. A quote that is not in the text turns "supported" into "not
supported". A model that sends an invalid answer is told which rule it broke and asked once more.

The prompts are packaged copies of the managed prompts of the same names in Langfuse (story 20 publishes them); each verdict
records its `PromptRef` with the text hash. **They are the old prompts word for word** (`tests/test_judge.py` pins their hashes).
They say `Call submit_score with ...`, and Strands names its structured-output tool after the schema class and describes it with
the class docstring, so each schema is named and described like the old tool (`submit_support`, `submit_claims`,
`submit_verdicts`, `submit_coverage`, `submit_contradiction`, `submit_score`, `submit_contact`). This matters: with that one
sentence reworded to `Give ...` the new correctness judge agreed with the old on 9 of 10 cases; with the original text and tool
names it agreed on 10 of 10 (2026-11-30, the examples run, `claude-sonnet-4.5`).

## 2. Which judge runs on a case

The rules of the old `judge_case`: fact support runs on every case with facts; the generation judges run only when the final turn
gave an answer; faithfulness also needs the app to have read a context (`finalize_context_count`); the contact judge runs for
contact and mixed answers. Deleted facts are not judged. `judge_one` and `judge_trajectory` implement this.

## 3. The judge phase: a Strands experiment with a store overlay

`run_judging(...)` judges the trajectories of a run as a Strands Evals `Experiment`: one evaluator per judgement, `max_workers`
cases at a time, one span per case and per evaluator, and error isolation. It writes one `CaseResult` per case, write-once.

Strands loads stored evaluation data and evaluates it **as saved**, including the expected output. After the facts were edited it
would still judge the old ones. `OverlayStore` is the store adapter that prevents this: the conversation comes from the stored
trajectory, and the golden answer, the facts and the answer type from the **current** dataset version. A trajectory that was
collected for a different golden answer (its hash differs) is refused: the case is listed in `JudgingRun.errors`, no judge sees
it, and it is not scored. A judging run resumes: a case that already has a result in that judging run is skipped.

## 4. Errors are not scores

- A judge that fails (invalid output twice, or the model unavailable) gives a verdict with `status = could_not_evaluate` and a
  short, content-free `error`. Only a refused gateway key stops the run.
- In Strands an evaluator that raises becomes a score-0 row. Ours never raises for a judge failure; it returns a row that is
  `NOT_APPLICABLE` and flagged `COULD_NOT_EVALUATE`, and its aggregator (`_aggregate_dropping_na`) leaves such rows out of the
  average. The case then has `passed = None` ([metrics.md](metrics.md), section 3).
- `JudgingRun.error_rate` is the share of cases with a judgement that could not be evaluated, or that the overlay refused;
  `usable(limit)` compares it with the profile's limit. A run over the limit is unusable, not failed.

## 5. The verdict cache

`VerdictCache` is content-addressed: the key is the hash of the judgement, the normalized inputs, the model and the hash of the
prompt, so an edited fact, answer or prompt finds another entry. Entries are stored write-once in the store. Verdicts that are not
`ok` are never stored. **Single flight**: while one caller computes a key, the others wait for it; fact support is cached per chunk,
so a chunk shared by two cases is judged once. This holds inside one process; across pods the design adds a Redis lock, and two
pods that miss together both compute while the store keeps the first entry.

## 6. Strands behaviours the code relies on

Each is covered by a test (`tests/test_judge.py`, `tests/test_judge_experiment.py`):

| Behaviour | What the code does |
|---|---|
| An `Agent` without `callback_handler=None` prints the model's text, HR content included, to stdout | `GatewayJudgeModel` always sets it to `None` (tested against the default handler) |
| An `Agent` refuses concurrent calls and keeps its history | one `Agent` per call |
| Stored data wins | the overlay store (section 3) |
| An evaluator error becomes a score-0 row | our evaluators return flagged not-applicable rows instead (section 4) |
| Not-applicable rows can be dropped from the score | our aggregator drops them |
| Importing `strands_evals` sets the root logger to INFO | logging is configured after the import (a test reproduces `30` to `20`) |
| The structured-output tool call is not forced | every gateway model passes `tool_choice` naming the schema's tool (section 8) |
| A model that keeps calling the structured-output tool with invalid input is re-prompted **without limit** (317 requests for one call in a test, until the recursion limit) | `limits={"structured_output_attempts": 3}` on every call; the third failure raises `StructuredOutputException` (tested: 3 requests) |
| The OpenAI client's retries are off (`max_retries=0`, LiteLLM retries server-side), so a dropped connection or a 5xx from the proxy itself failed the call at once, and in a judging run the whole case | `call_gateway` retries `APIConnectionError`, `InternalServerError` and `ModelThrottledException` up to `max_attempts` with a fresh `Agent`, maps a refused key to `GatewayAuthError` and the rest to a `GatewayError` naming the type only |

## 7. Converting an old run

`agentic_eval_pylib.convert` reads the old `results.jsonl` (one record per case: the run, the annotation, the judgements) and gives
trajectories, reference facts and verdicts; `write_old_run` stores them as a draft dataset version and a run, without the cases
that must be collected again. The old judgements become verdicts in the conventions of `metrics.md`. Tested on records written by
the old code: the converted run gives the numbers the old code gave (`tests/test_convert.py`).

## 8. The parity check

`scripts/judge_parity.py` judges one recorded run four times through LiteLLM (the new judges twice, the old judges twice) and
compares agreement per judgement. Two runs of one LLM judge never agree completely, so the new judges are within judge noise
when they agree with the old about as well as the old agree with themselves (`judge/parity.py`: the cross agreement is not lower
than the lower self-agreement minus 0.10). It needs the old repository's source and a recorded run
(`scripts/record_examples_run.py`), and prints only counts and agreement figures.

Result (2026-11-30, `claude-sonnet-4.5`, the 10 recorded cases of the examples sheet, 139 facts, 8656 fact-chunk pairs; printed
by the script). The share of identical scores, new against old:

| Judgement | n | new-new | old-old | old-new |
|---|---|---|---|---|
| fact_support | 8656 | 100% | 100% | 100% |
| fact_coverage | 139 | 98% | 100% | 95% |
| faithfulness | 10 | 80% | 70% | 60% |
| contradiction | 10 | 100% | 100% | 100% |
| correctness | 10 | 100% | 100% | 100% |
| contact_routing | 10 | 100% | 100% | 100% |

The pass verdict agrees in every pair (1.0); each run passes 3 of the 10 cases; no judgement could not be evaluated. All six
judgements are within judge noise. Faithfulness is the least stable judgement in both versions (its mean absolute difference is
0.06 old against new and 0.01 to 0.03 against themselves), and with n=10 one case moves it by 10 points.

Two findings changed the code on the way, both found by this check:

- Rewording one sentence of a prompt ("Call `submit_x` with" became "Give") lowered correctness agreement (9 of 10 instead of 10).
  The prompts are now the old files byte for byte (the hashes are pinned in `tests/test_judge.py`), and the tool names and
  descriptions match the old ones.
- Strands does not force the tool call by default, so the model sometimes wrote reasoning text first and extracted more claims
  (6 instead of 4; about 29 instead of 21 in another case). The three gateway models (`llm/structured.py`, `extraction/model.py`,
  `judge/model.py`) now pass `tool_choice` naming the schema's tool; claim counts match the old judges (4, 21 and 12 in the three
  cases compared).

The check was run again on 2026-12-01 after the gateway retry, the structured-output limit and the decision tier were added
(`decision: null` is this path, unchanged): same-score shares old against new were fact support 99%, coverage 96%, faithfulness
60%, the rest 100%, against self-agreements of 100%, 99 to 100% and 70 to 70%; the pass verdict agreed in every pair (1.0);
all six judgements stayed within judge noise.

An earlier run, before the second fix, had faithfulness at 50% old against new (self-agreement 70 to 80%) and was flagged for
review; this run replaces it.
