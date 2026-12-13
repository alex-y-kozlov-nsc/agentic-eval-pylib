# The decision tier

Closed judgement questions are asked of a Strands Decider first and go to the LLM only when the decider is unsure. The code is
`agentic_eval_pylib.decision` (`rubrics`, `cascade`, `judges`, `build`). A judgement uses the tier when its profile entry has
a `decision` step; `decision: null` (or none) is the LLM judges of [judges.md](judges.md), unchanged. Design:
`nsc-kb-docs/nsiq/hr-eval/judging.md`, sections 1 to 6.

<!-- toc -->

## Contents

- [1. The rule](#1-the-rule)
- [2. What is asked, and how many requests](#2-what-is-asked-and-how-many-requests)
- [3. The second opinion](#3-the-second-opinion)
- [4. What a decided verdict holds](#4-what-a-decided-verdict-holds)
- [5. What the decision tier does not give](#5-what-the-decision-tier-does-not-give)
- [6. Rules the preflight enforces](#6-rules-the-preflight-enforces)
- [7. Where it differs from the plan](#7-where-it-differs-from-the-plan)

<!-- /toc -->

## 1. The rule

A question escalates when its **gating probability** falls inside the profile's band, ends included (the rule of Strands'
`Band`). The gating probability is P(true) of a yes/no question (`form: noul`) and the probability of the most likely option
of a choice (`form: choice`) or a scale (`form: scale`). Outside the band the question is decided there: a yes/no by the side
of 0.5 that its probability is on, a choice or scale by its most likely option. A band therefore must contain 0.5 for a yes/no
question; for a choice such as `[0.0, 0.6]` it means "escalate when the best option has 60 % or less".

| Judgement | Form | The question |
|---|---|---|
| `fact_support` | `noul` | per passage and per fact: does the passage itself state the fact? |
| `fact_coverage` | `noul` | per fact: does the answer state it? |
| `contradiction` | `noul` | does the answer contradict the golden answer? |
| `correctness` | `choice` or `scale` | the grade 1 to 5 (`levels: 5`) |
| `contact_routing` | `choice` | which department does the answer send the employee to, or `none`? Correct when it is the expected one |
| `faithfulness` | `noul` | per claim: is it supported by the passages the app read? The claims are always extracted by the LLM |

The wording of every question is `decision/rubrics.py`. A calibration holds for one rubric version, so a change to a question
raises `RUBRIC_VERSION` (recorded in each verdict as `rubric`, for example `contradiction@1`).

## 2. What is asked, and how many requests

Every question about one state goes in one request, because the decider encodes the state once.

| State | Request |
|---|---|
| a passage | one per distinct passage of the case: a question per fact |
| the answer, with the question, the golden answer, the facts and the departments | one per pair of (decider, second opinion) among the answer-level judgements: coverage per fact, contradiction, correctness as a `choice`, the department |
| correctness as a native `scale` | one more (the decider's `score` type is a request of its own) |
| the passages the app read, with the claims | one for all the claims |

With the answer-level judgements on one decider and correctness as a choice, a case needs the number of passages plus two
requests. The decider's concurrency limit (`gateway.limits`, 1 for E4B) is kept by the limiter that all the model objects
share; a test shows at most one request in flight. The answer-level verdicts of a case are computed once and cached
(`VerdictCache`, stored write-once), so judging the same answer again asks nothing.

Questions that escalate are sent to the LLM judge with only the uncertain facts, claims or passages. A decider that fails
(throttled, unavailable, an invalid answer) sends its questions to the LLM too, with the path step reason `unavailable`.
A refused key stops the run, as everywhere.

## 3. The second opinion

With `second_opinion: {model: ...}` a question that the first decider is unsure of is asked, in the same state, of a larger
decider. It decides when it is **sure** (outside the band) and **leans the same way**; otherwise the question goes to the LLM,
with the reason `disagreement` (the larger decider is sure of the other side) or `in_band` (it is unsure too). It is asked only
when the first decider is unsure, so a sure verdict costs one request. Whether the larger decider's errors differ enough from
E4B's to be worth the request is for the calibration (story 17) to show **[verify]**; the band is the first decider's for now.

## 4. What a decided verdict holds

`tier: decision`, `value`, `probability` (the gating probability), `model` (the checkpoint that answered, as the response
reports it), `rubric`, and the `path`: one step per decider asked (`tier`, `model`, `probability`, `band`, `decided`, `reason`).
An escalated verdict is the LLM judge's, with the decision steps in front of its own step:

```text
decision  strands-decider-e4b  p=0.5  band [0.1, 0.9]  decided=false  reason=in_band
llm       claude-sonnet-4.5                              decided=true   reason=generative
```

## 5. What the decision tier does not give

A decider writes no text and names no passage, so a decided verdict has no `quote`, no `reason`, and, for a claim, no
supporting file; and a decided routing has no sensibility.

- `contact.sensibility` is measured on escalated cases only.
- `reference_support` (the share of the app's references that back a supported claim) needs the supporting file of each
  supported claim. It is left empty (`None`) for a case when any supported claim lacks one, which changes nothing for LLM-only
  judging.
- A reviewer reads the explanation of a decided verdict by asking the LLM for it on demand (not built yet).

## 6. Rules the preflight enforces

- The form fits the judgement (the table of section 1), a band is given, a yes/no band contains 0.5, correctness has 5 levels,
  and a second opinion is another model.
- **No calibration record that matches, no decision tier.** The record named by the step's `calibration` must exist, have
  passed, and match the step's model, form, band and rubric version and the profile's dataset (a `calibration` run is how a
  record is made). The decider must answer its canary as the checkpoint that the record names. Details:
  [calibration.md](calibration.md), section 5.
- Every decision model is listed by the gateway and answers a canary (a fixed question, "is 2 + 2 equal to 4?"). The deciders
  run on a schedule: outside it a cold start takes about five minutes, so the canary retries every 15 seconds for
  `AGENTIC_EVAL_DECIDER_WAIT_S` (600) and then refuses the run.
- An upper bound of the decider requests is checked against `budgets.decision_calls`, and the calls are counted against it while
  the run goes. `audit_sample` above 0 makes the LLM judge that share of the decision verdicts too (the drift audit,
  [calibration.md](calibration.md), section 6).

## 7. Where it differs from the plan

The issue lists static questions through Strands' `TypedRubricEvaluator` and `Cascade`. They are not used: they score a rubric
per case and return an `EvaluationOutput`, while our verdicts are per question (per fact, claim or passage) and carry their own
path. One code path (`CascadeJudges`) therefore serves the static and the per-case questions, with the band rule of Strands'
`Band` and the `path`, `probability` and `band` of its metadata kept in the `PathStep` of every verdict. The cascade is
`decision: null`-safe: without a decision step the judges are `LlmJudges`, and a test checks identical verdicts and requests.
