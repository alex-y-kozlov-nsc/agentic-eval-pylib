# Traces in Langfuse

`agentic_eval_pylib.tracing` makes every case a trace that people can open in Langfuse, for the conversation and for the
judging. Design: `nsc-kb-docs/nsiq/hr-eval/observability.md`, sections 2, 3 and 7. Needs the `otel` extra (and `langfuse` for the
settings).

<!-- toc -->

## Contents

- [1. How it works](#1-how-it-works)
- [2. The conversation trace](#2-the-conversation-trace)
- [3. The judge trace](#3-the-judge-trace)
- [4. Content, Datadog and failures](#4-content-datadog-and-failures)
- [5. Use](#5-use)
- [6. Checked against the real Langfuse](#6-checked-against-the-real-langfuse)
- [7. A live request: not in this library](#7-a-live-request-not-in-this-library)

<!-- /toc -->

## 1. How it works

`Tracing` is one setup: a tracer provider of its own (never the global one, so ddtrace and the Langfuse SDK keep theirs), with an
OTLP/HTTP exporter to `<host>/api/public/otel/v1/traces` and the project's Basic key, or an in-memory exporter for a test. A job
calls `flush` at the end of a phase and `shutdown` before it exits.

The span trees are built **from stored objects** (a `Trajectory`, a `Case`, a `CaseResult`) with explicit times, not by
instrumenting the run loop. So one function serves the tester (when a case ends), the Judge (in its publish step, through
`publish_traces`) and a notebook, a trace can be rebuilt at any time, and it is the same trace every time.

## 2. The conversation trace

One trace per case: `execute_case` (named `hr-eval/<case id>`) with a `collect` span and a `turn N` span per request.

| Span | Holds |
|---|---|
| `execute_case` | `langfuse.session.id` (the conversation id sent to the app), `langfuse.trace.name`, tags `run:<id>` and `suite:hr-documents`, `langfuse.environment: hr-eval`, metadata `run_id`, `case_id`, `dataset_version`, `app_version`, `stop_reason`, `persona` |
| `turn N` | the outcome, `state_source`, the **measured** latency, the app's own latency, `app_version`, the message id, chunk and context counts |
| `retrieval <round>` (type `retriever`) | the queries and hits of one round and the chunk keys. **Reconstructed**: `hr.reconstructed: true` |
| `app llm call N` (type `generation`) | the app's own model calls from its trace event. **Reconstructed** |
| `answerer` | the simulated user's reply kind and model |

The case spans run from the trajectory's `started_at` to `ended_at`, and each turn lasts its measured latency, one after the
other. The retrieval and the app's model calls are placed inside their turn, because the app's trace event has no per-step
times; the mark says so. Every span carries the session id, because Langfuse filters observations by it.

## 3. The judge trace

A second trace per case, `judge_case` (named `hr-eval/judge/<case id>`), in the **same session**, with an OpenTelemetry link to the
conversation trace. One `evaluator <judgement>` span per judgement, with the Strands attributes
`gen_ai.evaluation.score.value`, `.score.label` (`JUDGED`, `NOT_APPLICABLE` or `COULD_NOT_EVALUATE`) and `.test_pass`, and ours:

| Attribute | Meaning |
|---|---|
| `hr.tiers`, `hr.path` | the tiers that decided, and the cascade path of each verdict, for example `decision:strands-decider-e4b:in_band > llm:claude-sonnet-4.5:decided` |
| `hr.band`, `hr.min_probability`, `hr.rubric` | the bands, the lowest decision probability and the rubric versions |
| `hr.decided_by_decision_model`, `hr.escalated_to_llm` | how many verdicts each tier gave |
| `hr.quotes_verified` | verdicts whose quote passed the quote check |
| `hr.could_not_evaluate` | verdicts that failed (never a zero score) |

Each evaluator has a `decision` span per decision model it used and a `chat` span per LLM model (type `generation`, reconstructed).
The drift audit's `audit.*` verdicts are not traced.

## 4. Content, Datadog and failures

- **Content.** Questions, answers and chunk text are in the spans only with `include_content` (the job passes true: Langfuse is
  where people read cases). Without it the spans hold ids, counts, flags and numbers. The content table is in
  `observability.md`, section 7.
- **Datadog.** The tracer provider exports to Langfuse only. ddtrace's OpenTelemetry bridge (`DD_TRACE_OTEL_ENABLED`) would send
  the spans, content included, to Datadog; a Judge job refuses to start when the profile enables Langfuse and that variable is on.
- **Failures.** An export failure is counted (`Tracing.failures`) and logged by type only, and never fails a run: the manifest gets
  `counts.trace_export_failures` and the warning `traces: N spans could not be exported to Langfuse; S3 has everything`.
  Missing Langfuse keys, in contrast, refuse the run (`MissingKey` names the variable). With a Langfuse that is down, the
  publish step waits at most one flush timeout (30 seconds) and one retry per batch.

## 5. Use

```python
from agentic_eval_pylib.langfuse_facade import LangfuseSettings
from agentic_eval_pylib.tracing import Tracing, trace_conversation, trace_judging, publish_traces

tracing = Tracing.to_langfuse(LangfuseSettings.from_env(environment="hr-eval"))
case_trace = trace_conversation(tracing, trajectory, case, dataset_version="examples-1")
trace_judging(tracing, case_result, trajectory, judge_run_id="judge-1", link=case_trace)
publish_traces(store, tracing, "judge-1")          # or: every judged case of a judging run
tracing.shutdown()
```

A profile with `observability.langfuse.enabled: true` makes the Judge job do the last two steps, with the keys from
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` and the host from the variable the profile names (`LANGFUSE_HOST`).

## 6. Checked against the real Langfuse

`scripts/trace_smoke.py` (by hand, synthetic data) sends the two traces of one case to the Langfuse 4.90.0 of `poc` through the
port-forward and reads them back through the v2 API: all 14 spans of the case were found by session id (the conversation
trace, the judge trace and its evaluators), the evaluators had the type `EVALUATOR`, the environment was `hr-eval`, and no span
was lost on the way out. Reading the conversation trace back took 0.5 to 4 seconds. The run leaves two traces named
`hr-eval/<case id>` and `hr-eval/judge/<case id>`; delete them in the UI when you like (Langfuse cannot be cleaned through the
API reliably).

## 7. A live request: not in this library

An application that answers questions has no stored object while it answers, so the functions above do not fit it. The first
version of a live trace was written here (`RequestTrace`, `TracePolicy`, Strands hooks, on the tracer provider of a `Tracing`) and
**removed on 2026-12-02**: `agentic-eval-agent` writes its traces through the Langfuse SDK instead, which owns the provider,
exports the spans that Strands emits for the agent, the model calls and the tools, and propagates the session, the user, the tags
and the metadata to every span (`propagate_attributes`). The agent adds only the root observation `execute_case`. See
`agentic-eval-agent/docs/observability.md`. This library keeps what a job needs: `Tracing` and the traces rebuilt from stored
objects with explicit times, which the SDK's observation API does not give.
