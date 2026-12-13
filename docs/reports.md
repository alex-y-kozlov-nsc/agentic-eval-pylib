# Reports and comparisons

`agentic_eval_pylib.report` renders the reports of a judging run from what is stored. The Judge job calls it at its end, and
the reporting notebook (`agentic-eval/notebooks/03_reports.ipynb`) calls the same function. Design:
`nsc-kb-docs/nsiq/hr-eval/execution-protocol.md`, section 8.

<!-- toc -->

## Contents

- [1. What is written](#1-what-is-written)
- [2. How the numbers stay the same everywhere](#2-how-the-numbers-stay-the-same-everywhere)
- [3. Intervals, the target and the business report](#3-intervals-the-target-and-the-business-report)
- [4. Comparing two runs](#4-comparing-two-runs)
- [5. Case text, and what a notebook may show](#5-case-text-and-what-a-notebook-may-show)
- [6. Use](#6-use)

<!-- /toc -->

## 1. What is written

`publish_reports(store, judge_run_id)` writes under `judgements/<judge run id>/reports/`:

| File | Needs | Content |
|---|---|---|
| `report.html` | nothing | the gate and its checks, the slices, every metric of every slice with its interval and `n`, the cases that failed, the cases that could not be judged, the run |
| `business_report.html` | nothing | the headline against the target, scorecards, the pass rate by group, where the reference facts go, conversation and speed, the cases to review |
| `report.xlsx` | the `excel` extra | the sheets Summary, Slices, Gate, Run, Cases, Facts, Retrieval, Claims, Turns, Chunks, Queries |
| `compare.html`, `compare.xlsx` | a baseline | the paired comparison of this run with its baseline (section 4) |

The names written are recorded in `JudgeManifest.reports`. Without `openpyxl` the two HTML pages are still written and the
manifest has the warning `reports: report.xlsx was not rendered (the excel extra is not installed)`. A report that fails to
render never changes the gate: the manifest records `reports: not rendered (<error type>)` and the job's exit status stays the
gate's.

## 2. How the numbers stay the same everywhere

`load_report_data` reads the manifest, the summary, the stored resolved profile (`profile.json`, written at the end of the
judging run: names of variables, no secrets), the case results, the trajectories, the reference facts and the collect
manifests. `report.tables` turns that into plain tables, and the HTML pages and the workbook are rendered from the same tables.
So a report rebuilt in a notebook next month is identical, byte for byte, to the one the job wrote (a test checks it), and the
numbers agree with `summary.json` because they are read from it.

## 3. Intervals, the target and the business report

Every number shows its `n` and a 95 % interval (Wilson for rates, bootstrap for means). There is no small-sample caution: the
interval is the caution, and the slice overview marks slices under 30 cases in a column.

The business report's headline compares the interval of the pass rate with the target, `report.accuracy_target` of the profile
(default 0.85; in neither hash):

| The interval of the pass rate | The headline says |
|---|---|
| its low end is at or above the target | meets the target |
| its high end is below the target | is below the target |
| it contains the target | cannot be told from the target with this many cases |

Cases that could not be judged are named and not counted as failures.

## 4. Comparing two runs

`compare(first, second)` is `compare_runs` on the rows of the two judging runs: only cases judged in both count. The report
shows the pairs, the cases that passed only in one run, the exact McNemar p-value, the change of the pass rate and of every
metric with its paired bootstrap interval, and the list of cases whose result changed (`fixed` or `broken`) with their main
metrics. A change whose interval contains zero is reported as "no measurable change". Two runs judged with different
`judge_hash` values get a warning banner: their scores do not compare. A judging run with a baseline (`--baseline`) gets the
comparison files automatically.

## 5. Case text, and what a notebook may show

Questions, answers, golden answers, facts, chunks and quotes are HR content. `include_text=True` (the default of
`publish_reports`) puts them in the reports, which are for people and are stored next to the trajectories. `include_text=False`
leaves every one of them out of every file, and the tables hold only ids, counts, flags and numbers: the notebook uses it, and
prints aggregates only. A test runs the notebook and checks that nothing of a case reaches its output. To read a case, render
with `include_text=True` in the browser JupyterLab in EKS and open the file there. Values are HTML-escaped, and workbook cells
cannot run as formulas or hold control characters.

## 6. Use

```python
from agentic_eval_pylib.report import compare, load_report_data, publish_reports

publish_reports(store, "judge-2026-12-01", include_text=False)         # the files in the store
data = load_report_data(store, "judge-2026-12-01")                    # the same data as tables, for a notebook
comparison = compare(load_report_data(store, "judge-2026-11-24"), data)
```
