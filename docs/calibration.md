# Calibrating the decision tier

A decision model answers a closed question first only when that question has passed calibration for that checkpoint of that
model. The code is `agentic_eval_pylib.calibration` (`measures`, `items`, `labels`, `record`, `noise`) and `metrics.drift`; the
decision tier itself is in [decision-tier.md](decision-tier.md). Design: `nsc-kb-docs/nsiq/hr-eval/judging.md`, section 5.

<!-- toc -->

## Contents

- [1. The flow](#1-the-flow)
- [2. The calibration run](#2-the-calibration-run)
- [3. The labels](#3-the-labels)
- [4. The measures and the band](#4-the-measures-and-the-band)
- [5. The record and the preflight rule](#5-the-record-and-the-preflight-rule)
- [6. The drift audit](#6-the-drift-audit)
- [7. The noise of the LLM judges](#7-the-noise-of-the-llm-judges)
- [8. The targets](#8-the-targets)

<!-- /toc -->

## 1. The flow

1. **Calibration run.** A Judge job with `run_type: calibration` on a frozen dataset version and a finished collect run.
   Its decision tier never escalates and the LLM judges every question as well.
2. **Labels.** People label a sample of the questions in an Excel sheet. Without labels the run uses the LLM's verdicts and
   the record is marked provisional.
3. **Records.** `calibrate` writes `calibrations/<id>.json` for every judgement with a decision step, under the id the profile
   names in its `calibration` field. The run does this itself at its end; run it again after the labels are in.
4. **Use.** The profile's decision step carries the record's band. Preflight accepts the step only if the record passed and
   matches it (section 5).

A notebook walks through all of it on synthetic data: `agentic-eval/notebooks/04_calibration.ipynb`.

## 2. The calibration run

`build_judges(..., calibration=True)` gives a cascade whose bands are `(-1, -1)` (no probability is inside, so nothing escalates),
without second opinions, and with `audit_sample: 1`. For every question the case result holds the decider's verdict, with its
probability, checkpoint and rubric, and `audit.<judgement>` with the LLM's verdict on the same question. No metric reads the
`audit.` verdicts, and a failed audit does not make a case unjudgeable. The run's gate is about the records, not about the app:

| Gate | Meaning |
|---|---|
| `pass` | every record passed its targets and rests on people's labels |
| `inconclusive` (exit 3) | every record passed, but one rests on the LLM's labels: people must label before the tier opens |
| `fail` (exit 1) | a record did not pass: that decision model is not good enough for that question, as it is |

The preflight of a calibration run does not ask for records, and the canary does not check the checkpoint.

## 3. The labels

People cannot label every question. `plan_labelling` draws **every question where the decider and the LLM disagree** (and every
one whose audit failed), and a seeded share of the agreements, **per stratum** of answer type and topic, at least one per
stratum. A sampled agreement stands for the agreements that were not drawn, so it has a **weight** (the stratum's agreements
divided by those drawn). The measures are weighted, so the extra disagreements do not inflate the error rate.

`export_label_sheet` writes one row per question with the probability, the decider's verdict, the LLM's verdict, an empty
`label`, the weight and `notes`. It holds ids and verdicts only; a `context` function can add the question and the fact text for
the people who label. `import_label_sheet` reads it back: a label is `yes`, `no` or a whole number (a correctness grade); a row
with an empty label is ignored; a bad row stops the import and names the row, never the cell. The labels are stored as
`calibrations/<id>/labels.json` (`LabelSet`) and `calibrate` uses them, or the LLM's verdicts when there are none.

## 4. The measures and the band

All of them are weighted and computed over the labelled questions (`calibration/measures.py`; tested at known values):

| Measure | Meaning |
|---|---|
| agreement | the decider's verdict equals the label |
| kappa | Cohen's kappa of the verdicts against the labels (undefined when all verdicts and labels are one category: then the record needs complete agreement) |
| error rate | among the questions the band does **not** escalate, the share where the verdict is not the label |
| escalation rate | the share of questions the band escalates |
| reliability curve | per bin of 0.1 of the probability: what was said (mean probability) and what happened (for a yes/no, how often the label is true; for a choice, how often the best option was right) |
| ECE | the expected calibration error: the gaps of the curve, weighted by bin size |

**The band** is chosen on the labelled questions: the one with the **lowest escalation rate whose kept verdicts err at most
`error_rate_max`** of the time (ties: the lower error, then the narrower band). A yes/no band contains 0.5 and is searched at
steps of 0.01; a choice or scale band is `[0, high]`. A band is always a valid profile band (`low < high`). If no band keeps the
target short of escalating everything, that is the result, and the record fails the escalation target: the decider is not good
enough for the question.

## 5. The record and the preflight rule

`CalibrationRecord`: the judgement, the LiteLLM model, the **checkpoint** that answered (as the response reports it), the
**rubric** version, the **form**, the **band**, the dataset, the calibration run, the label source (`human` or `llm`), the
targets and the measures, whether it passed, and notes that name what was missed (numbers only).

A decision step is accepted by preflight (`check_calibration`) only if the record named by its `calibration` field:

- exists and is for that judgement, that model, that form and the **current rubric version** (`rubric_versions.py`);
- has **the band the step uses**: the profile is changed to the record's band, or the record is made again;
- is for the **dataset** the profile names;
- **passed**, and still meets the profile's `calibration.targets` (a stricter profile refuses an older record);
- rests on **people's labels**, unless the profile says `calibration.allow_provisional: true`.

The checkpoint is checked when the decider answers its canary: a decider that answers as another checkpoint than the record
names is refused (`... answered as the checkpoint X; its calibration names Y`), because the calibration does not hold for a
different model. A calibration run is how a record is made, so it skips these checks.

## 6. The drift audit

With `audit_sample: 0.05` in the profile, 5 % of the decision verdicts, chosen by a hash of the case and the judgement (the same in
every run), are also judged by the LLM as `audit.<judgement>`. The run's summary has `audit`: the audited pairs, the agreement per
judgement, and `demote`, the judgements with at least 10 pairs whose agreement is below `calibration.drift_min_agreement` (0.9).
They are named in the manifest's warnings: run them on the LLM tier until they are calibrated again. Tracking the numbers in Datadog is
story 22.

## 7. The noise of the LLM judges

`measure_llm_noise(make_judges, cases, repeats=3)` judges the same cases three times with an empty verdict cache each time (a
cached verdict would repeat itself) and reports, per judgement, the share of questions on which the repeats agree and the mean
spread of a score. A change smaller than this noise is not a change of the app.

## 8. The targets

The values in `CalibrationTargets` are **proposed** and are to be agreed; they are configuration, so a profile can set its own:

| Target | Proposed | Meaning |
|---|---|---|
| `error_rate_max` | 0.05 | errors among the verdicts the decider keeps |
| `kappa_min` | 0.6 | substantial agreement beyond chance |
| `ece_max` | 0.10 | the probabilities mean what they say |
| `escalation_rate_max` | 0.5 | at least half of the questions are answered without the LLM, or the tier does not pay |
| `min_labels` | 30 | labelled questions per judgement (before weighting) |
