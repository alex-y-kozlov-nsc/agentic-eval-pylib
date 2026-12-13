"""The new metrics equal those of today's ``metrics.py`` on recorded synthetic scenarios.

``scripts/record_metrics_fixtures.py`` ran the old code (``case_metrics`` and ``aggregate``) on eight scenarios and stored its
outputs next to the same scenarios in the new contracts. Here the new code runs on the new side and is compared with the old
numbers, metric by metric. The scenarios cover: retrieval and selection gaps, full coverage, a contradiction, a contact answer
without facts, a mixed answer with two clarifications (an option reply and an off-target value), a guardrail, the clarification
cap, and an answer with no chunks.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from agentic_eval_pylib.contracts import Case, ReferenceFacts, Trajectory, Verdict
from agentic_eval_pylib.metrics import CaseRow, PassPolicy, aggregate, judge_case

FIXTURE = Path(__file__).parent / "fixtures" / "metrics" / "scenarios.json"
DATA: dict[str, Any] = json.loads(FIXTURE.read_text())
POLICY = PassPolicy(
    conditions={
        "documented": ("correctness", "no_contradiction", "coverage"),
        "contact": ("correctness", "no_contradiction", "department_correct"),
        "mixed": ("correctness", "no_contradiction", "coverage", "department_correct"),
    },
    correctness_level=DATA["pass_threshold"],
    coverage=0.8,
)
K_LABELS = ("5", "10", "20", "ctx")
RANKED = ("fact_recall", "precision", "hit", "ndcg", "source_recall")
ATTRIBUTIONS = ("covered", "retrieval", "selection", "generation", "unanswered")


def flag(value: object) -> float | None:
    return None if value is None else float(bool(value))


def expected_metrics(row: dict[str, Any]) -> dict[str, float | None]:
    """The old row's numbers under the new names."""

    out: dict[str, float | None] = {
        "correctness": row["correctness"],
        "contradiction": flag(row["contradiction"]),
        "fact_coverage": row["generation"]["fact_coverage"],
        "faithfulness": row["generation"]["faithfulness"],
        "reference_support": row["generation"]["reference_support"],
        "contact.department_correct": flag(row["contact"]["department_correct"]) if row["contact"] else None,
        "contact.sensibility": row["contact"]["sensibility"] if row["contact"] else None,
        "conversation.clarifications": row["conversation"]["clarifications"],
        "conversation.replied": row["conversation"]["replied"],
        "conversation.unnecessary": row["conversation"]["unnecessary"],
        "conversation.off_target": row["conversation"]["off_target"],
        "cost.latency_ms": row["cost"]["latency_ms"],
        "cost.input_tokens": row["cost"]["input_tokens"],
        "cost.output_tokens": row["cost"]["output_tokens"],
    }
    retrieval = row["retrieval"]
    for label in K_LABELS:
        values = retrieval["at_k"][label] if retrieval else None
        for name in RANKED:
            out[f"retrieval.{name}_at_{label}"] = values[name] if values else None
    out["retrieval.mrr"] = retrieval["mrr"] if retrieval else None
    out["retrieval.store_fact_recall"] = retrieval["store_fact_recall"] if retrieval else None
    out["retrieval.useless_query_rate"] = retrieval["useless_query_rate"] if retrieval else None
    out["retrieval.chunks"] = retrieval["chunks"] if retrieval else None
    out["retrieval.context"] = retrieval["context"] if retrieval else None
    if row["facts"]:
        for name in ATTRIBUTIONS:
            out[f"attribution.{name}"] = sum(1 for f in row["facts"] if f["attribution"] == name)
        out["attribution.facts"] = len(row["facts"])
    else:
        out.update({f"attribution.{name}": None for name in ATTRIBUTIONS} | {"attribution.facts": None})
    return out


def judged(scenario: dict[str, Any]) -> CaseRow:
    return judge_case(
        judge_run_id="j1",
        trajectory=Trajectory.model_validate(scenario["trajectory"]),
        case=Case.model_validate(scenario["case"]),
        facts=ReferenceFacts.model_validate(scenario["facts"]),
        verdicts=[Verdict.model_validate(v) for v in scenario["verdicts"]],
        policy=POLICY,
    )


SCENARIOS = DATA["scenarios"]
ROWS: list[CaseRow] = [judged(s) for s in SCENARIOS]


def test_there_are_eight_recorded_scenarios_and_no_real_content() -> None:
    assert [s["name"] for s in SCENARIOS] == [
        "selection_and_retrieval_gaps",
        "all_covered",
        "contradiction",
        "contact_no_facts",
        "mixed_two_clarifications",
        "guardrail",
        "clarification_cap",
        "no_chunks",
    ]
    text = FIXTURE.read_text()
    assert "SYNTHETIC" in text and not re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text)  # no e-mail addresses


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["name"] for s in SCENARIOS])
def test_every_metric_equals_the_old_code(scenario: dict[str, Any]) -> None:
    got = judged(scenario).result.metrics
    want = expected_metrics(scenario["old_row"])
    assert set(want) <= set(got), sorted(set(want) - set(got))
    for name, expected in want.items():
        if expected is None:
            assert got[name] is None, name
        else:
            assert got[name] == pytest.approx(expected, abs=1e-9), name


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["name"] for s in SCENARIOS])
def test_the_pass_verdict_equals_the_old_code(scenario: dict[str, Any]) -> None:
    row = judged(scenario)
    assert row.passed is scenario["old_row"]["pass"]


def test_the_row_attributes_equal_the_old_code() -> None:
    for scenario, row in zip(SCENARIOS, ROWS, strict=True):
        old = scenario["old_row"]
        assert (row.persona, row.answer_type, row.turn_type, row.stop_reason) == (
            old["persona"],
            old["answer_type"],
            old["turn_type"],
            old["stop_reason"],
        )
        assert row.turn_latencies_ms == old["cost"]["turn_latency_ms"]


def test_the_overall_aggregate_equals_the_old_code() -> None:
    old = DATA["old_aggregate"]["overall"]
    new = aggregate(ROWS, ("overall",))["overall"].stats
    pairs: dict[str, tuple[dict[str, Any], str]] = {
        "hr_pass.rate": (old["overall"]["accuracy"], "value"),
        "correctness.mean": (old["overall"]["mean_correctness"], "value"),
        "fact_coverage.mean": (old["generation"]["fact_coverage"], "value"),
        "faithfulness.mean": (old["generation"]["faithfulness"], "value"),
        "contradiction.rate": (old["generation"]["contradiction_rate"], "value"),
        "reference_support.mean": (old["generation"]["reference_support"], "value"),
        "contact.department_correct.rate": (old["contact"]["routing_accuracy"], "value"),
        "contact.sensibility.mean": (old["contact"]["sensibility"], "value"),
        "conversation.clarification_rate": (old["conversation"]["clarification_rate"], "value"),
        "conversation.clarifications.mean": (old["conversation"]["mean_clarifications"], "value"),
        "conversation.unnecessary_rate": (old["conversation"]["unnecessary_rate"], "value"),
        "conversation.off_target_rate": (old["conversation"]["off_target_rate"], "value"),
        "retrieval.mrr.mean": (old["retrieval"]["mrr"], "value"),
        "retrieval.store_fact_recall.mean": (old["retrieval"]["store_fact_recall"], "value"),
        "retrieval.useless_query_rate.mean": (old["retrieval"]["useless_query_rate"], "value"),
        "cost.latency_p50_ms": (old["cost"]["latency_p50_ms"], "value"),
        "cost.latency_p95_ms": (old["cost"]["latency_p95_ms"], "value"),
        "cost.turn_latency_p50_ms": (old["cost"]["turn_latency_p50_ms"], "value"),
        "cost.turn_latency_p95_ms": (old["cost"]["turn_latency_p95_ms"], "value"),
        "cost.input_tokens.mean": (old["cost"]["input_tokens"], "value"),
        "cost.output_tokens.mean": (old["cost"]["output_tokens"], "value"),
    }
    for label in K_LABELS:
        for name in RANKED:
            suffix = "rate" if name == "hit" else "mean"
            pairs[f"retrieval.{name}_at_{label}.{suffix}"] = (old["retrieval"][f"{name}@{label}"], "value")
    for name in ATTRIBUTIONS:
        pairs[f"attribution.{name}_share"] = (old["attribution"][f"{name}_share"], "value")
        pairs[f"attribution.{name}_count"] = (old["attribution"][f"{name}_count"], "value")
    for name, (reference, key) in pairs.items():
        stat = new[name]
        if reference[key] is None:
            assert stat.value is None, name
        else:
            assert stat.value == pytest.approx(reference[key], abs=1e-9), name
        assert stat.n == reference["n"], name


def test_the_stop_reasons_equal_the_old_counts() -> None:
    old = DATA["old_aggregate"]["overall"]["conversation"]
    new = aggregate(ROWS)["overall"].stats
    for key, entry in old.items():
        if key.startswith("stop:"):
            assert new[f"stop.{key[5:]}"].value == pytest.approx(entry["value"] / entry["n"]), key
