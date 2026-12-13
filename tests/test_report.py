"""Reports: rendered from stored judgements, with intervals, the target of the profile, and the comparison of two runs."""

from __future__ import annotations

import dataclasses
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from openpyxl import load_workbook
from test_judge_experiment import friendly_model
from test_judge_protocol import NAME, RUN, VERSION, build, make_profile, run

from agentic_eval_pylib.contracts import Chunk, Stat
from agentic_eval_pylib.report import (
    BUSINESS_HTML,
    COMPARE_HTML,
    COMPARE_XLSX,
    REPORT_HTML,
    REPORT_XLSX,
    compare,
    load_report_data,
    publish_reports,
    render_business_html,
    render_compare_html,
    render_report_html,
)
from agentic_eval_pylib.report.tables import (
    cases_table,
    changed_cases,
    chunks_table,
    claims_table,
    compare_metrics,
    compare_overview,
    facts_table,
    gate_table,
    is_percent,
    queries_table,
    retrieval_table,
    run_table,
    slice_overview,
    summary_table,
    turns_table,
)
from agentic_eval_pylib.report.xlsx import render_workbook, safe_cell
from agentic_eval_pylib.store import LocalBackend, Store

GATES: list[dict[str, Any]] = [{"metric": "hr_pass.rate", "min": 0.5}]


@pytest.fixture
def judged(tmp_path: Path) -> tuple[Store, Any]:
    """Three cases judged: two pass, one fails (the guardrail gives no answer)."""

    store = build(tmp_path)
    manifest = run(store, make_profile(gates=GATES, slices=["overall", "single_turn", "answer_type"]), friendly_model())
    return store, manifest


# ---- the reports are part of the job, and are rebuilt from the store alone


def test_a_judge_run_renders_its_reports_and_records_them_in_the_manifest(judged: tuple[Store, Any]) -> None:
    store, manifest = judged
    assert manifest.reports == [REPORT_HTML, BUSINESS_HTML, REPORT_XLSX] and manifest.warnings == []
    assert sorted(store.list_report_files("j1")) == sorted([BUSINESS_HTML, REPORT_HTML, REPORT_XLSX])
    assert store.read_judge_manifest("j1").reports == manifest.reports
    assert store.read_judge_profile("j1").report.accuracy_target == 0.85  # kept so that a report can be rebuilt


def test_a_report_is_rebuilt_from_the_store_without_the_judging_process(
    judged: tuple[Store, Any], tmp_path: Path
) -> None:
    store, _ = judged
    before = store.read_report_file("j1", REPORT_HTML)
    again = Store(LocalBackend(tmp_path / "store"))  # a new process, a notebook: only the store
    assert publish_reports(again, "j1") == [REPORT_HTML, BUSINESS_HTML, REPORT_XLSX]
    assert again.read_report_file("j1", REPORT_HTML) == before  # the same numbers, byte for byte


def test_a_report_failure_never_changes_the_gate_and_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentic_eval_pylib.report as report

    def broken(*_: Any, **__: Any) -> list[str]:
        raise KeyError("a key that could hold content")

    monkeypatch.setattr(report, "publish_reports", broken)
    manifest = run(build(tmp_path), make_profile(gates=GATES), friendly_model())
    assert manifest.gate.status == "pass" and manifest.reports == []
    assert manifest.warnings == ["reports: not rendered (KeyError)"]  # the type only, never the message


def test_without_openpyxl_the_html_reports_are_still_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import agentic_eval_pylib.report.xlsx as xlsx

    def missing(*_: Any, **__: Any) -> bytes:
        raise ImportError("no openpyxl")

    monkeypatch.setattr(xlsx, "render_workbook", missing)
    manifest = run(build(tmp_path), make_profile(), friendly_model())
    assert manifest.reports == [REPORT_HTML, BUSINESS_HTML]
    assert manifest.warnings == ["reports: report.xlsx was not rendered (the excel extra is not installed)"]


def test_a_run_with_no_judged_case_renders_no_report(tmp_path: Path) -> None:
    store = build(tmp_path, state="stopped")
    manifest = run(store, make_profile(), friendly_model())
    assert manifest.reports == [] and store.list_report_files("j1") == []


# ---- the tables


def test_the_summary_has_a_value_an_interval_and_n_per_slice(judged: tuple[Store, Any]) -> None:
    data = load_report_data(judged[0], "j1")
    table = summary_table(data.summary)
    assert table.header[:5] == ["metric", "overall", "overall low", "overall high", "overall n"]
    assert "single_turn n" in table.header and "answer_type:documented n" in table.header
    row = {r[0]: r for r in table.rows}["hr_pass.rate"]
    assert row[1] == pytest.approx(2 / 3, abs=1e-4) and row[2] < row[1] < row[3] and row[4] == 3
    overview = slice_overview(data.summary)
    assert (
        overview.rows[0][:4] == ["overall", 3, 3, 0] and overview.rows[0][-1] is True
    )  # three cases are a small sample


def test_the_gate_the_run_and_the_cases_are_listed(judged: tuple[Store, Any]) -> None:
    data = load_report_data(judged[0], "j1")
    assert gate_table(data.summary.gate).rows == [["hr_pass.rate", "min", 0.5, "point", 0.6667, "held", ""]]
    items = {r[0]: r[1] for r in run_table(data).rows}
    assert items["judge run"] == "j1" and items["gate"] == "pass" and items["count: cases"] == 3
    assert items["dataset"] == f"{NAME}@{VERSION}" and items["judge hash"] == data.manifest.profile.judge_hash
    cases = cases_table(data.details, include_text=False)
    by_case = {r[1]: r for r in cases.rows}
    assert [r[1] for r in cases.rows] == ["2", "4", "6"] and by_case["6"][7] is False and by_case["2"][7] is True
    assert by_case["6"][8] != ""  # the failed conditions are named
    assert "question" not in cases.header and "question" in cases_table(data.details, include_text=True).header


def test_facts_retrieval_claims_turns_chunks_and_queries(judged: tuple[Store, Any]) -> None:
    data = load_report_data(judged[0], "j1")
    facts = facts_table(data.details, include_text=True)
    assert facts.header[:6] == [
        "run",
        "case",
        "fact",
        "stated in the answer",
        "supported by a retrieved chunk",
        "in the context",
    ]
    assert {r[1] for r in facts.rows} <= {"2", "4", "6"} and any(r[3] is True for r in facts.rows)
    assert "fact text" not in facts_table(data.details, include_text=False).header
    retrieval = retrieval_table(data.details)
    assert "fact_recall_at_ctx" in retrieval.header and len(retrieval.rows) == 3
    assert claims_table(data.details, include_text=False).header == [
        "run",
        "case",
        "claim",
        "supported",
        "supporting file",
    ]
    turns = turns_table(data.details, include_text=False)
    assert len(turns.rows) >= 3 and turns.header[:4] == ["run", "case", "turn", "outcome"]
    assert chunks_table(data.details, include_text=False).header[-1] == "in the context"
    assert queries_table(data.details, include_text=False).header[:3] == ["run", "case", "turn"]


def test_percent_columns_are_the_shares() -> None:
    assert is_percent("hr_pass.rate") and is_percent("fact_coverage.mean") and is_percent("attribution.covered_share")
    assert (
        not is_percent("correctness.mean")
        and not is_percent("cost.latency_p50_ms")
        and not is_percent("cost.input_tokens.mean")
    )


# ---- the workbook


def test_the_workbook_has_one_sheet_per_table_with_percentages_and_frozen_headers(judged: tuple[Store, Any]) -> None:
    store, _ = judged
    book = load_workbook(BytesIO(store.read_report_file("j1", REPORT_XLSX)))
    assert book.sheetnames == [
        "Summary",
        "Slices",
        "Gate",
        "Run",
        "Cases",
        "Facts",
        "Retrieval",
        "Claims",
        "Turns",
        "Chunks",
        "Queries",
    ]
    summary = book["Summary"]
    rows = {r[0].value: r for r in summary.iter_rows(min_row=2)}
    assert (
        rows["hr_pass.rate"][1].number_format == "0.0%" and rows["hr_pass.rate"][4].number_format != "0.0%"
    )  # n is a count
    assert rows["correctness.mean"][1].number_format != "0.0%"
    assert summary.freeze_panes == "A2" and book["Cases"].max_row == 4  # a header and three cases


def test_text_in_a_cell_cannot_run_as_a_formula_or_break_the_workbook() -> None:
    assert safe_cell("a\x0cb") == "a b" and safe_cell(["x", 1]) == '["x", 1]'
    assert safe_cell("x" * 40000).endswith("...(truncated)") and len(safe_cell("x" * 40000)) < 32100
    from agentic_eval_pylib.report import Table

    book = load_workbook(
        BytesIO(render_workbook({"T": Table(["answer"], [['=HYPERLINK("http://x")'], ["bad\x0bchar"]])}))
    )
    cell = book["T"]["A2"]
    assert cell.data_type == "s" and cell.value == '=HYPERLINK("http://x")'
    assert book["T"]["A3"].value == "bad char"


# ---- the html reports


def test_the_report_shows_the_gate_the_intervals_and_the_failed_cases(judged: tuple[Store, Any]) -> None:
    data = load_report_data(judged[0], "j1")
    page = render_report_html(data)
    assert "Gate: pass" in page and "hr_pass.rate" in page and "66.7%" in page and "n=3" in page
    assert "Cases that failed" in page and "<td>6</td>" in page and "SYNTHETIC" in page  # the failed case with its text
    assert "SYNTHETIC" not in render_report_html(data, include_text=False)


def test_text_of_a_case_is_escaped_in_the_html(tmp_path: Path) -> None:
    store = build(tmp_path)
    evil = "<script>alert('x')</script> & more"
    trajectory = store.read_trajectory(RUN, "6")
    turns = [
        t.model_copy(update={"emitted_text": evil, "chunks": [Chunk(rank=1, key="k", text=evil)]})
        for t in trajectory.turns
    ]
    store._b.put(
        f"runs/{RUN}/trajectories/6.json", trajectory.model_copy(update={"turns": turns}).model_dump_json().encode()
    )
    run(store, make_profile(), friendly_model(), reports=False)
    page = render_report_html(load_report_data(store, "j1"))
    assert "<script>" not in page and "&lt;script&gt;" in page and "&amp; more" in page


def test_the_business_headline_compares_the_interval_with_the_target(judged: tuple[Store, Any]) -> None:
    data = load_report_data(judged[0], "j1")
    summary = data.summary

    def headline(low: float, high: float, value: float = 0.8) -> str:
        overall = summary.slices["overall"].model_copy(
            update={
                "stats": {
                    **summary.slices["overall"].stats,
                    "hr_pass.rate": Stat(value=value, n=200, low=low, high=high),
                }
            }
        )
        changed = dataclasses.replace(data, summary=summary.model_copy(update={"slices": {"overall": overall}}))
        return render_business_html(changed)

    assert "meets the target" in headline(0.86, 0.95, 0.9) and "banner pass" in headline(0.86, 0.95, 0.9)
    assert "is below the target" in headline(0.70, 0.80) and "banner fail" in headline(0.70, 0.80)
    assert "cannot be told from the target" in headline(0.80, 0.90, 0.85) and "banner warn" in headline(
        0.80, 0.90, 0.85
    )
    assert "Target: 85.0%" in headline(0.80, 0.90)


def test_the_target_comes_from_the_profile(tmp_path: Path) -> None:
    store = build(tmp_path)
    run(store, make_profile(report={"accuracy_target": 0.6}), friendly_model())
    page = store.read_report_file("j1", BUSINESS_HTML).decode()
    assert "Target: 60.0%" in page and "Accuracy 66.7%" in page


def test_the_business_report_shows_the_sections_and_no_small_sample_caution(judged: tuple[Store, Any]) -> None:
    page = render_business_html(load_report_data(judged[0], "j1"))
    for heading in (
        "Scorecards",
        "By group",
        "Where the reference facts go",
        "Conversation and speed",
        "Cases to review",
    ):
        assert heading in page
    assert "small sample" not in page.lower() and "95 % interval" in page and "single_turn" in page
    assert "SYNTHETIC" not in page  # the business report leaves out text unless asked


def test_cases_that_could_not_be_judged_are_listed_and_not_counted_as_failures(tmp_path: Path) -> None:
    from strands.types.exceptions import ModelThrottledException

    store = build(tmp_path)
    broken = friendly_model(CorrectnessOut=lambda _u: (_ for _ in ()).throw(ModelThrottledException("busy")))
    run(store, make_profile(budgets={"judging_error_limit": 1.0}), broken)
    data = load_report_data(store, "j1")
    assert "could not be judged and are not counted as failures" in render_business_html(data)
    assert "Cases that could not be judged" in render_report_html(data)


# ---- comparing two runs


def test_a_comparison_of_two_synthetic_runs_shows_the_expected_deltas(tmp_path: Path) -> None:
    store = build(tmp_path)
    profile = make_profile(gates=GATES)
    run(store, profile, friendly_model(), "base")
    run(store, profile, friendly_model(CorrectnessOut={"score": 1, "reason": "SYNTHETIC wrong"}), "worse")
    first, second = load_report_data(store, "base"), load_report_data(store, "worse")
    comparison = compare(first, second)
    assert (comparison.pairs, comparison.only_first, comparison.only_second) == (3, 2, 0)  # cases 2 and 4 broke
    assert comparison.both_fail == 1 and comparison.p_value == pytest.approx(0.5)  # exact McNemar with 2 vs 0
    assert comparison.pass_delta.value == pytest.approx(-2 / 3)
    overview = {r[0]: r[1] for r in compare_overview(first, second, comparison).rows}
    assert overview["same judge_hash"] is True and overview["passed only in the first"] == 2
    assert overview["pass rate change"] == pytest.approx(-0.6667, abs=1e-4) and overview["no measurable change"] is True
    metrics = {r[0]: r for r in compare_metrics(comparison).rows}
    assert metrics["correctness"][2] == pytest.approx(-4.0)  # from 5 to 1 on every case
    changed = changed_cases(first, second, include_text=False)
    assert [(r[0], r[4]) for r in changed.rows] == [("2", "broken"), ("4", "broken")]
    assert changed.rows[0][5:7] == [5, 1] and "question" not in changed.header


def test_the_comparison_pages_and_files_are_written_for_a_run_with_a_baseline(tmp_path: Path) -> None:
    store = build(tmp_path)
    profile = make_profile()
    run(store, profile, friendly_model(), "base")
    manifest = run(store, profile, friendly_model(CorrectnessOut={"score": 1, "reason": "x"}), "worse", baseline="base")
    assert manifest.reports == [REPORT_HTML, BUSINESS_HTML, REPORT_XLSX, COMPARE_HTML, COMPARE_XLSX]
    page = store.read_report_file("worse", COMPARE_HTML).decode()
    assert "Comparison: base and worse" in page and "broken" in page and "No measurable change" in page
    book = load_workbook(BytesIO(store.read_report_file("worse", COMPARE_XLSX)))
    assert book.sheetnames == ["Overview", "Metrics", "Changed cases"]
    first, second = load_report_data(store, "base"), load_report_data(store, "worse")
    assert "SYNTHETIC" not in render_compare_html(first, second, compare(first, second), include_text=False)


def test_runs_with_another_judge_hash_are_flagged_in_the_comparison(tmp_path: Path) -> None:
    store = build(tmp_path)
    run(store, make_profile(), friendly_model(), "base")
    run(store, make_profile(thresholds={"coverage": 0.5}), friendly_model(), "other")
    first, second = load_report_data(store, "base"), load_report_data(store, "other")
    assert "Different judge_hash values" in render_compare_html(first, second, compare(first, second))


def test_nothing_about_a_secret_or_a_key_is_in_a_report(judged: tuple[Store, Any]) -> None:
    store, _ = judged
    for name in store.list_report_files("j1"):
        data = store.read_report_file("j1", name)
        assert b"Bearer" not in data and b"api_key" not in data.lower()
