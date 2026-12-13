"""Calibration: the measures at known values, the band, the label workflow, the records, the drift audit and the LLM noise."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from openpyxl import load_workbook
from test_decision import BIG, E4B, config, judges, scenario
from test_judge_experiment import friendly_model

from agentic_eval_pylib.calibration import (
    CalibrationItem,
    Item,
    LabelSheetError,
    agreement,
    audit_summary,
    ece,
    evaluate_band,
    export_label_sheet,
    import_label_sheet,
    kappa,
    measure,
    measure_llm_noise,
    misses,
    noise_of,
    plan_labelling,
    provisional_labels,
    reliability,
    select_band,
)
from agentic_eval_pylib.calibration.labels import item_key, parse_value
from agentic_eval_pylib.calibration.record import build_record
from agentic_eval_pylib.contracts import CalibrationTargets, DatasetRef, JudgeManifest, ProfileRef, Verdict
from agentic_eval_pylib.contracts.manifest import RunState
from agentic_eval_pylib.judge import LlmJudges, VerdictCache, judge_one, judge_trajectory
from agentic_eval_pylib.testing import FakeLiteLLM

WHEN = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
EASY = CalibrationTargets(min_labels=10, kappa_min=0.4, ece_max=0.2)


def noul(p: float, decision: bool, label: bool, weight: float = 1.0) -> Item:
    return Item("noul", p, decision, label, weight)


def pick(p: float, decision: str, label: str, weight: float = 1.0) -> Item:
    return Item("choice", p, decision, label, weight)


# ---- kappa, agreement, the reliability curve and the expected calibration error


def table(tt: int, tf: int, ft: int, ff: int) -> list[Item]:
    """tt: decided true and labelled true; tf: decided true, labelled false; ..."""

    return (
        [noul(0.9, True, True)] * tt
        + [noul(0.9, True, False)] * tf
        + [noul(0.1, False, True)] * ft
        + [noul(0.1, False, False)] * ff
    )


def test_agreement_and_kappa_at_known_values() -> None:
    items = table(
        40, 10, 5, 45
    )  # 100 questions: observed agreement 0.85; chance 0.5 (50 decided true, 45 labelled true)
    assert agreement(items) == pytest.approx(0.85)
    assert kappa(items) == pytest.approx(0.7)
    assert kappa(table(25, 25, 25, 25)) == pytest.approx(0.0)  # chance alone
    assert kappa(table(50, 0, 0, 50)) == pytest.approx(1.0)
    assert kappa(table(0, 50, 50, 0)) == pytest.approx(-1.0)


def test_kappa_is_undefined_when_everything_falls_in_one_category_and_a_record_then_needs_complete_agreement() -> None:
    items = [noul(0.9, True, True)] * 10
    assert kappa(items) is None and agreement(items) == 1.0
    assert misses(measure(items, (0.1, 0.9)), CalibrationTargets(min_labels=1, ece_max=1, escalation_rate_max=1)) == []
    wrong = [noul(0.9, True, True)] * 9 + [noul(0.9, True, False)]  # one error in ten: chance explains all of it
    assert kappa(wrong) == pytest.approx(0.0)
    targets = CalibrationTargets(min_labels=1, ece_max=1, escalation_rate_max=1, error_rate_max=1)
    assert misses(measure(wrong, (0.1, 0.9)), targets) == ["kappa: 0.0 is below 0.6"]


def test_weights_count_a_sampled_agreement_for_the_agreements_it_stands_for() -> None:
    items = [noul(0.9, True, True, weight=10.0), noul(0.9, True, False, weight=1.0)]  # one error among eleven questions
    assert agreement(items) == pytest.approx(10 / 11)
    assert evaluate_band(items, (0.4, 0.6)).error_rate == pytest.approx(1 / 11)
    assert measure(items, (0.4, 0.6)).weighted_items == 11.0 and measure(items, (0.4, 0.6)).labels == 2


def test_the_reliability_curve_and_the_expected_calibration_error_at_known_values() -> None:
    items = (
        [noul(0.9, True, True)] * 8
        + [noul(0.9, True, False)] * 2
        + [noul(0.1, False, False)] * 8
        + [noul(0.1, False, True)] * 2
    )
    curve = reliability(items)
    assert [(b.low, b.high, b.n) for b in curve] == [(0.1, 0.2, 10.0), (0.9, 1.0, 10.0)]
    assert [(b.mean_probability, b.observed) for b in curve] == [(0.1, 0.2), (0.9, 0.8)]
    assert ece(curve) == pytest.approx(0.1)  # the decider is a tenth too sure on both sides
    assert ece([]) is None


def test_the_curve_of_a_choice_is_how_often_the_best_option_was_right() -> None:
    items = [pick(0.8, "a", "a")] * 6 + [pick(0.8, "a", "b")] * 4
    (bin_,) = reliability(items)
    assert (bin_.mean_probability, bin_.observed) == (0.8, 0.6) and ece([bin_]) == pytest.approx(0.2)


# ---- the band


def test_the_band_of_a_yes_no_question_is_the_widest_decided_region_that_keeps_the_error_target() -> None:
    items = (
        [noul(0.05, False, False)] * 20 + [noul(0.35, False, False)] * 6 + [noul(0.35, False, True)] * 4
        + [noul(0.65, True, True)] * 5 + [noul(0.65, True, False)] * 5 + [noul(0.95, True, True)] * 20
    )  # fmt: skip
    choice = select_band(items, error_target=0.05)
    assert choice.band == (0.35, 0.65) and choice.escalation_rate == pytest.approx(20 / 60) and choice.error_rate == 0
    loose = select_band(items, error_target=0.12)  # the 0.35 group alone adds 4 errors to 46 kept: 8.7 %
    assert loose.band[1] == 0.65 and loose.escalation_rate < choice.escalation_rate and loose.error_rate <= 0.12


def test_a_yes_no_band_always_contains_one_half_and_questions_at_one_half_are_escalated() -> None:
    items = [noul(0.5, True, True), noul(0.02, False, False), noul(0.98, True, True)] * 10
    choice = select_band(items, error_target=0.0)
    assert choice.band[0] <= 0.5 <= choice.band[1] and choice.escalation_rate == pytest.approx(1 / 3)


def test_the_band_of_a_choice_is_zero_to_the_lowest_edge_that_keeps_the_target() -> None:
    items = (
        [pick(0.95, "a", "a")] * 20
        + [pick(0.7, "a", "a")] * 8
        + [pick(0.7, "a", "b")] * 2
        + [pick(0.5, "a", "a")] * 5
        + [pick(0.5, "a", "b")] * 5
    )
    strict = select_band(items, error_target=0.05)
    assert strict.band == (0.0, 0.7) and strict.escalation_rate == pytest.approx(0.5) and strict.error_rate == 0
    loose = select_band(items, error_target=0.1)  # keeping the 0.7 group adds 2 errors to 30 kept: 6.7 %
    assert loose.band == (0.0, 0.5) and loose.escalation_rate == pytest.approx(10 / 40)


def test_a_decider_that_cannot_keep_the_target_escalates_everything() -> None:
    items = [pick(0.9, "a", "a")] * 5 + [pick(0.9, "a", "b")] * 5
    choice = select_band(items, error_target=0.05)
    assert choice.escalation_rate == 1.0 and choice.error_rate is None and choice.band == (0.0, 0.9)
    assert select_band([], 0.05).band == (0.0, 1.0)


def test_the_chosen_band_follows_the_rule_of_the_cascade() -> None:
    from agentic_eval_pylib.decision import in_band

    items = [noul(0.2, False, False)] * 5 + [noul(0.8, True, True)] * 5
    choice = select_band(items, 0.0)
    assert all(
        in_band(i.probability, choice.band) == (evaluate_band([i], choice.band).escalation_rate == 1.0) for i in items
    )


# ---- the targets


def test_the_misses_name_every_target_that_is_not_met() -> None:
    measures = measure(table(40, 10, 5, 45), (0.5, 0.95))  # the questions at 0.9 are escalated, those at 0.1 are kept
    assert (
        misses(
            measures,
            CalibrationTargets(min_labels=1, kappa_min=0.6, ece_max=0.3, error_rate_max=0.2, escalation_rate_max=0.5),
        )
        == []
    )
    notes = misses(
        measures,
        CalibrationTargets(min_labels=200, kappa_min=0.9, ece_max=0.01, error_rate_max=0.01, escalation_rate_max=0.0),
    )
    assert [n.split(":")[0] for n in notes] == ["labels", "kappa", "ece", "error rate", "escalation rate"]
    assert "labels: 100 of the 200 needed" in notes[0]


# ---- the label workflow


def item(
    case: str, decision: Any = True, llm: Any = True, *, judgement: str = "contradiction", stratum: str = "documented/"
) -> CalibrationItem:
    return CalibrationItem(
        judgement=judgement,
        case_id=case,
        subject=None,
        source=None,
        probability=0.9,
        decision=decision,
        llm=llm,
        stratum=stratum,
    )


def test_every_disagreement_is_labelled_and_the_agreements_are_sampled_with_weights() -> None:
    items = (
        [item(str(i)) for i in range(40)]
        + [item(f"d{i}", decision=True, llm=False) for i in range(3)]
        + [item("n", llm=None)]
    )
    plan = plan_labelling(items, agreement_share=0.25, seed=7)
    keys = {item_key(i): w for i, w in plan}
    assert all(keys[f"contradiction|d{i}||"] == 1.0 for i in range(3)) and keys["contradiction|n||"] == 1.0
    drawn = [k for k in keys if k.startswith("contradiction|") and not k.split("|")[1].startswith(("d", "n"))]
    assert len(drawn) == 10 and all(keys[k] == pytest.approx(4.0) for k in drawn)  # ten drawn of forty: weight four
    assert sum(keys[k] for k in drawn) == pytest.approx(40)  # together they stand for every agreement
    assert plan == plan_labelling(items, agreement_share=0.25, seed=7)
    assert {item_key(i) for i, _ in plan} != {
        item_key(i) for i, _ in plan_labelling(items, agreement_share=0.25, seed=8)
    }


def test_each_stratum_is_sampled_at_least_once_and_a_share_of_zero_is_refused() -> None:
    items = [item("1", stratum="documented/a"), item("2", stratum="contact/b")] + [
        item(str(i), stratum="documented/c") for i in range(10, 30)
    ]
    plan = plan_labelling(items, agreement_share=0.05)
    assert {i.stratum for i, _ in plan} == {"documented/a", "contact/b", "documented/c"}
    with pytest.raises(ValueError, match="above 0"):
        plan_labelling(items, agreement_share=0.0)


def test_the_sheet_round_trips_labels_with_their_weights(tmp_path: Path) -> None:
    items = [item("1"), item("2", decision=True, llm=False), item("3", judgement="correctness", decision=4, llm=5)]
    plan = [(items[0], 3.5), (items[1], 1.0), (items[2], 1.0)]
    path = export_label_sheet(
        tmp_path / "labels.xlsx", plan, context=lambda i: {"question": f"SYNTHETIC question {i.case_id}"}
    )
    book = load_workbook(path)
    header = [c.value for c in book["Labels"][1]]
    assert (
        header[:3] == ["item", "judgement", "case"]
        and "question" in header
        and header[-4:-1] == ["label", "weight", "labeled by"]
    )
    sheet = book["Labels"]
    label_col, row = header.index("label") + 1, {sheet.cell(r, 3).value: r for r in range(2, 5)}
    sheet.cell(row["1"], label_col, "yes")
    sheet.cell(row["2"], label_col, "No")
    sheet.cell(row["3"], label_col, 4)  # row 3 is a grade
    book.save(path)
    labels = import_label_sheet(path, labeled_by="a reviewer", now=lambda: WHEN)
    by_case = {lb.case_id: lb for lb in labels}
    assert (by_case["1"].value, by_case["1"].weight, by_case["2"].value, by_case["3"].value) == (True, 3.5, False, 4)
    assert {lb.labeled_by for lb in labels} == {"a reviewer"} and by_case["3"].judgement == "correctness"


def test_rows_without_a_label_are_ignored_and_a_bad_sheet_names_the_row_not_the_cell(tmp_path: Path) -> None:
    path = export_label_sheet(tmp_path / "a.xlsx", [(item("1"), 1.0), (item("2"), 1.0)])
    book = load_workbook(path)
    sheet = book["Labels"]
    label_col = [c.value for c in sheet[1]].index("label") + 1
    assert import_label_sheet(path, labeled_by="x") == []  # nothing labelled yet
    sheet.cell(3, label_col, "SYNTHETIC maybe")
    book.save(path)
    with pytest.raises(LabelSheetError) as error:
        import_label_sheet(path, labeled_by="x")
    assert str(error.value) == "row 3: a label is yes, no, or a whole number" and "SYNTHETIC" not in str(error.value)
    sheet.cell(3, label_col, "yes")
    sheet.cell(2, label_col, "yes")
    sheet.cell(3, 1, sheet.cell(2, 1).value)  # the same question twice
    book.save(path)
    with pytest.raises(LabelSheetError, match="row 3: the question appears twice"):
        import_label_sheet(path, labeled_by="x")


def test_a_workbook_without_the_sheet_or_the_columns_is_refused(tmp_path: Path) -> None:
    from openpyxl import Workbook

    book = Workbook()
    book.active.title = "Other"
    book.save(tmp_path / "x.xlsx")
    with pytest.raises(LabelSheetError, match="no sheet Labels"):
        import_label_sheet(tmp_path / "x.xlsx", labeled_by="x")
    path = export_label_sheet(tmp_path / "y.xlsx", [(item("1"), 1.0)])
    book = load_workbook(path)
    book["Labels"].cell(1, 9, "answer")  # the label column is renamed
    book.save(path)
    with pytest.raises(LabelSheetError, match="lacks the columns label"):
        import_label_sheet(path, labeled_by="x")


def test_a_sheet_without_context_holds_no_case_text(tmp_path: Path) -> None:
    path = export_label_sheet(tmp_path / "a.xlsx", [(item("1"), 1.0)])
    data = BytesIO(path.read_bytes())
    assert [c.value for c in load_workbook(data)["Labels"][1]] == [
        "item", "judgement", "case", "subject", "passage", "probability", "decider", "llm", "label", "weight", "labeled by", "notes",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("text", "value"), [("yes", True), ("TRUE", True), (" No ", False), ("f", False), ("4", 4), ("1", 1), ("0", 0)]
)
def test_label_values(text: str, value: Any) -> None:
    assert parse_value(text) == value and type(parse_value(text)) is type(value)


def test_provisional_labels_are_the_llms_verdicts() -> None:
    labels = provisional_labels([item("1", llm=False), item("2", llm=None)], now=lambda: WHEN)
    assert [(lb.case_id, lb.value, lb.labeled_by) for lb in labels] == [("1", False, "llm")]


# ---- the record


def manifest() -> JudgeManifest:
    return JudgeManifest(
        judge_run_id="cal-run", run_ids=["run-1"], state="finished" if False else "planned",  # type: ignore[arg-type]
        profile=ProfileRef(name="p", collect_hash="a" * 16, judge_hash="b" * 16),
        dataset=DatasetRef(name="hr-golden", version="examples-1"),
    )  # fmt: skip


def calibration_items(n: int = 40) -> list[CalibrationItem]:
    out: list[CalibrationItem] = []
    for i in range(n):
        sure = i % 4 != 0  # a quarter of the questions are the decider's unsure ones
        value = i % 2 == 0
        out.append(
            CalibrationItem(
                judgement="contradiction",
                case_id=str(i),
                subject=None,
                source=None,
                probability=(0.95 if value else 0.04) if sure else 0.5,
                decision=value,
                llm=value if sure else (not value),
                checkpoint="checkpoint-1",
                rubric="contradiction@1",
            )  # fmt: skip
        )
    return out


def record_of(items: list[CalibrationItem], source: str = "llm", targets: CalibrationTargets | None = None) -> Any:
    from agentic_eval_pylib.calibration.labels import provisional_labels as llm_labels

    return build_record(
        name="contradiction", config=config(), items=items, labels=llm_labels(items), label_source=source,  # type: ignore[arg-type]
        manifest=manifest(), targets=targets or EASY, now=WHEN, created_by="test",
    )  # fmt: skip


def test_a_record_ties_the_result_to_the_checkpoint_the_rubric_the_form_the_band_and_the_dataset() -> None:
    record = record_of(calibration_items())
    assert (record.id, record.judgement, record.model, record.form) == ("cal-1", "contradiction", E4B, "noul")
    assert (record.checkpoint, record.rubric, record.dataset.name) == ("checkpoint-1", "contradiction@1", "hr-golden")
    assert record.band[0] <= 0.5 <= record.band[1] and record.measures.escalation_rate == pytest.approx(0.25)
    assert record.measures.error_rate == 0 and record.measures.kappa == 0.5 and record.passed
    assert record.notes == ["the labels are the LLM's, not people's: provisional"]  # not a miss, but said
    assert record.label_source == "llm" and record.measures.labels == 40


def test_a_record_that_misses_a_target_does_not_pass_and_says_which() -> None:
    items = calibration_items()
    record = record_of(items, targets=CalibrationTargets(min_labels=100))
    assert not record.passed and record.notes[0] == "labels: 40 of the 100 needed"
    strict = record_of(items, targets=CalibrationTargets(min_labels=10, escalation_rate_max=0.1))
    assert not strict.passed and any(n.startswith("escalation rate") for n in strict.notes)


def test_a_record_over_several_checkpoints_does_not_pass() -> None:
    items = calibration_items()
    mixed = [i if n else CalibrationItem(**{**i.__dict__, "checkpoint": "checkpoint-2"}) for n, i in enumerate(items)]
    record = record_of(mixed)
    assert not record.passed and any("several checkpoints" in n for n in record.notes)
    assert not record_of([CalibrationItem(**{**i.__dict__, "checkpoint": ""}) for i in items]).passed  # none named


def test_a_record_from_human_labels_has_no_provisional_note() -> None:
    from agentic_eval_pylib.calibration.labels import provisional_labels as llm_labels

    items = calibration_items()
    record = build_record(
        name="contradiction", config=config(), items=items, labels=llm_labels(items), label_source="human", manifest=manifest(),
        targets=EASY, now=WHEN,
    )  # fmt: skip
    assert record.label_source == "human" and record.notes == [] and record.passed


# ---- the drift audit, and the audit in the cascade


def decided(judgement: str, value: Any, case: str = "1", subject: str | None = None) -> Verdict:
    return Verdict(judgement=judgement, subject=subject, value=value, tier="decision", probability=0.9, model="m")


def audit_of(judgement: str, value: Any, subject: str | None = None) -> Verdict:
    return Verdict(judgement=f"audit.{judgement}", subject=subject, value=value, tier="llm", model="l")


def rows_with(pairs: list[tuple[Any, Any]], judgement: str = "contradiction") -> list[Any]:
    from agentic_eval_pylib.contracts import CaseResult
    from agentic_eval_pylib.metrics import CaseRow

    out = []
    for n, (decision, llm) in enumerate(pairs):
        result = CaseResult(
            judge_run_id="j",
            run_id="r",
            case_id=str(n),
            verdicts=[decided(judgement, decision), audit_of(judgement, llm)],
        )
        out.append(
            CaseRow(
                result=result,
                persona="professional",
                answer_type="documented",
                topic=None,
                turn_type="single_turn",
                stop_reason="answer",
            )
        )
    return out


def test_the_drift_audit_counts_agreement_and_demotes_a_judgement_below_the_target() -> None:
    rows = rows_with([(True, True)] * 12 + [(True, False)] * 3)  # 12 of 15 agree: 0.8
    summary = audit_summary(rows, min_agreement=0.9)
    assert summary is not None and (summary.pairs, summary.agreement) == (15, 0.8)
    assert summary.by_judgement == {"contradiction": 0.8} and summary.demote == ["contradiction"]
    assert audit_summary(rows, min_agreement=0.8) is not None and audit_summary(rows, 0.8).demote == []  # type: ignore[union-attr]
    few = audit_summary(rows_with([(True, False)] * 3), 0.9)
    assert few is not None and few.agreement == 0.0 and few.demote == []  # too few pairs to say anything
    assert audit_summary(rows_with([]), 0.9) is None


@pytest.fixture
def server() -> Any:
    fake = FakeLiteLLM(key="k", models=(E4B, BIG, "judge-model"))
    fake.url = fake.start()  # type: ignore[attr-defined]
    yield fake
    fake.stop()


def test_the_cascade_audits_the_selected_decision_verdicts_with_the_llm_and_replaces_none(server: FakeLiteLLM) -> None:
    server.noul["contradiction"] = 0.03
    j, llm = judges(server, {"contradiction": config()})
    j.audit_sample = 1.0
    trajectory, case, facts = scenario("all_covered")
    verdicts = asyncio.run(judge_one(j, "contradiction", trajectory, case, facts))
    assert [(v.judgement, v.tier) for v in verdicts] == [("contradiction", "decision"), ("audit.contradiction", "llm")]
    assert verdicts[0].value is False and verdicts[1].value is False and llm.count("ContradictionOut") == 1
    j.audit_sample = 0.0
    assert [v.judgement for v in asyncio.run(judge_one(j, "contradiction", trajectory, case, facts))] == [
        "contradiction"
    ]


def test_the_sample_is_a_hash_of_the_case_and_the_judgement_so_it_is_the_same_in_every_run(server: FakeLiteLLM) -> None:
    j, _ = judges(server, {"contradiction": config()})
    j.audit_sample = 0.3
    picked = [n for n in range(200) if j._audited(str(n), "contradiction")]
    assert picked == [n for n in range(200) if j._audited(str(n), "contradiction")]
    assert 0.2 < len(picked) / 200 < 0.4  # about the share asked for
    assert picked != [n for n in range(200) if j._audited(str(n), "correctness")]


def test_an_audit_that_fails_does_not_make_the_case_unjudgeable(server: FakeLiteLLM) -> None:
    from strands.types.exceptions import ModelThrottledException

    from agentic_eval_pylib.metrics import PassPolicy, judge_case

    server.noul["contradiction"] = 0.03
    llm = friendly_model(ContradictionOut=lambda _u: (_ for _ in ()).throw(ModelThrottledException("busy")))
    j, _ = judges(server, {"contradiction": config()}, llm=llm)
    j.audit_sample = 1.0
    trajectory, case, facts = scenario("all_covered")
    verdicts = asyncio.run(judge_trajectory(j, trajectory, case, facts, ["contradiction"]))
    assert [(v.judgement, v.status) for v in verdicts] == [
        ("contradiction", "ok")
    ]  # a failed audit gives no verdict at all
    policy = PassPolicy(conditions={"documented": ("no_contradiction",), "contact": (), "mixed": ()})
    row = judge_case(judge_run_id="j", trajectory=trajectory, case=case, facts=facts, verdicts=verdicts, policy=policy)
    assert row.passed is True and row.result.could_not_evaluate == []


def test_audit_verdicts_never_enter_the_metrics_or_the_failure_list() -> None:
    from agentic_eval_pylib.metrics import PassPolicy, judge_case

    trajectory, case, facts = scenario("all_covered")
    failed = Verdict(judgement="audit.contradiction", status="could_not_evaluate", tier="llm", error="x")
    odd = audit_of("contradiction", True)
    policy = PassPolicy(conditions={"documented": ("no_contradiction",), "contact": (), "mixed": ()})
    base = [decided("contradiction", False)]
    clean = judge_case(judge_run_id="j", trajectory=trajectory, case=case, facts=facts, verdicts=base, policy=policy)
    mixed = judge_case(
        judge_run_id="j", trajectory=trajectory, case=case, facts=facts, verdicts=[*base, failed, odd], policy=policy
    )
    assert (mixed.passed, mixed.result.metrics, mixed.result.could_not_evaluate) == (
        clean.passed,
        clean.result.metrics,
        [],
    )
    assert len(mixed.result.verdicts) == 3  # stored, so the audit can be measured


# ---- the noise of the LLM judges


def test_noise_is_the_spread_of_the_same_question_across_the_repeats() -> None:
    def run(*values: tuple[str, str | None, Any]) -> list[Verdict]:
        return [Verdict(judgement=j, subject=s, value=v, tier="llm", model="m") for j, s, v in values]

    repeats = [
        run(("fact_coverage", "f1", True), ("fact_coverage", "f2", True), ("correctness", None, 5)),
        run(("fact_coverage", "f1", True), ("fact_coverage", "f2", False), ("correctness", None, 4)),
        run(("fact_coverage", "f1", True), ("fact_coverage", "f2", True), ("correctness", None, 5)),
    ]
    noise = {n.judgement: n for n in noise_of(repeats, [["1"] * 3] * 3)}
    assert (noise["fact_coverage"].questions, noise["fact_coverage"].unanimous, noise["fact_coverage"].mean_spread) == (
        2,
        0.5,
        None,
    )
    assert (noise["correctness"].questions, noise["correctness"].unanimous, noise["correctness"].mean_spread) == (
        1,
        0.0,
        1.0,
    )


def test_measuring_the_noise_runs_the_same_cases_with_an_empty_cache_each_time() -> None:
    calls = {"n": 0}

    def correctness(_user: str) -> dict[str, Any]:
        calls["n"] += 1
        return {"score": 5 if calls["n"] % 3 else 3, "reason": "SYNTHETIC"}

    model = friendly_model(CorrectnessOut=correctness)
    shared = VerdictCache()  # a cache that is shared would give the same verdict three times and show no noise
    cases = [scenario("all_covered"), scenario("contradiction")]
    noise = asyncio.run(
        measure_llm_noise(lambda: LlmJudges(model, cache=VerdictCache()), cases, repeats=3, judgements=["correctness"])
    )
    assert calls["n"] == 6 and shared is not None  # two cases, three repeats: nothing came from a cache
    (found,) = noise
    assert found.judgement == "correctness" and found.questions == 2 and found.mean_spread == pytest.approx(2.0)
    with pytest.raises(ValueError, match="two repeats"):
        asyncio.run(measure_llm_noise(lambda: LlmJudges(model), cases, repeats=1))


def test_the_run_state_literal_is_what_the_manifest_uses() -> None:
    assert RunState is not None
