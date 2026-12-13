"""Fact extraction and the review loop: guards, the extractor, the plan, the review sheet, and an end-to-end pass."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook, load_workbook

from agentic_eval_pylib.contracts import Case
from agentic_eval_pylib.contracts.base import text_hash
from agentic_eval_pylib.dataset import exclude_cases, freeze, import_workbook, review_status
from agentic_eval_pylib.extraction import (
    ExtractionFailed,
    ExtractionInvalid,
    FactExtractor,
    ReviewSheetError,
    accept_cases,
    dedupe_facts,
    export_review_sheet,
    extract_version,
    import_review_sheet,
    packaged_facts_prompt,
    plan_extraction,
    select_sample,
    validate_extraction,
)
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.fake_fact_model import ScriptedFactModel
from agentic_eval_pylib.testing.synthetic import corrected_rows, synthetic_rows, write_synthetic_workbook

NAME = "hr-golden"
WHEN = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
PROMPT_TEXT, PROMPT_REF = packaged_facts_prompt()


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(LocalBackend(tmp_path / "store"))


def draft(
    store: Store,
    tmp_path: Path,
    version: str = "v1",
    *,
    rows: list[dict[str, str]] | None = None,
    count: int = 4,
    **kw: Any,
) -> None:
    path = write_synthetic_workbook(tmp_path / f"{version}.xlsx", rows=rows, count=count)
    import_workbook(store, path, name=NAME, version=version, created_by="tester", created_at=WHEN, **kw)


def extractor(model: ScriptedFactModel | None = None, attempts: int = 2) -> tuple[FactExtractor, ScriptedFactModel]:
    fake = model or ScriptedFactModel()
    return FactExtractor(fake, PROMPT_TEXT, PROMPT_REF, attempts=attempts), fake


def run(store: Store, version: str, ex: FactExtractor, **kw: Any) -> Any:
    return asyncio.run(extract_version(store, NAME, version, ex, **kw))


# ---- guards


def test_dedupe_numbers_the_distinct_facts() -> None:
    facts = dedupe_facts(["Fact  one.", "fact one", "  ", "Fact two", "FACT ONE!"])
    assert [(f.id, f.text) for f in facts] == [("f1", "Fact one."), ("f2", "Fact two")]


def test_validate_accepts_each_answer_type() -> None:
    doc = validate_extraction({"facts": ["a", "b"], "answer_type": "documented", "expected_department": "ignored"})
    assert doc.expected_department is None and [f.id for f in doc.facts] == ["f1", "f2"]
    contact = validate_extraction({"facts": [], "answer_type": "contact", "expected_department": " Example  Team "})
    assert contact.expected_department == "Example Team" and contact.facts == []
    mixed = validate_extraction({"facts": ["a"], "answer_type": "mixed", "expected_department": "Example Team"})
    assert mixed.answer_type == "mixed"


@pytest.mark.parametrize(
    ("raw", "rule"),
    [
        ({"facts": ["a"], "answer_type": "other"}, "answer_type must be one of"),
        ({"facts": ["a"], "answer_type": "contact"}, "contact needs expected_department"),
        ({"facts": ["a"], "answer_type": "mixed", "expected_department": " "}, "mixed needs expected_department"),
        ({"facts": "a", "answer_type": "documented"}, "facts must be a list"),
        ({"facts": [" ", ""], "answer_type": "documented"}, "documented needs at least one fact"),
        ({"facts": [], "answer_type": "mixed", "expected_department": "Team"}, "mixed needs at least one fact"),
    ],
)
def test_validate_refuses_each_broken_rule(raw: dict[str, Any], rule: str) -> None:
    with pytest.raises(ExtractionInvalid, match=rule):
        validate_extraction(raw)


def test_validation_messages_do_not_repeat_the_output() -> None:
    with pytest.raises(ExtractionInvalid) as caught:
        validate_extraction({"facts": ["SYNTHETIC-SECRET"], "answer_type": "SYNTHETIC-SECRET"})
    assert "SYNTHETIC-SECRET" not in str(caught.value)


# ---- the extractor


def case_of(n: int = 1, golden: str = "SYNTHETIC one. SYNTHETIC two.") -> Case:
    return Case(id=str(n), persona="manager", user_query=f"SYNTHETIC question {n}", golden_answer=golden)


def test_extract_case_records_hash_prompt_and_model() -> None:
    ex, fake = extractor()
    got = asyncio.run(ex.extract_case(case_of()))
    assert got.case_id == "1" and got.golden_answer_hash == text_hash("SYNTHETIC one. SYNTHETIC two.")
    assert [f.text for f in got.facts] == ["SYNTHETIC one", "SYNTHETIC two"] and got.reviewed is False
    assert got.extracted_with == PROMPT_REF and got.extracted_with.source == "fallback"
    assert got.model == "fake-fact-model" and all(f.review == "proposed" for f in got.facts)
    system, user = fake.calls[0]
    assert (
        system == PROMPT_TEXT
        and user == "Question:\nSYNTHETIC question 1\n\nGolden answer:\nSYNTHETIC one. SYNTHETIC two."
    )


def test_a_second_attempt_tells_the_model_what_was_wrong() -> None:
    bad = {"facts": ["a"], "answer_type": "contact"}
    ex, fake = extractor(ScriptedFactModel([bad]))
    got = asyncio.run(ex.extract_case(case_of()))
    assert got.answer_type == "documented" and len(fake.calls) == 2
    assert "Your previous output was invalid: answer_type contact needs expected_department" in fake.calls[1][1]


def test_it_gives_up_after_the_attempts_without_showing_content() -> None:
    bad = {"facts": ["SYNTHETIC-SECRET"], "answer_type": "contact"}
    ex, fake = extractor(ScriptedFactModel([bad, bad]), attempts=2)
    with pytest.raises(ExtractionFailed) as caught:
        asyncio.run(ex.extract_case(case_of()))
    assert caught.value.case_id == "1" and "needs expected_department" in caught.value.reason
    assert "SYNTHETIC-SECRET" not in str(caught.value) and len(fake.calls) == 2


def test_the_model_can_raise_invalid_itself() -> None:
    ex, _ = extractor(ScriptedFactModel([ExtractionInvalid("no structured output")]))
    assert asyncio.run(ex.extract_case(case_of())).answer_type == "documented"


def test_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError):
        FactExtractor(ScriptedFactModel(), PROMPT_TEXT, PROMPT_REF, attempts=0)


def test_the_packaged_prompt_is_the_fallback_copy() -> None:
    assert "atomic" in PROMPT_TEXT and PROMPT_REF.name == "hr.facts"
    assert PROMPT_REF.sha256 == text_hash(PROMPT_TEXT) and PROMPT_REF.version is None


# ---- extracting a version


def test_a_draft_is_extracted_in_case_order(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path, count=4)
    ex, fake = extractor()
    result = run(store, "v1", ex)
    assert result.extracted == ("1", "2", "3", "4") and result.copied == () and result.failed == {}
    facts = store.read_reference_facts(NAME, "v1")
    assert [f.case_id for f in facts] == ["1", "2", "3", "4"] and len(fake.calls) == 4


def test_a_second_run_extracts_nothing(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path)
    ex, fake = extractor()
    run(store, "v1", ex)
    again = run(store, "v1", ex)
    assert again.extracted == () and again.kept == ("1", "2", "3", "4") and len(fake.calls) == 4


def test_force_re_extracts_unreviewed_but_never_reviewed(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path)
    ex, fake = extractor()
    run(store, "v1", ex)
    accept_cases(store, NAME, "v1", ["2"], reviewer="Reviewer", reviewed_at=WHEN)
    forced = run(store, "v1", ex, force=True)
    assert forced.extracted == ("1", "3", "4") and forced.kept == ("2",) and len(fake.calls) == 7
    assert [f.reviewed for f in store.read_reference_facts(NAME, "v1")] == [False, True, False, False]


def test_excluded_cases_are_not_extracted(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path)
    exclude_cases(store, NAME, "v1", {"3": "SYNTHETIC reason"})
    ex, fake = extractor()
    assert run(store, "v1", ex).extracted == ("1", "2", "4") and len(fake.calls) == 3


def test_one_failing_case_does_not_stop_the_others(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path)
    bad = {"facts": ["a"], "answer_type": "contact"}
    ex, _ = extractor(ScriptedFactModel([bad, bad]), attempts=2)  # case 1 fails both attempts
    result = run(store, "v1", ex, concurrency=1)
    assert result.extracted == ("2", "3", "4") and list(result.failed) == ["1"]
    assert [f.case_id for f in store.read_reference_facts(NAME, "v1")] == ["2", "3", "4"]
    fixed = run(store, "v1", extractor()[0])  # the next run picks up the failed case
    assert fixed.extracted == ("1",) and fixed.kept == ("2", "3", "4")


def test_an_infrastructure_error_keeps_the_progress_and_propagates(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path)
    ex, _ = extractor(ScriptedFactModel([{"facts": ["a"], "answer_type": "documented"}, RuntimeError("gateway down")]))
    with pytest.raises(RuntimeError, match="gateway down"):
        run(store, "v1", ex, concurrency=1)
    saved = [f.case_id for f in store.read_reference_facts(NAME, "v1")]
    assert "1" in saved and "2" not in saved  # the progress before the error is kept, the failed case is not


def test_concurrency_is_bounded(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path, count=8)
    ex, fake = extractor(ScriptedFactModel(delay_s=0.02))
    run(store, "v1", ex, concurrency=3)
    assert 1 < fake.max_in_flight <= 3


def test_concurrency_must_be_positive(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path)
    with pytest.raises(ValueError):
        run(store, "v1", extractor()[0], concurrency=0)


# ---- a corrected version copies what did not change


def frozen_v1(store: Store, tmp_path: Path, count: int = 6) -> None:
    draft(store, tmp_path, count=count)
    ex, _ = extractor()
    run(store, "v1", ex)
    accept_cases(store, NAME, "v1", [c.id for c in store.read_cases(NAME, "v1")], reviewer="Reviewer", reviewed_at=WHEN)
    freeze(store, NAME, "v1")


def test_unchanged_cases_are_copied_from_the_parent(store: Store, tmp_path: Path) -> None:
    frozen_v1(store, tmp_path)
    rows = corrected_rows(synthetic_rows(6), {"2": "SYNTHETIC new answer two. SYNTHETIC extra."})
    rows = rows[:5] + synthetic_rows(1, start=7)  # case 6 removed, case 7 added
    draft(store, tmp_path, "v2", rows=rows, parent_version="v1")
    plan = plan_extraction(store, NAME, "v2")
    assert sorted(plan.copy) == ["1", "3", "4", "5"] and plan.extract == ("2", "7") and plan.keep == {}
    ex, fake = extractor()
    result = run(store, "v2", ex)
    assert result.copied == ("1", "3", "4", "5") and result.extracted == ("2", "7") and len(fake.calls) == 2
    parent = {f.case_id: f for f in store.read_reference_facts(NAME, "v1")}
    child = {f.case_id: f for f in store.read_reference_facts(NAME, "v2")}
    assert child["3"] == parent["3"] and child["3"].reviewed and child["2"].reviewed is False
    assert child["2"].golden_answer_hash != parent["2"].golden_answer_hash


def test_exclusions_of_unchanged_cases_are_carried_over(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path, count=3)
    run(store, "v1", extractor()[0])
    exclude_cases(store, NAME, "v1", {"2": "SYNTHETIC: under legal review"})
    accept_cases(store, NAME, "v1", ["1", "3"], reviewer="Reviewer", reviewed_at=WHEN)
    freeze(store, NAME, "v1")
    draft(store, tmp_path, "v2", count=3, parent_version="v1")
    ex, fake = extractor()
    result = run(store, "v2", ex)
    assert result.carried_exclusions == ("2",) and result.copied == ("1", "3") and fake.calls == []
    assert store.read_dataset_version(NAME, "v2").excluded == {"2": "SYNTHETIC: under legal review"}


# ---- sampling and the review sheet


def test_the_sample_is_stable_for_a_seed_and_differs_between_seeds() -> None:
    ids = [str(i) for i in range(1, 41)]
    first = select_sample(ids, 8, seed=7)
    assert first == select_sample(list(reversed(ids)), 8, seed=7) and len(first) == 8 and first == sorted(first)
    assert first != select_sample(ids, 8, seed=8)
    assert select_sample(ids, 99) == sorted(ids) and select_sample(ids, 0) == []


def extracted_version(store: Store, tmp_path: Path, count: int = 4) -> None:
    draft(store, tmp_path, count=count)
    run(store, "v1", extractor()[0])


def edit_sheet(path: Path, edit: Any) -> None:
    workbook = load_workbook(path)
    edit(workbook.worksheets[0])
    workbook.save(path)


def test_export_writes_one_row_per_live_fact(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path)
    summary = export_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx")
    assert (summary.cases, summary.rows) == (4, 8)  # two sentences in each synthetic answer
    sheet = load_workbook(tmp_path / "review.xlsx", read_only=True).worksheets[0]
    rows = list(sheet.iter_rows(values_only=True))
    assert rows[0] == (
        "case id",
        "user query",
        "golden answer",
        "answer type",
        "expected department",
        "fact id",
        "fact",
        "delete",
    )
    assert rows[1][0] == "1" and rows[1][5] == "f1" and rows[2][5] == "f2"


def test_export_a_sample_or_the_unreviewed_or_named_cases(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path, count=10)
    assert export_review_sheet(store, NAME, "v1", tmp_path / "a.xlsx", sample=3, seed=7).cases == 3
    chosen = select_sample([str(i) for i in range(1, 11)], 3, seed=7)
    sheet = load_workbook(tmp_path / "a.xlsx", read_only=True).worksheets[0]
    assert sorted({r[0] for r in sheet.iter_rows(min_row=2, values_only=True)}) == chosen
    accept_cases(store, NAME, "v1", ["1", "2"], reviewer="R", reviewed_at=WHEN)
    assert export_review_sheet(store, NAME, "v1", tmp_path / "b.xlsx", only_unreviewed=True).cases == 8
    assert export_review_sheet(store, NAME, "v1", tmp_path / "c.xlsx", case_ids=["4", "5"]).cases == 2
    with pytest.raises(ReviewSheetError, match="no extracted facts"):
        export_review_sheet(store, NAME, "v1", tmp_path / "d.xlsx", case_ids=["99"])


def test_the_review_round_trip(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path)
    sheet_path = tmp_path / "review.xlsx"
    export_review_sheet(store, NAME, "v1", sheet_path)

    def edit(sheet: Any) -> None:
        # case 1 has facts f1, f2: edit f1, delete f2, add a new fact
        sheet["G2"] = "SYNTHETIC edited fact"
        sheet["H3"] = "x"
        sheet.append(["1", "", "", "documented", "", None, "SYNTHETIC added fact", None])
        # case 2: only the answer type changes
        for row in sheet.iter_rows(min_row=2):
            if row[0].value == "2":
                row[3].value, row[4].value = "mixed", "SYNTHETIC Department"
        # case 3: remove the row of f2 from the sheet; case 4 is left out of the sheet altogether
        for index in range(sheet.max_row, 1, -1):
            if sheet.cell(index, 1).value == "3" and sheet.cell(index, 6).value == "f2":
                sheet.delete_rows(index)
            if sheet.cell(index, 1).value == "4":
                sheet.delete_rows(index)

    edit_sheet(sheet_path, edit)
    summary = import_review_sheet(store, NAME, "v1", sheet_path, reviewer="Reviewer One", reviewed_at=WHEN)
    assert summary.cases == ("1", "2", "3") and (summary.edited, summary.deleted, summary.added) == (1, 2, 1)
    assert summary.accepted == 3  # f1 and f2 of case 2, f1 of case 3
    facts = {f.case_id: f for f in store.read_reference_facts(NAME, "v1")}
    one = facts["1"]
    assert [(f.id, f.review) for f in one.facts] == [("f1", "edited"), ("f2", "deleted"), ("f3", "edited")]
    assert one.facts[0].text == "SYNTHETIC edited fact" and one.facts[2].text == "SYNTHETIC added fact"
    assert one.reviewed and one.reviewed_by == "Reviewer One" and one.reviewed_at == WHEN
    assert facts["2"].answer_type == "mixed" and facts["2"].expected_department == "SYNTHETIC Department"
    assert [(f.id, f.review) for f in facts["3"].facts] == [("f1", "accepted"), ("f2", "deleted")]
    assert facts["4"].reviewed is False and all(f.review == "proposed" for f in facts["4"].facts)
    # the next export shows only the live facts, with their ids unchanged
    export_review_sheet(store, NAME, "v1", tmp_path / "second.xlsx", case_ids=["1"])
    rows = list(
        load_workbook(tmp_path / "second.xlsx", read_only=True).worksheets[0].iter_rows(min_row=2, values_only=True)
    )
    assert [r[5] for r in rows] == ["f1", "f3"]


def test_an_untouched_sheet_accepts_everything(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path)
    export_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx")
    summary = import_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx", reviewer="R", reviewed_at=WHEN)
    assert (summary.accepted, summary.edited, summary.deleted, summary.added) == (8, 0, 0, 0)
    assert review_status(store, NAME, "v1").complete


def test_a_problem_anywhere_writes_nothing(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path)
    before = store.read_reference_facts(NAME, "v1")
    sheet_path = tmp_path / "review.xlsx"
    # rows: case 1 = 2-3, case 2 = 4-5, case 3 = 6-7, case 4 = 8-9
    problems = {
        "golden answer in the sheet differs": lambda s: s.__setitem__("C5", "SYNTHETIC a different golden answer"),
        "unknown fact id f9": lambda s: s.__setitem__("F5", "f9"),
        "answer type must be one of": lambda s: (s.__setitem__("D4", "invented"), s.__setitem__("D5", "invented")),
        "needs an expected department": lambda s: (s.__setitem__("D4", "contact"), s.__setitem__("D5", "contact")),
        "rows disagree on answer type": lambda s: s.__setitem__("D5", "mixed"),
        "more than one row": lambda s: s.__setitem__("F7", "f1"),
        "case 99 has no extracted facts": lambda s: s.__setitem__("A5", "99"),
    }
    for message, edit in problems.items():
        export_review_sheet(store, NAME, "v1", sheet_path)
        edit_sheet(sheet_path, lambda sheet, edit=edit: edit(sheet))  # type: ignore[misc]
        with pytest.raises(
            ReviewSheetError, match=message.replace("rows disagree on answer type", "disagree on answer type")
        ):
            import_review_sheet(store, NAME, "v1", sheet_path, reviewer="R", reviewed_at=WHEN)
        assert store.read_reference_facts(NAME, "v1") == before, message


def test_a_documented_case_cannot_lose_all_its_facts(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path, count=1)
    export_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx")
    edit_sheet(tmp_path / "review.xlsx", lambda s: (s.__setitem__("H2", "x"), s.__setitem__("H3", "x")))
    with pytest.raises(ReviewSheetError, match="case 1"):
        import_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx", reviewer="R")


def test_review_errors_never_repeat_cell_text(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path, count=1)
    export_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx")
    edit_sheet(
        tmp_path / "review.xlsx",
        lambda s: (s.__setitem__("G2", "SYNTHETIC-SECRET-FACT"), s.__setitem__("C2", "SYNTHETIC-SECRET-ANSWER")),
    )
    with pytest.raises(ReviewSheetError) as caught:
        import_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx", reviewer="R")
    assert "SYNTHETIC-SECRET" not in str(caught.value)


def test_not_a_review_sheet_and_a_missing_reviewer(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path)
    other = Workbook()
    other.active.append(["case id", "fact"])  # type: ignore[union-attr]
    other.save(tmp_path / "other.xlsx")
    with pytest.raises(ReviewSheetError, match="missing column"):
        import_review_sheet(store, NAME, "v1", tmp_path / "other.xlsx", reviewer="R")
    export_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx")
    with pytest.raises(ReviewSheetError, match="reviewer"):
        import_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx", reviewer=" ")


def test_accept_cases_records_the_decision(store: Store, tmp_path: Path) -> None:
    extracted_version(store, tmp_path)
    exclude_cases(store, NAME, "v1", {"4": "SYNTHETIC reason"})
    assert accept_cases(store, NAME, "v1", ["1", "2", "4"], reviewer="Reviewer", reviewed_at=WHEN) == 2
    facts = {f.case_id: f for f in store.read_reference_facts(NAME, "v1")}
    assert facts["1"].reviewed and facts["1"].reviewed_by == "Reviewer" and facts["1"].reviewed_at == WHEN
    assert all(f.review == "accepted" for f in facts["1"].facts) and facts["3"].reviewed is False
    assert facts["4"].reviewed is False  # excluded cases are left alone
    assert accept_cases(store, NAME, "v1", ["1"], reviewer="Someone Else") == 0  # already reviewed
    assert store.read_reference_facts(NAME, "v1")[0].reviewed_by == "Reviewer"
    with pytest.raises(ReviewSheetError, match="no extracted facts"):
        accept_cases(store, NAME, "v1", ["99"], reviewer="R")


# ---- end to end


def test_import_extract_review_freeze_and_a_corrected_child(store: Store, tmp_path: Path) -> None:
    draft(store, tmp_path, count=5)
    ex, fake = extractor()
    assert run(store, "v1", ex).extracted == ("1", "2", "3", "4", "5")
    export_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx", sample=2, seed=7)
    import_review_sheet(store, NAME, "v1", tmp_path / "review.xlsx", reviewer="Reviewer", reviewed_at=WHEN)
    assert not review_status(store, NAME, "v1").complete  # only the sample is reviewed
    accept_cases(store, NAME, "v1", [c.id for c in store.read_cases(NAME, "v1")], reviewer="Reviewer", reviewed_at=WHEN)
    assert review_status(store, NAME, "v1").complete
    assert freeze(store, NAME, "v1").status == "frozen"
    rows = corrected_rows(synthetic_rows(5), {"3": "SYNTHETIC corrected answer. It adds a fact."})
    draft(store, tmp_path, "v2", rows=rows, parent_version="v1")
    calls_before = len(fake.calls)
    result = run(store, "v2", ex)
    assert result.copied == ("1", "2", "4", "5") and result.extracted == ("3",) and len(fake.calls) == calls_before + 1
    assert [c.case_id for c in store.read_changes(NAME, "v2")] == ["3"]


# ---- the gateway model


def test_a_model_that_returns_no_structured_output_is_an_invalid_extraction() -> None:
    from agentic_eval_pylib.extraction import GatewayFactModel
    from agentic_eval_pylib.llm import GatewaySettings
    from agentic_eval_pylib.testing import FakeLiteLLM

    server = FakeLiteLLM(key="synthetic-key")  # its chat route answers plain text and never calls the tool
    url = server.start()
    try:
        settings = GatewaySettings.from_env(base_url=url, key_env="K", environ={"K": "synthetic-key"})
        model = GatewayFactModel(settings, "fake-model")
        assert model.model_name == "fake-model"
        with pytest.raises(ExtractionInvalid):
            asyncio.run(model.extract("system", "Question:\nq\n\nGolden answer:\na"))
    finally:
        server.stop()
