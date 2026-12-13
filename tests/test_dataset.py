"""Datasets: the workbook loader, versions, the diff, review, freeze and the change log."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from openpyxl import Workbook

from agentic_eval_pylib.contracts import Case, DatasetVersion, Fact, ReferenceFacts
from agentic_eval_pylib.dataset import (
    CaseLoadError,
    ChangeLogMismatch,
    DatasetError,
    NotReviewed,
    dataset_content_hash,
    diff_cases,
    diff_versions,
    exclude_cases,
    freeze,
    import_workbook,
    load_cases,
    load_change_log,
    mark_reviewed,
    review_status,
    stored_content_hash,
    verify_frozen,
)
from agentic_eval_pylib.store import AlreadyExists, LocalBackend, Store
from agentic_eval_pylib.testing.synthetic import corrected_rows, synthetic_rows, write_synthetic_workbook

NAME = "hr-golden"
WHEN = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(LocalBackend(tmp_path / "store"))


def workbook(tmp_path: Path, name: str = "golden.xlsx", **kw: object) -> Path:
    return write_synthetic_workbook(tmp_path / name, **kw)  # type: ignore[arg-type]


def raw_workbook(tmp_path: Path, rows: list[list[object]], name: str = "raw.xlsx") -> Path:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    wb.save(tmp_path / name)
    return tmp_path / name


def review_all(store: Store, version: str, *, skip: set[str] = frozenset()) -> None:  # type: ignore[assignment]
    facts = [
        ReferenceFacts(
            case_id=c.id,
            golden_answer_hash=c.golden_answer_hash,
            answer_type="documented",
            facts=[Fact(id="f1", text="SYNTHETIC fact", review="accepted")],
            reviewed=True,
        )
        for c in store.read_cases(NAME, version)
        if c.id not in skip
    ]
    store.write_reference_facts(NAME, version, facts)


def import_draft(store: Store, path: Path, version: str, **kw: object) -> None:
    import_workbook(store, path, name=NAME, version=version, created_by="tester", created_at=WHEN, **kw)  # type: ignore[arg-type]


def frozen_parent(store: Store, tmp_path: Path, version: str = "v1", count: int = 10) -> Path:
    path = workbook(tmp_path, f"{version}.xlsx", count=count)
    import_draft(store, path, version)
    review_all(store, version)
    freeze(store, NAME, version)
    return path


# ---- the loader


def test_load_cases_reads_the_contract(tmp_path: Path) -> None:
    cases = load_cases(workbook(tmp_path))
    assert len(cases) == 10
    assert cases[0].id == "1" and cases[0].persona == "manager" and cases[0].user_query == "SYNTHETIC question 1"
    assert cases[0].expected_sources == ["SYNTHETIC-doc-1.pdf", "SYNTHETIC-doc-2.pdf"]
    assert cases[2].expected_sources == []  # id 3 has no sources


def test_a_case_without_an_id_is_named_after_its_row(tmp_path: Path) -> None:
    cases = load_cases(workbook(tmp_path, id_column=False, count=3))
    assert [c.id for c in cases] == ["row-2", "row-3", "row-4"]


def test_headers_match_without_case_or_extra_spaces_and_blank_rows_are_skipped(tmp_path: Path) -> None:
    path = raw_workbook(
        tmp_path,
        [
            ["  User  Query ", "PERSONA", "Golden Answer", "Topic"],
            ["SYNTHETIC  q   one", "Craft", "SYNTHETIC a", "leave"],
            [None, None, None, None],
            ["SYNTHETIC q two", "executive", "SYNTHETIC b", None],
        ],
    )
    cases = load_cases(path)
    assert [(c.id, c.persona, c.user_query, c.topic) for c in cases] == [
        ("row-2", "craft", "SYNTHETIC q one", "leave"),
        ("row-4", "executive", "SYNTHETIC q two", None),
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "empty"),
        ([["user query", "persona"]], "missing required column"),
        ([["user query", "persona", "golden answer"]], "no cases"),
        ([["user query", "persona", "golden answer"], ["q", "", "a"]], "row 2: empty persona"),
        ([["user query", "persona", "golden answer"], ["q", "wizard", "a"]], "row 2: unknown persona"),
        ([["user query", "persona", "golden answer"], ["q", "manager", ""]], "row 2: empty golden answer"),
        ([["user query", "persona", "golden answer", "id"], ["q", "manager", "a", "bad id!"]], "row 2: id"),
        (
            [["user query", "persona", "golden answer", "id"], ["q", "manager", "a", "x"], ["q", "manager", "a", "x"]],
            "row 3: duplicate id",
        ),
    ],
)
def test_bad_sheets_are_refused_with_a_row_and_a_column(tmp_path: Path, rows: list[list[object]], message: str) -> None:
    with pytest.raises(CaseLoadError, match=message):
        load_cases(raw_workbook(tmp_path, rows))


def test_error_messages_never_repeat_a_cell(tmp_path: Path) -> None:
    secret = "SYNTHETIC-SECRET-CELL-TEXT"
    for rows in (
        [["user query", "persona", "golden answer", "id"], [secret, "wizard-" + secret, "a", "x"]],
        [["user query", "persona", "golden answer", "id"], ["q", "manager", "a", secret + " bad id"]],
        [["user query", "persona", "golden answer", "id"], ["q", "manager", "a", "x"], [secret, "manager", "a", "x"]],
    ):
        with pytest.raises(CaseLoadError) as caught:
            load_cases(raw_workbook(tmp_path, rows))
        assert secret not in str(caught.value)


def test_load_change_log(tmp_path: Path) -> None:
    path = workbook(tmp_path, change_log=[("1", "SYNTHETIC reason a"), ("2", "SYNTHETIC reason b"), ("2", "another")])
    changes = load_change_log(path)
    assert [(c.case_id, c.kind, c.reason) for c in changes] == [
        ("1", "changed", "SYNTHETIC reason a"),
        ("2", "changed", "SYNTHETIC reason b"),
        ("2", "changed", "another"),
    ]


def test_change_log_needs_its_sheet_and_columns(tmp_path: Path) -> None:
    with pytest.raises(CaseLoadError, match="no sheet named"):
        load_change_log(workbook(tmp_path))
    path = raw_workbook(tmp_path, [["id", "reason"], ["1", "x"]], name="log.xlsx")
    with pytest.raises(CaseLoadError, match="no sheet named"):
        load_change_log(path)


# ---- the diff and the hash


def make_cases(answers: dict[str, str]) -> list[Case]:
    return [Case(id=i, persona="manager", user_query=f"SYNTHETIC q {i}", golden_answer=a) for i, a in answers.items()]


def test_diff_cases() -> None:
    old = make_cases({"1": "a", "2": "b", "3": "c", "4": "d"})
    new = make_cases({"1": "a", "2": "B", "3": "c", "5": "e"})
    new[2] = new[2].model_copy(update={"topic": "leave"})  # only the topic differs
    diff = diff_cases(old, new)
    assert diff.added == ("5",) and diff.removed == ("4",)
    assert diff.changed == ("2", "3") and diff.unchanged == ("1",)
    assert diff.answer_changed == ("2",)  # case 3 changed but needs no new facts


def test_the_content_hash_ignores_order_and_changes_with_content() -> None:
    cases = make_cases({"1": "a", "2": "b"})
    assert dataset_content_hash(cases) == dataset_content_hash(list(reversed(cases)))
    assert len(dataset_content_hash(cases)) == 64
    assert dataset_content_hash(cases) != dataset_content_hash(make_cases({"1": "a", "2": "B"}))
    assert dataset_content_hash(cases) != dataset_content_hash(cases, excluded={"1": "why"})


# ---- import


def test_import_makes_a_draft_with_the_source_kept(store: Store, tmp_path: Path) -> None:
    path = workbook(tmp_path)
    result = import_workbook(store, path, name=NAME, version="examples-1", created_by="tester", created_at=WHEN)
    stored = store.read_dataset_version(NAME, "examples-1")
    assert stored == result.dataset
    assert stored.status == "draft" and stored.case_count == 10 and stored.content_hash is None
    assert stored.parent_version is None and stored.created_by == "tester"
    assert len(stored.source_sha256 or "") == 64
    assert store.read_cases(NAME, "examples-1") == result.cases
    assert store.list_dataset_sources(NAME, "examples-1") == ["golden.xlsx"]
    assert store.read_dataset_source(NAME, "examples-1", "golden.xlsx") == path.read_bytes()
    assert result.diff is None and result.changes == []


def test_an_existing_version_is_never_overwritten(store: Store, tmp_path: Path) -> None:
    path = workbook(tmp_path)
    import_draft(store, path, "v1")
    with pytest.raises(DatasetError, match="already exists"):
        import_draft(store, path, "v1")


def test_a_bad_workbook_writes_nothing(store: Store, tmp_path: Path) -> None:
    with pytest.raises(CaseLoadError):
        import_draft(store, raw_workbook(tmp_path, [["user query"]]), "v1")
    assert store.list_dataset_versions(NAME) == []


def test_a_change_log_needs_a_parent(store: Store, tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="needs a parent"):
        import_draft(store, workbook(tmp_path, change_log=[("1", "why")]), "v1", change_log_sheet="Change Log")


# ---- review and freeze


def test_freeze_needs_reviewed_facts_or_an_exclusion(store: Store, tmp_path: Path) -> None:
    import_draft(store, workbook(tmp_path, count=4), "v1")
    status = review_status(store, NAME, "v1")
    assert (status.total, status.reviewed, status.excluded) == (4, 0, 0) and status.missing == ("1", "2", "3", "4")
    with pytest.raises(NotReviewed) as caught:
        freeze(store, NAME, "v1")
    assert caught.value.missing == ["1", "2", "3", "4"] and "SYNTHETIC" not in str(caught.value)
    review_all(store, "v1", skip={"3", "4"})
    exclude_cases(store, NAME, "v1", {"3": "SYNTHETIC: answer under legal review"})
    with pytest.raises(NotReviewed) as caught:
        freeze(store, NAME, "v1")
    assert caught.value.missing == ["4"]
    exclude_cases(store, NAME, "v1", {"4": "SYNTHETIC: not a policy question"})
    frozen = freeze(store, NAME, "v1")
    assert frozen.status == "frozen" and len(frozen.content_hash or "") == 64
    assert set(frozen.excluded) == {"3", "4"}


def test_unreviewed_facts_do_not_count(store: Store, tmp_path: Path) -> None:
    import_draft(store, workbook(tmp_path, count=2), "v1")
    cases = store.read_cases(NAME, "v1")
    store.write_reference_facts(
        NAME,
        "v1",
        [
            ReferenceFacts(
                case_id=c.id,
                golden_answer_hash=c.golden_answer_hash,
                answer_type="documented",
                facts=[Fact(id="f1", text="SYNTHETIC")],
                reviewed=False,
            )
            for c in cases
        ],
    )
    assert review_status(store, NAME, "v1").missing == ("1", "2")


def test_facts_for_an_older_answer_are_stale(store: Store, tmp_path: Path) -> None:
    import_draft(store, workbook(tmp_path, count=2), "v1")
    store.write_reference_facts(
        NAME,
        "v1",
        [
            ReferenceFacts(
                case_id="1",
                golden_answer_hash="0" * 16,
                answer_type="documented",
                facts=[Fact(id="f1", text="SYNTHETIC")],
                reviewed=True,
            ),
            ReferenceFacts(
                case_id="2",
                golden_answer_hash=store.read_cases(NAME, "v1")[1].golden_answer_hash,
                answer_type="documented",
                facts=[Fact(id="f1", text="SYNTHETIC")],
                reviewed=True,
            ),
        ],
    )
    status = review_status(store, NAME, "v1")
    assert status.stale == ("1",) and status.reviewed == 1 and not status.complete
    with pytest.raises(NotReviewed) as caught:
        mark_reviewed(store, NAME, "v1")
    assert caught.value.stale == ["1"]


def test_exclusions_need_known_cases_and_a_reason(store: Store, tmp_path: Path) -> None:
    import_draft(store, workbook(tmp_path, count=2), "v1")
    with pytest.raises(DatasetError, match="not cases"):
        exclude_cases(store, NAME, "v1", {"99": "why"})
    with pytest.raises(DatasetError, match="needs a reason"):
        exclude_cases(store, NAME, "v1", {"1": "  "})
    assert store.read_dataset_version(NAME, "v1").excluded == {}


def test_mark_reviewed(store: Store, tmp_path: Path) -> None:
    import_draft(store, workbook(tmp_path, count=2), "v1")
    review_all(store, "v1")
    assert mark_reviewed(store, NAME, "v1").status == "reviewed"
    assert store.read_dataset_version(NAME, "v1").status == "reviewed"
    assert freeze(store, NAME, "v1").status == "frozen"


def test_a_frozen_version_refuses_writes_and_its_hash_is_stable(store: Store, tmp_path: Path) -> None:
    frozen_parent(store, tmp_path)
    version = store.read_dataset_version(NAME, "v1")
    assert version.status == "frozen"
    first_hash = version.content_hash
    assert stored_content_hash(store, NAME, "v1") == first_hash == stored_content_hash(store, NAME, "v1")
    assert verify_frozen(store, NAME, "v1")
    cases = store.read_cases(NAME, "v1")
    for write in (
        lambda: store.write_cases(NAME, "v1", cases),
        lambda: store.write_reference_facts(NAME, "v1", store.read_reference_facts(NAME, "v1")),
        lambda: store.write_dataset_source(NAME, "v1", "again.xlsx", b"x"),
        lambda: store.write_dataset_version(DatasetVersion.model_validate(version.model_dump() | {"created_by": "x"})),
        lambda: exclude_cases(store, NAME, "v1", {"1": "late"}),
    ):
        with pytest.raises(AlreadyExists):
            write()
    with pytest.raises(DatasetError, match="already frozen"):
        freeze(store, NAME, "v1")
    assert store.read_dataset_version(NAME, "v1").content_hash == first_hash


def test_the_same_content_gives_the_same_hash_in_another_store(tmp_path: Path) -> None:
    hashes = []
    for folder in ("a", "b"):
        other = Store(LocalBackend(tmp_path / folder))
        frozen_parent(other, tmp_path, version=f"v{folder}")
        hashes.append(other.read_dataset_version(NAME, f"v{folder}").content_hash)
    assert hashes[0] == hashes[1]


def test_tampering_with_a_frozen_version_is_detected(store: Store, tmp_path: Path) -> None:
    frozen_parent(store, tmp_path)
    root = tmp_path / "store" / "datasets" / NAME / "v1" / "cases.jsonl"
    root.write_text(root.read_text().replace("SYNTHETIC question 1", "SYNTHETIC question one"))
    assert verify_frozen(store, NAME, "v1") is False


# ---- a corrected version


def corrected_workbook(tmp_path: Path, changes: dict[str, str], log: list[tuple[str, str]] | None) -> Path:
    rows = corrected_rows(synthetic_rows(10), changes)
    return write_synthetic_workbook(tmp_path / "corrected.xlsx", rows=rows, change_log=log)


def test_the_corrected_version_links_to_its_parent_and_records_the_log(store: Store, tmp_path: Path) -> None:
    frozen_parent(store, tmp_path)
    log = [("2", "SYNTHETIC wrong deadline"), ("5", "SYNTHETIC wrong amount"), ("5", "SYNTHETIC wrong unit")]
    path = corrected_workbook(tmp_path, {"2": "SYNTHETIC new answer 2", "5": "SYNTHETIC new answer 5"}, log)
    result = import_workbook(
        store,
        path,
        name=NAME,
        version="v2",
        created_by="tester",
        created_at=WHEN,
        parent_version="v1",
        change_log_sheet="Change Log",
    )
    assert result.dataset.parent_version == "v1" and result.dataset.status == "draft"
    assert [(c.case_id, c.reason) for c in store.read_changes(NAME, "v2")] == [
        ("2", "SYNTHETIC wrong deadline"),
        ("5", "SYNTHETIC wrong amount"),
        ("5", "SYNTHETIC wrong unit"),
    ]  # 3 rows, 2 cases
    assert result.diff is not None and result.diff.changed == ("2", "5") and len(result.diff.unchanged) == 8
    assert diff_versions(store, NAME, "v1", "v2") == result.diff


def test_a_change_log_that_disagrees_with_the_difference_is_refused(store: Store, tmp_path: Path) -> None:
    frozen_parent(store, tmp_path)
    path = corrected_workbook(tmp_path, {"2": "SYNTHETIC new answer 2"}, [("7", "SYNTHETIC not changed")])
    with pytest.raises(ChangeLogMismatch) as caught:
        import_workbook(
            store, path, name=NAME, version="v2", created_by="t", parent_version="v1", change_log_sheet="Change Log"
        )
    assert "1 changed case(s) are not in the log (2)" in str(caught.value)
    assert "1 logged case(s) did not change (7)" in str(caught.value)
    assert "SYNTHETIC" not in str(caught.value)
    assert "v2" not in store.list_dataset_versions(NAME)


def test_without_a_log_the_changes_come_from_the_difference(store: Store, tmp_path: Path) -> None:
    frozen_parent(store, tmp_path)
    rows = corrected_rows(synthetic_rows(10), {"4": "SYNTHETIC new answer 4"})[:9]  # case 10 removed
    rows.append({**synthetic_rows(1, start=11)[0]})  # case 11 added
    path = write_synthetic_workbook(tmp_path / "next.xlsx", rows=rows)
    result = import_workbook(store, path, name=NAME, version="v2", created_by="t", parent_version="v1")
    assert [(c.case_id, c.kind) for c in store.read_changes(NAME, "v2")] == [
        ("10", "removed"),
        ("11", "added"),
        ("4", "changed"),
    ]
    assert result.diff is not None and result.diff.answer_changed == ("4",)


def test_the_parent_must_exist_and_be_frozen(store: Store, tmp_path: Path) -> None:
    import_draft(store, workbook(tmp_path), "v1")
    with pytest.raises(DatasetError, match="not frozen"):
        import_draft(store, workbook(tmp_path, "next.xlsx"), "v2", parent_version="v1")


# ---- the real workbooks (counts only; skipped unless a folder is given)

REAL = os.environ.get("AGENTIC_EVAL_REAL_WORKBOOKS")


@pytest.mark.skipif(not REAL, reason="set AGENTIC_EVAL_REAL_WORKBOOKS to the folder of the golden workbooks")
def test_the_real_workbooks_import_with_the_expected_counts(store: Store, tmp_path: Path) -> None:
    folder = Path(REAL or "")
    assert len(load_cases(folder / "golden_qna_examples.xlsx")) == 10
    full = folder / "golden_qna_145_full_set.xlsx"
    corrected = folder / "golden_qna_145_full_set_corrected.xlsx"
    assert len(load_cases(full)) == 144
    import_workbook(store, full, name=NAME, version="2026-11-full", created_by="test", created_at=WHEN)
    review_all(store, "2026-11-full")
    freeze(store, NAME, "2026-11-full")
    result = import_workbook(
        store,
        corrected,
        name=NAME,
        version="2026-11-20-corrected",
        created_by="test",
        created_at=WHEN,
        parent_version="2026-11-full",
        change_log_sheet="Change Log",
    )
    assert result.dataset.case_count == 144 and result.dataset.parent_version == "2026-11-full"
    assert len(store.read_changes(NAME, "2026-11-20-corrected")) == 24
    assert result.diff is not None and len(result.diff.changed) == 23 and len(result.diff.unchanged) == 121
