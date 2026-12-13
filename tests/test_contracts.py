"""The contracts: round trips, schema versions, validation rules, hashes and the behaviour of Trajectory."""

from __future__ import annotations

import json

import pytest
from factories import BUILDERS, T0, case, dataset_version, reference_facts, trajectory, turn
from pydantic import ValidationError

from agentic_eval_pylib.contracts import (
    CONTRACTS,
    GATE_EXIT_CODES,
    Case,
    DatasetVersion,
    Fact,
    GateResult,
    PathStep,
    ReferenceFacts,
    UnsupportedSchemaVersion,
    Verdict,
    canonical_json,
    content_hash,
    read_json,
    text_hash,
)

NAMES: list[str] = sorted(BUILDERS)


def test_every_contract_has_a_builder() -> None:
    assert NAMES == sorted(CONTRACTS)


@pytest.mark.parametrize("name", NAMES)
def test_json_round_trip_is_lossless(name: str) -> None:
    original = BUILDERS[name]()
    text: str = original.model_dump_json()
    again = type(original).model_validate_json(text)
    assert again == original
    assert again.model_dump_json() == text
    assert read_json(type(original), text) == original


@pytest.mark.parametrize("name", NAMES)
def test_an_unknown_field_is_rejected(name: str) -> None:
    payload = json.loads(BUILDERS[name]().model_dump_json())
    payload["surprise"] = 1
    with pytest.raises(ValidationError):
        type(BUILDERS[name]()).model_validate(payload)


@pytest.mark.parametrize("name", NAMES)
def test_an_unknown_schema_version_is_refused_without_echoing_content(name: str) -> None:
    model = type(BUILDERS[name]())
    payload = json.loads(BUILDERS[name]().model_dump_json())
    payload["schema_version"] = 2
    with pytest.raises(ValidationError):
        model.model_validate(payload)
    with pytest.raises(UnsupportedSchemaVersion) as info:
        read_json(model, json.dumps(payload))
    assert "this library reads 1" in str(info.value)


def test_content_hash_ignores_key_order_and_changes_with_content() -> None:
    a: dict[str, object] = {"b": 1, "a": {"y": 2, "x": [3, "é"]}}
    b: dict[str, object] = {"a": {"x": [3, "é"], "y": 2}, "b": 1}
    assert canonical_json(a) == canonical_json(b)
    assert content_hash(a) == content_hash(b)
    assert content_hash(a) != content_hash({**a, "b": 2})
    assert content_hash(case()) == content_hash(case())
    assert len(content_hash(case())) == 64


def test_golden_answer_hash_matches_the_hash_of_todays_tool() -> None:
    c = Case(id="x", persona="manager", user_query="q", golden_answer="hello")
    assert text_hash("hello") == "2cf24dba5fb0a30e"  # first 16 hex digits of the SHA-256 of "hello"
    assert c.golden_answer_hash == "2cf24dba5fb0a30e"


@pytest.mark.parametrize("bad_id", ["", "-x", "a b", "a/b", "x" * 81])
def test_case_ids_are_checked(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        Case(id=bad_id, persona="manager", user_query="q", golden_answer="a")


def test_a_contact_answer_needs_a_department_and_a_documented_one_needs_facts() -> None:
    base = reference_facts().model_dump()
    with pytest.raises(ValidationError, match="expected_department"):
        ReferenceFacts.model_validate({**base, "answer_type": "contact", "expected_department": None})
    with pytest.raises(ValidationError, match="at least one fact"):
        ReferenceFacts.model_validate({**base, "facts": []})
    ok = ReferenceFacts.model_validate(
        {**base, "answer_type": "contact", "expected_department": "Benefits", "facts": []}
    )
    assert ok.facts == []


def test_a_documented_answer_with_only_deleted_facts_is_refused() -> None:
    base = reference_facts().model_dump()
    only_deleted = [Fact(id="f1", text="gone", review="deleted").model_dump()]
    with pytest.raises(ValidationError, match="at least one fact"):
        ReferenceFacts.model_validate({**base, "facts": only_deleted})


def test_fact_ids_must_be_unique_and_well_formed() -> None:
    base = reference_facts().model_dump()
    twice = [{"id": "f1", "text": "a"}, {"id": "f1", "text": "b"}]
    with pytest.raises(ValidationError, match="unique"):
        ReferenceFacts.model_validate({**base, "facts": twice})
    with pytest.raises(ValidationError):
        Fact(id="fact-1", text="a")


def test_a_frozen_dataset_version_needs_a_content_hash() -> None:
    payload = dataset_version().model_dump()
    DatasetVersion.model_validate({**payload, "status": "draft", "content_hash": None})
    with pytest.raises(ValidationError, match="content_hash"):
        DatasetVersion.model_validate({**payload, "content_hash": None})


def test_datetimes_must_carry_a_time_zone() -> None:
    payload = dataset_version().model_dump()
    with pytest.raises(ValidationError):
        DatasetVersion.model_validate({**payload, "created_at": "2026-11-30T12:00:00"})
    assert DatasetVersion.model_validate({**payload, "created_at": "2026-11-30T12:00:00Z"}).created_at == T0


def test_probabilities_are_between_zero_and_one() -> None:
    with pytest.raises(ValidationError):
        Verdict(judgement="j", tier="decision", probability=1.5)
    with pytest.raises(ValidationError):
        PathStep(tier="decision", probability=-0.1)


def test_verdict_values_keep_their_type_through_json() -> None:
    for value in (True, 4, 0.5, "Benefits"):
        v = Verdict(judgement="j", tier="llm", value=value)
        back = Verdict.model_validate_json(v.model_dump_json())
        assert back.value == value and type(back.value) is type(value)


def test_gate_results_map_to_the_documented_exit_codes() -> None:
    assert GATE_EXIT_CODES == {"pass": 0, "fail": 1, "unusable": 2, "inconclusive": 3}
    assert [GateResult(status=s).exit_code for s in ("pass", "fail", "unusable", "inconclusive")] == [0, 1, 2, 3]


def test_a_turn_is_answered_only_with_an_answer_or_a_contact_and_some_text() -> None:
    assert turn(1, "answer", "SYNTHETIC text").is_answered()
    assert turn(1, "route_to_contact", "SYNTHETIC text").is_answered()
    assert not turn(1, "answer", "   ").is_answered()
    assert not turn(1, "clarification", "SYNTHETIC?").is_answered()
    assert not turn(1, "guardrail", "SYNTHETIC").is_answered()


def test_context_chunks_are_the_top_n_or_none() -> None:
    t = turn(1)
    assert [c.key for c in t.context_chunks()] == ["k1"]
    assert t.model_copy(update={"finalize_context_count": None}).context_chunks() == []
    assert len(t.model_copy(update={"finalize_context_count": 5}).context_chunks()) == 2


def test_trajectory_helpers() -> None:
    tr = trajectory()
    assert tr.final_turn() is not None and tr.final_turn().index == 1  # type: ignore[union-attr]
    assert tr.is_answered()
    assert not tr.needs_retry()
    assert tr.app_versions() == ["synthetic-1"]
    for reason in ("no_trace", "target_error", "answerer_error"):
        assert tr.model_copy(update={"stop_reason": reason}).needs_retry()
    empty = tr.model_copy(update={"turns": [], "stop_reason": "target_error"})
    assert empty.final_turn() is None and not empty.is_answered() and empty.needs_retry()
