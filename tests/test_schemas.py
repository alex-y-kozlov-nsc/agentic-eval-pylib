"""The committed JSON Schemas equal what the models generate. Run ``make schemas`` after changing a model."""

from __future__ import annotations

from pathlib import Path

from agentic_eval_pylib.contracts import all_schemas
from agentic_eval_pylib.contracts.schemas import schema_text

SCHEMAS: Path = Path(__file__).resolve().parents[1] / "schemas"


def test_there_is_one_committed_schema_per_contract_and_one_for_the_profile() -> None:
    assert sorted(p.name for p in SCHEMAS.glob("*.schema.json")) == [f"{n}.schema.json" for n in sorted(all_schemas())]
    assert "profile" in all_schemas()


def test_committed_schemas_are_current() -> None:
    for name, model in all_schemas().items():
        committed: str = (SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8")
        assert committed == schema_text(model), f"{name}: run `make schemas` and review the change"


def test_every_schema_requires_nothing_it_does_not_declare() -> None:
    for name, model in all_schemas().items():
        schema = model.model_json_schema()
        assert schema.get("additionalProperties") is False, name  # strict: unknown fields are errors
        assert "schema_version" in schema["properties"], name
