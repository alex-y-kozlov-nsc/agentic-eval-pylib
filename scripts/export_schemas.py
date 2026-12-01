"""Write the JSON Schemas of the contracts to schemas/. Run by ``make schemas``."""

from pathlib import Path

from agentic_eval_pylib.contracts import export_schemas

if __name__ == "__main__":
    for path in export_schemas(Path(__file__).resolve().parents[1] / "schemas"):
        print(path.name)  # noqa: T201 - a command-line script reports what it wrote
