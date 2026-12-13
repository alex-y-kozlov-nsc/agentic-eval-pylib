"""Run fact extraction through the real LiteLLM proxy. By hand, never in CI. Prints counts only, never case text.

By default it uses a synthetic 10-row sheet. ``--workbook`` takes a golden workbook (for example the 10-row examples sheet,
which is HR content): the run happens in a temporary folder that is deleted at the end, and the output has only counts,
answer types and rule names.

    set -a; . ~/.hr-eval-test.env; set +a      # LITELLM_BASE_URL, LITELLM_KEY
    python scripts/extraction_smoke.py [--workbook PATH] [--model claude-sonnet-4.5] [--concurrency 4]
"""

import argparse
import asyncio
import os
import statistics
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from agentic_eval_pylib.dataset import import_workbook
from agentic_eval_pylib.extraction import (
    ExtractionResult,
    FactExtractor,
    GatewayFactModel,
    extract_version,
    packaged_facts_prompt,
)
from agentic_eval_pylib.llm import GatewaySettings, MissingKey
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.synthetic import write_synthetic_workbook

NAME: str = "smoke"
VERSION: str = "smoke-1"


async def run(workbook: Path, model: str, concurrency: int, settings: GatewaySettings) -> int:
    with TemporaryDirectory() as folder:
        store: Store = Store(LocalBackend(Path(folder) / "store"))
        imported = import_workbook(store, workbook, name=NAME, version=VERSION, created_by="smoke", keep_source=False)
        text, ref = packaged_facts_prompt()
        extractor: FactExtractor = FactExtractor(GatewayFactModel(settings, model), text, ref)
        result: ExtractionResult = await extract_version(store, NAME, VERSION, extractor, concurrency=concurrency)
        facts = store.read_reference_facts(NAME, VERSION)
        counts: list[int] = [len(f.facts) for f in facts]
        types: Counter[str] = Counter(f.answer_type for f in facts)
        sys.stdout.write(
            f"cases {imported.dataset.case_count}: extracted {len(result.extracted)}, "
            f"failed {len(result.failed)} {dict(result.failed) if result.failed else ''}\n"
        )
        if counts:
            sys.stdout.write(
                f"facts per case: min {min(counts)}, median {statistics.median(counts)}, max {max(counts)}\n"
            )
        sys.stdout.write(f"answer types: {dict(types)}\n")
        with_department: int = sum(1 for f in facts if f.expected_department)
        needs_department: int = sum(1 for f in facts if f.answer_type != "documented")
        sys.stdout.write(f"contact or mixed answers with a department: {with_department} of {needs_department}\n")
        ok: bool = not result.failed and len(result.extracted) == imported.dataset.case_count
        sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  extraction through the gateway ({model})\n")
        return 0 if ok else 1


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--model", default="claude-sonnet-4.5")
    parser.add_argument("--concurrency", type=int, default=4)
    args: argparse.Namespace = parser.parse_args()
    try:
        settings: GatewaySettings = GatewaySettings.from_env(
            base_url=os.environ.get("LITELLM_BASE_URL", ""), key_env="LITELLM_KEY"
        )
    except MissingKey as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    if args.workbook is not None:
        return asyncio.run(run(args.workbook, args.model, args.concurrency, settings))
    with TemporaryDirectory() as folder:
        workbook: Path = write_synthetic_workbook(Path(folder) / "synthetic.xlsx", count=10)
        return asyncio.run(run(workbook, args.model, args.concurrency, settings))


if __name__ == "__main__":
    raise SystemExit(main())
