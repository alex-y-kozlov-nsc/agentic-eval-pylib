"""Record a run of the 10-row examples sheet for the judges' parity check. By hand; needs a token; counts only.

It builds a small local store with three things that the judges need, from the REAL examples sheet (HR content, so the
store is git-ignored and stays on this machine):

1. the sheet imported as the draft dataset ``examples-1``;
2. reference facts extracted through LiteLLM and accepted (a parity check, not a review);
3. the trajectories collected from the live RAG app, with the real simulated user.

    read -s HR_EVAL_BEARER_TOKEN; export HR_EVAL_BEARER_TOKEN
    set -a; . ~/.hr-eval-test.env; set +a                       # LITELLM_BASE_URL, LITELLM_KEY
    .venv/bin/python scripts/record_examples_run.py --workbook /path/to/golden_qna_examples.xlsx

Run it again with the same ``--run-id`` to resume: finished cases are kept. The default folder ``.local-
runs/examples`` is in ``.gitignore``. Delete it when the parity check is done.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from agentic_eval_pylib.collect import (
    AuthError,
    HttpTarget,
    ReplySchema,
    Selection,
    TieredUser,
    collect_run,
    packaged_answerer_prompt,
)
from agentic_eval_pylib.dataset import import_workbook
from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.extraction import (
    FactExtractor,
    GatewayFactModel,
    accept_cases,
    extract_version,
    packaged_facts_prompt,
)
from agentic_eval_pylib.llm import (
    ConcurrencyLimiter,
    GatewaySettings,
    GatewayStructuredModel,
    SystemOneDecisionModel,
)
from agentic_eval_pylib.profile import load_profile
from agentic_eval_pylib.store import LocalBackend, NotFound, Store

NAME = "hr-golden"
VERSION = "examples-1"
PROFILE = Path(__file__).resolve().parent.parent / "examples" / "profiles" / "smoke-llm-only.yaml"


async def run(args: argparse.Namespace, settings: GatewaySettings, token: str) -> int:
    store = Store(LocalBackend(args.store_dir))
    try:
        store.read_dataset_version(NAME, VERSION)
        sys.stdout.write("dataset: already imported\n")
    except NotFound:
        imported = import_workbook(
            store, args.workbook, name=NAME, version=VERSION, created_by="parity", keep_source=False
        )
        sys.stdout.write(f"dataset: imported {imported.dataset.case_count} cases as a draft\n")
    text, ref = packaged_facts_prompt()
    extractor = FactExtractor(GatewayFactModel(settings, args.facts_model), text, ref)
    extracted = await extract_version(store, NAME, VERSION, extractor, concurrency=4)
    ids = [c.id for c in store.read_cases(NAME, VERSION)]
    accepted = accept_cases(store, NAME, VERSION, ids, reviewer="parity")
    sys.stdout.write(
        f"facts: extracted {len(extracted.extracted)}, failed {len(extracted.failed)}, accepted {accepted}\n"
    )
    if extracted.failed:
        return 1

    profile = load_profile(PROFILE, environ={"AGENTIC_EVAL_TARGET_URL": args.url}).profile
    limiter = ConcurrencyLimiter({args.decider: 1})
    prompt, prompt_ref = packaged_answerer_prompt()
    user = TieredUser(
        llm=GatewayStructuredModel(settings, args.llm, ReplySchema, limiter=limiter),
        system_prompt=prompt,
        decider=SystemOneDecisionModel(settings, args.decider, limiter=limiter),
        band=(0.3, 0.7),
    )
    target = HttpTarget(args.url, token, timeout_s=300.0)
    try:
        manifest = await collect_run(
            store=store,
            profile=profile,
            run_id=args.run_id,
            run_type="smoke",
            target=target,
            user=user,
            started_by="parity",
            prompts=[prompt_ref],
            selection=Selection(limit=args.limit or None),
        )
    except AuthError:
        sys.stdout.write("FAIL  the app rejected the token (401): get a fresh token\n")
        return 1
    finally:
        await target.aclose()
    sys.stdout.write(f"run {manifest.run_id}: {manifest.state}, counts {manifest.counts}\n")
    ok = manifest.state == "finished" and manifest.counts.get("missing") == 0
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  recorded in {args.store_dir}\n")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, default=Path(".local-runs/examples"))
    parser.add_argument("--run-id", default="examples-parity-1")
    parser.add_argument("--url", default="http://localhost:8000/chat/completions")
    parser.add_argument("--facts-model", default="claude-sonnet-4.5")
    parser.add_argument("--llm", default="claude-haiku-4.5")
    parser.add_argument("--decider", default="strands-decider-e4b")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    token = os.environ.get("HR_EVAL_BEARER_TOKEN", "").strip()
    if not token:
        sys.stderr.write("export HR_EVAL_BEARER_TOKEN (see run-token-howto.md)\n")
        return 2
    try:
        settings = GatewaySettings.from_env(base_url=os.environ.get("LITELLM_BASE_URL", ""), key_env="LITELLM_KEY")
    except MissingKey as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    return asyncio.run(run(args, settings, token))


if __name__ == "__main__":
    raise SystemExit(main())
