"""Collect conversations from the live RAG app, with the real simulated user. By hand, never in CI. Prints counts only.

It needs a bearer token of a real user of the app (``docs`` of the kb: ``run-token-howto.md``) and the LiteLLM key. The
trajectories go to a temporary folder that is deleted at the end; the output has stop reasons, counts and timings, never
case text, answers or replies.

    read -s HR_EVAL_BEARER_TOKEN; export HR_EVAL_BEARER_TOKEN
    set -a; . ~/.hr-eval-test.env; set +a                       # LITELLM_BASE_URL, LITELLM_KEY
    python scripts/collect_smoke.py --workbook golden_qna_examples.xlsx [--url http://localhost:8000/chat/completions]
"""

import argparse
import asyncio
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

from agentic_eval_pylib.collect import (
    AuthError,
    HttpTarget,
    ReplySchema,
    TieredUser,
    packaged_answerer_prompt,
    run_case,
)
from agentic_eval_pylib.contracts import Trajectory
from agentic_eval_pylib.dataset import load_cases
from agentic_eval_pylib.llm import (
    ConcurrencyLimiter,
    GatewaySettings,
    GatewayStructuredModel,
    MissingKey,
    SystemOneDecisionModel,
)


async def run(args: argparse.Namespace, settings: GatewaySettings, token: str) -> int:
    cases = load_cases(args.workbook)
    if args.limit:
        cases = cases[: args.limit]
    limiter: ConcurrencyLimiter = ConcurrencyLimiter({args.decider: 1})
    text, _ = packaged_answerer_prompt()
    user: TieredUser = TieredUser(
        llm=GatewayStructuredModel(settings, args.llm, ReplySchema, limiter=limiter),
        system_prompt=text,
        decider=SystemOneDecisionModel(settings, args.decider, limiter=limiter),
        band=(0.3, 0.7),
    )
    target: HttpTarget = HttpTarget(args.url, token, timeout_s=300.0)
    gate: asyncio.Semaphore = asyncio.Semaphore(args.concurrency)
    results: list[Trajectory] = []

    async def one(index: int) -> None:
        async with gate:
            results.append(
                await run_case(
                    cases[index],
                    run_id="smoke",
                    target=target,
                    user=user,
                    max_clarifications=args.max_clarifications,
                )
            )

    try:
        async with asyncio.TaskGroup() as group:
            for index in range(len(cases)):
                group.create_task(one(index))
    except ExceptionGroup as error:
        if any(isinstance(e, AuthError) for e in error.exceptions):
            sys.stdout.write("FAIL  the app rejected the token (401): get a fresh token\n")
            return 1
        raise
    finally:
        await target.aclose()
    reasons: Counter[str] = Counter(t.stop_reason for t in results)
    turns: list[int] = [len(t.turns) for t in results]
    replies = [turn.reply for t in results for turn in t.turns if turn.reply is not None]
    warnings: Counter[str] = Counter(w.split(":", 1)[1].strip().split("=")[0] for t in results for w in t.warnings)
    latencies: list[float] = [turn.latency_ms for t in results for turn in t.turns]
    sys.stdout.write(f"cases {len(results)}; stop reasons {dict(reasons)}\n")
    sys.stdout.write(f"turns per case: min {min(turns)}, median {statistics.median(turns)}, max {max(turns)}\n")
    sys.stdout.write(
        f"clarification replies {len(replies)}: kinds {dict(Counter(r.kind for r in replies))}, "
        f"by model {dict(Counter(r.model for r in replies))}\n"
    )
    sys.stdout.write(f"warnings {dict(warnings) if warnings else 'none'}\n")
    if latencies:
        sys.stdout.write(f"turn latency ms: median {statistics.median(latencies):.0f}, max {max(latencies):.0f}\n")
    traced: int = sum(1 for t in results if t.stop_reason != "no_trace")
    ok: bool = traced == len(results) and not reasons.get("target_error") and not reasons.get("answerer_error")
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  collected through the live app\n")
    return 0 if ok else 1


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:8000/chat/completions")
    parser.add_argument("--decider", default="strands-decider-e4b")
    parser.add_argument("--llm", default="claude-haiku-4.5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-clarifications", type=int, default=3)
    args: argparse.Namespace = parser.parse_args()
    token: str = os.environ.get("HR_EVAL_BEARER_TOKEN", "").strip()
    if not token:
        sys.stderr.write("export HR_EVAL_BEARER_TOKEN (see run-token-howto.md)\n")
        return 2
    try:
        settings: GatewaySettings = GatewaySettings.from_env(
            base_url=os.environ.get("LITELLM_BASE_URL", ""), key_env="LITELLM_KEY"
        )
    except MissingKey as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    return asyncio.run(run(args, settings, token))


if __name__ == "__main__":
    raise SystemExit(main())
