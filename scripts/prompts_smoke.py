"""Smoke test of the managed prompts against a real Langfuse. Run it by hand, never in CI. No HR data: the prompts are
instructions only.

It fetches the nine prompts by the ``production`` label and by pinned version, checks each against the code (the output
model of its ``config``), compares the texts with the packaged copies, and resolves them the way a job does.

    set -a; . ~/.hr-eval-test.env; set +a      # LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
    agentic-eval prompts publish              # once; it creates nothing when the managed prompts are the copies
    python scripts/prompts_smoke.py
"""

import sys

from agentic_eval_pylib.contracts.base import text_hash
from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.langfuse_facade import LangfuseSettings, PromptResolver, make_client
from agentic_eval_pylib.profile.models import PromptsSpec
from agentic_eval_pylib.prompts.catalog import CATALOG
from agentic_eval_pylib.prompts.resolve import check_compatibility, resolve_prompts


def report(name: str, ok: bool, detail: str = "") -> bool:
    sys.stdout.write(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}\n")
    return ok


def main() -> int:
    try:
        settings = LangfuseSettings.from_env()
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    resolver = PromptResolver(make_client(settings, tracing_enabled=False))
    results: list[bool] = []
    for name, definition in CATALOG.items():
        fetched = resolver.resolve(name)
        problems = check_compatibility(definition, fetched.text, fetched.config)
        results.append(
            report(
                f"{name} by label",
                fetched.source == "langfuse" and not problems and fetched.sha256 == text_hash(definition.packaged()),
                f"version {fetched.version}, config {dict(fetched.config)}, {problems or 'compatible'}",
            )
        )
        pinned = resolver.resolve(name, version=1)
        results.append(
            report(
                f"{name} pinned to version 1",
                pinned.version == 1,
            )
        )
    used = resolve_prompts(PromptsSpec(source="langfuse"), resolver, list(CATALOG))
    results.append(report("the nine resolve like a job", len(used.items) == 9 and used.warnings == []))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
