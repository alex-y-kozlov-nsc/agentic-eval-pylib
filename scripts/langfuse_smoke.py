"""Smoke test of the Langfuse facade against a real Langfuse. Run it by hand, never in CI.

It uses synthetic text only. It creates a prompt, resolves and pins it, renders it, sends one span and one score, reads the
observation back by trace id (through the v2 API, waiting for ingestion), and checks the fallback with the host
unreachable. Langfuse cannot be cleaned through the API reliably, so the run leaves one prompt named ``zz-agentic-eval-smoke``
(a new version per run) and one trace named ``smoke-case`` in the project. Delete them in the UI when you like.

    set -a; . ~/.hr-eval-test.env; set +a      # LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
    python scripts/langfuse_smoke.py
"""

import sys
import uuid
from dataclasses import replace

from opentelemetry.sdk.trace import TracerProvider

from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.langfuse_facade import (
    LangfuseRest,
    LangfuseSettings,
    PromptResolver,
    make_client,
    shutdown_client,
    wait_for_ingestion,
)

PASS: str = "PASS"
FAIL: str = "FAIL"
PROMPT: str = "zz-agentic-eval-smoke"


def report(name: str, ok: bool, detail: str = "") -> bool:
    sys.stdout.write(f"{PASS if ok else FAIL}  {name}  {detail}\n")
    return ok


def main() -> int:
    try:
        settings: LangfuseSettings = LangfuseSettings.from_env()
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    provider: TracerProvider = TracerProvider()
    client = make_client(settings, tracer_provider=provider)
    results: list[bool] = []
    results.append(report("auth check", client.auth_check()))

    resolver: PromptResolver = PromptResolver(client, {PROMPT: "fallback copy {{word}}"})
    text: str = f"Say {{{{word}}}} (smoke run {uuid.uuid4().hex[:8]})"
    created = resolver.publish(PROMPT, text, labels=("production",), commit_message="agentic-eval smoke test")
    results.append(report("create prompt", created.version is not None, f"version={created.version}"))
    labelled = resolver.resolve(PROMPT)
    results.append(
        report(
            "get by label",
            labelled.version == created.version and labelled.text == text,
            f"version={labelled.version} source={labelled.source}",
        )
    )
    pinned = resolver.pin(PROMPT)
    by_version = resolver.resolve(PROMPT, version=pinned.version)
    results.append(
        report(
            "pin and get by version",
            by_version.text == text and by_version.sha256 == pinned.sha256,
            f"pinned version={pinned.version}",
        )
    )
    results.append(report("render", by_version.render(word="hello").startswith("Say hello"), ""))

    with client.start_as_current_observation(name="smoke-case", as_type="span") as span:
        span.update(input="synthetic question", output="synthetic answer", metadata={"smoke": "true"})
        trace_id: str | None = client.get_current_trace_id()
    results.append(report("span created", trace_id is not None, f"trace={trace_id}"))
    if trace_id is not None:
        client.create_score(name="smoke.score", value=1.0, trace_id=trace_id, comment="synthetic smoke score")
        provider.force_flush(30_000)
        client.flush()
        waited = wait_for_ingestion(client, trace_id=trace_id, expected=1, timeout_s=90, poll_s=3)
        names: list[str] = [str(row.get("name")) for row in waited.observations]
        results.append(
            report(
                "read observation back (v2)",
                waited.complete and "smoke-case" in names,
                f"waited={waited.waited_s:.1f}s polls={waited.polls} names={names}",
            )
        )
        row: dict[str, object] = waited.observations[0] if waited.observations else {}
        results.append(
            report(
                "input and output intact",
                row.get("input") == "synthetic question" and row.get("output") == "synthetic answer",
                "",
            )
        )
    rest: LangfuseRest = LangfuseRest(settings)
    try:
        connections: list[dict[str, object]] = rest.list_llm_connections()
        results.append(report("REST: list LLM connections", True, f"{len(connections)} connections"))
        evaluators: list[dict[str, object]] = rest.list_evaluators()
        results.append(report("REST: list evaluators", True, f"{len(evaluators)} evaluators"))
    except Exception as exc:  # noqa: BLE001 - a smoke test reports every failure by type and goes on
        results.append(report("REST calls", False, type(exc).__name__))
    finally:
        rest.close()
    results.append(report("shutdown", shutdown_client(client, provider)))

    # the fallback with the host unreachable (a different public key, because the SDK keeps one client per key)
    offline: LangfuseSettings = replace(
        settings, host="http://127.0.0.1:1", public_key=settings.public_key + "-offline"
    )
    offline_client = make_client(offline, tracing_enabled=False)
    got = PromptResolver(offline_client, {PROMPT: "fallback copy {{word}}"}, fetch_timeout_s=2, max_retries=0).resolve(
        PROMPT
    )
    results.append(
        report("fallback when unreachable", got.source == "fallback" and got.version is None, f"source={got.source}")
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
