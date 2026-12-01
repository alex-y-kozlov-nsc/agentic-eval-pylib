"""The Langfuse client, the span filter, and the flush and shutdown that a short-lived job needs.

Uses the SDK. Langfuse SDK 5.x sits on OpenTelemetry: it adds its exporter to the tracer provider it is given (or to a
new one), and by default exports only the spans that look like LLM work (its own, ``gen_ai.*`` and known
instrumentations such as ``strands-agents``). ``export_filter`` widens that by scope name.

The SDK keeps one client per public key in a process: a second ``make_client`` with the same key returns a client that
shares the first one's configuration (host, provider, filter). A job builds its client once.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from langfuse import Langfuse
from langfuse.span_filter import is_default_export_span
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter

from .settings import LangfuseSettings

logger: logging.Logger = logging.getLogger(__name__)

SpanFilter = Callable[[ReadableSpan], bool]


def export_filter(*extra_scope_prefixes: str) -> SpanFilter:
    """The SDK's default filter, plus every span whose instrumentation scope starts with one of the prefixes."""

    prefixes: tuple[str, ...] = tuple(extra_scope_prefixes)

    def should_export(span: ReadableSpan) -> bool:
        if is_default_export_span(span):
            return True
        scope = span.instrumentation_scope
        name: str = scope.name if scope is not None else ""
        return bool(prefixes) and name.startswith(prefixes)

    return should_export


def make_client(
    settings: LangfuseSettings,
    *,
    tracer_provider: TracerProvider | None = None,
    should_export_span: SpanFilter | None = None,
    tracing_enabled: bool = True,
    span_exporter: SpanExporter | None = None,
    flush_at: int | None = None,
    flush_interval: float | None = None,
) -> Langfuse:
    """Build the Langfuse client. Pass a ``tracer_provider`` to share it with other exporters (Strands, OTLP)."""

    return Langfuse(
        public_key=settings.public_key,
        secret_key=settings.secret_key,
        host=settings.base_url,
        timeout=int(settings.timeout_s),
        environment=settings.environment,
        tracing_enabled=tracing_enabled,
        tracer_provider=tracer_provider,
        should_export_span=should_export_span,
        span_exporter=span_exporter,
        flush_at=flush_at,
        flush_interval=flush_interval,
    )


def shutdown_client(
    client: Langfuse, tracer_provider: TracerProvider | None = None, *, timeout_s: float = 30.0
) -> bool:
    """Flush and close, in the order a Job needs: the provider, then the client, then the provider's shutdown.

    Each step runs even if an earlier one failed. Returns ``True`` when every step succeeded. A failure is logged by
    step and exception type only (never the message), and does not raise: the run record in S3 is written regardless.
    """

    ok: bool = True
    if tracer_provider is not None:
        try:
            ok = bool(tracer_provider.force_flush(int(timeout_s * 1000))) and ok
        except Exception as exc:  # noqa: BLE001 - an export failure must not stop the job from writing its manifest
            logger.warning("langfuse step failed: step=%s error=%s", "provider flush", type(exc).__name__)
            ok = False
    for step, action in (("client flush", client.flush), ("client shutdown", client.shutdown)):
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - see above
            logger.warning("langfuse step failed: step=%s error=%s", step, type(exc).__name__)
            ok = False
    if tracer_provider is not None:
        try:
            tracer_provider.shutdown()
        except Exception as exc:  # noqa: BLE001 - see above
            logger.warning("langfuse step failed: step=%s error=%s", "provider shutdown", type(exc).__name__)
            ok = False
    return ok
