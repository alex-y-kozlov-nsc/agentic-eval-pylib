"""One setup function for the tracer provider: Langfuse's OTLP endpoint, flush on exit, and the Datadog guard.

``Tracing`` owns a tracer provider of its own (never the global one, so ddtrace and the Langfuse SDK keep theirs).
Spans go to Langfuse over OTLP/HTTP with the project's Basic key, or to memory for a test. A job calls ``flush`` at
the end of each phase and ``shutdown`` before it exits; an export failure is counted and returned, and never raises:
S3 has everything. Needs the ``otel`` extra.
"""

from __future__ import annotations

import base64
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from ..langfuse_facade import LangfuseSettings

logger: logging.Logger = logging.getLogger(__name__)

SCOPE: str = "agentic-eval"
ENVIRONMENT: str = "hr-eval"
OTLP_PATH: str = "/api/public/otel/v1/traces"
DATADOG_OTEL_VARIABLE: str = "DD_TRACE_OTEL_ENABLED"


def datadog_otel_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether ddtrace's OpenTelemetry bridge is on. It would take our spans, content included, to Datadog."""

    env: Mapping[str, str] = os.environ if environ is None else environ
    return (env.get(DATADOG_OTEL_VARIABLE) or "").strip().lower() in ("1", "true", "yes", "on")


class _CountingExporter(SpanExporter):
    """Wraps an exporter, counts what it could not send, and never raises."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner: SpanExporter = inner
        self.failures: int = 0
        self.exported: int = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result: SpanExportResult = self._inner.export(spans)
        except Exception as exc:  # noqa: BLE001 - a failed export must not stop a run; the type is counted
            self.failures += len(spans)
            logger.warning("trace export failed: error=%s", type(exc).__name__)
            return SpanExportResult.FAILURE
        if result == SpanExportResult.SUCCESS:
            self.exported += len(spans)
        else:
            self.failures += len(spans)
        return result

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


@dataclass
class Tracing:
    provider: TracerProvider
    exporter: _CountingExporter
    memory: InMemorySpanExporter | None = None
    environment: str = ENVIRONMENT
    _closed: bool = field(default=False, repr=False)

    @property
    def tracer(self) -> Tracer:
        return self.provider.get_tracer(SCOPE)

    @property
    def failures(self) -> int:
        """Spans that could not be exported. A run records it in its manifest instead of failing."""

        return self.exporter.failures

    def finished_spans(self) -> list[ReadableSpan]:
        """The spans kept in memory by ``Tracing.in_memory`` (a test's view)."""

        return list(self.memory.get_finished_spans()) if self.memory is not None else []

    def flush(self, timeout_s: float = 30.0) -> bool:
        try:
            return bool(self.provider.force_flush(int(timeout_s * 1000)))
        except Exception as exc:  # noqa: BLE001 - see above
            logger.warning("trace flush failed: error=%s", type(exc).__name__)
            return False

    def shutdown(self) -> bool:
        if self._closed:
            return True
        self._closed = True
        ok: bool = self.flush()
        try:
            self.provider.shutdown()
        except Exception as exc:  # noqa: BLE001 - see above
            logger.warning("trace shutdown failed: error=%s", type(exc).__name__)
            return False
        return ok and self.failures == 0

    @classmethod
    def in_memory(cls, environment: str = ENVIRONMENT) -> Tracing:
        memory: InMemorySpanExporter = InMemorySpanExporter()
        exporter: _CountingExporter = _CountingExporter(memory)
        provider: TracerProvider = TracerProvider(resource=_resource(environment))
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return cls(provider=provider, exporter=exporter, memory=memory, environment=environment)

    @classmethod
    def to_langfuse(
        cls, settings: LangfuseSettings, *, environment: str = ENVIRONMENT, exporter: SpanExporter | None = None
    ) -> Tracing:
        """Export to the Langfuse of ``settings`` over OTLP/HTTP. ``exporter`` replaces the OTLP one (for a test)."""

        token: str = base64.b64encode(f"{settings.public_key}:{settings.secret_key}".encode()).decode()
        otlp: SpanExporter = exporter or OTLPSpanExporter(
            endpoint=f"{settings.base_url}{OTLP_PATH}",
            headers={"Authorization": f"Basic {token}", "x-langfuse-ingestion-version": "4"},
            timeout=int(settings.timeout_s),
        )
        counting: _CountingExporter = _CountingExporter(otlp)
        provider: TracerProvider = TracerProvider(resource=_resource(environment))
        provider.add_span_processor(BatchSpanProcessor(counting))
        return cls(provider=provider, exporter=counting, environment=environment)


def _resource(environment: str) -> Resource:
    return Resource.create({"service.name": SCOPE, "deployment.environment.name": environment})
