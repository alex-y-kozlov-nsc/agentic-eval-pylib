"""The Langfuse facade against the fake: settings, client and spans, prompts, observation reads, scores and REST."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentic_eval_pylib.contracts.base import text_hash
from agentic_eval_pylib.errors import MissingKey
from agentic_eval_pylib.langfuse_facade import (
    LangfuseAuthError,
    LangfuseError,
    LangfuseNotFound,
    LangfuseRest,
    LangfuseSettings,
    MissingPromptVariable,
    PromptResolver,
    PromptUnavailable,
    export_filter,
    make_client,
    read_observations,
    shutdown_client,
    wait_for_ingestion,
)
from agentic_eval_pylib.testing.fake_langfuse import FakeLangfuse

PK_ENV = "TEST_LF_PUBLIC"
SK_ENV = "TEST_LF_SECRET"
PK = "pk-lf-synthetic-public"
SK = "sk-lf-synthetic-secret"
TRACE = "a" * 32


@pytest.fixture
def fake() -> Iterator[FakeLangfuse]:
    server = FakeLangfuse(secret_key=SK)
    server.start()
    yield server
    server.stop()


def settings_for(fake: FakeLangfuse, **kw: Any) -> LangfuseSettings:
    return LangfuseSettings.from_env(
        host=fake.url, public_key_env=PK_ENV, secret_key_env=SK_ENV, environ={PK_ENV: fake.public_key, SK_ENV: SK}, **kw
    )


# ---- settings


def test_settings_read_the_named_variables_and_hide_the_keys() -> None:
    s = LangfuseSettings.from_env(
        host="http://x/", public_key_env=PK_ENV, secret_key_env=SK_ENV, environ={PK_ENV: PK, SK_ENV: SK}
    )
    assert s.base_url == "http://x"
    assert PK not in repr(s) and SK not in repr(s) and SK not in str(s)


def test_a_missing_key_names_only_the_variable() -> None:
    with pytest.raises(MissingKey) as caught:
        LangfuseSettings.from_env(host="http://x", public_key_env=PK_ENV, secret_key_env=SK_ENV, environ={PK_ENV: PK})
    assert SK_ENV in str(caught.value) and PK not in str(caught.value)
    with pytest.raises(MissingKey) as caught:
        LangfuseSettings.from_env(host="http://x", public_key_env=PK_ENV, secret_key_env=SK_ENV, environ={})
    assert PK_ENV in str(caught.value)


def test_the_host_comes_from_the_argument_or_the_environment() -> None:
    env = {PK_ENV: PK, SK_ENV: SK, "LANGFUSE_HOST": "http://shared.example"}
    assert (
        LangfuseSettings.from_env(public_key_env=PK_ENV, secret_key_env=SK_ENV, environ=env).host
        == "http://shared.example"
    )
    local = LangfuseSettings.from_env(
        host="http://localhost:3000", public_key_env=PK_ENV, secret_key_env=SK_ENV, environ=env
    )
    assert local.host == "http://localhost:3000"
    with pytest.raises(ValueError, match="LANGFUSE_HOST"):
        LangfuseSettings.from_env(public_key_env=PK_ENV, secret_key_env=SK_ENV, environ={PK_ENV: PK, SK_ENV: SK})


# ---- client, spans, scores


def test_the_client_authenticates_and_posts_scores(fake: FakeLangfuse) -> None:
    client = fake.client()
    assert client.auth_check() is True
    client.create_score(name="hr.coverage.ours", value=0.75, trace_id=TRACE, comment="synthetic")
    client.flush()
    assert [(s["name"], s["value"], s["traceId"]) for s in fake.scores] == [("hr.coverage.ours", 0.75, TRACE)]
    assert shutdown_client(client) is True


def test_make_client_uses_the_settings(fake: FakeLangfuse) -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    client = make_client(settings_for(fake), tracer_provider=provider, span_exporter=exporter, flush_at=1)
    assert client.auth_check() is True
    with client.start_as_current_observation(name="case", as_type="span") as span:
        span.update(input="synthetic question", metadata={"k": "v"})
    assert shutdown_client(client, provider) is True
    assert [s.name for s in exporter.get_finished_spans()] == ["case"]
    assert all(r["authorized"] for r in fake.requests)


def test_a_wrong_key_does_not_authenticate(fake: FakeLangfuse) -> None:
    wrong = LangfuseSettings.from_env(
        host=fake.url,
        public_key_env=PK_ENV,
        secret_key_env=SK_ENV,
        environ={PK_ENV: fake.public_key, SK_ENV: "sk-lf-wrong"},
    )
    client = make_client(wrong, tracing_enabled=False)
    try:
        assert client.auth_check() is False
    except Exception as exc:  # the SDK may raise instead of returning False
        assert "sk-lf-wrong" not in str(exc)


def scoped_span(scope: str) -> Any:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer(scope).start_as_current_span("work"):
        pass
    return exporter.get_finished_spans()[0]


def test_export_filter_keeps_the_default_and_adds_scopes() -> None:
    other = scoped_span("some.library")
    assert export_filter()(other) is False
    assert export_filter("some.")(other) is True
    assert export_filter("elsewhere.")(other) is False
    assert export_filter()(scoped_span("langfuse-sdk")) is True  # the SDK's own spans stay in


def test_shutdown_runs_every_step_and_reports_a_failure() -> None:
    calls: list[str] = []

    class Client:
        def flush(self) -> None:
            calls.append("flush")
            raise RuntimeError("synthetic failure text that must not be logged")

        def shutdown(self) -> None:
            calls.append("shutdown")

    class Provider:
        def force_flush(self, timeout_millis: int) -> bool:
            calls.append("provider flush")
            return True

        def shutdown(self) -> None:
            calls.append("provider shutdown")

    assert shutdown_client(Client(), Provider()) is False  # type: ignore[arg-type]
    assert calls == ["provider flush", "flush", "shutdown", "provider shutdown"]


def test_shutdown_reports_a_provider_that_could_not_flush() -> None:
    class Client:
        def flush(self) -> None: ...

        def shutdown(self) -> None: ...

    class Provider:
        def force_flush(self, timeout_millis: int) -> bool:
            return False

        def shutdown(self) -> None: ...

    assert shutdown_client(Client(), Provider()) is False  # type: ignore[arg-type]


# ---- prompts


def resolver_for(fake: FakeLangfuse, fallbacks: dict[str, str] | None = None) -> PromptResolver:
    return PromptResolver(fake.client(tracing_enabled=False), fallbacks, fetch_timeout_s=2, max_retries=0)


def test_publish_label_and_resolve(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake)
    first = resolver.publish("hr.run", "Answer {{question}}", labels=("production",))
    assert first.version == 1 and first.source == "langfuse"
    got = resolver.resolve("hr.run")
    assert (got.version, got.text, got.label, got.source) == (1, "Answer {{question}}", "production", "langfuse")
    assert got.sha256 == text_hash("Answer {{question}}") == first.sha256


def test_an_edit_in_langfuse_is_seen_and_a_version_can_be_pinned(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake)
    resolver.publish("hr.run", "v1 text", labels=("production",))
    resolver.publish("hr.run", "v2 text", labels=("staging",))
    assert resolver.resolve("hr.run").text == "v1 text"
    resolver.set_label("hr.run", 2, "production")
    assert resolver.resolve("hr.run").text == "v2 text"
    pinned = resolver.resolve("hr.run", version=1)
    assert (pinned.version, pinned.text, pinned.label) == (1, "v1 text", None)
    assert resolver.pin("hr.run").version == 2  # the label becomes a version at plan time
    assert resolver.pin("hr.run", label="latest").version == 2


def test_the_prompt_ref_goes_into_a_manifest(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake)
    resolver.publish("hr.judge", "Judge it", labels=("production",))
    ref = resolver.pin("hr.judge").ref()
    assert ref.model_dump() == {"name": "hr.judge", "version": 1, "sha256": text_hash("Judge it"), "source": "langfuse"}


def test_render_fills_variables_and_names_a_missing_one(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake)
    prompt = resolver.publish("hr.run", "Q: {{ question }} / {{persona}} / {{question}}", labels=("production",))
    assert prompt.variables == ["question", "persona"]
    assert prompt.render(question="q1", persona="p1") == "Q: q1 / p1 / q1"
    with pytest.raises(MissingPromptVariable, match="persona"):
        prompt.render(question="q1")


def test_an_empty_prompt_is_refused(fake: FakeLangfuse) -> None:
    with pytest.raises(ValueError):
        resolver_for(fake).publish("hr.run", "   ")
    assert fake.prompts == {}


def test_missing_prompt_without_a_copy_is_unavailable(fake: FakeLangfuse) -> None:
    with pytest.raises(PromptUnavailable, match="hr.absent"):
        resolver_for(fake).resolve("hr.absent")


def test_fallback_when_the_prompt_does_not_exist(fake: FakeLangfuse) -> None:
    got = resolver_for(fake, {"hr.absent": "packaged copy"}).resolve("hr.absent")
    assert (got.source, got.version, got.text, got.sha256) == (
        "fallback",
        None,
        "packaged copy",
        text_hash("packaged copy"),
    )
    assert got.ref().source == "fallback" and got.ref().version is None


def unreachable_resolver(fallbacks: dict[str, str] | None) -> PromptResolver:
    """A client whose host refuses connections: nothing listens on port 1."""

    closed = FakeLangfuse()
    closed.url = "http://127.0.0.1:1"
    return PromptResolver(closed.client(tracing_enabled=False), fallbacks, fetch_timeout_s=1, max_retries=0)


def test_fallback_when_langfuse_is_unreachable() -> None:
    got = unreachable_resolver({"hr.run": "packaged copy"}).resolve("hr.run")
    assert got.source == "fallback" and got.text == "packaged copy" and got.version is None


def test_unreachable_without_a_copy_is_unavailable_and_names_no_text() -> None:
    with pytest.raises(PromptUnavailable) as caught:
        unreachable_resolver(None).resolve("hr.run")
    assert "hr.run" in str(caught.value)


def test_pin_refuses_a_copy_even_when_one_exists() -> None:
    with pytest.raises(PromptUnavailable):
        unreachable_resolver({"hr.run": "packaged copy"}).pin("hr.run")


# ---- observations


def test_read_observations_by_trace_across_pages(fake: FakeLangfuse) -> None:
    for i in range(5):
        fake.add_observation(TRACE, name=f"s{i}", input="synthetic", metadata={"k": i})
    fake.add_observation("b" * 32, name="other")
    fake.page_size_cap = 2
    rows = read_observations(fake.client(tracing_enabled=False), trace_id=TRACE)
    assert [r["name"] for r in rows] == [f"s{i}" for i in range(5)]
    assert rows[0]["input"] == "synthetic" and rows[0]["metadata"] == {"k": 0}
    reads = [r for r in fake.requests if r["path"] == "/api/public/v2/observations"]
    assert len(reads) == 3
    assert reads[0]["query"]["fields"] == ["core,basic,io,metadata"] and reads[0]["query"]["traceId"] == [TRACE]


def test_read_observations_by_session(fake: FakeLangfuse) -> None:
    fake.add_observation(TRACE, name="in", sessionId="conv-1")
    fake.add_observation(TRACE, name="out", sessionId="conv-2")
    rows = read_observations(fake.client(tracing_enabled=False), session_id="conv-1")
    assert [r["name"] for r in rows] == ["in"]


def test_read_observations_needs_a_trace_or_a_session(fake: FakeLangfuse) -> None:
    with pytest.raises(ValueError):
        read_observations(fake.client(tracing_enabled=False))


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_wait_for_ingestion_polls_until_the_spans_arrive(fake: FakeLangfuse) -> None:
    for i in range(3):
        fake.add_observation(TRACE, name=f"s{i}")
    fake.hide_observations_for_reads = 2
    clock = Clock()
    got = wait_for_ingestion(
        fake.client(tracing_enabled=False),
        trace_id=TRACE,
        expected=3,
        timeout_s=60,
        poll_s=2,
        sleep=clock.sleep,
        clock=clock,
    )
    assert got.complete and got.polls == 3 and len(got.observations) == 3 and got.waited_s == 4


def test_wait_for_ingestion_times_out_with_what_it_has(fake: FakeLangfuse) -> None:
    fake.add_observation(TRACE, name="only")
    clock = Clock()
    got = wait_for_ingestion(
        fake.client(tracing_enabled=False),
        trace_id=TRACE,
        expected=3,
        timeout_s=10,
        poll_s=2,
        sleep=clock.sleep,
        clock=clock,
    )
    assert not got.complete and len(got.observations) == 1 and got.waited_s <= 10 and got.polls >= 2


def test_wait_for_ingestion_with_a_predicate(fake: FakeLangfuse) -> None:
    fake.add_observation(TRACE, name="case", isRootObservation=True)
    clock = Clock()
    got = wait_for_ingestion(
        fake.client(tracing_enabled=False),
        trace_id=TRACE,
        is_complete=lambda rows: any(r.get("isRootObservation") for r in rows),
        sleep=clock.sleep,
        clock=clock,
    )
    assert got.complete and got.polls == 1


def test_wait_for_ingestion_needs_a_completion_rule(fake: FakeLangfuse) -> None:
    with pytest.raises(ValueError):
        wait_for_ingestion(fake.client(tracing_enabled=False), trace_id=TRACE)


# ---- REST


def test_rest_connections_and_evaluators(fake: FakeLangfuse) -> None:
    rest = LangfuseRest(settings_for(fake))
    assert rest.list_llm_connections() == []
    rest.upsert_llm_connection({"provider": "strands-decider", "adapter": "system-one", "baseUrl": "http://x/v1"})
    assert [c["provider"] for c in rest.list_llm_connections()] == ["strands-decider"]
    rest.create_evaluator({"name": "hr.coverage.langfuse", "type": "decision_model"})
    assert [e["type"] for e in rest.list_evaluators()] == ["decision_model"]
    assert all(r["authorized"] for r in fake.requests)
    rest.close()


def test_rest_maps_errors_without_the_body_or_the_keys(fake: FakeLangfuse) -> None:
    wrong = LangfuseSettings.from_env(
        host=fake.url,
        public_key_env=PK_ENV,
        secret_key_env=SK_ENV,
        environ={PK_ENV: fake.public_key, SK_ENV: "sk-lf-wrong"},
    )
    with pytest.raises(LangfuseAuthError) as caught:
        LangfuseRest(wrong).list_evaluators()
    text = str(caught.value)
    assert PK_ENV in text and SK_ENV in text and "sk-lf-wrong" not in text and SK not in text
    rest = LangfuseRest(settings_for(fake))
    with pytest.raises(LangfuseNotFound):
        rest.request("GET", "/api/public/nothing")
    fake.fail_next(500)
    with pytest.raises(LangfuseError, match="HTTP 500") as server_error:
        rest.request("GET", "/api/public/v2/evaluators")
    assert "scripted failure" not in str(server_error.value)
    with pytest.raises(ValueError):
        rest.request("GET", "/etc/passwd")


def test_rest_unreachable() -> None:
    closed = LangfuseSettings.from_env(
        host="http://127.0.0.1:1", public_key_env=PK_ENV, secret_key_env=SK_ENV, environ={PK_ENV: PK, SK_ENV: SK}
    )
    with pytest.raises(LangfuseError, match="could not reach"):
        LangfuseRest(closed).list_evaluators()
