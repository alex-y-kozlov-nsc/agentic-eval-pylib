"""The model access layer: settings, limiter, retry, the System One decision model and the model factory."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from strands.decisions import Question, Uncertain
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
    StructuredOutputException,
)

from agentic_eval_pylib.llm import (
    ConcurrencyLimiter,
    GatewayAuthError,
    GatewayError,
    GatewaySettings,
    MissingKey,
    SystemOneDecisionModel,
    make_model,
    retry_async,
)
from agentic_eval_pylib.testing import FakeLiteLLM

KEY_ENV = "TEST_GATEWAY_KEY"
KEY = "synthetic-key-value-123"
STATE = "SYNTHETIC-STATE-TEXT"
YES_NO: dict[str, Question] = {"q": {"question": "Is it grounded?", "choices": "boolean"}}


@pytest.fixture
def fake() -> Iterator[FakeLiteLLM]:
    server = FakeLiteLLM(key=KEY)
    server.url = server.start()  # type: ignore[attr-defined]
    yield server
    server.stop()


def settings_for(fake: FakeLiteLLM, **kw: Any) -> GatewaySettings:
    defaults: dict[str, Any] = {"retry_base_delay_s": 0.0}
    defaults.update(kw)
    return GatewaySettings.from_env(
        base_url=fake.url,
        key_env=KEY_ENV,
        environ={KEY_ENV: KEY},
        **defaults,  # type: ignore[attr-defined]
    )


def ask(model: SystemOneDecisionModel, questions: dict[str, Question] | None = None, state: str = STATE) -> Any:
    return asyncio.run(model.ask(state, questions or YES_NO))


# ---- settings


def test_missing_key_names_only_the_variable() -> None:
    with pytest.raises(MissingKey) as caught:
        GatewaySettings.from_env(base_url="http://x", key_env=KEY_ENV, environ={})
    assert KEY_ENV in str(caught.value)


def test_blank_key_is_missing() -> None:
    with pytest.raises(MissingKey):
        GatewaySettings.from_env(base_url="http://x", key_env=KEY_ENV, environ={KEY_ENV: "   "})


def test_the_key_is_not_in_repr_or_str() -> None:
    s = GatewaySettings.from_env(base_url="http://x/", key_env=KEY_ENV, environ={KEY_ENV: KEY})
    assert KEY not in repr(s) and KEY not in str(s)
    assert s.openai_base_url == "http://x/v1"
    assert s.system_one_url == "http://x/v1/systemone"


# ---- limiter and retry


def test_limiter_one_at_a_time() -> None:
    limiter = ConcurrencyLimiter({"slow": 1})
    active = 0
    peak = 0

    async def work() -> None:
        nonlocal active, peak
        async with limiter.slot("slow"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    async def run() -> None:
        await asyncio.gather(*(work() for _ in range(6)))

    asyncio.run(run())
    assert peak == 1


def test_limiter_does_not_limit_an_unlisted_model() -> None:
    limiter = ConcurrencyLimiter({"slow": 1})
    peak = 0
    active = 0

    async def work() -> None:
        nonlocal active, peak
        async with limiter.slot("fast"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    async def run() -> None:
        await asyncio.gather(*(work() for _ in range(4)))

    asyncio.run(run())
    assert peak == 4


def test_limiter_works_across_event_loops() -> None:
    limiter = ConcurrencyLimiter({"m": 1})

    async def once() -> str:
        async with limiter.slot("m"):
            return "ok"

    assert asyncio.run(once()) == "ok"
    assert asyncio.run(once()) == "ok"


def test_limiter_rejects_a_limit_below_one() -> None:
    with pytest.raises(ValueError):
        ConcurrencyLimiter({"m": 0})


def test_retry_retries_listed_errors_only() -> None:
    calls = {"n": 0}

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError
        return "done"

    async def no_sleep(_: float) -> None:
        return None

    assert asyncio.run(retry_async(flaky, attempts=3, retry_on=(TimeoutError,), sleep=no_sleep)) == "done"
    assert calls["n"] == 3

    async def wrong() -> str:
        calls["n"] += 1
        raise KeyError("x")

    calls["n"] = 0
    with pytest.raises(KeyError):
        asyncio.run(retry_async(wrong, attempts=3, retry_on=(TimeoutError,), sleep=no_sleep))
    assert calls["n"] == 1


def test_retry_gives_up_after_the_attempts() -> None:
    calls = {"n": 0}

    async def always() -> str:
        calls["n"] += 1
        raise TimeoutError

    async def no_sleep(_: float) -> None:
        return None

    with pytest.raises(TimeoutError):
        asyncio.run(retry_async(always, attempts=2, retry_on=(TimeoutError,), sleep=no_sleep))
    assert calls["n"] == 2


# ---- System One decision model


def test_boolean_question_is_a_noul_question(fake: FakeLiteLLM) -> None:
    fake.noul["q"] = 0.9
    model = SystemOneDecisionModel(settings_for(fake), "strands-decider-e4b")
    result = ask(model)
    assert result.answers == {"q": True}
    assert result.metadata.probabilities["q"] == {"true": 0.9, "false": pytest.approx(0.1)}
    assert result.metadata.confidence["q"] == pytest.approx(0.8)
    assert result.metadata.provider_name == "litellm"
    assert result.metadata.model_id == "fake-upstream-for-strands-decider-e4b"
    assert result.usage == {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12}
    sent = fake.requests[-1]
    assert sent["authorized"] and sent["path"] == "/v1/systemone"
    assert sent["body"]["model"] == "strands-decider-e4b"
    assert sent["body"]["state"] == STATE
    assert sent["body"]["questions"] == {"q": {"type": "noul", "instructions": "Is it grounded?"}}


def test_a_low_probability_is_false(fake: FakeLiteLLM) -> None:
    fake.noul["q"] = 0.2
    assert ask(SystemOneDecisionModel(settings_for(fake), "m")).answers == {"q": False}


def test_choice_question(fake: FakeLiteLLM) -> None:
    fake.choice["q"] = "partial"
    questions: dict[str, Question] = {"q": {"question": "How complete?", "choices": ["none", "partial", "full"]}}
    result = ask(SystemOneDecisionModel(settings_for(fake), "m"), questions)
    assert result.answers == {"q": "partial"}
    assert set(result.metadata.probabilities["q"]) == {"none", "partial", "full"}
    assert fake.requests[-1]["body"]["questions"]["q"] == {
        "type": "choice",
        "instructions": "How complete?",
        "criteria": {"none": None, "partial": None, "full": None},
    }


def test_a_scale_is_asked_as_choices(fake: FakeLiteLLM) -> None:
    fake.choice["q"] = "3"
    questions: dict[str, Question] = {"q": {"question": "Level?", "choices": ["0", "1", "2", "3", "4"]}}
    result = ask(SystemOneDecisionModel(settings_for(fake), "m"), questions)
    assert result.answers == {"q": "3"}
    assert sum(result.metadata.probabilities["q"].values()) == pytest.approx(1.0)


def test_several_questions_in_one_call(fake: FakeLiteLLM) -> None:
    fake.noul["a"] = 0.1
    questions: dict[str, Question] = {
        "a": {"question": "A?", "choices": "boolean"},
        "b": {"question": "B?", "choices": ["x", "y"]},
    }
    result = ask(SystemOneDecisionModel(settings_for(fake), "m"), questions)
    assert result.answers == {"a": False, "b": "x"}
    assert len(fake.requests) == 1


def test_low_confidence_is_uncertain(fake: FakeLiteLLM) -> None:
    fake.noul["q"] = 0.55  # confidence 0.1
    questions: dict[str, Question] = {
        "q": {"question": "?", "choices": "boolean", "uncertainty": {"min_confidence": 0.5}}
    }
    result = ask(SystemOneDecisionModel(settings_for(fake), "m"), questions)
    assert isinstance(result.answers["q"], Uncertain)


def test_the_default_minimum_confidence_applies(fake: FakeLiteLLM) -> None:
    fake.noul["q"] = 0.55
    model = SystemOneDecisionModel(settings_for(fake), "m", default_min_confidence=0.5)
    assert isinstance(ask(model).answers["q"], Uncertain)
    questions: dict[str, Question] = {"q": {"question": "?", "choices": "boolean", "uncertainty": False}}
    assert ask(model, questions).answers == {"q": True}


def test_a_question_without_a_model_name_is_refused(fake: FakeLiteLLM) -> None:
    with pytest.raises(ValueError):
        SystemOneDecisionModel(settings_for(fake), " ")


def scale(model: SystemOneDecisionModel, levels: list[str] | None = None) -> Any:
    return asyncio.run(
        model.ask_scale(
            STATE, "How complete is the answer?", levels if levels is not None else ["0", "1", "2", "3", "4"]
        )
    )


def test_ask_scale_uses_the_native_score_type(fake: FakeLiteLLM) -> None:
    fake.level["scale"] = 3
    result = scale(SystemOneDecisionModel(settings_for(fake), "strands-decider-e4b"))
    assert 0 <= result.score <= 4
    assert result.score == pytest.approx(0.3 / 4 * (0 + 1 + 2 + 4) + 0.7 * 3, abs=1e-3)
    assert result.confidence == 0.7 and result.model_id == "fake-upstream-for-strands-decider-e4b"
    assert set(result.probabilities) == {"0", "1", "2", "3", "4"}
    assert result.usage == {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12}
    assert result.latency_ms >= 0
    assert fake.requests[-1]["body"]["questions"] == {
        "scale": {"type": "score", "instructions": "How complete is the answer?", "criteria": ["0", "1", "2", "3", "4"]}
    }


@pytest.mark.parametrize("levels", [[], ["only"], ["a", "a"], ["a", " "]])
def test_a_bad_scale_is_refused_before_any_request(fake: FakeLiteLLM, levels: list[str]) -> None:
    with pytest.raises(ValueError):
        scale(SystemOneDecisionModel(settings_for(fake), "m"), levels)
    assert fake.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "noul", "noul": 0.5},  # wrong type
        {"type": "score", "score": 9.0, "confidence": 0.5, "probabilities": {"a": 0.5, "b": 0.5}},  # outside the scale
        {"type": "score", "score": "1", "confidence": 0.5, "probabilities": {"a": 0.5, "b": 0.5}},  # not a number
        {"type": "score", "score": 0.5, "confidence": 0.5, "probabilities": {"a": 0.5}},  # missing level
        {"type": "score", "score": 0.5, "confidence": 0.5, "probabilities": {"a": 0.9, "b": 0.9}},  # sum
        {"type": "score", "score": 0.5, "probabilities": {"a": 0.5, "b": 0.5}},  # no confidence
    ],
)
def test_malformed_scale_answers(fake: FakeLiteLLM, answer: dict[str, Any]) -> None:
    fake.raw_response = {"model": "m", "answers": {"scale": answer}}
    with pytest.raises(StructuredOutputException):
        scale(SystemOneDecisionModel(settings_for(fake), "m"), ["a", "b"])


def test_a_scale_is_limited_like_other_asks() -> None:
    server = FakeLiteLLM(key=KEY, delay_s=0.05)
    server.url = server.start()  # type: ignore[attr-defined]
    try:
        model = SystemOneDecisionModel(settings_for(server, limits={"m": 1}), "m")

        async def run() -> None:
            await asyncio.gather(
                model.ask_scale(STATE, "?", ["a", "b"]),
                model.ask(STATE, YES_NO),
                model.ask_scale(STATE, "?", ["a", "b"]),
            )

        asyncio.run(run())
        assert server.max_in_flight == 1
    finally:
        server.stop()


# ---- errors


def test_throttling_is_retried_then_succeeds(fake: FakeLiteLLM) -> None:
    fake.fail_next(429)
    assert ask(SystemOneDecisionModel(settings_for(fake), "m")).answers == {"q": True}
    assert len(fake.requests) == 2


def test_throttling_gives_up_with_the_strands_exception(fake: FakeLiteLLM) -> None:
    fake.fail_next(503, 5)
    with pytest.raises(ModelThrottledException):
        ask(SystemOneDecisionModel(settings_for(fake, max_attempts=2), "m"))
    assert len(fake.requests) == 2


def test_a_refused_key_names_the_variable_and_is_not_retried(fake: FakeLiteLLM) -> None:
    settings = GatewaySettings.from_env(base_url=fake.url, key_env=KEY_ENV, environ={KEY_ENV: "wrong-key-value-999"})  # type: ignore[attr-defined]
    with pytest.raises(GatewayAuthError) as caught:
        ask(SystemOneDecisionModel(settings, "m"))
    assert KEY_ENV in str(caught.value)
    assert "wrong-key-value-999" not in str(caught.value) and KEY not in str(caught.value)
    assert len(fake.requests) == 1


def test_413_is_a_context_overflow(fake: FakeLiteLLM) -> None:
    fake.fail_next(413)
    with pytest.raises(ContextWindowOverflowException):
        ask(SystemOneDecisionModel(settings_for(fake), "m"))
    assert len(fake.requests) == 1


def test_a_server_error_is_a_gateway_error_and_not_retried(fake: FakeLiteLLM) -> None:
    fake.fail_next(500)
    with pytest.raises(GatewayError) as caught:
        ask(SystemOneDecisionModel(settings_for(fake), "m"))
    assert not isinstance(caught.value, GatewayAuthError)
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "response",
    [
        "not json",
        "[1, 2]",
        '{"answers": {}}',  # no model
        '{"model": "m"}',  # no answers
        '{"model": "m", "answers": {}}',  # no answer for q
        '{"model": "m", "answers": {"q": {"type": "choice"}}}',  # wrong type
        '{"model": "m", "answers": {"q": {"type": "noul", "noul": 1.5}}}',  # not a probability
        '{"model": "m", "answers": {"q": {"type": "noul", "noul": NaN}}}',  # NaN
        '{"model": "m", "answers": {"q": {"type": "noul", "noul": true}}}',  # a boolean is not a probability
    ],
)
def test_malformed_responses(fake: FakeLiteLLM, response: str) -> None:
    fake.raw_response = response
    with pytest.raises(StructuredOutputException):
        ask(SystemOneDecisionModel(settings_for(fake), "m"))


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": "z", "probabilities": {"x": 0.5, "y": 0.5}, "confidence": 0.5},  # unknown choice
        {"type": "choice", "choice": "x", "probabilities": {"x": 0.5}, "confidence": 0.5},  # missing choice
        {"type": "choice", "choice": "x", "probabilities": {"x": 0.6, "y": 0.6}, "confidence": 0.6},  # sum
        {"type": "choice", "choice": "y", "probabilities": {"x": 0.7, "y": 0.3}, "confidence": 0.3},  # not the highest
        {"type": "choice", "choice": "x", "probabilities": {"x": 0.7, "y": 0.3}},  # no confidence
    ],
)
def test_malformed_choice_answers(fake: FakeLiteLLM, answer: dict[str, Any]) -> None:
    fake.raw_response = {"model": "m", "answers": {"q": answer}}
    questions: dict[str, Question] = {"q": {"question": "?", "choices": ["x", "y"]}}
    with pytest.raises(StructuredOutputException):
        ask(SystemOneDecisionModel(settings_for(fake), "m"), questions)


def test_rounded_probabilities_are_accepted(fake: FakeLiteLLM) -> None:
    probabilities = {"x": 0.3333, "y": 0.3333, "z": 0.3333}  # sums to 0.9999
    fake.raw_response = {
        "model": "m",
        "answers": {"q": {"type": "choice", "choice": "x", "probabilities": probabilities, "confidence": 0.3}},
    }
    questions: dict[str, Question] = {"q": {"question": "?", "choices": ["x", "y", "z"]}}
    assert ask(SystemOneDecisionModel(settings_for(fake), "m"), questions).answers == {"q": "x"}


def test_a_missing_usage_is_none(fake: FakeLiteLLM) -> None:
    fake.raw_response = {"model": "m", "answers": {"q": {"type": "noul", "noul": 0.9}}}
    assert ask(SystemOneDecisionModel(settings_for(fake), "m")).usage is None


def test_errors_never_hold_the_state_or_the_key(fake: FakeLiteLLM) -> None:
    for status in (401, 413, 429, 500, 503):
        fake.fail_next(status, 5)
        with pytest.raises(Exception) as caught:  # noqa: B017 - every exception type is under test here
            ask(SystemOneDecisionModel(settings_for(fake, max_attempts=1), "m"))
        text = f"{caught.value!s} {caught.value!r}"
        assert STATE not in text and KEY not in text
        fake._failures.clear()


# ---- concurrency


def asks(model: SystemOneDecisionModel, count: int) -> None:
    async def run() -> None:
        await asyncio.gather(*(model.ask(STATE, YES_NO) for _ in range(count)))

    asyncio.run(run())


def test_a_limit_of_one_means_one_request_in_flight() -> None:
    server = FakeLiteLLM(key=KEY, delay_s=0.05)
    server.url = server.start()  # type: ignore[attr-defined]
    try:
        settings = settings_for(server, limits={"strands-decider-e4b": 1})
        asks(SystemOneDecisionModel(settings, "strands-decider-e4b"), 5)
        assert len(server.requests) == 5
        assert server.max_in_flight == 1
    finally:
        server.stop()


def test_without_a_limit_requests_overlap() -> None:
    server = FakeLiteLLM(key=KEY, delay_s=0.1)
    server.url = server.start()  # type: ignore[attr-defined]
    try:
        asks(SystemOneDecisionModel(settings_for(server), "m"), 4)
        assert server.max_in_flight > 1
    finally:
        server.stop()


def test_the_limit_is_shared_between_instances_with_one_limiter() -> None:
    server = FakeLiteLLM(key=KEY, delay_s=0.05)
    server.url = server.start()  # type: ignore[attr-defined]
    try:
        settings = settings_for(server)
        limiter = ConcurrencyLimiter({"m": 1})
        first = SystemOneDecisionModel(settings, "m", limiter=limiter)
        second = SystemOneDecisionModel(settings, "m", limiter=limiter)

        async def run() -> None:
            await asyncio.gather(first.ask(STATE, YES_NO), second.ask(STATE, YES_NO), first.ask(STATE, YES_NO))

        asyncio.run(run())
        assert server.max_in_flight == 1
    finally:
        server.stop()


# ---- model factory and the fake itself


def test_make_model_points_the_openai_client_at_the_gateway() -> None:
    settings = GatewaySettings.from_env(
        base_url="http://gateway.example:4000/", key_env=KEY_ENV, environ={KEY_ENV: KEY}, timeout_s=30
    )
    model = make_model(settings, "claude-haiku-4.5", temperature=0)
    assert model.client_args["base_url"] == "http://gateway.example:4000/v1"
    assert model.client_args["max_retries"] == 0
    assert model.client_args["timeout"] == 30
    assert model.config["model_id"] == "claude-haiku-4.5"
    assert model.config["params"] == {"temperature": 0}
    assert KEY not in repr(settings)


def test_make_model_refuses_a_blank_name() -> None:
    settings = GatewaySettings.from_env(base_url="http://x", key_env=KEY_ENV, environ={KEY_ENV: KEY})
    with pytest.raises(ValueError):
        make_model(settings, "")


def test_the_fake_serves_models_and_rejects_a_wrong_key(fake: FakeLiteLLM) -> None:
    import httpx

    ok = httpx.get(f"{fake.url}/v1/models", headers={"Authorization": f"Bearer {KEY}"})  # type: ignore[attr-defined]
    assert ok.status_code == 200 and ok.json()["data"] == [{"id": "fake-model"}]
    bad = httpx.get(f"{fake.url}/v1/models", headers={"Authorization": "Bearer nope"})  # type: ignore[attr-defined]
    assert bad.status_code == 401
