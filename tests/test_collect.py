"""Collecting a conversation: the app client, the simulated user with its leak guard, and every stop reason."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from strands.types.exceptions import ModelThrottledException, StructuredOutputException

from agentic_eval_pylib.collect import (
    AnswererError,
    AuthError,
    Exchange,
    HttpTarget,
    NoTraceError,
    TargetError,
    TieredUser,
    packaged_answerer_prompt,
    parse_stream,
    render_reply,
    request_body,
    run_case,
)
from agentic_eval_pylib.contracts import Case, Message
from agentic_eval_pylib.contracts.base import text_hash
from agentic_eval_pylib.contracts.trajectory import SimulatedUserReply
from agentic_eval_pylib.llm import ConcurrencyLimiter, GatewayAuthError, GatewaySettings, SystemOneDecisionModel
from agentic_eval_pylib.testing import FakeLiteLLM
from agentic_eval_pylib.testing.scripted_target import ScriptedTarget, clarification_body, trace_body

FRAMES = Path(__file__).parent / "fixtures" / "frames"
GOLDEN = "SYNTHETIC golden answer: the plan covers dental cleanings twice a year for full-time employees."


def make_case(case_id: str = "1", golden: str = GOLDEN, prior: list[Message] | None = None) -> Case:
    return Case(
        id=case_id,
        persona="manager",
        user_query="SYNTHETIC question one",
        golden_answer=golden,
        prior_turns=prior or [],
    )


class ScriptedLLM:
    model_name = "fake-llm"

    def __init__(self, outputs: list[Mapping[str, Any] | BaseException]) -> None:
        self.outputs = list(outputs)
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system: str, user: str) -> Mapping[str, Any]:
        self.calls.append((system, user))
        item = self.outputs.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


SYSTEM, _ = packaged_answerer_prompt()


class FixedUser:
    """A user that replies with fixed text, to test the conversation loop alone."""

    def __init__(self, replies: list[str | BaseException]) -> None:
        self.replies = list(replies)
        self.asked: list[tuple[str, tuple[str, ...], int]] = []

    async def reply(self, case: Case, question: str, options: Any, history: Any) -> SimulatedUserReply:
        self.asked.append((question, tuple(options), len(history)))
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return SimulatedUserReply(kind="value", value=item, reply=item)


def collect(case: Case, target: ScriptedTarget, user: Any = None, **kw: Any) -> Any:
    ids = iter(f"id{i}" for i in range(100))
    return asyncio.run(
        run_case(
            case,
            run_id="run-1",
            target=target,
            user=user or FixedUser([]),
            max_clarifications=kw.pop("cap", 3),
            new_id=lambda: next(ids),
            clock=lambda: datetime(2026, 11, 30, tzinfo=UTC),
            **kw,
        )
    )


# ---- the stream and the request


def sse(*payloads: Any) -> list[str]:
    return [f"data: {json.dumps(p)}" if not isinstance(p, str) else p for p in payloads] + ["data: [DONE]"]


def chunk(text: str) -> dict[str, Any]:
    return {"object": "chat.completion.chunk", "choices": [{"delta": {"content": text}}]}


def test_parse_stream_joins_chunks_removes_status_lines_and_finds_the_frame() -> None:
    frame = json.loads((FRAMES / "answer.json").read_text())
    lines = sse(
        chunk("__status__: searching\n"), chunk("Hello "), chunk("world"), "event: ping", "data: not json", frame
    )
    text, found = parse_stream(lines)
    assert text == "Hello world" and found == frame


def test_parse_stream_without_a_frame() -> None:
    assert parse_stream(sse(chunk("text"))) == ("text", None)


def test_the_request_body_has_the_design_fields() -> None:
    case = make_case(prior=[Message(role="user", content="earlier"), Message(role="assistant", content="reply")])
    body = request_body(case, "conv-1", "msg-1", [*case.prior_turns, Message(role="user", content="now")])
    assert body == {
        "conversationId": "conv-1",
        "messageId": "msg-1",
        "use_case": "hr_documents",
        "persona": "manager",
        "messages": [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "now"},
        ],
    }


def http_target(handler: Any, token: str = "synthetic-token", **kw: Any) -> HttpTarget:
    return HttpTarget(
        "http://app.test/chat/completions", token, transport=httpx.MockTransport(handler), retry_delay_s=0.0, **kw
    )


def send(target: HttpTarget, case: Case | None = None) -> Any:
    case = case or make_case()
    return asyncio.run(
        target.send_turn(
            case=case, conversation_id="c", message_id="m", messages=[Message(role="user", content=case.user_query)]
        )
    )


def stream_response(lines: list[str]) -> httpx.Response:
    return httpx.Response(200, content="\n".join(lines).encode(), headers={"content-type": "text/event-stream"})


def test_http_target_sends_headers_and_returns_text_and_frame() -> None:
    seen: list[httpx.Request] = []
    frame = json.loads((FRAMES / "answer.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return stream_response(sse(chunk("SYNTHETIC "), chunk("answer"), frame))

    result = send(http_target(handler))
    assert result.content_text == "SYNTHETIC answer" and result.frame["object"] == "hr.eval_trace"
    assert result.latency_ms >= 0
    request = seen[0]
    assert request.headers["authorization"] == "Bearer synthetic-token"
    assert request.headers["x-nsiq-eval-trace"] == "1" and request.headers["accept"] == "text/event-stream"
    assert json.loads(request.content)["use_case"] == "hr_documents"


def test_a_401_is_an_auth_error_and_is_not_retried() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, text="SYNTHETIC-SECRET body")

    with pytest.raises(AuthError) as caught:
        send(http_target(handler, token="synthetic-token"))
    assert (
        len(calls) == 1 and "synthetic-token" not in str(caught.value) and "SYNTHETIC-SECRET" not in str(caught.value)
    )


def test_a_server_error_is_retried_once() -> None:
    frame = json.loads((FRAMES / "answer.json").read_text())
    responses = [httpx.Response(503), stream_response(sse(chunk("ok"), frame))]
    assert send(http_target(lambda r: responses.pop(0))).content_text == "ok"
    failing = [httpx.Response(502), httpx.Response(502)]
    with pytest.raises(TargetError, match="after a retry"):
        send(http_target(lambda r: failing.pop(0)))


def test_a_transport_error_is_retried_once() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused")

    with pytest.raises(TargetError, match="ConnectError"):
        send(http_target(handler))
    assert len(calls) == 2


def test_a_client_error_is_final_and_its_body_is_not_in_the_message() -> None:
    with pytest.raises(TargetError) as caught:
        send(http_target(lambda r: httpx.Response(422, text="SYNTHETIC-SECRET echoed content")))
    assert "422" in str(caught.value) and "SYNTHETIC-SECRET" not in str(caught.value)


def test_no_frame_is_a_no_trace_error() -> None:
    with pytest.raises(NoTraceError):
        send(http_target(lambda r: stream_response(sse(chunk("text only")))))


def test_a_stream_that_never_ends_is_cut_off() -> None:
    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            while True:
                await asyncio.sleep(0.01)
                yield b'data: {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "x"}}]}\n'

    target = http_target(lambda r: httpx.Response(200, stream=Endless()), timeout_s=0.1)
    with pytest.raises(TargetError, match="no complete reply"):
        send(target)


def test_the_token_is_not_in_the_repr_and_must_not_be_empty() -> None:
    assert "synthetic-token" not in repr(http_target(lambda r: httpx.Response(200)))
    with pytest.raises(ValueError):
        HttpTarget("http://x", " ")


# ---- the leak guard and the reply rules


def render(raw: dict[str, Any], options: list[str] | None = None, golden: str = GOLDEN) -> SimulatedUserReply:
    return render_reply(raw, options=options or [], golden_answer=golden, model="m")


def test_render_each_kind() -> None:
    assert render({"kind": "option", "option_index": 1, "rationale": " why  now "}, ["A", "B"]).reply == "B"
    value = render({"kind": "value", "value": "Non-agreement, full-time"})
    assert (value.kind, value.reply, value.value, value.model) == (
        "value",
        "Non-agreement, full-time",
        "Non-agreement, full-time",
        "m",
    )
    assert render({"kind": "all"}).reply == "All of them." and render({"kind": "not_sure"}).reply == "I'm not sure."
    assert render({"kind": "option", "option_index": 0, "rationale": " why  now "}, ["A"]).rationale == "why now"


@pytest.mark.parametrize(
    ("raw", "options", "rule"),
    [
        ({"kind": "option", "option_index": 2}, ["A", "B"], "option_index must be one of 0..1"),
        ({"kind": "option", "option_index": True}, ["A"], "option_index"),
        ({"kind": "option"}, [], "option_index must be one of 0..-1"),
        ({"kind": "value", "value": "  "}, [], "needs a non-empty value"),
        (
            {"kind": "value", "value": "one two three four five six seven eight nine ten eleven twelve thirteen"},
            [],
            "more than 12 words",
        ),
        ({"kind": "maybe"}, [], "kind must be"),
    ],
)
def test_render_refuses(raw: dict[str, Any], options: list[str], rule: str) -> None:
    with pytest.raises(ValueError, match=rule):
        render(raw, options)


def test_the_leak_guard_refuses_copied_golden_wording() -> None:
    copied = "dental cleanings twice a year for full-time employees"  # a run of the golden answer
    with pytest.raises(ValueError, match="copies wording") as caught:
        render({"kind": "value", "value": copied})
    assert "dental" not in str(caught.value)
    render({"kind": "value", "value": "I work full time"})  # shares only short fragments
    render({"kind": "value", "value": "dental cleanings"})  # a two-word overlap is below the shortest span


def test_a_short_golden_answer_is_guarded_by_a_shorter_run() -> None:
    with pytest.raises(ValueError, match="copies wording"):
        render({"kind": "value", "value": "covers cleanings twice"}, golden="The plan covers cleanings twice yearly.")


# ---- the tiered user


@pytest.fixture
def litellm() -> Any:
    server = FakeLiteLLM(key="synthetic-key")
    url = server.start()
    yield (
        server,
        GatewaySettings.from_env(base_url=url, key_env="K", environ={"K": "synthetic-key"}, retry_base_delay_s=0.0),
    )
    server.stop()


def tiered(settings: GatewaySettings, llm: ScriptedLLM, band: tuple[float, float] | None = None) -> TieredUser:
    decider = SystemOneDecisionModel(settings, "strands-decider-e4b", limiter=ConcurrencyLimiter({}))
    return TieredUser(llm=llm, system_prompt=SYSTEM, decider=decider, band=band)


def ask_user(
    user: TieredUser, options: list[str], history: list[Exchange] | None = None, case: Case | None = None
) -> SimulatedUserReply:
    return asyncio.run(user.reply(case or make_case(), "SYNTHETIC clarification?", options, history or []))


def test_options_go_through_the_decider(litellm: Any) -> None:
    server, settings = litellm
    server.choice["reply"] = "1. Part-time"
    llm = ScriptedLLM([])
    reply = ask_user(tiered(settings, llm), ["Full-time", "Part-time"])
    assert (reply.kind, reply.option_index, reply.reply, reply.model) == (
        "option",
        1,
        "Part-time",
        "strands-decider-e4b",
    )
    assert llm.calls == []
    sent = server.requests[-1]["body"]
    assert sent["questions"]["reply"]["type"] == "choice"
    assert list(sent["questions"]["reply"]["criteria"]) == ["0. Full-time", "1. Part-time", "none of these fit"]
    assert GOLDEN in sent["state"] and "SYNTHETIC question one" in sent["state"]


def test_none_fits_escalates_to_the_llm(litellm: Any) -> None:
    server, settings = litellm
    server.choice["reply"] = "none of these fit"
    llm = ScriptedLLM([{"kind": "value", "value": "Non-agreement", "rationale": "r"}])
    reply = ask_user(tiered(settings, llm), ["Full-time", "Part-time"])
    assert (reply.kind, reply.reply, reply.model) == ("value", "Non-agreement", "fake-llm")


def test_a_low_probability_inside_the_band_escalates(litellm: Any) -> None:
    server, settings = litellm  # the fake gives the chosen option probability 0.8
    llm = ScriptedLLM([{"kind": "option", "option_index": 0, "rationale": "r"}])
    assert ask_user(tiered(settings, llm, band=(0.3, 0.9)), ["A", "B"]).model == "fake-llm"
    llm2 = ScriptedLLM([])
    assert ask_user(tiered(settings, llm2, band=(0.3, 0.7)), ["A", "B"]).model == "strands-decider-e4b"


def test_no_options_means_the_llm_without_asking_the_decider(litellm: Any) -> None:
    server, settings = litellm
    llm = ScriptedLLM([{"kind": "all", "rationale": "r"}])
    assert ask_user(tiered(settings, llm), []).reply == "All of them."
    assert server.requests == []


def test_an_unavailable_decider_falls_back_to_the_llm(litellm: Any) -> None:
    server, settings = litellm
    server.fail_next(503, 5)
    llm = ScriptedLLM([{"kind": "option", "option_index": 0, "rationale": "r"}])
    assert ask_user(tiered(settings, llm), ["A", "B"]).model == "fake-llm"


def test_a_refused_gateway_key_stops_the_run(litellm: Any) -> None:
    _, good = litellm
    settings = GatewaySettings.from_env(base_url=good.base_url, key_env="K", environ={"K": "wrong-key"})
    llm = ScriptedLLM([])
    with pytest.raises(GatewayAuthError):
        ask_user(tiered(settings, llm), ["A", "B"])
    assert llm.calls == []  # a refused key stops the run: it does not fall back to the LLM


def test_the_llm_gets_a_second_attempt_naming_the_broken_rule() -> None:
    copied = "dental cleanings twice a year for full-time employees"
    llm = ScriptedLLM([{"kind": "value", "value": copied}, {"kind": "value", "value": "I work full time"}])
    user = TieredUser(llm=llm, system_prompt=SYSTEM)
    assert ask_user(user, []).reply == "I work full time"
    assert "Your previous reply was invalid: value copies wording from the golden answer" in llm.calls[1][1]


def test_the_llm_prompt_holds_the_situation_and_the_history() -> None:
    llm = ScriptedLLM([{"kind": "option", "option_index": 0}])
    history = [Exchange(question="Earlier question?", options=("x",), reply="Earlier reply")]
    ask_user(TieredUser(llm=llm, system_prompt=SYSTEM), ["A", "B"], history)
    system, prompt = llm.calls[0]
    assert system == SYSTEM
    assert "SYNTHETIC question one" in prompt and "0. A" in prompt and "Earlier reply" in prompt
    assert f"Golden answer (never reveal it):\n{GOLDEN}" in prompt


@pytest.mark.parametrize(
    "failure",
    [{"kind": "value", "value": ""}, StructuredOutputException("no output")],
)
def test_two_bad_attempts_are_an_answerer_error_without_content(failure: Any) -> None:
    llm = ScriptedLLM([failure, failure])
    with pytest.raises(AnswererError) as caught:
        ask_user(TieredUser(llm=llm, system_prompt=SYSTEM), [])
    assert GOLDEN not in str(caught.value) and "case 1" in str(caught.value)


def test_a_throttled_model_is_an_answerer_error() -> None:
    llm = ScriptedLLM([ModelThrottledException("busy")])
    with pytest.raises(AnswererError, match="unavailable"):
        ask_user(TieredUser(llm=llm, system_prompt=SYSTEM), [])


def test_the_packaged_answerer_prompt_is_the_fallback_copy() -> None:
    text, ref = packaged_answerer_prompt()
    assert "golden answer" in text and "12 words" in text
    assert ref.name == "hr.answerer" and ref.source == "fallback" and ref.sha256 == text_hash(text)


# ---- the conversation: every stop reason


def test_an_answer_ends_the_conversation() -> None:
    target = ScriptedTarget({"1": [trace_body("answer", "SYNTHETIC final")]})
    got = collect(make_case(), target)
    assert got.stop_reason == "answer" and len(got.turns) == 1 and got.is_answered() and got.warnings == []
    assert got.run_id == "run-1" and got.case_id == "1" and got.conversation_id == "eval-id0"
    assert got.golden_answer_hash == text_hash(GOLDEN) and got.turns[0].message_id == "msg-id1"
    assert target.requests[0]["conversationId"] == "eval-id0"


@pytest.mark.parametrize("outcome", ["route_to_contact", "guardrail", "error"])
def test_the_app_can_end_the_conversation_itself(outcome: str) -> None:
    got = collect(make_case(), ScriptedTarget({"1": [trace_body(outcome, "SYNTHETIC text")]}))
    assert got.stop_reason == outcome and got.error is None


def test_a_clarification_is_answered_and_the_history_is_echoed_verbatim() -> None:
    target = ScriptedTarget(
        {"1": [clarification_body("Which plan?", ["Gold", "Silver"]), trace_body("answer", "SYNTHETIC final")]}
    )
    user = FixedUser(["Gold"])
    got = collect(make_case(), target, user)
    assert got.stop_reason == "answer" and [t.outcome for t in got.turns] == ["clarification", "answer"]
    assert user.asked == [("Which plan?", ("Gold", "Silver"), 0)]
    assert got.turns[0].reply is not None and got.turns[0].reply.reply == "Gold" and got.turns[1].reply is None
    second = target.requests[1]["messages"]
    assert second == [
        {"role": "user", "content": "SYNTHETIC question one"},
        {"role": "assistant", "content": "Which plan?"},  # the emitted text, as the app stored it
        {"role": "user", "content": "Gold"},
    ]
    assert got.turns[1].messages[-1].content == "Gold"


def test_prior_turns_start_the_history() -> None:
    prior = [Message(role="user", content="earlier"), Message(role="assistant", content="earlier reply")]
    target = ScriptedTarget({"1": [trace_body()]})
    collect(make_case(prior=prior), target)
    assert [m["content"] for m in target.requests[0]["messages"]] == [
        "earlier",
        "earlier reply",
        "SYNTHETIC question one",
    ]


def test_the_clarification_cap() -> None:
    steps = [clarification_body(f"Q{i}?") for i in range(1, 6)]
    user = FixedUser(["a", "b", "c", "d"])
    got = collect(make_case(), ScriptedTarget({"1": steps}), user, cap=3)
    assert got.stop_reason == "clarification_cap" and len(got.turns) == 4 and len(user.asked) == 3
    assert got.error is None and got.turns[-1].reply is None


def test_a_cap_of_zero_stops_at_the_first_clarification() -> None:
    got = collect(make_case(), ScriptedTarget({"1": [clarification_body()]}), FixedUser([]), cap=0)
    assert got.stop_reason == "clarification_cap" and len(got.turns) == 1


def test_a_clarification_outcome_without_a_clarification_is_an_error() -> None:
    body = trace_body("clarification", "SYNTHETIC text")
    got = collect(make_case(), ScriptedTarget({"1": [body]}))
    assert got.stop_reason == "error" and got.error == "clarification outcome without a clarification"


def test_no_trace_target_error_and_answerer_error() -> None:
    assert collect(make_case(), ScriptedTarget({"1": [NoTraceError("no frame")]})).stop_reason == "no_trace"
    target_error = collect(make_case(), ScriptedTarget({"1": [TargetError("HTTP 500")]}))
    assert target_error.stop_reason == "target_error" and target_error.error == "HTTP 500"
    failing = FixedUser([AnswererError("case 1: no valid clarification reply (rule)")])
    got = collect(make_case(), ScriptedTarget({"1": [clarification_body(), trace_body()]}), failing)
    assert got.stop_reason == "answerer_error" and "no valid clarification reply" in (got.error or "")
    assert all(t.needs_retry() for t in (got,)) and len(got.turns) == 1


def test_a_frame_the_library_cannot_read_is_no_trace() -> None:
    target = ScriptedTarget({"1": [trace_body("not-an-outcome")]})
    got = collect(make_case(), target)
    assert got.stop_reason == "no_trace" and got.needs_retry()


def test_an_auth_error_escapes() -> None:
    with pytest.raises(AuthError):
        collect(make_case(), ScriptedTarget({"1": [AuthError("401")]}))


def test_a_refused_gateway_key_escapes() -> None:
    with pytest.raises(GatewayAuthError):
        collect(make_case(), ScriptedTarget({"1": [clarification_body()]}), FixedUser([GatewayAuthError("refused")]))


def test_state_source_warnings_are_recorded_without_content() -> None:
    steps = [clarification_body("Q?"), trace_body("answer", "SYNTHETIC final", state_source="request")]
    got = collect(make_case(), ScriptedTarget({"1": steps}), FixedUser(["a"]))
    assert got.warnings == ["turn 1: state_source=request"]
    first_turn_ok = collect(make_case(), ScriptedTarget({"1": [trace_body(state_source="none")]}))
    assert first_turn_ok.warnings == []  # a first turn has no saved state to match


def test_streamed_text_that_differs_is_a_warning() -> None:
    target = ScriptedTarget({"1": [trace_body()]}, content_override={"1": "SYNTHETIC something else"})
    assert collect(make_case(), target).warnings == ["turn 0: streamed text differs from emitted_text"]


def test_the_trajectory_round_trips_through_json() -> None:
    from agentic_eval_pylib.contracts import Trajectory

    steps = [clarification_body("Q?", ["A"]), trace_body()]
    got = collect(make_case(), ScriptedTarget({"1": steps}), FixedUser(["a"]))
    assert Trajectory.model_validate_json(got.model_dump_json()) == got
