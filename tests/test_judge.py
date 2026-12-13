"""The seven LLM judges on a scripted fake model: conventions, quote checks, batching, retries, errors, cache and single flight."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from strands.types.exceptions import ModelThrottledException, StructuredOutputException

from agentic_eval_pylib.contracts import Chunk, Fact
from agentic_eval_pylib.judge import (
    FACT_SUPPORT_BATCH,
    GatewayJudgeModel,
    LlmJudges,
    VerdictCache,
    cache_key,
    packaged_prompts,
)
from agentic_eval_pylib.llm import GatewayAuthError, GatewaySettings
from agentic_eval_pylib.store import LocalBackend, Store
from agentic_eval_pylib.testing.fake_judge_model import ScriptedJudgeModel

FACTS = [Fact(id="f1", text="SYNTHETIC fact one"), Fact(id="f2", text="SYNTHETIC fact two")]
ANSWER = "The SYNTHETIC plan covers fact one for all employees. Nothing else is stated."
GOLDEN = "SYNTHETIC golden answer"


def chunk(n: int, text: str | None = None, source: str = "doc.pdf") -> Chunk:
    return Chunk(
        rank=n,
        key=f"k{n}",
        text=text or f"SYNTHETIC chunk {n}: the plan covers fact one for all employees",
        source_file_name=source,
    )


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def judges(model: ScriptedJudgeModel, **kw: Any) -> LlmJudges:
    return LlmJudges(model, **kw)


# ---- fact support


def test_fact_support_gives_a_verdict_for_every_fact_and_chunk_with_the_quote_check() -> None:
    model = ScriptedJudgeModel(
        SupportOut={
            "supports": [
                {"chunk": 0, "fact_id": "f1", "quote": "the plan covers fact one"},  # a real quote of chunk 0
                {
                    "chunk": 1,
                    "fact_id": "f2",
                    "quote": "words that are not in the chunk",
                },  # not in chunk 1: unsupported
                {"chunk": 1, "fact_id": "f9", "quote": "the plan covers fact one"},  # an unknown fact id: ignored
                {
                    "chunk": 7,
                    "fact_id": "f1",
                    "quote": "the plan covers fact one",
                },  # a chunk number out of range: ignored
            ]
        }
    )
    verdicts = run(judges(model).fact_support(FACTS, [chunk(1), chunk(2)]))
    assert [(v.subject, v.source, v.value) for v in verdicts] == [
        ("f1", "k1", True),
        ("f2", "k1", False),
        ("f1", "k2", False),
        ("f2", "k2", False),
    ]
    first = verdicts[0]
    assert (
        first.judgement == "fact_support"
        and first.tier == "llm"
        and first.impl == "ours"
        and first.model == "fake-judge"
    )
    assert first.quote == "the plan covers fact one" and verdicts[1].quote is None
    assert (
        first.prompt is not None and first.prompt.name == "hr.judge.fact_support" and first.prompt.source == "fallback"
    )
    assert first.path[0].tier == "llm" and first.path[0].reason == "generative"


def test_fact_support_batches_ten_chunks_and_caches_each_chunk() -> None:
    model = ScriptedJudgeModel(SupportOut={"supports": []})
    j = judges(model)
    chunks = [chunk(n) for n in range(1, 24)]
    assert len(run(j.fact_support(FACTS, chunks))) == 23 * 2
    assert model.count("SupportOut") == 3 and FACT_SUPPORT_BATCH == 10  # 10, 10 and 3
    sizes = [user.count("### Chunk ") for name, _, user in model.calls if name == "SupportOut"]
    assert sorted(sizes) == [3, 10, 10]
    run(j.fact_support(FACTS, chunks))
    assert model.count("SupportOut") == 3  # every chunk was cached
    run(j.fact_support(FACTS, chunks + [chunk(99)]))
    assert model.count("SupportOut") == 4  # only the new chunk is judged


def test_a_chunk_shared_by_two_cases_is_judged_once() -> None:
    model = ScriptedJudgeModel(delay_s=0.05, SupportOut={"supports": []})
    j = judges(model)

    async def both() -> None:
        await asyncio.gather(j.fact_support(FACTS, [chunk(1), chunk(2)]), j.fact_support(FACTS, [chunk(2), chunk(3)]))

    run(both())
    judged = [user.count("### Chunk ") for name, _, user in model.calls if name == "SupportOut"]
    assert sum(judged) == 3  # chunks 1, 2 and 3 once each, though chunk 2 was asked for twice
    assert j.cache.shared >= 1


def test_fact_support_without_facts_or_chunks_makes_no_call() -> None:
    model = ScriptedJudgeModel()
    assert run(judges(model).fact_support([], [chunk(1)])) == [] and run(judges(model).fact_support(FACTS, [])) == []
    assert model.calls == []


def test_an_edited_fact_is_judged_again() -> None:
    model = ScriptedJudgeModel(SupportOut={"supports": []})
    j = judges(model)
    run(j.fact_support(FACTS, [chunk(1)]))
    run(j.fact_support([FACTS[0], Fact(id="f2", text="SYNTHETIC fact two, edited")], [chunk(1)]))
    assert model.count("SupportOut") == 2


# ---- faithfulness (claims and claim support)


def test_faithfulness_has_one_verdict_per_claim_with_the_supporting_file() -> None:
    model = ScriptedJudgeModel(
        ClaimsOut={"claims": ["The plan covers fact one", "  ", "Nothing else is stated"]},
        ClaimSupportOut={
            "verdicts": [
                {"claim_index": 0, "supported": True, "chunk": 0, "quote": "the plan covers fact one"},
                {"claim_index": 1, "supported": True, "chunk": 0, "quote": "an invented quote"},  # not in the chunk
            ]
        },
    )
    verdicts = run(judges(model).faithfulness(ANSWER, [chunk(1, source="Policy.pdf")]))
    assert [(v.judgement, v.subject, v.value, v.source) for v in verdicts] == [
        ("faithfulness", "c1", True, "Policy.pdf"),
        ("faithfulness", "c2", False, None),
    ]
    assert verdicts[0].quote == "the plan covers fact one" and verdicts[0].reason == "The plan covers fact one"


def test_a_claim_without_a_verdict_is_unsupported() -> None:
    model = ScriptedJudgeModel(ClaimsOut={"claims": ["a", "b"]}, ClaimSupportOut={"verdicts": []})
    verdicts = run(judges(model).faithfulness(ANSWER, [chunk(1)]))
    assert [v.value for v in verdicts] == [False, False]


def test_no_context_means_every_claim_is_unsupported_without_asking_the_model() -> None:
    model = ScriptedJudgeModel(ClaimsOut={"claims": ["a", "b"]})
    verdicts = run(judges(model).faithfulness(ANSWER, []))
    assert [v.value for v in verdicts] == [False, False] and model.count("ClaimSupportOut") == 0


def test_an_answer_without_claims_is_not_applicable() -> None:
    model = ScriptedJudgeModel(ClaimsOut={"claims": []})
    verdicts = run(judges(model).faithfulness(ANSWER, [chunk(1)]))
    assert [(v.status, v.value) for v in verdicts] == [("not_applicable", None)]


def test_claims_are_cached_and_claim_support_follows_the_context() -> None:
    model = ScriptedJudgeModel(ClaimsOut={"claims": ["a"]}, ClaimSupportOut={"verdicts": []})
    j = judges(model)
    run(j.faithfulness(ANSWER, [chunk(1)]))
    run(j.faithfulness(ANSWER, [chunk(1)]))
    assert model.count("ClaimsOut") == 1 and model.count("ClaimSupportOut") == 1
    run(
        j.faithfulness(ANSWER, [chunk(1), chunk(2)])
    )  # another context: the support is judged again, the claims are not
    assert model.count("ClaimsOut") == 1 and model.count("ClaimSupportOut") == 2


# ---- coverage, contradiction, correctness, contact


def test_coverage_checks_the_quote_and_fills_missing_facts() -> None:
    model = ScriptedJudgeModel(
        CoverageOut={"verdicts": [{"fact_id": "f1", "covered": True, "quote": "covers fact one"}]}
    )
    verdicts = run(judges(model).fact_coverage(FACTS, ANSWER))
    assert [(v.subject, v.value) for v in verdicts] == [("f1", True), ("f2", False)]
    assert verdicts[0].quote == "covers fact one" and verdicts[1].quote is None
    bad = ScriptedJudgeModel(CoverageOut={"verdicts": [{"fact_id": "f1", "covered": True, "quote": "never said"}]})
    assert run(judges(bad).fact_coverage(FACTS, ANSWER))[0].value is False  # a claimed quote that is not in the answer
    assert run(judges(ScriptedJudgeModel()).fact_coverage([], ANSWER)) == []


def test_contradiction_and_correctness() -> None:
    model = ScriptedJudgeModel(
        ContradictionOut={"contradicts": True, "details": ["one", "two"]},
        CorrectnessOut={"score": 4, "reason": "close"},
    )
    j = judges(model)
    contradiction = run(j.contradiction("q", GOLDEN, ANSWER))
    assert [(v.judgement, v.value, v.reason) for v in contradiction] == [("contradiction", True, "one | two")]
    correctness = run(j.correctness("q", GOLDEN, ANSWER))
    assert [(v.judgement, v.value, v.reason) for v in correctness] == [("correctness", 4, "close")]


def test_contact_gives_routing_and_sensibility() -> None:
    model = ScriptedJudgeModel(
        ContactOut={"routed": True, "department_correct": False, "sensibility": 2, "reason": "wrong team"}
    )
    verdicts = run(judges(model).contact("q", GOLDEN, "SYNTHETIC Department", ANSWER, {"department": "Other"}))
    assert [(v.judgement, v.value) for v in verdicts] == [("contact_routing", False), ("contact_sensibility", 2)]
    assert "SYNTHETIC Department" in model.calls[0][2] and '"department": "Other"' in model.calls[0][2]
    run(judges(model).contact("q", GOLDEN, "SYNTHETIC Department", ANSWER, None))
    assert "Assistant's routing decision:\nnone" in model.calls[1][2]


# ---- retries and errors


def test_a_second_attempt_names_what_was_wrong() -> None:
    model = ScriptedJudgeModel(CorrectnessOut=[StructuredOutputException("no output"), {"score": 3, "reason": "ok"}])
    assert run(judges(model).correctness("q", GOLDEN, ANSWER))[0].value == 3
    assert "Your previous output was invalid: no valid structured output" in model.calls[1][2]


def test_an_invalid_score_is_retried_and_then_a_failure_without_content() -> None:
    model = ScriptedJudgeModel(
        CorrectnessOut=[{"score": 9, "reason": "SYNTHETIC-SECRET"}, {"score": 0, "reason": "SYNTHETIC-SECRET"}]
    )
    verdicts = run(judges(model).correctness("q", GOLDEN, ANSWER))
    assert [(v.status, v.value) for v in verdicts] == [("could_not_evaluate", None)]
    assert (
        verdicts[0].error is not None
        and "SYNTHETIC-SECRET" not in verdicts[0].error
        and "no valid verdict" in verdicts[0].error
    )
    assert model.count("CorrectnessOut") == 2


def test_a_throttled_model_is_a_failure_not_a_score() -> None:
    model = ScriptedJudgeModel(ContradictionOut=[ModelThrottledException("busy")])
    verdicts = run(judges(model).contradiction("q", GOLDEN, ANSWER))
    assert (
        verdicts[0].status == "could_not_evaluate"
        and "unavailable" in (verdicts[0].error or "")
        and verdicts[0].value is None
    )


def test_a_refused_gateway_key_is_not_swallowed() -> None:
    model = ScriptedJudgeModel(ContradictionOut=[GatewayAuthError("refused")])
    with pytest.raises(GatewayAuthError):
        run(judges(model).contradiction("q", GOLDEN, ANSWER))


def test_a_failed_batch_marks_its_chunks_and_the_others_are_judged() -> None:
    model = ScriptedJudgeModel(
        SupportOut=[StructuredOutputException("x"), StructuredOutputException("x"), {"supports": []}]
    )
    chunks = [chunk(n) for n in range(1, 16)]  # a batch of 10 that fails, and a batch of 5 that works
    verdicts = run(judges(model).fact_support(FACTS, chunks))
    failed = [v for v in verdicts if v.status == "could_not_evaluate"]
    assert len(failed) == 10 and all(v.value is None for v in failed) and len(verdicts) == 10 + 5 * 2


def test_failures_are_not_cached() -> None:
    model = ScriptedJudgeModel(CorrectnessOut=[ModelThrottledException("busy"), {"score": 5, "reason": "ok"}])
    j = judges(model)
    assert run(j.correctness("q", GOLDEN, ANSWER))[0].status == "could_not_evaluate"
    assert run(j.correctness("q", GOLDEN, ANSWER))[0].value == 5  # tried again, not served the failure
    assert run(j.correctness("q", GOLDEN, ANSWER))[0].value == 5 and model.count("CorrectnessOut") == 2


def test_attempts_and_concurrency_must_be_positive() -> None:
    with pytest.raises(ValueError):
        LlmJudges(ScriptedJudgeModel(), attempts=0)


# ---- the cache


def test_the_same_inputs_hit_and_a_changed_input_misses() -> None:
    model = ScriptedJudgeModel(CorrectnessOut={"score": 4, "reason": "ok"})
    j = judges(model)
    for _ in range(3):
        run(j.correctness("q", GOLDEN, ANSWER))
    assert model.count("CorrectnessOut") == 1 and j.cache.hits == 2
    run(j.correctness("q", GOLDEN, ANSWER + " More."))
    run(j.correctness("q2", GOLDEN, ANSWER))
    run(j.correctness("q", "another golden", ANSWER))
    assert model.count("CorrectnessOut") == 4


def test_a_changed_prompt_or_model_misses() -> None:
    model = ScriptedJudgeModel(CorrectnessOut={"score": 4, "reason": "ok"})
    cache = VerdictCache()
    run(judges(model, cache=cache).correctness("q", GOLDEN, ANSWER))
    edited = packaged_prompts()
    text, ref = edited.texts["correctness"]
    edited.texts["correctness"] = (text + "\nExtra rule.", ref.model_copy(update={"sha256": "f" * 16}))  # type: ignore[index]
    run(judges(model, prompts=edited, cache=cache).correctness("q", GOLDEN, ANSWER))
    assert model.count("CorrectnessOut") == 2
    other = ScriptedJudgeModel(CorrectnessOut={"score": 4, "reason": "ok"})
    other.model_name = "another-model"
    run(judges(other, cache=cache).correctness("q", GOLDEN, ANSWER))
    assert other.count("CorrectnessOut") == 1


def test_the_cache_is_stored_write_once_and_shared_by_a_new_cache(tmp_path: Path) -> None:
    store = Store(LocalBackend(tmp_path))
    model = ScriptedJudgeModel(CorrectnessOut={"score": 4, "reason": "ok"})
    run(
        judges(model, cache=VerdictCache(store, clock=lambda: datetime(2026, 11, 30, tzinfo=UTC))).correctness(
            "q", GOLDEN, ANSWER
        )
    )
    fresh = ScriptedJudgeModel()
    assert run(judges(fresh, cache=VerdictCache(store)).correctness("q", GOLDEN, ANSWER))[0].value == 4
    assert fresh.calls == []
    entries = [k for k in LocalBackend(tmp_path).list_keys("verdicts/")]
    assert len(entries) == 1 and entries[0].startswith("verdicts/") and entries[0].endswith(".json")


def test_single_flight_two_identical_calls_make_one_model_call() -> None:
    model = ScriptedJudgeModel(delay_s=0.05, CorrectnessOut={"score": 4, "reason": "ok"})
    j = judges(model)

    async def both() -> list[Any]:
        return await asyncio.gather(*(j.correctness("q", GOLDEN, ANSWER) for _ in range(5)))

    results = run(both())
    assert model.count("CorrectnessOut") == 1 and j.cache.shared == 4
    assert all(r[0].value == 4 for r in results)


def test_an_error_in_single_flight_reaches_every_waiter() -> None:
    model = ScriptedJudgeModel(delay_s=0.02, ContradictionOut=[GatewayAuthError("refused")])
    j = judges(model)

    async def both() -> list[Any]:
        return await asyncio.gather(*(j.contradiction("q", GOLDEN, ANSWER) for _ in range(3)), return_exceptions=True)

    assert all(isinstance(r, GatewayAuthError) for r in run(both()))


def test_cache_keys_are_stable_hashes() -> None:
    assert cache_key("a", 1, ["x"]) == cache_key("a", 1, ["x"]) and cache_key("a", 1) != cache_key("a", 2)
    assert len(cache_key("a")) == 64


# ---- Strands behaviours that the design relies on


def settings() -> GatewaySettings:
    return GatewaySettings.from_env(base_url="http://127.0.0.1:9", key_env="K", environ={"K": "synthetic-key"})


def test_the_gateway_model_builds_one_agent_per_call_without_a_printing_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import strands

    seen: list[dict[str, Any]] = []

    class SpyAgent:
        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs)
            self.kwargs = kwargs

        async def invoke_async(self, user: str, structured_output_model: Any = None, limits: Any = None) -> Any:
            assert limits == {"structured_output_attempts": 3}  # Strands retries without limit unless told

            class Result:
                structured_output = structured_output_model(score=3, reason="ok")
                metrics = type("M", (), {"accumulated_usage": {"inputTokens": 7, "outputTokens": 2}})()

            return Result()

    monkeypatch.setattr(strands, "Agent", SpyAgent)
    from agentic_eval_pylib.judge.model import CorrectnessOut

    model = GatewayJudgeModel(settings(), "claude-sonnet-4.5")
    for _ in range(2):
        out = run(model.generate("system text", "user text", CorrectnessOut))
        assert out == {"score": 3, "reason": "ok"}
    assert len(seen) == 2  # a new Agent for each call: an Agent refuses concurrent calls and keeps its history
    assert all(kw["callback_handler"] is None and kw["system_prompt"] == "system text" for kw in seen)
    assert (model.meter.calls, model.meter.input_tokens, model.meter.output_tokens) == (2, 14, 4)


def test_strands_prints_the_models_text_unless_the_handler_is_none() -> None:
    """The reason for ``callback_handler=None``: the default handler writes the streamed text, HR content included, to stdout."""

    from strands import Agent
    from strands.handlers.callback_handler import PrintingCallbackHandler

    from agentic_eval_pylib.llm import make_model

    default = Agent(model=make_model(settings(), "m"))
    silent = Agent(model=make_model(settings(), "m"), callback_handler=None)
    assert isinstance(default.callback_handler, PrintingCallbackHandler)
    assert not isinstance(silent.callback_handler, PrintingCallbackHandler)


def test_importing_strands_evals_raises_the_root_logger_so_logging_is_configured_after() -> None:
    """A documented Strands behaviour (``strands-notes.md``): the import sets the root logger to INFO (20, from 30)."""

    import subprocess
    import sys

    code = (
        "import logging; before = logging.getLogger().level; import strands_evals; "
        "after = logging.getLogger().level; print(before, after)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.stdout.split() == ["30", "20"], done.stderr


# ---- the prompts and the tool names are the old ones


OLD_PROMPT_HASHES = {
    "fact_support": "9faa607c31745685",
    "claims": "94afa26ae22f83ba",
    "claim_support": "e18bcf159feec509",
    "coverage": "3d8bbb216aee5157",
    "contradiction": "636b9c954e9d1231",
    "correctness": "bea3e1e7323ac8a1",
    "contact": "c53a8c584059115d",
}


def test_the_packaged_prompts_are_the_old_prompts_word_for_word() -> None:
    """Rewording one sentence changed verdicts, so the prompts stay as they were: a change here must be deliberate."""

    assert {judge: ref.sha256 for judge, (_, ref) in packaged_prompts().texts.items()} == OLD_PROMPT_HASHES
    assert "submit_score" in packaged_prompts().get("correctness")[0]  # the sentence that names the tool is still there


def test_the_structured_output_tools_carry_the_names_and_descriptions_the_prompts_refer_to() -> None:
    from strands.tools.structured_output.structured_output_utils import convert_pydantic_to_tool_spec

    from agentic_eval_pylib.judge import model as schemas

    expected = {
        "SupportOut": ("submit_support", "Submit the supported (chunk, fact) pairs."),
        "ClaimsOut": ("submit_claims", "Submit the answer's atomic claims."),
        "ClaimSupportOut": ("submit_verdicts", "Submit one verdict per claim."),
        "CoverageOut": ("submit_coverage", "Submit one coverage verdict per fact."),
        "ContradictionOut": ("submit_contradiction", "Submit whether the answer contradicts the golden answer."),
        "CorrectnessOut": ("submit_score", "Submit the 1-5 correctness score."),
        "ContactOut": ("submit_contact", "Submit the routing verdict."),
    }
    for key, (name, description) in expected.items():
        schema = getattr(schemas, key)
        spec = convert_pydantic_to_tool_spec(schema)
        assert (spec["name"], spec["description"], schema.schema_key) == (name, description, key)
    assert schemas.CorrectnessOut(score=3, reason="ok").score == 3
    with pytest.raises(ValueError):
        schemas.CorrectnessOut(score=6, reason="too high")


# ---- the tool call is forced


def test_every_gateway_model_forces_the_structured_output_tool() -> None:
    """Strands does not force the tool: the model may write reasoning text first, which changed what the claims judge extracted
    (about 29 claims instead of 21 on one answer). All three Strands-based models force it, like the old tools."""

    from agentic_eval_pylib.extraction import ExtractionSchema, GatewayFactModel
    from agentic_eval_pylib.extraction.guards import ExtractionInvalid
    from agentic_eval_pylib.judge.model import ContradictionOut
    from agentic_eval_pylib.llm import GatewayStructuredModel
    from agentic_eval_pylib.testing import FakeLiteLLM

    server = FakeLiteLLM(
        key="synthetic-key"
    )  # it answers plain text, never the tool: Strands gives up, which is fine here
    url = server.start()
    try:
        s = GatewaySettings.from_env(base_url=url, key_env="K", environ={"K": "synthetic-key"}, max_attempts=1)
        calls: list[tuple[str, Any]] = [
            ("submit_contradiction", GatewayJudgeModel(s, "m").generate("sys", "user", ContradictionOut)),
            ("ExtractionSchema", GatewayFactModel(s, "m").extract("sys", "user")),
            ("ExtractionSchema", GatewayStructuredModel(s, "m", ExtractionSchema).generate("sys", "user")),
        ]
        for expected_tool, call in calls:
            before = len(server.requests)
            with pytest.raises((StructuredOutputException, ExtractionInvalid)):
                run(call)
            first = server.requests[before]["body"]
            assert first["tool_choice"] == {"type": "function", "function": {"name": expected_tool}}
            assert first["tools"][0]["function"]["name"] == expected_tool and first["temperature"] == 0.0
    finally:
        server.stop()


def test_the_fake_gateway_answers_a_forced_tool_call_so_a_real_model_object_can_run_without_a_network() -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel
    from agentic_eval_pylib.judge.model import CorrectnessOut, CoverageOut
    from agentic_eval_pylib.testing.fake_litellm import FakeLiteLLM

    server = FakeLiteLLM(key="k", models=("judge-model",))
    server.tool_arguments["submit_score"] = {"score": 4, "reason": "SYNTHETIC"}
    server.tool_arguments["submit_coverage"] = lambda request: {
        "verdicts": [{"fact_id": "f1", "covered": True, "quote": str(len(request["messages"]))}]
    }
    url = server.start()
    try:
        settings = GatewaySettings(base_url=url, key_env="K", key="k")
        model = GatewayJudgeModel(settings, "judge-model")
        assert asyncio.run(model.generate("system", "user", CorrectnessOut)) == {"score": 4, "reason": "SYNTHETIC"}
        covered = asyncio.run(model.generate("system", "user", CoverageOut))
        assert covered["verdicts"][0]["fact_id"] == "f1"
        assert model.meter.calls == 2 and model.meter.input_tokens > 0
    finally:
        server.stop()


def _transport_server() -> tuple[Any, GatewaySettings]:
    from agentic_eval_pylib.testing.fake_litellm import FakeLiteLLM

    server = FakeLiteLLM(key="k", models=("judge-model",))
    server.tool_arguments["submit_score"] = {"score": 4, "reason": "SYNTHETIC"}
    url = server.start()
    return server, GatewaySettings(base_url=url, key_env="K", key="k", max_attempts=2, retry_base_delay_s=0.01)


def test_a_transient_gateway_failure_is_retried_with_a_fresh_agent() -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel
    from agentic_eval_pylib.judge.model import CorrectnessOut

    server, settings = _transport_server()
    try:
        server.fail_next(500)  # the proxy itself fails once
        model = GatewayJudgeModel(settings, "judge-model")
        assert asyncio.run(model.generate("s", "u", CorrectnessOut)) == {"score": 4, "reason": "SYNTHETIC"}
        assert model.meter.calls == 2  # both attempts are counted: the budget counts real calls
    finally:
        server.stop()


def test_a_gateway_that_keeps_failing_becomes_a_gateway_error_without_content_or_key() -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel
    from agentic_eval_pylib.judge.model import CorrectnessOut
    from agentic_eval_pylib.llm import GatewayError

    server, settings = _transport_server()
    try:
        server.fail_next(500, count=5)
        with pytest.raises(GatewayError) as error:
            asyncio.run(GatewayJudgeModel(settings, "judge-model").generate("s", "SYNTHETIC user text", CorrectnessOut))
        assert str(error.value) == "the call to judge-model through the gateway failed (InternalServerError)"
        assert "SYNTHETIC" not in str(error.value)
    finally:
        server.stop()


def test_a_refused_key_is_an_auth_error_that_stops_a_run_and_is_not_retried() -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel
    from agentic_eval_pylib.judge.model import CorrectnessOut

    server, settings = _transport_server()
    try:
        wrong = GatewaySettings(base_url=settings.base_url, key_env="K", key="wrong", retry_base_delay_s=0.01)
        model = GatewayJudgeModel(wrong, "judge-model")
        with pytest.raises(GatewayAuthError, match="check the key in K"):
            asyncio.run(model.generate("s", "u", CorrectnessOut))
        assert model.meter.calls == 1 and len(server.requests) == 1
    finally:
        server.stop()


def test_a_connection_that_cannot_be_made_is_a_gateway_error_the_judges_count_as_unavailable() -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel
    from agentic_eval_pylib.judge.model import CorrectnessOut
    from agentic_eval_pylib.llm import GatewayError

    dead = GatewaySettings(base_url="http://127.0.0.1:9", key_env="K", key="k", max_attempts=2, retry_base_delay_s=0.01)
    with pytest.raises(GatewayError, match="APIConnectionError"):
        asyncio.run(GatewayJudgeModel(dead, "judge-model").generate("s", "u", CorrectnessOut))


def test_a_model_that_keeps_answering_invalidly_costs_three_requests_not_hundreds() -> None:
    from agentic_eval_pylib.judge import GatewayJudgeModel
    from agentic_eval_pylib.judge.model import CorrectnessOut

    server, settings = _transport_server()
    server.tool_arguments["submit_score"] = {"score": 9, "reason": "SYNTHETIC: out of range"}
    try:
        model = GatewayJudgeModel(settings, "judge-model")
        with pytest.raises(StructuredOutputException):
            asyncio.run(model.generate("s", "u", CorrectnessOut))
        assert len(server.requests) == 3 and model.meter.calls == 1  # one call of ours; Strands asked the model 3 times
    finally:
        server.stop()
