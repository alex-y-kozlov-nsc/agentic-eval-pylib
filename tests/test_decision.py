"""The decision tier: bands, escalation, bundling, the second opinion, the paths and the fallbacks."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from test_judge_experiment import BY_NAME, friendly_model

from agentic_eval_pylib.contracts import Case, Fact, ReferenceFacts, Trajectory, Verdict
from agentic_eval_pylib.decision import CascadeJudges, DecisionConfig, in_band, noul_outcome
from agentic_eval_pylib.judge import LlmJudges, VerdictCache, judge_one, judge_trajectory
from agentic_eval_pylib.llm import ConcurrencyLimiter, GatewayAuthError, GatewaySettings, SystemOneDecisionModel
from agentic_eval_pylib.testing import FakeLiteLLM
from agentic_eval_pylib.testing.fake_judge_model import ScriptedJudgeModel

E4B, BIG = "decider-e4b", "decider-12b"
DEPARTMENTS = ["SYNTHETIC Department", "SYNTHETIC Other"]
BAND = (0.1, 0.9)


@pytest.fixture
def server() -> Iterator[FakeLiteLLM]:
    fake = FakeLiteLLM(key="k", models=(E4B, BIG, "judge-model"))
    fake.url = fake.start()  # type: ignore[attr-defined]
    yield fake
    fake.stop()


def config(model: str = E4B, form: str = "noul", band: tuple[float, float] = BAND, **kw: Any) -> DecisionConfig:
    return DecisionConfig(model=model, form=form, band=band, calibration="cal-1", **kw)


def judges(
    server: FakeLiteLLM, configs: Mapping[str, DecisionConfig], *, llm: ScriptedJudgeModel | None = None,
    limits: Mapping[str, int] | None = None, departments: list[str] | None = None, key: str = "k",
) -> tuple[CascadeJudges, ScriptedJudgeModel]:  # fmt: skip
    gateway = GatewaySettings(
        base_url=server.url,  # type: ignore[attr-defined]
        key_env="K", key=key, limits=dict(limits or {}), retry_base_delay_s=0.0, max_attempts=1,
    )  # fmt: skip
    limiter = ConcurrencyLimiter(gateway.limits)
    deciders = {name: SystemOneDecisionModel(gateway, name, limiter=limiter) for name in (E4B, BIG)}
    model = llm or friendly_model()
    return (
        CascadeJudges(model, deciders, configs, departments=DEPARTMENTS if departments is None else departments),
        model,
    )


def scenario(name: str, run_id: str = "r") -> tuple[Trajectory, Case, ReferenceFacts]:
    s = BY_NAME[name]
    case = Case.model_validate(s["case"])
    trajectory = Trajectory.model_validate(
        s["trajectory"] | {"run_id": run_id, "golden_answer_hash": case.golden_answer_hash}
    )
    return trajectory, case, ReferenceFacts.model_validate(s["facts"])


def one(j: CascadeJudges | LlmJudges, judgement: str, name: str = "all_covered") -> list[Verdict]:
    trajectory, case, facts = scenario(name)
    return asyncio.run(judge_one(j, judgement, trajectory, case, facts))


def decider_requests(server: FakeLiteLLM) -> list[dict[str, Any]]:
    return [r for r in server.requests if r["path"] == "/v1/systemone"]


def question_ids(request: dict[str, Any]) -> set[str]:
    return set(request["body"]["questions"])


# ---- the rule of the band


def test_a_probability_inside_the_band_ends_included_is_uncertain() -> None:
    assert in_band(0.1, BAND) and in_band(0.5, BAND) and in_band(0.9, BAND)
    assert not in_band(0.0999, BAND) and not in_band(0.9001, BAND)
    low, high = noul_outcome({"true": 0.05, "false": 0.95}, BAND), noul_outcome({"true": 0.95, "false": 0.05}, BAND)
    assert (low.value, low.uncertain, high.value, high.uncertain) == (False, False, True, False)
    assert noul_outcome({"true": 0.7, "false": 0.3}, BAND).uncertain  # a lean that is not sure enough


# ---- a yes/no question: contradiction


def test_a_probability_outside_the_band_is_decided_and_the_llm_is_not_asked(server: FakeLiteLLM) -> None:
    server.noul["contradiction"] = 0.03
    j, llm = judges(server, {"contradiction": config()})
    (verdict,) = one(j, "contradiction")
    assert (verdict.tier, verdict.value, verdict.status) == ("decision", False, "ok")
    assert verdict.probability == pytest.approx(0.03) and verdict.rubric == "contradiction@1"
    assert verdict.model == f"fake-upstream-for-{E4B}"  # the checkpoint that answered
    assert [(s.tier, s.model, s.decided, s.reason, s.band) for s in verdict.path] == [
        ("decision", E4B, True, None, BAND)
    ]
    assert llm.calls == []
    assert verdict.prompt is None and verdict.quote is None and verdict.reason is None  # the decider writes no text


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
def test_a_probability_in_the_band_goes_to_the_llm_and_the_path_shows_both(server: FakeLiteLLM, p: float) -> None:
    server.noul["contradiction"] = p
    j, llm = judges(server, {"contradiction": config()})
    (verdict,) = one(j, "contradiction")
    assert verdict.tier == "llm" and verdict.value is False and llm.count("ContradictionOut") == 1
    assert [(s.tier, s.decided, s.reason) for s in verdict.path] == [
        ("decision", False, "in_band"), ("llm", True, "generative"),
    ]  # fmt: skip
    assert verdict.path[0].probability == pytest.approx(p) and verdict.path[0].band == BAND


def test_a_high_probability_decides_true(server: FakeLiteLLM) -> None:
    server.noul["contradiction"] = 0.97
    j, _ = judges(server, {"contradiction": config()})
    assert one(j, "contradiction")[0].value is True


# ---- coverage: only the uncertain facts go to the LLM


def test_facts_are_decided_or_escalated_one_by_one(server: FakeLiteLLM) -> None:
    server.noul.update({"c_f1": 0.97, "c_f2": 0.02, "c_f3": 0.5})
    llm = friendly_model()
    j, _ = judges(server, {"fact_coverage": config()}, llm=llm)
    by_fact = {v.subject: v for v in one(j, "fact_coverage")}
    assert [(f, by_fact[f].tier, by_fact[f].value) for f in ("f1", "f2", "f3")] == [
        ("f1", "decision", True), ("f2", "decision", False), ("f3", "llm", True),
    ]  # fmt: skip
    (call,) = [c for c in llm.calls if c[0] == "CoverageOut"]
    assert "[f3]" in call[2] and "[f1]" not in call[2] and "[f2]" not in call[2]  # only the uncertain fact is asked
    assert [s.decided for s in by_fact["f3"].path] == [False, True]


# ---- correctness: a choice, or a native scale


def test_correctness_as_a_choice_is_decided_by_its_most_likely_level(server: FakeLiteLLM) -> None:
    server.choice["correctness"], server.top_p["correctness"] = "4", 0.8
    j, llm = judges(server, {"correctness": config(form="choice", band=(0.0, 0.6), levels=5)})
    (verdict,) = one(j, "correctness")
    assert (verdict.tier, verdict.value, verdict.probability) == ("decision", 4, 0.8) and llm.calls == []
    assert decider_requests(server)[0]["body"]["questions"]["correctness"]["type"] == "choice"


def test_correctness_as_a_native_scale_uses_the_score_type_and_its_own_request(server: FakeLiteLLM) -> None:
    server.level["scale"], server.top_p["scale"] = 2, 0.7  # the level "3", seven chances in ten
    j, _ = judges(server, {"correctness": config(form="scale", band=(0.0, 0.6), levels=5)})
    (verdict,) = one(j, "correctness")
    assert (verdict.tier, verdict.value) == ("decision", 3)
    (request,) = decider_requests(server)
    assert request["body"]["questions"]["scale"]["type"] == "score"


def test_a_scale_that_is_not_sure_goes_to_the_llm(server: FakeLiteLLM) -> None:
    server.level["scale"], server.top_p["scale"] = 2, 0.55
    j, llm = judges(server, {"correctness": config(form="scale", band=(0.0, 0.6), levels=5)})
    (verdict,) = one(j, "correctness")
    assert verdict.tier == "llm" and verdict.value == 5 and llm.count("CorrectnessOut") == 1
    assert verdict.path[0].reason == "in_band" and verdict.path[0].probability == pytest.approx(0.55)


# ---- contact


def test_the_department_is_a_choice_and_a_correct_one_is_decided(server: FakeLiteLLM) -> None:
    server.choice["department"], server.top_p["department"] = "SYNTHETIC Department", 0.95
    j, llm = judges(server, {"contact_routing": config(form="choice", band=(0.0, 0.7))})
    verdicts = one(j, "contact", "mixed_two_clarifications")
    assert [(v.judgement, v.value, v.tier) for v in verdicts] == [
        ("contact_routing", True, "decision")
    ]  # no sensibility
    assert llm.calls == []
    sent = decider_requests(server)[0]["body"]["questions"]["department"]
    assert set(sent["criteria"]) == {*DEPARTMENTS, "none"}


@pytest.mark.parametrize("chosen", ["SYNTHETIC Other", "none"])
def test_another_department_or_none_is_decided_as_not_correct(server: FakeLiteLLM, chosen: str) -> None:
    server.choice["department"], server.top_p["department"] = chosen, 0.95
    j, _ = judges(server, {"contact_routing": config(form="choice", band=(0.0, 0.7))})
    assert one(j, "contact", "mixed_two_clarifications")[0].value is False


def test_an_unsure_department_goes_to_the_llm_which_adds_the_sensibility(server: FakeLiteLLM) -> None:
    server.top_p["department"] = 0.5
    j, llm = judges(server, {"contact_routing": config(form="choice", band=(0.0, 0.7))})
    verdicts = one(j, "contact", "mixed_two_clarifications")
    assert {v.judgement for v in verdicts} == {"contact_routing", "contact_sensibility"}
    assert {v.tier for v in verdicts} == {"llm"} and llm.count("ContactOut") == 1
    assert all(v.path[0].reason == "in_band" for v in verdicts)


def test_without_departments_the_contact_judgement_stays_with_the_llm(server: FakeLiteLLM) -> None:
    j, llm = judges(server, {"contact_routing": config(form="choice", band=(0.0, 0.7))}, departments=[])
    assert "contact" not in j.bundled_judgements
    assert {v.tier for v in one(j, "contact", "mixed_two_clarifications")} == {"llm"} and decider_requests(server) == []


# ---- fact support: one request per passage


def test_fact_support_asks_once_per_passage_with_a_question_per_fact(server: FakeLiteLLM) -> None:
    j, llm = judges(server, {"fact_support": config()})
    verdicts = one(j, "fact_support")
    requests = decider_requests(server)
    assert len(requests) == 6  # the six passages of the case
    assert all(question_ids(r) == {"s_f1", "s_f2", "s_f3"} for r in requests)
    assert all(r["body"]["state"].startswith("Passage:\n") for r in requests)
    assert len(verdicts) == 18 and {v.tier for v in verdicts} == {"decision"} and llm.calls == []
    assert {v.source for v in verdicts} == {
        c["key"] for c in BY_NAME["all_covered"]["trajectory"]["turns"][-1]["chunks"]
    }


def test_only_the_uncertain_pairs_of_a_passage_go_to_the_llm(server: FakeLiteLLM) -> None:
    server.noul.update({"s_f1": 0.97, "s_f2": 0.5, "s_f3": 0.01})
    j, llm = judges(server, {"fact_support": config()})
    verdicts = one(j, "fact_support")
    assert {(v.subject, v.tier) for v in verdicts} == {("f1", "decision"), ("f2", "llm"), ("f3", "decision")}
    assert llm.count("SupportOut") == 1  # the six passages in one batch of the LLM judge
    assert all(len(v.path) == 2 for v in verdicts if v.tier == "llm")


# ---- faithfulness: the claims are the LLM's, the support is the decider's


def test_the_claims_are_extracted_by_the_llm_and_judged_in_one_request(server: FakeLiteLLM) -> None:
    llm = friendly_model(ClaimsOut={"claims": ["SYNTHETIC claim one", "SYNTHETIC claim two"]})
    server.noul.update({"k_c1": 0.96, "k_c2": 0.04})
    j, _ = judges(server, {"faithfulness": config()}, llm=llm)
    verdicts = one(j, "faithfulness")
    assert [(v.subject, v.value, v.tier) for v in verdicts] == [("c1", True, "decision"), ("c2", False, "decision")]
    assert llm.count("ClaimsOut") == 1 and llm.count("ClaimSupportOut") == 0
    (request,) = decider_requests(server)
    assert question_ids(request) == {"k_c1", "k_c2"} and request["body"]["state"].startswith("Passages the assistant")
    assert all(v.source is None for v in verdicts)  # the decider names no supporting file


def test_an_uncertain_claim_goes_to_the_llm_claim_support(server: FakeLiteLLM) -> None:
    llm = friendly_model(ClaimsOut={"claims": ["SYNTHETIC claim one", "SYNTHETIC claim two"]})
    server.noul.update({"k_c1": 0.96, "k_c2": 0.5})
    j, _ = judges(server, {"faithfulness": config()}, llm=llm)
    by_subject = {v.subject: v for v in one(j, "faithfulness")}
    assert by_subject["c1"].tier == "decision" and by_subject["c2"].tier == "llm" and llm.count("ClaimSupportOut") == 1


# ---- the number of requests of a case, and the decider's limit


def test_a_case_needs_one_request_per_passage_one_for_the_answer_questions_and_one_for_the_claims(
    server: FakeLiteLLM,
) -> None:
    configs = {
        "fact_support": config(), "fact_coverage": config(), "contradiction": config(),
        "correctness": config(form="choice", band=(0.0, 0.6), levels=5), "faithfulness": config(),
    }  # fmt: skip
    llm = friendly_model(ClaimsOut={"claims": ["SYNTHETIC claim"]})
    j, _ = judges(server, configs, llm=llm)
    trajectory, case, facts = scenario("all_covered")
    verdicts = asyncio.run(judge_trajectory(j, trajectory, case, facts))
    requests = decider_requests(server)
    answer_level = [r for r in requests if "contradiction" in question_ids(r)]
    assert len(answer_level) == 1 and question_ids(answer_level[0]) == {
        "c_f1",
        "c_f2",
        "c_f3",
        "contradiction",
        "correctness",
    }
    assert len(requests) == 6 + 1 + 1  # six passages, the answer-level questions together, the claims
    assert {v.tier for v in verdicts if v.judgement in ("fact_coverage", "contradiction", "correctness")} == {
        "decision"
    }


def test_a_native_scale_costs_one_more_request_and_two_deciders_cost_one_each(server: FakeLiteLLM) -> None:
    configs = {
        "fact_coverage": config(BIG), "contradiction": config(),
        "correctness": config(form="scale", band=(0.0, 0.6), levels=5),
    }  # fmt: skip
    j, _ = judges(server, configs)
    trajectory, case, facts = scenario("all_covered")
    asyncio.run(judge_trajectory(j, trajectory, case, facts))
    sent = {(r["body"]["model"], tuple(sorted(question_ids(r)))) for r in decider_requests(server)}
    assert sent == {
        (BIG, ("c_f1", "c_f2", "c_f3")), (E4B, ("contradiction",)), (E4B, ("scale",)),
    }  # fmt: skip


def test_the_limit_of_one_request_at_a_time_is_kept_for_the_decider(server: FakeLiteLLM) -> None:
    server.delay_s = 0.03
    j, _ = judges(server, {"fact_support": config(), "contradiction": config()}, limits={E4B: 1})
    trajectory, case, facts = scenario("all_covered")
    asyncio.run(judge_trajectory(j, trajectory, case, facts))
    assert len(decider_requests(server)) == 7 and server.max_in_flight == 1
    server.max_in_flight = 0
    unlimited, _ = judges(server, {"fact_support": config()}, limits={E4B: 6})
    one(unlimited, "fact_support")
    assert server.max_in_flight > 1  # without the limit the passages go together


def test_verdicts_are_cached_so_a_second_judging_asks_nothing(server: FakeLiteLLM) -> None:
    j, _ = judges(server, {"contradiction": config(), "fact_support": config()})
    first = one(j, "contradiction") + one(j, "fact_support")
    asked = len(server.requests)
    again = one(j, "contradiction") + one(j, "fact_support")
    assert len(server.requests) == asked and again == first


# ---- the second opinion


def test_the_second_opinion_decides_when_it_is_sure_and_leans_the_same_way(server: FakeLiteLLM) -> None:
    server.noul_for.update({(E4B, "contradiction"): 0.6, (BIG, "contradiction"): 0.97})  # E4B unsure, the larger sure
    j, llm = judges(server, {"contradiction": config(second_opinion=BIG)})
    (verdict,) = one(j, "contradiction")
    assert (verdict.tier, verdict.value, llm.calls) == ("decision", True, [])
    assert [(s.model, s.decided, s.reason) for s in verdict.path] == [(E4B, False, "in_band"), (BIG, True, None)]
    assert verdict.model == f"fake-upstream-for-{BIG}"
    assert [r["body"]["model"] for r in decider_requests(server)] == [E4B, BIG]  # asked in turn, only when unsure


def test_a_sure_first_decider_is_not_double_checked(server: FakeLiteLLM) -> None:
    server.noul_for[(E4B, "contradiction")] = 0.02
    j, _ = judges(server, {"contradiction": config(second_opinion=BIG)})
    (verdict,) = one(j, "contradiction")
    assert verdict.tier == "decision" and [r["body"]["model"] for r in decider_requests(server)] == [E4B]


def test_a_second_opinion_that_disagrees_goes_to_the_llm(server: FakeLiteLLM) -> None:
    server.noul_for.update(
        {(E4B, "contradiction"): 0.6, (BIG, "contradiction"): 0.02}
    )  # leans true, then sure of false
    j, llm = judges(server, {"contradiction": config(second_opinion=BIG)})
    (verdict,) = one(j, "contradiction")
    assert verdict.tier == "llm" and llm.count("ContradictionOut") == 1
    assert [(s.model, s.decided, s.reason) for s in verdict.path] == [
        (E4B, False, "in_band"), (BIG, False, "disagreement"), ("fake-judge", True, "generative"),
    ]  # fmt: skip


def test_a_second_opinion_that_is_unsure_too_goes_to_the_llm(server: FakeLiteLLM) -> None:
    server.noul_for.update({(E4B, "contradiction"): 0.6, (BIG, "contradiction"): 0.7})
    j, llm = judges(server, {"contradiction": config(second_opinion=BIG)})
    (verdict,) = one(j, "contradiction")
    assert verdict.tier == "llm" and verdict.path[1].reason == "in_band" and llm.count("ContradictionOut") == 1


# ---- when a decider cannot answer


def test_a_decider_that_is_unavailable_sends_the_question_to_the_llm(server: FakeLiteLLM) -> None:
    server.fail_next(503, count=5)
    j, llm = judges(server, {"contradiction": config()})
    (verdict,) = one(j, "contradiction")
    assert verdict.tier == "llm" and llm.count("ContradictionOut") == 1
    assert (verdict.path[0].tier, verdict.path[0].decided, verdict.path[0].reason) == ("decision", False, "unavailable")


def test_a_refused_key_stops_the_run_it_is_not_escalated(server: FakeLiteLLM) -> None:
    j, llm = judges(server, {"contradiction": config()}, key="wrong")
    with pytest.raises(GatewayAuthError):
        one(j, "contradiction")
    assert llm.calls == []


# ---- no decision step: the same as the LLM judges


def test_without_a_decision_step_the_cascade_judges_are_the_llm_judges(server: FakeLiteLLM) -> None:
    trajectory, case, facts = scenario("all_covered")
    llm_a, llm_b = friendly_model(), friendly_model()
    plain = LlmJudges(llm_a, cache=VerdictCache())
    cascade, _ = judges(server, {}, llm=llm_b)
    expected = asyncio.run(judge_trajectory(plain, trajectory, case, facts))
    actual = asyncio.run(judge_trajectory(cascade, trajectory, case, facts))
    assert actual == expected and decider_requests(server) == []
    assert llm_a.calls == llm_b.calls  # the same requests to the same model


def test_judgements_without_a_step_stay_with_the_llm_next_to_ones_with_it(server: FakeLiteLLM) -> None:
    j, llm = judges(server, {"contradiction": config()})
    trajectory, case, facts = scenario("all_covered")
    verdicts = asyncio.run(judge_trajectory(j, trajectory, case, facts))
    tiers = {v.judgement: v.tier for v in verdicts if v.judgement != "fact_support"}
    assert tiers["contradiction"] == "decision" and tiers["correctness"] == "llm" and tiers["fact_coverage"] == "llm"


# ---- the data of a decided verdict


def test_a_decided_verdict_round_trips_with_its_path(server: FakeLiteLLM) -> None:
    server.noul["contradiction"] = 0.02
    j, _ = judges(server, {"contradiction": config(second_opinion=BIG)})
    (verdict,) = one(j, "contradiction")
    assert Verdict.model_validate_json(verdict.model_dump_json()) == verdict


def test_the_facts_of_the_dataset_do_not_leak_into_a_request_of_another_case(server: FakeLiteLLM) -> None:
    j, _ = judges(server, {"fact_coverage": config()})
    one(j, "fact_coverage", "all_covered")
    one(j, "fact_coverage", "mixed_two_clarifications")
    sets = [question_ids(r) for r in decider_requests(server)]
    assert sets == [{"c_f1", "c_f2", "c_f3"}, {"c_f1", "c_f2"}]


def test_fact_objects_are_not_needed_to_build_the_rubric_ids() -> None:
    from agentic_eval_pylib.decision.rubrics import RUBRIC_VERSION, claim_questions, support_questions

    assert set(support_questions([Fact(id="f1", text="SYNTHETIC")])) == {"s_f1"}
    assert set(claim_questions(["a", "b"])) == {"k_c1", "k_c2"} and RUBRIC_VERSION["contradiction"] == 1
