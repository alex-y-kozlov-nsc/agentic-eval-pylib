"""Profiles: schema, layering, the two hashes, and the checks that combine settings."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from agentic_eval_pylib.contracts import ProfileRef
from agentic_eval_pylib.profile import Profile, ProfileError, check_profile, load_profile, parse_profile

EXAMPLES: Path = Path(__file__).resolve().parents[1] / "examples" / "profiles"


def raw(name: str = "hr-full") -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text(encoding="utf-8"))
    return data


def make(**changes: Any) -> Profile:
    data = copy.deepcopy(raw())
    for path, value in changes.items():
        node = data
        parts = path.split("__")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return parse_profile(data, environ={}).profile


# ---------------------------------------------------------------- the examples


@pytest.mark.parametrize("name", ["hr-full", "smoke-llm-only"])
def test_the_example_profiles_load_and_pass_every_check(name: str) -> None:
    resolved = load_profile(EXAMPLES / f"{name}.yaml", environ={})
    assert check_profile(resolved.profile) == []
    assert isinstance(resolved.profile.ref(), ProfileRef)


def test_defaults_fill_what_the_file_leaves_out() -> None:
    p = load_profile(EXAMPLES / "smoke-llm-only.yaml", environ={}).profile
    assert (p.target.request_timeout_s, p.target.max_clarifications) == (300.0, 3)
    assert p.collect.concurrency == 2 and p.judging.judge == "ours" and p.judging.sinks == ["s3"]
    assert p.thresholds.correctness_pass_level == 4 and p.thresholds.coverage == 0.8


# ---------------------------------------------------------------- layering and provenance


def test_environment_overrides_win_over_the_file_and_are_recorded() -> None:
    env = {"AGENTIC_EVAL_TARGET_URL": "http://other:8000/chat/completions", "AGENTIC_EVAL_ENVIRONMENT": "qa"}
    resolved = parse_profile(raw(), environ=env)
    assert resolved.profile.target.url == "http://other:8000/chat/completions"
    assert resolved.profile.target.environment == "qa"
    assert resolved.layer_of("target.url") == "env" and resolved.layer_of("target.environment") == "env"
    assert resolved.layer_of("dataset.version") == "file"
    assert resolved.layer_of("target.max_clarifications") == "file"
    assert parse_profile(raw("smoke-llm-only"), environ={}).layer_of("collect.concurrency") == "default"


def test_other_environment_variables_are_ignored() -> None:
    resolved = parse_profile(raw(), environ={"AGENTIC_EVAL_SOMETHING_ELSE": "x", "HOME": "/h"})
    assert resolved.profile.target.url == raw()["target"]["url"]


# ---------------------------------------------------------------- errors name fields and never echo values


def test_a_missing_field_is_named() -> None:
    data = raw()
    del data["target"]["url"]
    with pytest.raises(ProfileError, match=r"target\.url"):
        parse_profile(data, environ={})


def test_a_wrong_value_is_reported_without_the_value() -> None:
    data = raw()
    data["gateway"]["key_env"] = "sk-SYNTHETIC-SECRET-VALUE"  # a secret pasted where a variable name belongs
    with pytest.raises(ProfileError) as info:
        parse_profile(data, environ={})
    assert "gateway.key_env" in str(info.value)
    assert "SYNTHETIC-SECRET" not in str(info.value)


def test_an_unknown_key_is_an_error() -> None:
    data = raw()
    data["judgements"]["fact_coverage"]["decison"] = {}  # a typo
    with pytest.raises(ProfileError, match="decison"):
        parse_profile(data, environ={})


def test_the_file_must_be_yaml_with_a_mapping(tmp_path: Path) -> None:
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    (tmp_path / "bad.yaml").write_text("a: [unclosed\n")
    with pytest.raises(ProfileError, match="mapping"):
        load_profile(tmp_path / "list.yaml", environ={})
    with pytest.raises(ProfileError, match="not valid YAML"):
        load_profile(tmp_path / "bad.yaml", environ={})
    with pytest.raises(ProfileError, match="cannot read"):
        load_profile(tmp_path / "missing.yaml", environ={})


# ---------------------------------------------------------------- the schema's own rules


def test_a_band_must_be_ordered_probabilities() -> None:
    for band in ([0.9, 0.1], [0.5, 0.5], [-0.1, 0.5], [0.1, 1.2]):
        data = raw()
        data["judgements"]["fact_coverage"]["decision"]["band"] = band
        with pytest.raises(ProfileError, match="band"):
            parse_profile(data, environ={})


def test_a_scale_question_needs_levels() -> None:
    data = raw()
    del data["judgements"]["correctness"]["decision"]["levels"]
    with pytest.raises(ProfileError, match="levels"):
        parse_profile(data, environ={})


def test_a_judgement_needs_a_judge_and_a_second_opinion_needs_a_decision() -> None:
    data = raw()
    data["judgements"]["contradiction"] = {}
    with pytest.raises(ProfileError, match="contradiction"):
        parse_profile(data, environ={})
    data = raw()
    data["judgements"]["contradiction"] = {"llm": {"model": "m", "prompt": "p@1"}, "second_opinion": {"model": "x"}}
    with pytest.raises(ProfileError, match="second_opinion|second opinion"):
        parse_profile(data, environ={})


def test_the_pass_policy_must_cover_every_answer_type() -> None:
    data = raw()
    del data["pass_policy"]["mixed"]
    with pytest.raises(ProfileError, match="pass_policy"):
        parse_profile(data, environ={})
    data = raw()
    data["pass_policy"]["mixed"] = []
    with pytest.raises(ProfileError, match="pass policy"):
        parse_profile(data, environ={})


def test_a_gate_sets_exactly_one_condition() -> None:
    for gate in ({"metric": "hr_pass.rate"}, {"metric": "hr_pass.rate", "min": 0.8, "max": 0.9}):
        data = raw()
        data["gates"] = [gate]
        with pytest.raises(ProfileError, match="exactly one"):
            parse_profile(data, environ={})
    data = raw()
    data["gates"] = [{"metric": "hr_pass.rate", "max_drop": 0.03}]
    with pytest.raises(ProfileError, match="baseline"):
        parse_profile(data, environ={})


def test_prompts_are_name_at_version_and_urls_are_checked() -> None:
    data = raw()
    data["judgements"]["fact_coverage"]["llm"]["prompt"] = "judge_coverage"  # no version
    with pytest.raises(ProfileError, match="prompt"):
        parse_profile(data, environ={})
    data = raw()
    data["target"]["url"] = "localhost:8000"
    with pytest.raises(ProfileError, match=r"target\.url"):
        parse_profile(data, environ={})


# ---------------------------------------------------------------- the two hashes


def test_hashes_are_short_and_stable_under_key_order_and_comments(tmp_path: Path) -> None:
    original = load_profile(EXAMPLES / "hr-full.yaml", environ={}).profile
    reordered = dict(reversed(list(raw().items())))
    path = tmp_path / "reordered.yaml"
    path.write_text("# a comment that changes nothing\n" + yaml.safe_dump(reordered, sort_keys=False), encoding="utf-8")
    again = load_profile(path, environ={}).profile
    assert (again.collect_hash, again.judge_hash) == (original.collect_hash, original.judge_hash)
    assert len(original.collect_hash) == len(original.judge_hash) == 16


def test_changing_a_threshold_changes_the_judge_hash_and_not_the_collect_hash() -> None:
    base = make()
    stricter = make(thresholds__coverage=0.9)
    assert stricter.judge_hash != base.judge_hash
    assert stricter.collect_hash == base.collect_hash


def test_changing_the_target_or_the_simulated_user_changes_the_collect_hash_and_not_the_judge_hash() -> None:
    base = make()
    moved = make(target__url="http://other:8000/chat/completions")
    assert moved.collect_hash != base.collect_hash and moved.judge_hash == base.judge_hash
    answerer = copy.deepcopy(raw()["answerer"])
    answerer["values"]["model"] = "claude-sonnet-4.5"
    other_user = make(answerer=answerer)
    assert other_user.collect_hash != base.collect_hash and other_user.judge_hash == base.judge_hash


def test_a_change_of_dataset_version_changes_both_hashes() -> None:
    base = make()
    other = make(dataset__version="2026-12-01")
    assert other.collect_hash != base.collect_hash and other.judge_hash != base.judge_hash


@pytest.mark.parametrize(
    "changes",
    [
        {"gates": []},
        {"budgets": {"llm_calls": 10}},
        {"slices": ["overall"]},
        {"observability": {"langfuse": {"enabled": True}, "datadog_metrics": False}},
        {"judging__source": "langfuse"},
        {"judging__snapshot": False},
        {"judging__sinks": ["s3"]},
        {"gateway__limits": {"strands-decider-e4b": 2}},
    ],
)
def test_what_does_not_shape_a_verdict_does_not_change_the_judge_hash(changes: dict[str, Any]) -> None:
    base = make()
    assert make(**changes).judge_hash == base.judge_hash
    assert make(**changes).collect_hash == base.collect_hash


def test_the_judge_choice_a_prompt_version_and_a_band_change_the_judge_hash() -> None:
    base = make()
    assert make(judging__judge="both").judge_hash != base.judge_hash
    llm = copy.deepcopy(raw()["judgements"])
    llm["fact_coverage"]["llm"]["prompt"] = "judge_coverage@4"
    assert make(judgements=llm).judge_hash != base.judge_hash
    band = copy.deepcopy(raw()["judgements"])
    band["fact_coverage"]["decision"]["band"] = [0.2, 0.8]
    assert make(judgements=band).judge_hash != base.judge_hash


# ---------------------------------------------------------------- combinations that cannot work


def test_a_langfuse_judge_needs_a_langfuse_sink() -> None:
    p = make(judging__judge="langfuse", judging__sinks=["s3"])
    assert any(i.path == "judging.sinks" for i in check_profile(p))


def test_langfuse_use_needs_langfuse_enabled() -> None:
    p = make(observability={"langfuse": {"enabled": False}})  # the file's sinks include langfuse
    assert any(i.path == "observability.langfuse.enabled" for i in check_profile(p))
    p = make(collect__trajectory_source="langfuse", observability={"langfuse": {"enabled": False}})
    assert any(i.path == "collect.trajectory_source" for i in check_profile(p))


def test_an_override_names_a_known_judgement_and_a_langfuse_override_names_its_evaluator() -> None:
    p = make(judging__overrides={"nonsense": {"judge": "ours"}, "helpfulness": {"judge": "langfuse"}})
    paths = {i.path for i in check_profile(p)}
    assert "judging.overrides.nonsense" in paths and "judging.overrides.helpfulness.evaluator" in paths


def test_a_decision_step_needs_a_calibration_id_except_in_a_calibration_run() -> None:
    judgements = copy.deepcopy(raw()["judgements"])
    judgements["fact_coverage"]["decision"]["calibration"] = ""
    p = make(judgements=judgements)
    assert any(i.path == "judgements.fact_coverage.decision.calibration" for i in check_profile(p))
    assert check_profile(p, run_type="calibration") == []


def test_every_issue_names_a_path_and_never_a_value() -> None:
    p = make(judging__judge="both", judging__sinks=["s3"], observability={"langfuse": {"enabled": False}})
    issues = check_profile(p)
    assert len(issues) >= 2
    assert all(str(i).startswith(i.path + ": ") for i in issues)


def test_the_profile_ref_carries_the_name_and_both_hashes() -> None:
    ref = make().ref()
    assert ref.name == "hr-full" and ref.collect_hash == make().collect_hash and ref.judge_hash == make().judge_hash
