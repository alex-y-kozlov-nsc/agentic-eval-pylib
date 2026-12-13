"""The nine managed prompts: publishing, resolving with pins, the compatibility check, the fallback, drift, the hashes."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_judge_protocol import build, make_profile, run
from test_langfuse_facade import PK_ENV, SK, SK_ENV

from agentic_eval_pylib.cli import main as cli_main
from agentic_eval_pylib.contracts.base import text_hash
from agentic_eval_pylib.judge import LlmJudges, Prompts, packaged_prompts
from agentic_eval_pylib.langfuse_facade import PromptResolver
from agentic_eval_pylib.profile.models import PromptsSpec
from agentic_eval_pylib.prompts.catalog import CATALOG, JUDGE_PROMPTS
from agentic_eval_pylib.prompts.job import resolve_for_job
from agentic_eval_pylib.prompts.manage import check_drift, export_managed, publish_all
from agentic_eval_pylib.prompts.resolve import PromptsRefused, check_compatibility, pin, resolve_prompts
from agentic_eval_pylib.testing.fake_langfuse import FakeLangfuse

ALL = tuple(CATALOG)
LANGFUSE = PromptsSpec(source="langfuse")


@pytest.fixture
def fake() -> Iterator[FakeLangfuse]:
    server = FakeLangfuse(secret_key=SK)
    server.start()
    yield server
    server.stop()


def resolver_for(fake: FakeLangfuse, fallbacks: dict[str, str] | None = None) -> PromptResolver:
    return PromptResolver(fake.client(tracing_enabled=False), fallbacks, fetch_timeout_s=2, max_retries=0)


def copies() -> dict[str, str]:
    return {name: d.packaged() for name, d in CATALOG.items()}


def unreachable(fallbacks: dict[str, str] | None) -> PromptResolver:
    closed = FakeLangfuse()
    closed.url = "http://127.0.0.1:1"
    return PromptResolver(closed.client(tracing_enabled=False), fallbacks, fetch_timeout_s=1, max_retries=0)


# ---- the catalog


def test_there_are_nine_prompts_and_every_one_has_a_packaged_file() -> None:
    assert len(CATALOG) == 9 and len(JUDGE_PROMPTS) == 7
    assert all(d.packaged().strip() for d in CATALOG.values())
    assert {d.name for d in CATALOG.values() if d.kind != "judge"} == {"hr.facts", "hr.answerer"}


def test_the_judges_packaged_prompts_are_the_catalogs_judge_prompts() -> None:
    packaged = packaged_prompts()
    by_name = {ref.name: (text, ref) for text, ref in packaged.texts.values()}
    assert sorted(by_name) == sorted(JUDGE_PROMPTS)
    for name, (text, ref) in by_name.items():
        assert text == CATALOG[name].packaged() and ref.sha256 == text_hash(text)
    assert {d.judge for d in CATALOG.values() if d.kind == "judge"} == set(packaged.texts)


# ---- publishing and fetching


def test_all_nine_are_published_with_the_two_labels_and_a_config_that_names_the_output(fake: FakeLangfuse) -> None:
    done = publish_all(resolver_for(fake))
    assert [p.action for p in done] == ["created"] * 9
    for name, versions in fake.prompts.items():
        (version,) = versions
        assert sorted(version["labels"]) == ["production", "staging"] and version["type"] == "text"
        assert version["config"]["output_model"] == CATALOG[name].output_model
        assert version["prompt"] == CATALOG[name].packaged()
    assert sorted(fake.prompts) == sorted(CATALOG)


def test_publishing_again_creates_nothing_and_an_edit_of_the_packaged_text_creates_a_version(
    fake: FakeLangfuse,
) -> None:
    resolver = resolver_for(fake)
    publish_all(resolver)
    assert [p.action for p in publish_all(resolver)] == ["unchanged"] * 9
    assert all(len(v) == 1 for v in fake.prompts.values())
    fake.prompts["hr.judge.coverage"][0]["prompt"] = "an edit made in Langfuse"
    again = {p.name: p for p in publish_all(resolver)}
    assert again["hr.judge.coverage"].action == "created" and again["hr.judge.coverage"].version == 2


def test_an_app_fetches_each_of_the_nine_by_its_label(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake, copies())
    publish_all(resolver)
    used = resolve_prompts(LANGFUSE, resolver, ALL)
    assert sorted(used.items) == sorted(ALL) and used.warnings == []
    for name, item in used.items.items():
        assert item.ref.source == "langfuse" and item.ref.version == 1 and item.ref.name == name
        assert item.text == CATALOG[name].packaged() and item.ref.sha256 == text_hash(item.text)


def test_an_edit_in_langfuse_is_what_the_next_run_uses_and_the_pin_keeps_the_old_one(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake, copies())
    publish_all(resolver)
    resolver.publish("hr.judge.coverage", "A reworded coverage prompt.", labels=("production",),
                     config=CATALOG["hr.judge.coverage"].config())  # fmt: skip
    latest = resolve_prompts(LANGFUSE, resolver, ["hr.judge.coverage"])
    assert (
        latest.ref("hr.judge.coverage").version == 2
        and latest.text("hr.judge.coverage") == "A reworded coverage prompt."
    )
    pinned = resolve_prompts(
        PromptsSpec(source="langfuse", pins={"hr.judge.coverage": 1}), resolver, ["hr.judge.coverage"]
    )
    assert pinned.ref("hr.judge.coverage").version == 1
    assert pinned.text("hr.judge.coverage") == CATALOG["hr.judge.coverage"].packaged()


# ---- the compatibility check


def test_a_prompt_whose_config_names_another_output_is_refused_with_the_names_and_not_the_text(
    fake: FakeLangfuse,
) -> None:
    resolver = resolver_for(fake, copies())
    publish_all(resolver)
    resolver.publish(
        "hr.judge.coverage", "SECRET TEXT of an edit", labels=("production",), config={"output_model": "ContactOut"}
    )
    with pytest.raises(PromptsRefused) as caught:
        resolve_prompts(LANGFUSE, resolver, ALL)
    message = str(caught.value)
    assert "hr.judge.coverage" in message and "ContactOut" in message and "CoverageOut" in message
    assert "SECRET TEXT" not in message


def test_a_prompt_without_a_config_a_variable_or_a_text_is_refused_and_all_problems_come_together() -> None:
    d = CATALOG["hr.judge.correctness"]
    assert check_compatibility(d, d.packaged(), d.config()) == []
    missing = check_compatibility(d, d.packaged(), {})
    assert len(missing) == 1 and "config.output_model is missing" in missing[0]
    assert "variables question" in check_compatibility(d, "Answer {{question}}", d.config())[0]
    assert "empty" in check_compatibility(d, "  ", d.config())[0]


def test_two_incompatible_prompts_are_reported_in_one_refusal(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake, copies())
    publish_all(resolver)
    for name in ("hr.judge.claims", "hr.judge.contact"):
        resolver.publish(name, "edit", labels=("production",), config={})
    with pytest.raises(PromptsRefused) as caught:
        resolve_prompts(LANGFUSE, resolver, ALL)
    assert "hr.judge.claims" in str(caught.value) and "hr.judge.contact" in str(caught.value)


# ---- the fallback


def test_when_langfuse_is_down_the_packaged_copies_are_used_and_the_refs_say_so() -> None:
    used = resolve_prompts(LANGFUSE, unreachable(copies()), JUDGE_PROMPTS)
    assert {i.ref.source for i in used.items.values()} == {"fallback"} and {
        i.ref.version for i in used.items.values()
    } == {None}
    assert len(used.warnings) == 7 and all("packaged copy is used" in w for w in used.warnings)
    assert used.text("hr.judge.coverage") == CATALOG["hr.judge.coverage"].packaged()


def test_with_the_fallback_off_a_prompt_that_langfuse_cannot_serve_refuses_the_run() -> None:
    with pytest.raises(PromptsRefused, match="hr.judge.coverage"):
        resolve_prompts(PromptsSpec(source="langfuse", fallback=False), unreachable(None), ["hr.judge.coverage"])


def test_a_copy_cannot_take_the_place_of_a_pinned_version_without_the_run_being_refused() -> None:
    spec = PromptsSpec(
        source="langfuse", pins={"hr.judge.coverage": 3}, hashes={"hr.judge.coverage": text_hash("v3 text")}
    )
    with pytest.raises(PromptsRefused, match="another hash"):
        resolve_prompts(spec, unreachable(copies()), ["hr.judge.coverage"])


# ---- pinning and the hashes


def test_pin_writes_the_versions_and_hashes_of_what_was_used(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake, copies())
    publish_all(resolver)
    pinned = pin(make_profile(), resolve_prompts(LANGFUSE, resolver, JUDGE_PROMPTS))
    assert pinned.prompts.pins == {n: 1 for n in JUDGE_PROMPTS}
    assert pinned.prompts.hashes == {n: text_hash(CATALOG[n].packaged()) for n in JUDGE_PROMPTS}


def test_the_judge_hash_follows_the_prompt_text_and_not_the_label_or_the_source() -> None:
    base = make_profile()
    packaged = pin(base, resolve_prompts(PromptsSpec(), None, JUDGE_PROMPTS))
    other_label = packaged.model_copy(update={"prompts": packaged.prompts.model_copy(update={"label": "staging"})})
    assert packaged.judge_hash == other_label.judge_hash
    changed = packaged.model_copy(
        update={
            "prompts": packaged.prompts.model_copy(
                update={"hashes": {**packaged.prompts.hashes, "hr.judge.coverage": "0" * 64}}
            )
        }
    )
    assert changed.judge_hash != packaged.judge_hash and changed.collect_hash == packaged.collect_hash


def test_the_answerers_prompt_belongs_to_the_collect_hash_and_not_to_the_judge_hash() -> None:
    base = make_profile()
    one = pin(base, resolve_prompts(PromptsSpec(), None, ["hr.answerer"]))
    two = one.model_copy(update={"prompts": one.prompts.model_copy(update={"hashes": {"hr.answerer": "1" * 64}})})
    assert one.collect_hash != two.collect_hash and one.judge_hash == two.judge_hash


def test_a_judging_run_records_the_version_and_hash_of_every_prompt_and_pins_its_profile(tmp_path: Path) -> None:
    from test_judge_experiment import friendly_model

    store = build(tmp_path)
    manifest = run(store, make_profile(), friendly_model())
    assert sorted(r.name for r in manifest.prompts) == sorted(JUDGE_PROMPTS)
    assert all(r.sha256 == text_hash(CATALOG[r.name].packaged()) for r in manifest.prompts)
    stored = store.read_judge_profile("j1")
    assert stored.prompts.hashes == {r.name: r.sha256 for r in manifest.prompts}
    assert stored.judge_hash == manifest.profile.judge_hash


def reworded() -> Prompts:
    texts = dict(packaged_prompts().texts)
    text, ref = texts["coverage"]
    texts["coverage"] = (text + " Be strict.", ref.model_copy(update={"sha256": text_hash(text + " Be strict.")}))
    return Prompts(texts)


def run_with_prompts(store: Any, prompts: Prompts, judge_run_id: str) -> Any:
    import asyncio

    from test_judge_experiment import friendly_model

    from agentic_eval_pylib.judge import judge_runs

    model = friendly_model()
    return asyncio.run(
        judge_runs(store=store, profile=make_profile(), judge_run_id=judge_run_id, run_ids=["run-1"],
                   judges=LlmJudges(model, prompts), models=[model], run_type="smoke", job_id="j", started_by="t")
    )  # fmt: skip


def test_a_reworded_prompt_gives_another_judge_hash(tmp_path: Path) -> None:
    store = build(tmp_path)
    first = run_with_prompts(store, packaged_prompts(), "j1")
    second = run_with_prompts(store, reworded(), "j2")
    assert first.profile.judge_hash != second.profile.judge_hash
    assert first.profile.collect_hash == second.profile.collect_hash


def test_a_resume_with_a_reworded_prompt_is_refused_as_another_profile(tmp_path: Path) -> None:
    from agentic_eval_pylib.judge import JudgeRefused

    store = build(tmp_path)
    run_with_prompts(store, packaged_prompts(), "j1")
    with pytest.raises(JudgeRefused, match="different profile"):
        run_with_prompts(store, reworded(), "j1")


def test_a_baseline_judged_with_other_prompt_text_does_not_compare(tmp_path: Path) -> None:
    from agentic_eval_pylib.judge.preflight import check_baseline

    store = build(tmp_path)
    run_with_prompts(store, reworded(), "j1")
    pinned = pin(make_profile(), resolve_prompts(PromptsSpec(), None, JUDGE_PROMPTS))
    assert any("another judge_hash" in p for p in check_baseline(store, pinned, "j1"))


# ---- the job helper


def job_env(fake: FakeLangfuse) -> dict[str, str]:
    return {"LANGFUSE_HOST": fake.url, "LANGFUSE_PUBLIC_KEY": fake.public_key, "LANGFUSE_SECRET_KEY": SK}


def test_a_job_resolves_from_the_profile_and_a_resume_keeps_the_versions_of_the_first_attempt(
    fake: FakeLangfuse,
) -> None:
    publish_all(resolver_for(fake))
    profile = make_profile(prompts={"source": "langfuse"})
    first = resolve_for_job(profile, job_env(fake), ["hr.judge.coverage"])
    first_profile = pin(profile, first)
    resolver_for(fake).publish("hr.judge.coverage", "An edit in between.", labels=("production",),
                               config=CATALOG["hr.judge.coverage"].config())  # fmt: skip
    resumed = resolve_for_job(profile, job_env(fake), ["hr.judge.coverage"], stored=first_profile.prompts)
    assert resumed.ref("hr.judge.coverage").version == 1 == first.ref("hr.judge.coverage").version
    fresh = resolve_for_job(profile, job_env(fake), ["hr.judge.coverage"])
    assert fresh.ref("hr.judge.coverage").version == 2


def test_the_packaged_source_needs_no_langfuse_and_no_keys() -> None:
    used = resolve_for_job(make_profile(), {}, JUDGE_PROMPTS)
    assert len(used.items) == 7 and {i.ref.source for i in used.items.values()} == {"fallback"}


# ---- drift, export and the command line


def test_drift_says_same_differs_or_missing_and_export_refreshes_the_copies(fake: FakeLangfuse, tmp_path: Path) -> None:
    resolver = resolver_for(fake)
    assert {d.state for d in check_drift(resolver)} == {"missing"}
    publish_all(resolver)
    assert {d.state for d in check_drift(resolver)} == {"same"}
    resolver.publish(
        "hr.judge.correctness",
        "edited in the UI",
        labels=("production",),
        config=CATALOG["hr.judge.correctness"].config(),
    )
    states = {d.name: d.state for d in check_drift(resolver)}
    assert states["hr.judge.correctness"] == "differs" and list(states.values()).count("same") == 8
    assert export_managed(resolver, tmp_path) == ["hr.judge.correctness"]
    assert (tmp_path / "judge_correctness.md").read_text() == "edited in the UI"
    assert [p.name for p in tmp_path.iterdir()] == ["judge_correctness.md"]


def test_the_command_line_publishes_checks_and_exports(
    fake: FakeLangfuse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key, value in job_env(fake).items():
        monkeypatch.setenv(key, value)
    assert cli_main(["prompts", "check"]) == 1  # nothing published yet
    assert cli_main(["prompts", "publish"]) == 0
    assert "hr.judge.coverage  created  version 1" in capsys.readouterr().out
    assert cli_main(["prompts", "check"]) == 0
    resolver_for(fake).publish("hr.facts", "edited", labels=("production",), config=CATALOG["hr.facts"].config())
    assert cli_main(["prompts", "check"]) == 1
    assert cli_main(["prompts", "export", "--dir", str(tmp_path)]) == 0
    assert (tmp_path / "facts.md").read_text() == "edited"


def test_the_command_line_without_keys_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit) as caught:
        cli_main(["prompts", "check"])
    assert caught.value.code == 2


def test_the_env_names_used_by_these_tests_are_the_documented_ones() -> None:
    assert (PK_ENV, SK_ENV) != (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    )  # the tests use their own, the CLI the default
