"""An application's own prompt catalog: nothing in the machinery is tied to the nine evaluation prompts."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_langfuse_facade import SK
from test_prompts import job_env, resolver_for

from agentic_eval_pylib.cli import main as cli_main
from agentic_eval_pylib.profile.models import PromptsSpec
from agentic_eval_pylib.prompts.catalog import CATALOG, PromptDef, catalog_of
from agentic_eval_pylib.prompts.manage import check_drift, export_managed, publish_all
from agentic_eval_pylib.prompts.resolve import (
    PromptsRefused,
    check_compatibility,
    fill_variables,
    packaged_set,
    resolve_prompts,
)
from agentic_eval_pylib.testing.fake_langfuse import FakeLangfuse

SYSTEM = PromptDef("app.system", "system", "agent", None, loader=lambda: "You answer HR questions.")
GREET = PromptDef("app.greet", "greet", "agent", None, variables=("user_name",), loader=lambda: "Hello {{user_name}}!")
ROUTER = PromptDef("app.router", "router", "router", "RouteOut", loader=lambda: "Pick a route.")
APP = catalog_of([SYSTEM, GREET, ROUTER])


@pytest.fixture
def fake() -> Iterator[FakeLangfuse]:
    server = FakeLangfuse(secret_key=SK)
    server.start()
    yield server
    server.stop()


def test_a_catalog_is_the_applications_own_and_a_name_twice_is_an_error() -> None:
    assert set(APP) == {"app.system", "app.greet", "app.router"} and set(APP).isdisjoint(CATALOG)
    with pytest.raises(ValueError, match="defined twice"):
        catalog_of([SYSTEM, SYSTEM])


def test_the_packaged_copy_comes_from_the_applications_own_loader() -> None:
    used = packaged_set(["app.system", "app.greet"], APP)
    assert used.text("app.system") == "You answer HR questions." and used.ref("app.greet").source == "fallback"
    assert used.items["app.system"].kind == "agent"
    with pytest.raises(PromptsRefused, match="unknown prompts: hr.facts"):
        resolve_prompts(PromptsSpec(), None, ["hr.facts"], APP)  # a library prompt is not in this application's catalog


def test_free_text_has_no_output_model_and_a_prompt_with_one_is_refused() -> None:
    assert check_compatibility(SYSTEM, "text", {}) == []
    assert "free text" in check_compatibility(SYSTEM, "text", {"output_model": "X"})[0]
    assert "config.output_model is missing" in check_compatibility(ROUTER, "text", {})[0]


def test_a_listed_variable_is_filled_and_an_unknown_one_is_refused() -> None:
    assert check_compatibility(GREET, "Hi {{user_name}}", {}) == []
    problems = check_compatibility(GREET, "Hi {{user_name}} {{secret}}", {})
    assert len(problems) == 1 and "secret" in problems[0] and "user_name" not in problems[0]
    assert fill_variables(GREET, "Hi {{user_name}}!", {"user_name": "Ada"}) == "Hi Ada!"
    with pytest.raises(ValueError, match="do not list|does not list"):
        fill_variables(GREET, "Hi", {"other": "x"})
    with pytest.raises(ValueError, match="no value"):
        fill_variables(GREET, "Hi {{user_name}}", {})


def test_the_machinery_publishes_checks_and_exports_with_an_application_catalog(
    fake: FakeLangfuse, tmp_path: Path
) -> None:
    resolver = resolver_for(fake)
    assert {d.state for d in check_drift(resolver, catalog=APP)} == {"missing"}
    assert {p.action for p in publish_all(resolver, catalog=APP)} == {"created"}
    assert {p.action for p in publish_all(resolver, catalog=APP)} == {"unchanged"}  # a second call changes nothing
    assert {d.state for d in check_drift(resolver, catalog=APP)} == {"same"}
    assert fake.prompts["app.system"][0]["config"] == {
        "kind": "agent",
        "role": "system",
    }  # no output_model for free text
    resolver.publish("app.system", "edited in the UI", labels=("production",), config=SYSTEM.config())
    assert export_managed(resolver, tmp_path, catalog=APP) == ["app.system"]
    assert (tmp_path / "system.md").read_text() == "edited in the UI"


def test_an_edited_prompt_is_served_checked_and_pinned_for_the_application(fake: FakeLangfuse) -> None:
    resolver = resolver_for(fake, {n: d.packaged() for n, d in APP.items()})
    publish_all(resolver, catalog=APP)
    used = resolve_prompts(PromptsSpec(source="langfuse"), resolver, ["app.system", "app.greet"], APP)
    assert used.ref("app.system").version == 1 and used.ref("app.system").source == "langfuse"
    resolver.publish("app.greet", "Hi {{user_name}} {{secret}}", labels=("production",), config=GREET.config())
    with pytest.raises(PromptsRefused, match="secret"):
        resolve_prompts(PromptsSpec(source="langfuse"), resolver, ["app.greet"], APP)


def test_the_command_line_takes_the_applications_catalog(
    fake: FakeLangfuse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "my_app_prompts.py").write_text(
        "from agentic_eval_pylib.prompts.catalog import PromptDef, catalog_of\n"
        "CATALOG = catalog_of([PromptDef('app.system', 'system', 'agent', None, loader=lambda: 'You answer.')])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("my_app_prompts", None)
    for key, value in job_env(fake).items():
        monkeypatch.setenv(key, value)
    ref = "my_app_prompts:CATALOG"
    assert cli_main(["prompts", "check", "--catalog", ref]) == 1  # nothing published yet
    assert cli_main(["prompts", "publish", "--catalog", ref]) == 0
    assert "app.system  created  version 1" in capsys.readouterr().out
    assert cli_main(["prompts", "check", "--catalog", ref]) == 0
    with pytest.raises(SystemExit) as caught:
        cli_main(["prompts", "export", "--catalog", ref])  # --dir is required with a catalog
    assert caught.value.code == 2
    for bad in ("nomodule:CATALOG", "my_app_prompts:NOPE", "no_colon"):
        with pytest.raises(SystemExit) as caught:
            cli_main(["prompts", "check", "--catalog", bad])
        assert caught.value.code == 2
