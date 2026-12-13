"""The command line of the library.

``agentic-eval profile validate FILE`` checks a profile before a run. ``agentic-eval prompts publish|check|export``
works on the managed prompts of an application in Langfuse (``--catalog module:attribute``; without it the library's
shim of the nine evaluation prompts; host and keys from ``LANGFUSE_HOST``, ``LANGFUSE_PUBLIC_KEY`` and
``LANGFUSE_SECRET_KEY``).

Exit codes: 0 valid (or no drift), 1 invalid (or drift), 2 usage error or no Langfuse. It prints to stdout and stderr
by design: a person runs it and reads the result.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .profile import ProfileError, check_profile, load_profile

if TYPE_CHECKING:
    from .prompts.catalog import PromptDef


def _resolver() -> Any:
    import logging

    from .errors import MissingKey
    from .langfuse_facade import LangfuseSettings, PromptResolver, make_client

    logging.getLogger("langfuse").setLevel(logging.ERROR)  # the SDK warns for every prompt that does not exist yet

    try:
        settings = LangfuseSettings.from_env()
    except (MissingKey, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        raise SystemExit(2) from exc
    return PromptResolver(make_client(settings, tracing_enabled=False))  # no fallback: a missing prompt is "missing"


def _judge_setup(args: argparse.Namespace) -> int:
    from .langfuse_facade import LangfuseSettings
    from .langfuse_facade.rest import LangfuseRest
    from .langfuse_judge import bodies, setup_evaluators
    from .prompts.catalog import CATALOG
    from .prompts.resolve import PromptSet, UsedPrompt

    resolver = _resolver()
    used = PromptSet()
    for name in sorted({d for d in CATALOG if d.startswith("hr.judge.")}):
        fetched = resolver.resolve(name)
        used.items[name] = UsedPrompt(fetched.text, fetched.ref())
    requests = bodies(
        used,
        provider=args.provider,
        model=args.model,
        decision=args.decision,
        decider=args.decider,
        decider_provider=args.decider_provider,
    )
    rest = LangfuseRest(LangfuseSettings.from_env())
    for result in setup_evaluators(rest, requests, apply=args.apply):
        sys.stdout.write(f"{result.name}  {result.action}\n")
    if not args.apply:
        sys.stdout.write("nothing was changed; run again with --apply\n")
    return 0


def _judge_check(args: argparse.Namespace) -> int:
    from .langfuse_facade import LangfuseSettings
    from .langfuse_facade.rest import LangfuseRest
    from .langfuse_judge import check_evaluators
    from .prompts.catalog import CATALOG
    from .prompts.resolve import PromptSet, UsedPrompt

    resolver = _resolver()
    used = PromptSet()
    for name in sorted({d for d in CATALOG if d.startswith("hr.judge.")}):
        fetched = resolver.resolve(name, label=args.label)
        used.items[name] = UsedPrompt(fetched.text, fetched.ref())
    checks = check_evaluators(LangfuseRest(LangfuseSettings.from_env()), used)
    for check in checks:
        sys.stdout.write(f"{check.name}  {check.state}\n")
    return 0 if all(c.state == "current" for c in checks) else 1


def _load_catalog(spec: str | None) -> Mapping[str, PromptDef]:
    """The application's catalog from ``module:attribute``; without it the library's shim (nine evaluation prompts)."""

    from .prompts.catalog import CATALOG

    if not spec:
        return CATALOG
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        sys.stderr.write("--catalog must be module:attribute, for example my_app.prompts:CATALOG\n")
        raise SystemExit(2)
    try:
        loaded: Any = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        sys.stderr.write(f"--catalog {spec}: cannot load it ({type(exc).__name__})\n")
        raise SystemExit(2) from exc
    return cast("Mapping[str, PromptDef]", loaded)


def _prompts_publish(args: argparse.Namespace) -> int:
    from .prompts.manage import publish_all

    for item in publish_all(_resolver(), labels=tuple(args.label), catalog=_load_catalog(args.catalog)):
        sys.stdout.write(f"{item.name}  {item.action}  version {item.version}\n")
    return 0


def _prompts_check(args: argparse.Namespace) -> int:
    from .prompts.manage import check_drift

    drifts = check_drift(_resolver(), label=args.label, catalog=_load_catalog(args.catalog))
    for d in drifts:
        sys.stdout.write(f"{d.name}  {d.state}  managed version {d.managed_version}\n")
    return 0 if all(d.state == "same" for d in drifts) else 1


def _prompts_export(args: argparse.Namespace) -> int:
    from .prompts.manage import export_managed

    if args.catalog and not args.dir:
        sys.stderr.write("--dir is required with --catalog: the copies are in the application's folder\n")
        raise SystemExit(2)
    target: Path = Path(args.dir) if args.dir else Path(__file__).parent / "prompts"
    changed = export_managed(_resolver(), target, label=args.label, catalog=_load_catalog(args.catalog))
    sys.stdout.write(f"{len(changed)} packaged copies refreshed in {target}: {', '.join(changed) or 'none'}\n")
    return 0


RUN_TYPES: list[str] = ["smoke", "full", "rejudge", "calibration", "monitor", "scheduled", "gate"]


def _validate(args: argparse.Namespace) -> int:
    try:
        resolved = load_profile(Path(args.file))
    except ProfileError as exc:
        sys.stderr.write(f"invalid: {exc}\n")
        return 1
    issues = check_profile(resolved.profile, run_type=args.run_type)
    for issue in issues:
        sys.stderr.write(f"invalid: {issue}\n")
    if issues:
        return 1
    ref = resolved.profile.ref()
    sys.stdout.write(f"profile OK: {ref.name}  collect_hash={ref.collect_hash}  judge_hash={ref.judge_hash}\n")
    if args.sources:
        for path in sorted(resolved.sources):
            sys.stdout.write(f"  {path}: {resolved.layer_of(path)}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-eval")
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="work with evaluation profiles").add_subparsers(
        dest="profile_command", required=True
    )
    validate = profile.add_parser("validate", help="check a profile file")
    validate.add_argument("file")
    validate.add_argument("--run-type", choices=RUN_TYPES, default="full")
    validate.add_argument("--sources", action="store_true", help="also show which layer set each value")
    validate.set_defaults(func=_validate)
    prompts = commands.add_parser("prompts", help="the managed prompts in Langfuse").add_subparsers(
        dest="prompts_command", required=True
    )
    publish = prompts.add_parser("publish", help="create the prompts that are missing or differ from the packaged copy")
    publish.add_argument(
        "--label", action="append", default=None, help="labels to put on a new version (default: production, staging)"
    )
    publish.add_argument(
        "--catalog", help="the application's catalog as module:attribute (default: the library's shim)"
    )
    publish.set_defaults(func=_prompts_publish)
    check = prompts.add_parser("check", help="compare the packaged copies with the managed version of a label")
    check.add_argument("--label", default="production")
    check.add_argument("--catalog", help="the application's catalog as module:attribute (default: the library's shim)")
    check.set_defaults(func=_prompts_check)
    export = prompts.add_parser("export", help="overwrite the packaged copies with the managed version of a label")
    export.add_argument("--label", default="production")
    export.add_argument("--dir", help="where the copies are (default: the library's prompts folder)")
    export.add_argument("--catalog", help="the application's catalog as module:attribute (default: the library's shim)")
    export.set_defaults(func=_prompts_export)
    judge = commands.add_parser("langfuse-judge", help="the Langfuse judge's evaluators").add_subparsers(
        dest="judge_command", required=True
    )
    setup = judge.add_parser(
        "setup", help="create or update the evaluators from the managed prompts (dry run by default)"
    )
    setup.add_argument("--provider", help="the provider of the LLM connection, as `GET /llm-connections` lists it")
    setup.add_argument("--model", help="the model of the evaluators; without provider and model the project default")
    setup.add_argument("--decision", action="store_true", help="also create the decision-model evaluators")
    setup.add_argument("--decider", help="the LiteLLM name of the decider for them")
    setup.add_argument("--decider-provider", help="the NAME of the System One connection (default litellm-decider)")
    setup.add_argument("--apply", action="store_true", help="make the changes")
    setup.set_defaults(func=_judge_setup)
    judge_check = judge.add_parser("check", help="whether the evaluators were made from the current managed prompts")
    judge_check.add_argument("--label", default="production")
    judge_check.set_defaults(func=_judge_check)
    args = parser.parse_args(argv)
    if getattr(args, "label", None) is None and args.command == "prompts" and args.prompts_command == "publish":
        args.label = ["production", "staging"]
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
