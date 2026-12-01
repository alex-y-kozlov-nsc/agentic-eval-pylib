"""The command line of the library. ``agentic-eval profile validate FILE`` checks a profile before a run.

Exit codes: 0 valid, 1 invalid, 2 usage error. It prints to stdout and stderr by design: a person runs it and reads
the result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .profile import ProfileError, check_profile, load_profile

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
    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
