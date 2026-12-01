"""Load a profile from YAML in layers: built-in defaults, then the file, then a few environment overrides.

Each value remembers which layer it came from, and the resolved profile is what gets frozen into the run manifest. Needs
the ``profile`` extra (PyYAML). Error messages name fields and types and never echo values.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..contracts import safe_errors
from .models import Profile

# The few things an operator may override without editing the file: environment variable -> dotted path in the profile.
ENV_OVERRIDES: dict[str, str] = {
    "AGENTIC_EVAL_TARGET_URL": "target.url",
    "AGENTIC_EVAL_ENVIRONMENT": "target.environment",
    "AGENTIC_EVAL_DATASET_VERSION": "dataset.version",
    "AGENTIC_EVAL_GATEWAY_BASE_URL": "gateway.base_url",
}


class ProfileError(ValueError):
    """The profile cannot be loaded or is not valid. The message holds no values from the file."""


@dataclass(frozen=True)
class ResolvedProfile:
    profile: Profile
    sources: dict[str, str]  # dotted path of every value set by the file or the environment -> "file" or "env"

    def layer_of(self, path: str) -> str:
        """Where a value came from. A path that neither the file nor the environment set comes from the defaults."""

        return self.sources.get(path, "default")


def _leaf_paths(data: Any, prefix: str = "") -> list[str]:
    if isinstance(data, Mapping) and data:
        found: list[str] = []
        for key, value in data.items():
            found.extend(_leaf_paths(value, f"{prefix}.{key}" if prefix else str(key)))
        return found
    return [prefix]


def _set_path(data: dict[str, Any], path: str, value: Any) -> None:
    parts: list[str] = path.split(".")
    node: dict[str, Any] = data
    for part in parts[:-1]:
        child: Any = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def parse_profile(data: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> ResolvedProfile:
    """Apply the environment overrides to ``data`` and validate it."""

    env: Mapping[str, str] = os.environ if environ is None else environ
    merged: dict[str, Any] = {k: v for k, v in data.items()}
    sources: dict[str, str] = {p: "file" for p in _leaf_paths(merged) if p}
    for variable, path in ENV_OVERRIDES.items():
        if env.get(variable):
            _set_path(merged, path, env[variable])
            sources[path] = "env"
    try:
        return ResolvedProfile(profile=Profile.model_validate(merged), sources=sources)
    except ValidationError as exc:
        raise ProfileError(f"the profile is not valid: {safe_errors(exc)}") from exc


def load_profile(path: Path, *, environ: Mapping[str, str] | None = None) -> ResolvedProfile:
    try:
        import yaml
    except ImportError as exc:
        raise ProfileError("reading a profile needs the 'profile' extra (agentic-eval-pylib[profile])") from exc
    try:
        data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProfileError(f"cannot read the profile file ({type(exc).__name__})") from exc
    except yaml.YAMLError as exc:
        raise ProfileError("the profile file is not valid YAML") from exc
    if not isinstance(data, dict):
        raise ProfileError("the profile file must hold a mapping at its top level")
    return parse_profile(data, environ=environ)
