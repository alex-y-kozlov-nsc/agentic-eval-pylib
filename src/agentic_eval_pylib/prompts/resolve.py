"""Resolving the managed prompts at plan time: fetch, check, pin, fall back, and say which text was used.

``resolve_prompts`` gives a ``PromptSet``: for each requested prompt the text and a ``PromptRef`` (name, version, hash,
source). The plan step then writes the versions and hashes into the profile (``pin``), so that a manifest says which
text a run used, and a resume asks for the same versions.

Rules:

* ``source: packaged`` uses the copies in the image. The ref says ``fallback`` and has no version.
* ``source: langfuse`` fetches by the version in ``pins``, else by ``label``. A prompt that Langfuse cannot serve is
  replaced by the image copy when ``fallback`` is true (a warning says so), and otherwise refuses the run.
* A fetched prompt must fit the code (``check_compatibility``): the ``config`` names the output model the code
  validates, and the text has no ``{{variable}}`` that the code does not fill. All problems of all prompts are
  reported together.
* A ``hashes`` entry in the profile is a promise about the text: a text with another hash refuses the run, so a copy
  cannot take the place of a pinned version without anyone noticing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..contracts.base import text_hash
from ..contracts.dataset import PromptRef
from ..errors import SafeMessage
from ..profile import Profile
from ..profile.models import PromptsSpec
from .catalog import CATALOG, JUDGE_PROMPTS, Catalog, PromptDef

_VARIABLE: re.Pattern[str] = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class PromptsRefused(SafeMessage, RuntimeError):
    """The prompts cannot be used for this run. The message names prompts and rules, never their text."""


class Fetcher(Protocol):
    """What the resolution needs of ``langfuse_facade.PromptResolver``."""

    def resolve(self, name: str, *, version: int | None = ..., label: str = ...) -> Any: ...


@dataclass(frozen=True)
class UsedPrompt:
    text: str
    ref: PromptRef
    kind: str = ""  # from the definition, so that a set can be read without the catalog
    judge: str | None = None


@dataclass
class PromptSet:
    items: dict[str, UsedPrompt] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def text(self, name: str) -> str:
        return self.items[name].text

    def ref(self, name: str) -> PromptRef:
        return self.items[name].ref

    def judge_texts(self) -> dict[str, tuple[str, PromptRef]]:
        """The judge prompts by the key of the judge (``coverage``, ...), as ``judge.Prompts`` wants them."""

        return {
            used.judge: (used.text, used.ref)
            for used in self.items.values()
            if used.kind == "judge" and used.judge is not None
        }


def check_compatibility(definition: PromptDef, text: str, config: Mapping[str, Any]) -> list[str]:
    """Why a fetched prompt does not fit the code, as short sentences without the text."""

    problems: list[str] = []
    if not text.strip():
        problems.append(f"{definition.name}: the text is empty")
    declared: Any = config.get("output_model")
    if definition.output_model is not None:
        if declared is None:
            problems.append(f"{definition.name}: config.output_model is missing; it must be {definition.output_model}")
        elif declared != definition.output_model:
            problems.append(
                f"{definition.name}: config.output_model is {declared!r} but the code validates "
                f"{definition.output_model}"
            )
    elif declared is not None:
        problems.append(f"{definition.name}: config.output_model is {declared!r} but the code reads free text")
    variables: list[str] = [v for v in dict.fromkeys(_VARIABLE.findall(text)) if v not in definition.variables]
    if variables:
        problems.append(f"{definition.name}: the text has variables {', '.join(variables)} that the eval does not fill")
    return problems


def fill_variables(definition: PromptDef, text: str, values: Mapping[str, str]) -> str:
    """The text with its listed ``{{variables}}`` replaced.

    A variable that the definition does not list is an error, and so is a listed one that has no value: a prompt is
    never sent half filled.
    """

    unknown: list[str] = [v for v in values if v not in definition.variables]
    if unknown:
        raise ValueError(f"{definition.name}: variables the definition does not list: {', '.join(unknown)}")
    missing: list[str] = [v for v in definition.variables if v in _VARIABLE.findall(text) and v not in values]
    if missing:
        raise ValueError(f"{definition.name}: no value for the variables {', '.join(missing)}")
    return _VARIABLE.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text)


def _used(definition: PromptDef, text: str, ref: PromptRef) -> UsedPrompt:
    return UsedPrompt(text, ref, kind=definition.kind, judge=definition.judge)


def packaged_set(names: Iterable[str], catalog: Catalog = CATALOG) -> PromptSet:
    result: PromptSet = PromptSet()
    for name in names:
        text: str = catalog[name].packaged()
        ref: PromptRef = PromptRef(name=name, sha256=text_hash(text), source="fallback")
        result.items[name] = _used(catalog[name], text, ref)
    return result


def resolve_prompts(
    spec: PromptsSpec, fetcher: Fetcher | None, names: Iterable[str] = JUDGE_PROMPTS, catalog: Catalog = CATALOG
) -> PromptSet:
    """The prompts a run uses, resolved as ``spec`` says. Raises ``PromptsRefused`` with every problem found.

    ``catalog`` is the application's own; the default is the library's shim of the nine evaluation prompts.
    """

    wanted: list[str] = list(names)
    unknown: list[str] = [n for n in wanted if n not in catalog]
    if unknown:
        raise PromptsRefused(f"unknown prompts: {', '.join(unknown)}")
    if spec.source == "packaged":
        result: PromptSet = packaged_set(wanted, catalog)
        problems: list[str] = _hash_problems(spec, result)
        if problems:
            raise PromptsRefused("; ".join(problems))
        return result
    if fetcher is None:
        raise PromptsRefused("prompts.source is langfuse but no Langfuse client was given")
    result = PromptSet()
    problems = []
    for name in wanted:
        definition: PromptDef = catalog[name]
        try:
            fetched: Any = fetcher.resolve(name, version=spec.pins.get(name), label=spec.label)
        except SafeMessage as error:
            problems.append(f"{name}: {error}")
            continue
        except Exception as error:  # noqa: BLE001 - the facade raises its own types; any of them means "not served"
            problems.append(f"{name}: could not be fetched ({type(error).__name__})")
            continue
        if fetched.source == "fallback":
            if not spec.fallback:
                problems.append(f"{name}: Langfuse did not serve it and prompts.fallback is off")
                continue
            result.warnings.append(f"{name}: Langfuse did not serve it; the packaged copy is used (source=fallback)")
        else:
            problems += check_compatibility(definition, fetched.text, fetched.config)
        result.items[name] = _used(definition, fetched.text, fetched.ref())
    problems += _hash_problems(spec, result)
    if problems:
        raise PromptsRefused("; ".join(problems))
    return result


def _hash_problems(spec: PromptsSpec, used: PromptSet) -> list[str]:
    return [
        f"{name}: the text used has another hash than the profile pins; the pinned version was not served"
        for name, item in used.items.items()
        if name in spec.hashes and spec.hashes[name] != item.ref.sha256
    ]


def pin(profile: Profile, used: PromptSet) -> Profile:
    """The profile with the versions and hashes of what was used. Other prompts' entries stay."""

    pins: dict[str, int] = dict(profile.prompts.pins)
    hashes: dict[str, str] = dict(profile.prompts.hashes)
    for name, item in used.items.items():
        hashes[name] = item.ref.sha256
        if item.ref.version is not None:
            pins[name] = item.ref.version
        else:
            pins.pop(name, None)
    spec: PromptsSpec = profile.prompts.model_copy(update={"pins": pins, "hashes": hashes})
    return profile.model_copy(update={"prompts": spec})


def pin_refs(profile: Profile, refs: Iterable[PromptRef]) -> Profile:
    """``pin`` for refs that are already known (the prompts of a ``LlmJudges``)."""

    items: dict[str, UsedPrompt] = {r.name: UsedPrompt("", r) for r in refs}
    return pin(profile, PromptSet(items=items))
