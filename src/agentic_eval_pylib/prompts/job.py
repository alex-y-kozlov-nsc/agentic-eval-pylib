"""The prompts of a job: resolve them as the profile says, for the Judge and the Test User app alike."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..profile import Profile
from ..profile.models import PromptsSpec
from .catalog import ANSWERER, CATALOG, JUDGE_PROMPTS, Catalog
from .resolve import PromptSet, PromptsRefused, resolve_prompts


def _fetcher(profile: Profile, environ: Mapping[str, str], catalog: Catalog) -> object:
    from ..langfuse_facade import LangfuseSettings, PromptResolver, make_client

    langfuse = profile.observability.langfuse
    settings: LangfuseSettings = LangfuseSettings.from_env(
        host=(environ.get(langfuse.host_env) or "").strip() or None, environ=environ
    )
    fallbacks: dict[str, str] = {name: definition.packaged() for name, definition in catalog.items()}
    return PromptResolver(make_client(settings, tracing_enabled=False), fallbacks if profile.prompts.fallback else None)


def resolve_for_job(
    profile: Profile,
    environ: Mapping[str, str],
    names: Iterable[str],
    *,
    stored: PromptsSpec | None = None,
    catalog: Catalog = CATALOG,
) -> PromptSet:
    """The prompts ``names`` for a job.

    ``stored`` is the ``prompts`` of the profile that a resumed run started with: its pins and hashes win over the
    label, so that a resume uses the text of the first attempt.
    """

    spec: PromptsSpec = profile.prompts
    if stored is not None and stored.pins:
        spec = spec.model_copy(
            update={"pins": {**spec.pins, **stored.pins}, "hashes": {**spec.hashes, **stored.hashes}}
        )
    fetcher: object | None = _fetcher(profile, environ, catalog) if spec.source == "langfuse" else None
    return resolve_prompts(spec, fetcher, names, catalog)  # type: ignore[arg-type]


def judge_names() -> tuple[str, ...]:
    return JUDGE_PROMPTS


def answerer_names() -> tuple[str, ...]:
    return (ANSWERER,)


__all__ = ["PromptSet", "PromptsRefused", "answerer_names", "judge_names", "resolve_for_job"]
