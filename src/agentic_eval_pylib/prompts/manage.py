"""Publishing the packaged prompts to Langfuse, checking them against the managed versions, and refreshing the copies.

* ``publish_all``: a new version of each prompt, with the labels ``production`` and ``staging``, unless the managed
  production version already has the same text and config.
* ``check_drift``: for each prompt, whether the image copy and the version with a label (``production``) have the
  same text.
* ``export_managed``: writes the managed text over the image copy, so that a release carries what people edited.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from ..contracts.base import text_hash
from .catalog import CATALOG, Catalog, PromptDef

DEFAULT_LABELS: tuple[str, ...] = ("production", "staging")
DriftState = Literal["same", "differs", "missing", "unavailable"]
PublishAction = Literal["created", "unchanged"]


class Resolver(Protocol):
    """``langfuse_facade.PromptResolver``: the calls this module makes."""

    def resolve(self, name: str, *, version: int | None = ..., label: str = ...) -> Any: ...

    def publish(
        self, name: str, text: str, *, labels: tuple[str, ...] = ..., commit_message: str | None = ...,
        config: Mapping[str, Any] | None = ...,
    ) -> Any: ...  # fmt: skip


@dataclass(frozen=True)
class Published:
    name: str
    action: PublishAction
    version: int | None


@dataclass(frozen=True)
class Drift:
    name: str
    state: DriftState
    packaged_sha256: str
    managed_sha256: str | None = None
    managed_version: int | None = None


def _managed(resolver: Resolver, name: str, label: str) -> Any | None:
    """The managed prompt with the label, or ``None`` when it does not exist (or Langfuse cannot serve it)."""

    try:
        fetched: Any = resolver.resolve(name, label=label)
    except Exception:  # noqa: BLE001 - missing and unreachable both mean "nothing to compare with"
        return None
    return None if fetched.source == "fallback" else fetched


def publish_all(
    resolver: Resolver, names: Iterable[str] | None = None, *, labels: tuple[str, ...] = DEFAULT_LABELS,
    commit_message: str = "seeded from the packaged copy", catalog: Catalog = CATALOG,
) -> list[Published]:  # fmt: skip
    """Create the prompts that are missing or differ from the packaged copy. A second call creates nothing."""

    done: list[Published] = []
    for name in names or catalog:
        definition: PromptDef = catalog[name]
        text: str = definition.packaged()
        current: Any = _managed(resolver, name, labels[0])
        if current is not None and current.sha256 == text_hash(text) and dict(current.config) == definition.config():
            done.append(Published(name, "unchanged", current.version))
            continue
        created: Any = resolver.publish(
            name, text, labels=labels, commit_message=commit_message, config=definition.config()
        )
        done.append(Published(name, "created", created.version))
    return done


def check_drift(
    resolver: Resolver, names: Iterable[str] | None = None, *, label: str = "production", catalog: Catalog = CATALOG
) -> list[Drift]:
    out: list[Drift] = []
    for name in names or catalog:
        packaged: str = text_hash(catalog[name].packaged())
        managed: Any = _managed(resolver, name, label)
        if managed is None:
            out.append(Drift(name, "missing", packaged))
        else:
            state: DriftState = "same" if managed.sha256 == packaged else "differs"
            out.append(Drift(name, state, packaged, managed.sha256, managed.version))
    return out


def export_managed(
    resolver: Resolver,
    directory: Path,
    names: Iterable[str] | None = None,
    *,
    label: str = "production",
    catalog: Catalog = CATALOG,
) -> list[str]:
    """Overwrite the packaged copies that differ from the managed ``label`` version. Returns the names it changed."""

    changed: list[str] = []
    for drift in check_drift(resolver, names, label=label, catalog=catalog):
        if drift.state != "differs":
            continue
        managed: Any = resolver.resolve(drift.name, label=label)
        (directory / f"{catalog[drift.name].file}.md").write_text(managed.text, encoding="utf-8")
        changed.append(drift.name)
    return changed
