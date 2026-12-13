"""Prompts managed in Langfuse: get by name and label, pin a version, freeze the text and its hash, fall back to a copy.

Uses the SDK (``get_prompt``, ``create_prompt``, ``update_prompt``). Only text prompts are supported: the prompts of
the eval (run, judge, fact extraction) are text. The plan step pins the version of every prompt a run uses, and the
manifest records ``PromptRef(name, version, sha256, source)``. The job then asks for that exact version. If Langfuse
is unreachable and the image carries a copy of the prompt, the copy is used and ``source`` says ``fallback``, so the
run is never silently different from what its manifest claims.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from langfuse import Langfuse

from ..contracts.base import text_hash
from ..contracts.dataset import PromptRef
from .errors import LangfuseError, MissingPromptVariable, PromptUnavailable

logger: logging.Logger = logging.getLogger(__name__)

PRODUCTION_LABEL: str = "production"
_VARIABLE: re.Pattern[str] = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


@dataclass(frozen=True)
class ResolvedPrompt:
    """A prompt as resolved: the template text, where it came from and its hash. ``version`` is ``None`` for a copy."""

    name: str
    text: str
    sha256: str
    source: Literal["langfuse", "fallback"]
    version: int | None = None
    label: str | None = None
    config: Mapping[str, Any] = field(default_factory=dict)

    def ref(self) -> PromptRef:
        return PromptRef(name=self.name, version=self.version, sha256=self.sha256, source=self.source)

    @property
    def variables(self) -> list[str]:
        return list(dict.fromkeys(_VARIABLE.findall(self.text)))

    def render(self, **values: str) -> str:
        """Fill the ``{{variable}}`` placeholders. A variable without a value raises, naming the variable."""

        missing: list[str] = [name for name in self.variables if name not in values]
        if missing:
            raise MissingPromptVariable(f"prompt {self.name} needs a value for: {', '.join(missing)}")
        return _VARIABLE.sub(lambda match: str(values[match.group(1)]), self.text)


class PromptResolver:
    def __init__(
        self,
        client: Langfuse,
        fallbacks: Mapping[str, str] | None = None,
        *,
        fetch_timeout_s: int = 5,
        max_retries: int = 1,
    ) -> None:
        """``fallbacks`` maps a prompt name to the text packaged in the image."""

        self._client: Langfuse = client
        self._fallbacks: dict[str, str] = dict(fallbacks or {})
        self._fetch_timeout_s: int = fetch_timeout_s
        self._max_retries: int = max_retries

    def resolve(self, name: str, *, version: int | None = None, label: str = PRODUCTION_LABEL) -> ResolvedPrompt:
        """Fetch a prompt: the given ``version``, else the version that carries ``label``.

        When Langfuse cannot be reached (or the prompt is missing) and a packaged copy exists, the copy is returned with
        ``source="fallback"``. Without a copy this raises ``PromptUnavailable``.
        """

        fallback: str | None = self._fallbacks.get(name)
        try:
            fetched: Any = self._client.get_prompt(
                name,
                version=version,
                label=None if version is not None else label,
                type="text",
                cache_ttl_seconds=0,  # a run must see an edit made a minute ago; the pinned version is frozen anyway
                fallback=fallback,
                max_retries=self._max_retries,
                fetch_timeout_seconds=self._fetch_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - the SDK raises many types; all mean "not available"
            raise PromptUnavailable(f"prompt {name} could not be fetched ({type(exc).__name__})") from exc
        if getattr(fetched, "is_fallback", False):
            if fallback is None:  # pragma: no cover - the SDK only returns a fallback it was given
                raise PromptUnavailable(f"prompt {name} could not be fetched")
            logger.warning("prompt fallback used: name=%s", name)
            return ResolvedPrompt(name=name, text=fallback, sha256=text_hash(fallback), source="fallback")
        text: Any = fetched.prompt
        if not isinstance(text, str):
            raise LangfuseError(f"prompt {name} is not a text prompt")
        return ResolvedPrompt(
            name=name,
            text=text,
            sha256=text_hash(text),
            source="langfuse",
            version=int(fetched.version),
            label=None if version is not None else label,
            config=dict(fetched.config or {}),
        )

    def pin(self, name: str, *, label: str = PRODUCTION_LABEL) -> ResolvedPrompt:
        """At plan time: turn a label into a version. Needs Langfuse; a packaged copy is not accepted here.

        Pinning a label that resolves to a copy would record ``version=None`` as if it were a choice. So the plan step
        fails loudly when Langfuse cannot be reached.
        """

        pinned: ResolvedPrompt = PromptResolver(
            self._client, None, fetch_timeout_s=self._fetch_timeout_s, max_retries=self._max_retries
        ).resolve(name, label=label)
        if pinned.version is None:  # pragma: no cover - without a fallback, resolve raises first
            raise PromptUnavailable(f"prompt {name} could not be pinned")
        return pinned

    def publish(
        self,
        name: str,
        text: str,
        *,
        labels: tuple[str, ...] = (),
        commit_message: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> ResolvedPrompt:
        """Create a new version of a text prompt, with the given labels. Used to seed prompts from the image copies."""

        if not text.strip():
            raise ValueError("the prompt text must not be empty")
        created: Any = self._client.create_prompt(
            name=name,
            prompt=text,
            labels=list(labels),
            type="text",
            config=dict(config or {}),
            commit_message=commit_message,
        )
        return ResolvedPrompt(
            name=name,
            text=text,
            sha256=text_hash(text),
            source="langfuse",
            version=int(created.version),
            label=labels[0] if labels else None,
            config=dict(config or {}),
        )

    def set_label(self, name: str, version: int, label: str) -> None:
        """Move ``label`` to ``version`` (Langfuse keeps a label on one version of a prompt)."""

        self._client.update_prompt(name=name, version=version, new_labels=[label])
