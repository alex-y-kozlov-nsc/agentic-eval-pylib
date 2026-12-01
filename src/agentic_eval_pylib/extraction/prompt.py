"""The packaged copy of the fact-extraction prompt, and its reference.

The prompt is managed in Langfuse (story 20 publishes it) under the name ``hr.facts``. The copy in the package is the
fallback, and what an offline run uses. ``PromptRef.source`` records which one a version was extracted with.
"""

from __future__ import annotations

from importlib.resources import files

from ..contracts import PromptRef
from ..contracts.base import text_hash

FACTS_PROMPT_NAME: str = "hr.facts"


def packaged_facts_prompt() -> tuple[str, PromptRef]:
    """The text packaged with the library, and a ``PromptRef`` that says it is the fallback copy."""

    text: str = (files("agentic_eval_pylib.prompts") / "facts.md").read_text(encoding="utf-8")
    return text, PromptRef(name=FACTS_PROMPT_NAME, version=None, sha256=text_hash(text), source="fallback")
