"""The packaged copy of the simulated user's prompt, the fallback for the managed prompt ``hr.answerer`` in Langfuse."""

from __future__ import annotations

from importlib.resources import files

from ..contracts import PromptRef
from ..contracts.base import text_hash

ANSWERER_PROMPT_NAME: str = "hr.answerer"


def packaged_answerer_prompt() -> tuple[str, PromptRef]:
    text: str = (files("agentic_eval_pylib.prompts") / "answerer.md").read_text(encoding="utf-8")
    return text, PromptRef(name=ANSWERER_PROMPT_NAME, version=None, sha256=text_hash(text), source="fallback")
