"""Text helpers shared by fact extraction and the judges' quote checks. No third-party imports."""

from __future__ import annotations

import re

_WORD: re.Pattern[str] = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)*")
_PUNCT_EDGES: str = " \t\n.,;:!?\"'()[]"


def normalize(text: str) -> str:
    """Lower case, single spaces, edge punctuation removed: for deduplication and cache keys."""

    return " ".join(text.lower().split()).strip(_PUNCT_EDGES)


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def contains_quote(haystack: str, quote: str) -> bool:
    """Whether ``quote`` occurs in ``haystack`` ignoring case, whitespace and punctuation."""

    needle: list[str] = words(quote)
    if not needle:
        return False
    return f" {' '.join(needle)} " in f" {' '.join(words(haystack))} "


def shares_span(candidate: str, source: str, span: int) -> bool:
    """Whether ``candidate`` contains any ``span``-word run of ``source``."""

    source_words: list[str] = words(source)
    candidate_text: str = f" {' '.join(words(candidate))} "
    return any(
        f" {' '.join(source_words[start : start + span])} " in candidate_text
        for start in range(0, len(source_words) - span + 1)
    )
