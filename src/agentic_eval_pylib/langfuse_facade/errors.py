"""Errors of the Langfuse facade. Messages name the call, the status and variable names, never a key or any content."""

from __future__ import annotations


class LangfuseError(RuntimeError):
    """A call to Langfuse failed."""


class LangfuseAuthError(LangfuseError):
    """Langfuse refused the keys (HTTP 401 or 403)."""


class LangfuseNotFound(LangfuseError):
    """The object does not exist in Langfuse (HTTP 404)."""


class PromptUnavailable(LangfuseError):
    """A prompt could not be fetched and no packaged fallback copy is registered for it."""


class MissingPromptVariable(ValueError):
    """A prompt template has a variable that was not given a value. The message names the variable."""
