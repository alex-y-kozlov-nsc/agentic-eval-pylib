"""Errors shared by the access layers. No third-party imports."""

from __future__ import annotations


class SafeMessage(Exception):
    """A marker: the message of this error holds only ids, counts, variable names and rules, so it may be logged and
    written to a manifest. Any other exception is recorded by its type alone."""


class MissingKey(SafeMessage, RuntimeError):
    """The environment variable that should hold a key is not set. The message names the variable and nothing else."""
