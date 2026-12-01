"""Errors shared by the access layers. No third-party imports."""

from __future__ import annotations


class MissingKey(RuntimeError):
    """The environment variable that should hold a key is not set. The message names the variable and nothing else."""
