"""Shared library of agentic-eval: contracts, store, state, model and Langfuse access, statistics.

The package imports nothing from third parties, so ``import agentic_eval_pylib`` works with the
core install alone. Modules that need a service live behind extras (``s3``, ``redis``, ``otel``,
``langfuse``, ``strands``).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("agentic-eval-pylib")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

__all__ = ["__version__"]
