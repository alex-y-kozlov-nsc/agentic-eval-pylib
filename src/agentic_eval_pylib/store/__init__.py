"""The store: the S3 layout of agentic-eval behind one API, with a local-folder backend and an S3 backend.

``S3Backend`` needs the ``s3`` extra, so it is imported on first use, and ``import agentic_eval_pylib.store`` works
without ``boto3``.
"""

from typing import TYPE_CHECKING, Any

from . import layout
from .backend import AlreadyExists, Backend, NotFound, StoreError
from .local import LocalBackend
from .store import Store

if TYPE_CHECKING:
    from .s3 import RETENTION_TAG, S3Backend

__all__ = [
    "RETENTION_TAG",
    "AlreadyExists",
    "Backend",
    "LocalBackend",
    "NotFound",
    "S3Backend",
    "Store",
    "StoreError",
    "layout",
]


def __getattr__(name: str) -> Any:
    if name in ("S3Backend", "RETENTION_TAG"):
        from . import s3

        return getattr(s3, name)
    raise AttributeError(name)
