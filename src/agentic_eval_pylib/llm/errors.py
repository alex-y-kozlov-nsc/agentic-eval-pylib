"""Errors of the model gateway. Messages name the model, the status and variable names, never a key or content."""

from __future__ import annotations

from ..errors import MissingKey


class GatewayError(RuntimeError):
    """A request to the model gateway failed."""


class GatewayAuthError(GatewayError):
    """The gateway refused the key (HTTP 401 or 403)."""


__all__ = ["GatewayAuthError", "GatewayError", "MissingKey"]
