"""The Strands model for LLM calls through LiteLLM: an ``OpenAIModel`` pointed at the gateway.

Structured output works through the proxy both with a forced tool call and with a JSON schema (checked on 2026-11-30 for
``claude-sonnet-4.5``, ``claude-haiku-4.5`` and ``gemma-4-12b``). The model name is a LiteLLM ``model_name``.
"""

from __future__ import annotations

from typing import Any

from strands.models.openai import OpenAIModel

from .settings import GatewaySettings


def make_model(settings: GatewaySettings, model_name: str, **params: Any) -> OpenAIModel:
    """A Strands model that calls ``model_name`` through the gateway. Keyword arguments become model parameters.

    The OpenAI client does its own retries (``max_retries``), so it is set to 0: LiteLLM retries on the server side,
    and the retries of the two must not multiply.
    """

    if not model_name.strip():
        raise ValueError("model_name must be a LiteLLM model name")
    return OpenAIModel(
        client_args={
            "base_url": settings.openai_base_url,
            "api_key": settings.key,
            "timeout": settings.timeout_s,
            "max_retries": 0,
        },
        model_id=model_name,
        params=params or None,
    )
