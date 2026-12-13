"""Langfuse access: a thin layer over the Langfuse Python SDK 5.x that every component uses.

Needs the ``langfuse`` extra.

Which calls use the SDK and which use REST:

| Need | Through | |---|---| | client, tracer provider, span filter, flush and shutdown | SDK (``make_client``,
``export_filter``, ``shutdown_client``) | | prompts: get, create, label | SDK (``PromptResolver``) | | scores | SDK
(``client.create_score``) | | reading observations (v2), waiting for ingestion | SDK (``iter_observation_pages``) | |
evaluators of type ``decision_model``, System One connections, anything else the SDK lacks | REST (``LangfuseRest``) |
"""

from .client import export_filter, make_client, shutdown_client
from .errors import (
    LangfuseAuthError,
    LangfuseError,
    LangfuseNotFound,
    MissingPromptVariable,
    PromptUnavailable,
)
from .observations import IngestionWait, read_observations, wait_for_ingestion
from .prompts import PromptResolver, ResolvedPrompt
from .rest import LangfuseRest
from .settings import LangfuseSettings

__all__ = [
    "IngestionWait",
    "LangfuseAuthError",
    "LangfuseError",
    "LangfuseNotFound",
    "LangfuseRest",
    "LangfuseSettings",
    "MissingPromptVariable",
    "PromptResolver",
    "PromptUnavailable",
    "ResolvedPrompt",
    "export_filter",
    "make_client",
    "read_observations",
    "shutdown_client",
    "wait_for_ingestion",
]
