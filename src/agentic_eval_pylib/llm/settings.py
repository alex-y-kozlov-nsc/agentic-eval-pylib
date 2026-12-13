"""How to reach the model gateway (LiteLLM): its address, the key, timeouts and the per-model concurrency limits.

The key is never part of a profile: the profile names the environment variable (``gateway.key_env``) and this module
reads it. A missing variable raises ``MissingKey`` that names the variable and nothing else.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from .errors import MissingKey


@dataclass(frozen=True)
class GatewaySettings:
    base_url: str
    key_env: str
    key: str = field(repr=False)  # never printed
    limits: Mapping[str, int] = field(default_factory=dict)
    timeout_s: float = 120.0
    # LiteLLM already retries (num_retries 3), so ours is lowered: the two must not multiply.
    max_attempts: int = 2
    retry_base_delay_s: float = 1.0

    @property
    def openai_base_url(self) -> str:
        """The base URL of the OpenAI-compatible routes, ending in ``/v1``."""

        return self.base_url.rstrip("/") + "/v1"

    @property
    def system_one_url(self) -> str:
        return self.base_url.rstrip("/") + "/v1/systemone"

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str,
        key_env: str,
        limits: Mapping[str, int] | None = None,
        timeout_s: float = 120.0,
        max_attempts: int = 2,
        retry_base_delay_s: float = 1.0,
        environ: Mapping[str, str] | None = None,
    ) -> GatewaySettings:
        env: Mapping[str, str] = os.environ if environ is None else environ
        key: str = (env.get(key_env) or "").strip()
        if not key:
            raise MissingKey(f"the gateway key is not set: export the environment variable {key_env}")
        return cls(
            base_url=base_url,
            key_env=key_env,
            key=key,
            limits=dict(limits or {}),
            timeout_s=timeout_s,
            max_attempts=max_attempts,
            retry_base_delay_s=retry_base_delay_s,
        )
