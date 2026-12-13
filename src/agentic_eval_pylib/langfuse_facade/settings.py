"""How to reach Langfuse: the host, the two keys and the environment name.

The keys are never part of a profile: the profile names the environment variables and this module reads them. The host
is configurable, so the same code runs against the local port-forward (``http://localhost:3000``) and the shared
instance.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..errors import MissingKey

DEFAULT_PUBLIC_KEY_ENV: str = "LANGFUSE_PUBLIC_KEY"
DEFAULT_SECRET_KEY_ENV: str = "LANGFUSE_SECRET_KEY"
HOST_ENV: str = "LANGFUSE_HOST"


@dataclass(frozen=True)
class LangfuseSettings:
    host: str
    public_key_env: str
    secret_key_env: str
    public_key: str = field(repr=False)  # never printed
    secret_key: str = field(repr=False)
    environment: str | None = None
    timeout_s: float = 30.0

    @property
    def base_url(self) -> str:
        return self.host.rstrip("/")

    @classmethod
    def from_env(
        cls,
        *,
        host: str | None = None,
        public_key_env: str = DEFAULT_PUBLIC_KEY_ENV,
        secret_key_env: str = DEFAULT_SECRET_KEY_ENV,
        environment: str | None = None,
        timeout_s: float = 30.0,
        environ: Mapping[str, str] | None = None,
    ) -> LangfuseSettings:
        """Read the keys from the named variables. The host is the argument, else ``LANGFUSE_HOST``."""

        env: Mapping[str, str] = os.environ if environ is None else environ
        resolved_host: str = (host or env.get(HOST_ENV) or "").strip()
        if not resolved_host:
            raise ValueError(f"the Langfuse host is not set: pass host or export the environment variable {HOST_ENV}")
        public_key: str = (env.get(public_key_env) or "").strip()
        if not public_key:
            raise MissingKey(f"the Langfuse public key is not set: export the environment variable {public_key_env}")
        secret_key: str = (env.get(secret_key_env) or "").strip()
        if not secret_key:
            raise MissingKey(f"the Langfuse secret key is not set: export the environment variable {secret_key_env}")
        return cls(
            host=resolved_host,
            public_key_env=public_key_env,
            secret_key_env=secret_key_env,
            public_key=public_key,
            secret_key=secret_key,
            environment=environment,
            timeout_s=timeout_s,
        )
