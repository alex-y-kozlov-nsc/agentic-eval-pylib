"""Where the transport failures of an LLM call become the library's own errors, and transient ones are retried.

``make_model`` sets the OpenAI client's own retries to 0 (LiteLLM retries on the server side), so a dropped
connection or a 5xx from the proxy itself would fail the call at once and, in a judging run, cost the whole case.
``call_gateway`` retries those a few times (``GatewaySettings.max_attempts``) and maps what is left: a refused key is
a ``GatewayAuthError`` (stops a run), anything else from the SDK is a ``GatewayError`` naming only the type. A busy
proxy (``ModelThrottledException``) is passed through for the caller to handle, as before.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import openai
from strands.types.exceptions import ModelThrottledException

from .errors import GatewayAuthError, GatewayError
from .retry import retry_async
from .settings import GatewaySettings

# Strands re-prompts a model that calls the structured-output tool with invalid input, with no limit by default: a model
# that keeps answering the same invalid way made 317 requests for one call in a test, until the recursion limit. Three
# failed attempts end the call with ``StructuredOutputException``.
STRUCTURED_OUTPUT_LIMITS: dict[str, int] = {"structured_output_attempts": 3}

TRANSIENT: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,  # also its subclass APITimeoutError
    openai.InternalServerError,
    ModelThrottledException,
)


async def call_gateway[T](settings: GatewaySettings, model_name: str, call: Callable[[], Awaitable[T]]) -> T:
    """Run ``call`` (one complete attempt, with a fresh Agent) with the retry and the error mapping above."""

    try:
        return await retry_async(
            call, attempts=settings.max_attempts, retry_on=TRANSIENT, base_delay_s=settings.retry_base_delay_s
        )
    except (openai.AuthenticationError, openai.PermissionDeniedError):
        raise GatewayAuthError(
            f"the gateway refused the key for {model_name}; check the key in {settings.key_env}"
        ) from None
    except openai.OpenAIError as error:
        raise GatewayError(f"the call to {model_name} through the gateway failed ({type(error).__name__})") from None
