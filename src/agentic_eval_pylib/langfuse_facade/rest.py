"""Calls that the SDK does not cover, made with the public REST API.

SDK 5.2.0 has no ``decision_model`` evaluator type and no System One connection adapter, so those go through REST. This
class is deliberately generic (``request``) with a few named wrappers for what the eval uses. Paths must start with
``/api/public/``. Errors name the method, the path and the status, never the response body, which could echo content.
"""

from __future__ import annotations

from typing import Any

import httpx

from .errors import LangfuseAuthError, LangfuseError, LangfuseNotFound
from .settings import LangfuseSettings

API_PREFIX: str = "/api/public/"


class LangfuseRest:
    def __init__(self, settings: LangfuseSettings, *, client: httpx.Client | None = None) -> None:
        self._settings: LangfuseSettings = settings
        self._client: httpx.Client = client or httpx.Client(timeout=settings.timeout_s)

    def close(self) -> None:
        self._client.close()

    def request(self, method: str, path: str, *, json: Any = None, params: dict[str, Any] | None = None) -> Any:
        """Call the API and return the parsed JSON (``None`` for an empty body)."""

        if not path.startswith(API_PREFIX):
            raise ValueError(f"the path must start with {API_PREFIX}")
        where: str = f"{method.upper()} {path.split('?', 1)[0]}"
        try:
            response: httpx.Response = self._client.request(
                method.upper(),
                self._settings.base_url + path,
                json=json,
                params=params,
                auth=(self._settings.public_key, self._settings.secret_key),
            )
        except httpx.TransportError as exc:
            raise LangfuseError(f"{where} could not reach Langfuse ({type(exc).__name__})") from exc
        status: int = response.status_code
        if status in (401, 403):
            raise LangfuseAuthError(
                f"{where} was refused (HTTP {status}); check {self._settings.public_key_env} and "
                f"{self._settings.secret_key_env}"
            )
        if status == 404:
            raise LangfuseNotFound(f"{where} found nothing (HTTP 404)")
        if not response.is_success:
            raise LangfuseError(f"{where} failed (HTTP {status})")
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise LangfuseError(f"{where} returned a response that is not JSON") from exc

    # ---- named wrappers

    def list_llm_connections(self) -> list[dict[str, Any]]:
        return list(self.request("GET", "/api/public/llm-connections")["data"])

    def upsert_llm_connection(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create or update an LLM connection. Whether the API accepts a System One adapter is **[verify]**."""

        result: dict[str, Any] = self.request("PUT", "/api/public/llm-connections", json=body)
        return result

    def list_evaluators(self) -> list[dict[str, Any]]:
        return list(self.request("GET", "/api/public/v2/evaluators")["data"])

    def create_evaluator(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create an evaluator, including the ``decision_model`` type that SDK 5.2.0 does not model."""

        result: dict[str, Any] = self.request("POST", "/api/public/v2/evaluators", json=body)
        return result

    def update_evaluator(self, evaluator_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Replace an evaluator's definition (a new version of the same evaluator)."""

        result: dict[str, Any] = self.request("PATCH", f"/api/public/v2/evaluators/{evaluator_id}", json=body)
        return result

    def delete_evaluator(self, evaluator_id: str) -> None:
        self.request("DELETE", f"/api/public/v2/evaluators/{evaluator_id}")

    def create_rule(self, body: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self.request("POST", "/api/public/v2/evaluation-rules", json=body)
        return result

    def delete_rule(self, rule_id: str) -> None:
        self.request("DELETE", f"/api/public/v2/evaluation-rules/{rule_id}")

    # ---- scores and datasets (story 19)

    def post_score(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create or overwrite a score. The ``id`` in the body makes the call idempotent."""

        result: dict[str, Any] = self.request("POST", "/api/public/scores", json=body)
        return result

    def list_scores(self, **filters: Any) -> list[dict[str, Any]]:
        """Read scores (``traceId``, ``name``, ``experimentId`` ...), following the cursor.

        Langfuse 4.90.0 has the read only as ``/api/public/v3/scores`` (the v1 and v2 paths answer 404).
        ``details`` adds the comment and metadata, ``subject`` says what the score is attached to. ``experimentId``
        is the dataset run id.
        """

        found: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {**filters, "limit": 100, "fields": "details,subject"}
            if cursor:
                params["cursor"] = cursor
            answer: dict[str, Any] = self.request("GET", "/api/public/v3/scores", params=params)
            found.extend(answer.get("data") or [])
            cursor = (answer.get("meta") or {}).get("cursor")
            if not cursor:
                return found

    def upsert_dataset(self, name: str, description: str, metadata: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self.request(
            "POST", "/api/public/v2/datasets", json={"name": name, "description": description, "metadata": metadata}
        )
        return result

    def upsert_dataset_item(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create the item, or overwrite the item with the same ``id``."""

        result: dict[str, Any] = self.request("POST", "/api/public/dataset-items", json=body)
        return result

    def create_run_item(self, body: dict[str, Any]) -> dict[str, Any]:
        """Link a trace to a dataset item inside a named dataset run. The answer carries ``datasetRunId``."""

        result: dict[str, Any] = self.request("POST", "/api/public/dataset-run-items", json=body)
        return result
