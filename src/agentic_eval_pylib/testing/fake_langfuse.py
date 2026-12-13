"""A fake Langfuse for tests: a stub of the REST API plus an in-memory span exporter. The stub is standard library only.

The stub serves what the facade calls: ``/api/public/health``, ``/projects`` (the SDK's ``auth_check``), text prompts
(``/v2/prompts``), scores (written with ``POST /scores``, upserted by id, read with ``GET /v3/scores``), datasets,
dataset items and dataset run items (upserted like the real ones), v2 observations, and in-memory lists for
``/llm-connections`` and ``/evaluators``. It checks the Basic key, records every request, and can hold
observations back for a number of reads, to test waiting for ingestion. ``FakeLangfuse.client()`` builds a real
SDK client pointed at the stub, with its spans kept in memory, and needs the ``langfuse`` extra.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit


class FakeLangfuse:
    def __init__(self, *, public_key: str | None = None, secret_key: str = "sk-lf-fake") -> None:
        # The SDK keeps one client per public key in a process, so every fake gets its own key unless told otherwise.
        self.public_key: str = public_key or f"pk-lf-fake-{uuid.uuid4().hex[:10]}"
        self.secret_key: str = secret_key
        self.url: str = ""
        self.requests: list[dict[str, Any]] = []  # method, path, query, authorized, body
        self.prompts: dict[str, list[dict[str, Any]]] = {}
        self.scores: list[dict[str, Any]] = []
        self.datasets: dict[str, dict[str, Any]] = {}
        self.dataset_items: dict[str, dict[str, Any]] = {}
        self.run_items: list[dict[str, Any]] = []
        self.observations: list[dict[str, Any]] = []
        self.connections: list[dict[str, Any]] = []
        self.evaluators: list[dict[str, Any]] = []
        self.hide_observations_for_reads: int = 0  # the first N observation reads return nothing
        self.page_size_cap: int | None = None  # force smaller pages than the client asks for
        self._failures: list[int] = []
        self._observation_reads: int = 0
        self._lock: threading.Lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._exporters: list[Any] = []

    # ---- control

    def fail_next(self, status: int, count: int = 1) -> None:
        with self._lock:
            self._failures.extend([status] * count)

    def add_observation(self, trace_id: str, *, name: str = "span", **fields: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": f"obs{len(self.observations) + 1:04d}",
            "traceId": trace_id,
            "name": name,
            "type": "SPAN",
            "startTime": "2026-11-30T12:00:00.000Z",
            "projectId": "fake-project",
            **fields,
        }
        self.observations.append(row)
        return row

    def start(self) -> str:
        fake: FakeLangfuse = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                fake._handle(self, "GET")

            def do_POST(self) -> None:
                fake._handle(self, "POST")

            def do_PUT(self) -> None:
                fake._handle(self, "PUT")

            def do_PATCH(self) -> None:
                fake._handle(self, "PATCH")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        self.url = f"http://{host!s}:{port}"
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def client(self, **kwargs: Any) -> Any:
        """A real SDK client for this stub. Its spans go to ``self.spans`` (in memory), not over the network."""

        from langfuse import Langfuse
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        exporter: InMemorySpanExporter = InMemorySpanExporter()
        self._exporters.append(exporter)
        options: dict[str, Any] = {
            "public_key": self.public_key,
            "secret_key": self.secret_key,
            "host": self.url,
            "tracer_provider": TracerProvider(),
            "span_exporter": exporter,
            "flush_at": 1,
        }
        options.update(kwargs)
        return Langfuse(**options)

    @property
    def spans(self) -> list[Any]:
        return [span for exporter in self._exporters for span in exporter.get_finished_spans()]

    # ---- handling

    def _handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        parts = urlsplit(handler.path)
        query: dict[str, list[str]] = parse_qs(parts.query)
        length: int = int(handler.headers.get("Content-Length") or 0)
        raw: bytes = handler.rfile.read(length) if length else b""
        try:
            body: Any = json.loads(raw) if raw else None
        except ValueError:
            body = None
        authorized: bool = self._authorized(handler.headers.get("Authorization"))
        with self._lock:
            failure: int | None = self._failures.pop(0) if self._failures else None
            self.requests.append(
                {"method": method, "path": parts.path, "query": query, "authorized": authorized, "body": body}
            )
        if failure is not None:
            self._send(handler, failure, {"message": f"scripted failure {failure}"})
        elif parts.path == "/api/public/health":
            self._send(handler, 200, {"status": "OK", "version": "fake"})
        elif not authorized:
            self._send(handler, 401, {"message": "Invalid credentials"})
        else:
            status, payload = self._route(method, parts.path, query, body)
            self._send(handler, status, payload)

    def _authorized(self, header: str | None) -> bool:
        expected: str = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
        return header == f"Basic {expected}"

    def _route(self, method: str, path: str, query: dict[str, list[str]], body: Any) -> tuple[int, Any]:
        if path == "/api/public/projects":
            project: dict[str, Any] = {
                "id": "fake-project",
                "name": "fake",
                "metadata": {},
                "organization": {"id": "fake-org", "name": "fake"},
            }
            return 200, {"data": [project]}
        if path == "/api/public/v2/prompts" and method == "POST":
            return self._create_prompt(body)
        match = re.fullmatch(r"/api/public/v2/prompts/([^/]+)", path)
        if match and method == "GET":
            return self._get_prompt(match.group(1), query)
        match = re.fullmatch(r"/api/public/v2/prompts/([^/]+)/versions/(\d+)", path)
        if match and method == "PATCH":
            return self._label_prompt(match.group(1), int(match.group(2)), body)
        if path == "/api/public/scores" and method == "POST":
            return self._post_scores(body)
        if path == "/api/public/v3/scores" and method == "GET":
            return self._read_scores(query)
        if path == "/api/public/v2/datasets" and method == "POST":
            self.datasets[body["name"]] = {"id": f"ds-{len(self.datasets) + 1}", **body}
            return 200, self.datasets[body["name"]]
        if path == "/api/public/dataset-items" and method == "POST":
            if body["datasetName"] not in self.datasets:
                return 404, {"message": "Dataset not found"}
            self.dataset_items[body["id"]] = dict(body)
            return 200, dict(body)
        if path == "/api/public/dataset-run-items" and method == "POST":
            return self._post_run_item(body)
        match = re.fullmatch(r"/api/public/v2/evaluators/([^/]+)", path)
        if match and method in ("PATCH", "DELETE"):
            known = [e for e in self.evaluators if e.get("id") == match.group(1)]
            if not known:
                return 404, {"message": "not found"}
            if method == "DELETE":
                self.evaluators.remove(known[0])
                return 200, {"id": match.group(1)}
            known[0].update(body or {})
            known[0]["version"] = int(known[0].get("version") or 1) + 1
            return 200, known[0]
        if path == "/api/public/v2/observations" and method == "GET":
            return self._read_observations(query)
        stores: dict[str, list[dict[str, Any]]] = {
            "/api/public/llm-connections": self.connections,
            "/api/public/v2/evaluators": self.evaluators,
        }
        for route, store in stores.items():
            if path == route and method == "GET":
                meta: dict[str, int] = {"page": 1, "limit": 50, "totalItems": len(store), "totalPages": 1}
                return 200, {"data": list(store), "meta": meta}
            if path == route and method in ("POST", "PUT"):
                created = {"id": f"obj-{len(store) + 1}", "version": 1, **(body or {})}
                store.append(created)
                return 200, dict(created)
        return 404, {"message": "not found"}

    def _post_scores(self, body: Any) -> tuple[int, Any]:
        items: list[Any] = body if isinstance(body, list) else [body]
        for item in items:
            known: list[int] = [i for i, s in enumerate(self.scores) if item.get("id") and s.get("id") == item["id"]]
            if known:
                self.scores[known[0]] = item
            else:
                self.scores.append(item)
        return 200, {"id": (items[0] or {}).get("id", "score")}

    def _read_scores(self, query: dict[str, list[str]]) -> tuple[int, Any]:
        rows: list[dict[str, Any]] = list(self.scores)
        for param, key in (("traceId", "traceId"), ("experimentId", "datasetRunId"), ("name", "name")):
            if param in query:
                wanted: list[str] = query[param][0].split(",")
                rows = [r for r in rows if r.get(key) in wanted]
        limit: int = int(query.get("limit", ["50"])[0])
        start: int = int(query["cursor"][0]) if "cursor" in query else 0
        page: list[dict[str, Any]] = []
        for row in rows[start : start + limit]:
            subject: dict[str, Any] = row.get("subject") or (  # a test can post what a rule's score looks like
                {"kind": "trace", "id": row["traceId"]}
                if row.get("traceId")
                else {"kind": "experiment", "id": row.get("datasetRunId")}
            )
            page.append(
                {
                    "id": row.get("id"),
                    "name": row["name"],
                    "value": row["value"],
                    "dataType": row.get("dataType"),
                    "comment": row.get("comment"),
                    "metadata": row.get("metadata"),
                    "subject": subject,
                }
            )
        more: bool = start + limit < len(rows)
        return 200, {"data": page, "meta": {"limit": limit, "cursor": str(start + limit) if more else None}}

    def _post_run_item(self, body: Any) -> tuple[int, Any]:
        if body["datasetItemId"] not in self.dataset_items:
            return 404, {"message": "Dataset item not found"}
        run_id: str = f"run-{abs(hash(body['runName'])) % 10**8}"
        created: dict[str, Any] = {
            "id": f"ri-{len(self.run_items) + 1}",
            "datasetRunId": run_id,
            "datasetRunName": body["runName"],
            "datasetItemId": body["datasetItemId"],
            "traceId": body.get("traceId"),
        }
        self.run_items = [
            r
            for r in self.run_items
            if (r["datasetRunName"], r["datasetItemId"]) != (body["runName"], body["datasetItemId"])
        ]
        self.run_items.append(created)
        return 200, created

    def _create_prompt(self, body: Any) -> tuple[int, Any]:
        versions: list[dict[str, Any]] = self.prompts.setdefault(body["name"], [])
        labels: list[str] = list(body.get("labels") or [])
        for other in versions:
            other["labels"] = [label for label in other["labels"] if label not in labels]
        created: dict[str, Any] = {
            "type": body.get("type") or "text",
            "name": body["name"],
            "version": len(versions) + 1,
            "prompt": body["prompt"],
            "config": body.get("config") or {},
            "labels": labels,
            "tags": body.get("tags") or [],
            "commitMessage": body.get("commitMessage"),
            "resolutionGraph": None,
        }
        versions.append(created)
        return 200, created

    def _get_prompt(self, name: str, query: dict[str, list[str]]) -> tuple[int, Any]:
        versions: list[dict[str, Any]] = self.prompts.get(name, [])
        if "version" in query:
            found = [v for v in versions if v["version"] == int(query["version"][0])]
        else:
            label: str = query.get("label", ["production"])[0]
            found = [versions[-1]] if label == "latest" and versions else [v for v in versions if label in v["labels"]]
        if not found:
            return 404, {"message": "Prompt not found", "error": "LangfuseNotFoundError"}
        return 200, found[0]

    def _label_prompt(self, name: str, version: int, body: Any) -> tuple[int, Any]:
        versions: list[dict[str, Any]] = self.prompts.get(name, [])
        target = [v for v in versions if v["version"] == version]
        if not target:
            return 404, {"message": "Prompt not found"}
        new_labels: list[str] = list(body.get("newLabels") or [])
        for other in versions:
            other["labels"] = [label for label in other["labels"] if label not in new_labels]
        target[0]["labels"] = sorted(set(target[0]["labels"]) | set(new_labels))
        return 200, target[0]

    def _read_observations(self, query: dict[str, list[str]]) -> tuple[int, Any]:
        with self._lock:
            self._observation_reads += 1
            hidden: bool = self._observation_reads <= self.hide_observations_for_reads
        rows: list[dict[str, Any]] = [] if hidden else list(self.observations)
        if "traceId" in query:
            rows = [r for r in rows if r.get("traceId") == query["traceId"][0]]
        if "sessionId" in query:
            rows = [r for r in rows if r.get("sessionId") == query["sessionId"][0]]
        limit: int = int(query.get("limit", ["50"])[0])
        if self.page_size_cap is not None:
            limit = min(limit, self.page_size_cap)
        start: int = int(query["cursor"][0]) if "cursor" in query else 0
        page: list[dict[str, Any]] = rows[start : start + limit]
        more: bool = start + limit < len(rows)
        return 200, {"data": page, "meta": {"cursor": str(start + limit) if more else None}}

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
        data: bytes = json.dumps(payload).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
