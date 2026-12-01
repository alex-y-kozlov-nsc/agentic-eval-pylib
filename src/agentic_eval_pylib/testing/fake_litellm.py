"""A fake LiteLLM server for tests: ``/v1/models``, ``/v1/systemone`` and a minimal ``/v1/chat/completions``.

It needs only the standard library. It checks the bearer key, records every request, measures the highest number of
requests in flight (to test concurrency limits), and can fail the next requests with a chosen status. The decider
answers are scripted: by default a boolean question gets probability 0.93 and a choice question picks its first
choice.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeLiteLLM:
    def __init__(
        self, *, key: str = "fake-key", delay_s: float = 0.0, models: tuple[str, ...] = ("fake-model",)
    ) -> None:
        self.key: str = key
        self.delay_s: float = delay_s
        self.models: tuple[str, ...] = models
        self.requests: list[dict[str, Any]] = []  # path, authorized, body (parsed), model
        self.max_in_flight: int = 0
        self.noul: dict[str, float] = {}  # question id -> probability of yes
        self.choice: dict[str, str] = {}  # question id -> the choice to pick
        self.level: dict[str, int] = {}  # question id -> the position the scale answer leans to
        self.raw_response: dict[str, Any] | str | None = None  # replace the decider response with this
        self._failures: list[int] = []
        self._in_flight: int = 0
        self._lock: threading.Lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ---- control

    def fail_next(self, status: int, count: int = 1) -> None:
        with self._lock:
            self._failures.extend([status] * count)

    def start(self) -> str:
        fake: FakeLiteLLM = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # silence the default stderr log
                return

            def do_GET(self) -> None:
                fake._handle(self, "GET")

            def do_POST(self) -> None:
                fake._handle(self, "POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---- handling

    def _handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        length: int = int(handler.headers.get("Content-Length") or 0)
        raw: bytes = handler.rfile.read(length) if length else b""
        try:
            body: Any = json.loads(raw) if raw else None
        except ValueError:
            body = None
        authorized: bool = handler.headers.get("Authorization") == f"Bearer {self.key}"
        with self._lock:
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            failure: int | None = self._failures.pop(0) if self._failures else None
            self.requests.append(
                {"method": method, "path": handler.path, "authorized": authorized, "body": body,
                 "model": body.get("model") if isinstance(body, dict) else None}
            )
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            if not authorized:
                self._send(handler, 401, {"error": "invalid key"})
            elif failure is not None:
                self._send(handler, failure, {"error": f"scripted failure {failure}"})
            elif handler.path == "/v1/models":
                self._send(handler, 200, {"data": [{"id": m} for m in self.models]})
            elif handler.path == "/v1/systemone" or handler.path == "/systemone":
                self._send(handler, 200, self._decide(body))
            elif handler.path == "/v1/chat/completions":
                self._send(handler, 200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
            else:
                self._send(handler, 404, {"error": "not found"})
        finally:
            with self._lock:
                self._in_flight -= 1

    def _decide(self, body: Any) -> Any:
        if self.raw_response is not None:
            return self.raw_response
        answers: dict[str, Any] = {}
        for qid, question in (body or {}).get("questions", {}).items():
            if question.get("type") == "noul":
                answers[qid] = {"type": "noul", "noul": self.noul.get(qid, 0.93)}
            elif question.get("type") == "score":
                labels: list[str] = list(question["criteria"])
                lean: int = self.level.get(qid, len(labels) - 1)
                rest_share: float = 0.3 / max(len(labels) - 1, 1)
                shares: list[float] = [0.7 if i == lean else rest_share for i in range(len(labels))]
                answers[qid] = {
                    "type": "score", "score": round(sum(i * s for i, s in enumerate(shares)), 4),
                    "confidence": 0.7, "legend": {label: label for label in labels},
                    "probabilities": dict(zip(labels, shares, strict=True)),
                }
            else:
                names: list[str] = list(question["criteria"])
                picked: str = self.choice.get(qid, names[0])
                rest: float = 0.2 / max(len(names) - 1, 1)
                probabilities: dict[str, float] = {n: (0.8 if n == picked else rest) for n in names}
                if len(names) == 1:
                    probabilities = {picked: 1.0}
                answers[qid] = {
                    "type": "choice", "choice": picked, "probabilities": probabilities,
                    "confidence": probabilities[picked],
                }
        return {
            "model": f"fake-upstream-for-{(body or {}).get('model')}", "answers": answers,
            "usage": {"input_tokens": 10, "output_tokens": 2}, "latency_ms": 5,
        }

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
        data: bytes = (payload if isinstance(payload, str) else json.dumps(payload)).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
