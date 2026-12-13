"""A fake LiteLLM server for tests: ``/v1/models``, ``/v1/systemone``, ``/v1/embeddings``, ``/v1/rerank`` and a minimal
``/v1/chat/completions``.

Embeddings are deterministic (the words of a text are hashed into a vector of ``embedding_dims`` numbers, so texts that
share words are close), and a rerank score is the share of the query's words that a passage has.

A chat request that forces a tool (``tool_choice``, as every structured-output call of the library does) is answered
with a call of that tool whose arguments come from ``tool_arguments`` (a dict, or a function of the request body), as a
stream or as one message, like the real proxy. Without an entry the answer is a plain text ``ok``.

It needs only the standard library. It checks the bearer key, records every request, measures the highest number of
requests in flight (to test concurrency limits), and can fail the next requests with a chosen status. The decider
answers are scripted: by default a boolean question gets probability 0.93 and a choice question picks its first
choice.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2]


class FakeLiteLLM:
    def __init__(
        self, *, key: str = "fake-key", delay_s: float = 0.0, models: tuple[str, ...] = ("fake-model",)
    ) -> None:
        self.key: str = key
        self.delay_s: float = delay_s
        self.models: tuple[str, ...] = models
        self.requests: list[dict[str, Any]] = []  # path, authorized, body (parsed), model
        self.max_in_flight: int = 0
        self.max_in_flight_by_path: dict[str, int] = {}  # the same, for each endpoint
        self._in_flight_by_path: dict[str, int] = {}
        self.noul: dict[str, float] = {}  # question id -> probability of yes
        self.noul_for: dict[tuple[str, str], float] = {}  # (model, question id) -> probability of yes; wins over noul
        self.choice: dict[str, str] = {}  # question id -> the choice to pick
        self.level: dict[str, int] = {}  # question id -> the position the scale answer leans to
        self.top_p: dict[str, float] = {}  # question id -> probability of the picked choice or the leaning level
        self.raw_response: dict[str, Any] | str | None = None  # replace the decider response with this
        self.tool_arguments: dict[str, dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.embedding_dims: int = 64  # the size of a vector that /v1/embeddings returns
        self._failures: list[int] = []
        self._in_flight: int = 0
        self._lock: threading.Lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ---- control

    def fail_next(self, status: int, count: int = 1) -> None:
        with self._lock:
            self._failures.extend([status] * count)

    def start(self, host: str = "127.0.0.1", port: int = 0) -> str:
        fake: FakeLiteLLM = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # silence the default stderr log
                return

            def do_GET(self) -> None:
                fake._handle(self, "GET")

            def do_POST(self) -> None:
                fake._handle(self, "POST")

        server_class: type[ThreadingHTTPServer] = type(
            "_Server", (ThreadingHTTPServer,), {"request_queue_size": 128}
        )  # the default backlog of 5 drops connections when a test sends a burst
        self._server = server_class((host, port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()
        bound_host, bound_port = self._server.server_address[:2]
        return f"http://{bound_host!s}:{bound_port}"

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
            here: int = self._in_flight_by_path.get(handler.path, 0) + 1
            self._in_flight_by_path[handler.path] = here
            self.max_in_flight_by_path[handler.path] = max(self.max_in_flight_by_path.get(handler.path, 0), here)
            failure: int | None = self._failures.pop(0) if self._failures else None
            self.requests.append(
                {
                    "method": method,
                    "path": handler.path,
                    "authorized": authorized,
                    "body": body,
                    "model": body.get("model") if isinstance(body, dict) else None,
                }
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
                self._chat(handler, body)
            elif handler.path == "/v1/embeddings":
                self._send(handler, 200, self._embed(body))
            elif handler.path == "/v1/rerank":
                self._send(handler, 200, self._rerank(body))
            else:
                self._send(handler, 404, {"error": "not found"})
        finally:
            with self._lock:
                self._in_flight -= 1
                self._in_flight_by_path[handler.path] -= 1

    def _chat(self, handler: BaseHTTPRequestHandler, body: Any) -> None:
        request: dict[str, Any] = body if isinstance(body, dict) else {}
        tool: str | None = ((request.get("tool_choice") or {}).get("function") or {}).get("name")
        scripted: Any = self.tool_arguments.get(tool) if tool else None
        if scripted is None:
            self._send(handler, 200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
            return
        arguments: str = json.dumps(scripted(request) if callable(scripted) else scripted)
        usage: dict[str, int] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        model: str = str(request.get("model"))
        if not request.get("stream"):
            call: dict[str, Any] = {
                "id": "call_1",
                "type": "function",
                "function": {"name": tool, "arguments": arguments},
            }
            message: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [call]}
            self._send(
                handler, 200,
                {"id": "chatcmpl-1", "object": "chat.completion", "model": model, "usage": usage,
                 "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}]},
            )  # fmt: skip
            return

        def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
            data: dict[str, Any] = {
                "id": "chatcmpl-1", "object": "chat.completion.chunk", "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra,
            }  # fmt: skip
            return f"data: {json.dumps(data)}\n\n"

        start: dict[str, Any] = {
            "role": "assistant",
            "tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": tool, "arguments": ""}}
            ],
        }
        last: dict[str, Any] = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [],
            "usage": usage,
        }
        chunk_with_usage: str = f"data: {json.dumps(last)}\n\n"
        body_text: str = (
            chunk(start)
            + chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]})
            + chunk({}, "tool_calls")
            + chunk_with_usage
            + "data: [DONE]\n\n"
        )
        data_bytes: bytes = body_text.encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(data_bytes)))
        handler.end_headers()
        handler.wfile.write(data_bytes)

    def _embed(self, body: Any) -> dict[str, Any]:
        """Deterministic embeddings: the words are hashed into a vector, so texts with common words are close."""

        request: dict[str, Any] = body if isinstance(body, dict) else {}
        raw: Any = request.get("input")
        texts: list[str] = [raw] if isinstance(raw, str) else [str(x) for x in (raw or [])]
        data: list[dict[str, Any]] = []
        for index, text in enumerate(texts):
            vector: list[float] = [0.0] * self.embedding_dims
            for word in _words(text):
                vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.embedding_dims] += 1.0
            norm: float = math.sqrt(sum(v * v for v in vector)) or 1.0
            data.append({"object": "embedding", "index": index, "embedding": [v / norm for v in vector]})
        tokens: int = sum(len(_words(t)) for t in texts)
        return {
            "object": "list", "data": data, "model": request.get("model"),
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }  # fmt: skip

    def _rerank(self, body: Any) -> dict[str, Any]:
        """The score of a passage is the share of the query's words that it has; the results come best first."""

        request: dict[str, Any] = body if isinstance(body, dict) else {}
        query: set[str] = set(_words(str(request.get("query") or "")))
        documents: list[Any] = list(request.get("documents") or [])
        scored: list[dict[str, Any]] = [
            {"index": i, "relevance_score": len(query & set(_words(str(d)))) / (len(query) or 1)}
            for i, d in enumerate(documents)
        ]
        scored.sort(key=lambda r: (-r["relevance_score"], r["index"]))
        top: Any = request.get("top_n")
        return {"id": "rerank-1", "meta": {}, "results": scored[: int(top)] if top else scored}

    def _decide(self, body: Any) -> Any:
        if self.raw_response is not None:
            return self.raw_response
        answers: dict[str, Any] = {}
        for qid, question in (body or {}).get("questions", {}).items():
            if question.get("type") == "noul":
                answers[qid] = {
                    "type": "noul",
                    "noul": self.noul_for.get((str(body.get("model")), qid), self.noul.get(qid, 0.93)),
                }
            elif question.get("type") == "score":
                labels: list[str] = list(question["criteria"])
                lean: int = self.level.get(qid, len(labels) - 1)
                rest_share: float = 0.3 / max(len(labels) - 1, 1)
                top: float = self.top_p.get(qid, 0.7)
                rest_share = (1 - top) / max(len(labels) - 1, 1)
                shares: list[float] = [top if i == lean else rest_share for i in range(len(labels))]
                answers[qid] = {
                    "type": "score",
                    "score": round(sum(i * s for i, s in enumerate(shares)), 4),
                    "confidence": 0.7,
                    "legend": {label: label for label in labels},
                    "probabilities": dict(zip(labels, shares, strict=True)),
                }
            else:
                names: list[str] = list(question["criteria"])
                picked: str = self.choice.get(qid, names[0])
                top_choice: float = self.top_p.get(qid, 0.8)
                rest: float = (1 - top_choice) / max(len(names) - 1, 1)
                probabilities: dict[str, float] = {n: (top_choice if n == picked else rest) for n in names}
                if len(names) == 1:
                    probabilities = {picked: 1.0}
                answers[qid] = {
                    "type": "choice",
                    "choice": picked,
                    "probabilities": probabilities,
                    "confidence": probabilities[picked],
                }
        return {
            "model": f"fake-upstream-for-{(body or {}).get('model')}",
            "answers": answers,
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "latency_ms": 5,
        }

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
        data: bytes = (payload if isinstance(payload, str) else json.dumps(payload)).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
