"""A fake ``JudgeModel`` for tests: answers by schema, records every call. No network.

Give one handler per schema name (``"SupportOut"``, ``"ClaimsOut"``, ``"ClaimSupportOut"``, ``"CoverageOut"``,
``"ContradictionOut"``, ``"CorrectnessOut"``, ``"ContactOut"``). A handler is a dict (returned every time), a callable
of the user message that returns a dict or raises, or a list consumed one item per call (each a dict or an exception).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel

Handler = Mapping[str, Any] | Callable[[str], Mapping[str, Any]] | list[Mapping[str, Any] | BaseException]


class ScriptedJudgeModel:
    model_name: str = "fake-judge"

    def __init__(self, delay_s: float = 0.0, **handlers: Handler) -> None:
        self._handlers: dict[str, Handler] = dict(handlers)
        self._delay_s: float = delay_s
        self.calls: list[tuple[str, str, str]] = []  # (schema name, system, user)

    def count(self, schema_name: str) -> int:
        return sum(1 for name, _, _ in self.calls if name == schema_name)

    async def generate(self, system: str, user: str, schema: type[BaseModel]) -> Mapping[str, Any]:
        name: str = getattr(schema, "schema_key", schema.__name__)
        self.calls.append((name, system, user))
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        handler: Handler | None = self._handlers.get(name)
        if handler is None:
            raise AssertionError(f"no handler for {name}")
        if isinstance(handler, list):
            item = handler.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if callable(handler):
            return handler(user)
        return handler
