"""A fake ``FactModel`` for tests and offline notebooks. No network, no randomness.

By default it splits the golden answer into sentences and calls each a fact. A golden answer that contains
``[contact]`` or ``[mixed]`` becomes that answer type with the department ``SYNTHETIC Department``. ``outputs``
scripts the answers instead: each item is a dict (returned) or an exception (raised), consumed one per call, in order.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any


class ScriptedFactModel:
    model_name: str = "fake-fact-model"

    def __init__(
        self, outputs: Sequence[Mapping[str, Any] | BaseException] | None = None, *, delay_s: float = 0.0
    ) -> None:
        self._outputs: list[Mapping[str, Any] | BaseException] = list(outputs or [])
        self._delay_s: float = delay_s
        self.calls: list[tuple[str, str]] = []  # (system, user) of every call
        self.in_flight: int = 0
        self.max_in_flight: int = 0

    async def extract(self, system: str, user: str) -> Mapping[str, Any]:
        self.calls.append((system, user))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            if self._outputs:
                item = self._outputs.pop(0)
                if isinstance(item, BaseException):
                    raise item
                return item
            return self._by_rule(user)
        finally:
            self.in_flight -= 1

    @staticmethod
    def _by_rule(user: str) -> dict[str, Any]:
        golden: str = user.split("Golden answer:\n", 1)[-1]
        sentences: list[str] = [s.strip() for s in golden.replace("[contact]", "").replace("[mixed]", "").split(".")]
        facts: list[str] = [s for s in sentences if s]
        if "[contact]" in golden:
            return {"facts": facts, "answer_type": "contact", "expected_department": "SYNTHETIC Department"}
        if "[mixed]" in golden:
            return {"facts": facts, "answer_type": "mixed", "expected_department": "SYNTHETIC Department"}
        return {"facts": facts, "answer_type": "documented", "expected_department": None}
