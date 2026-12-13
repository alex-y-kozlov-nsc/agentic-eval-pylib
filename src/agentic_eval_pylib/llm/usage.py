"""Counting what a model did in a run: calls, tokens, and the upstream model the server reported."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..contracts.manifest import ModelUse


@dataclass
class UsageMeter:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    upstream_model: str | None = None

    def add(self, *, input_tokens: int = 0, output_tokens: int = 0, upstream_model: str | None = None) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if upstream_model:
            self.upstream_model = upstream_model

    def to_model_use(self, model_name: str) -> ModelUse:
        return ModelUse(
            model_name=model_name,
            upstream_model=self.upstream_model,
            calls=self.calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )


def merge_model_use(before: Sequence[ModelUse], now: Sequence[ModelUse]) -> list[ModelUse]:
    merged: dict[str, ModelUse] = {m.model_name: m for m in before}
    for use in now:
        old: ModelUse | None = merged.get(use.model_name)
        if old is None:
            merged[use.model_name] = use
            continue
        merged[use.model_name] = ModelUse(
            model_name=use.model_name,
            upstream_model=use.upstream_model or old.upstream_model,
            calls=old.calls + use.calls,
            input_tokens=old.input_tokens + use.input_tokens,
            output_tokens=old.output_tokens + use.output_tokens,
        )
    return list(merged.values())
