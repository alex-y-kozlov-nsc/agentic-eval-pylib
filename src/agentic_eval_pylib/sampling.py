"""Seeded selection of cases. No third-party imports."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable


def select_sample(case_ids: Iterable[str], n: int, seed: int = 7) -> list[str]:
    """``n`` case ids, the same ones for the same seed: ranked by the hash of seed and id, returned in id order."""

    ranked: list[str] = sorted(set(case_ids), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    return sorted(ranked[: max(n, 0)])
