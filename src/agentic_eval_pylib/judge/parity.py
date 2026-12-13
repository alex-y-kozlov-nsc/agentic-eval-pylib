"""Agreement between two judgings of the same cases: parity of the new judges with the old, and judge noise.

Two runs of the same LLM judge on the same case rarely agree on everything, so a parity check compares three things:
the new judges against the old, the new against the new (their own noise), and the old against the old. The new judges
are "within judge noise" when they agree with the old about as well as the old agree with themselves. Pure functions
over verdicts; no model.

How each judgement is compared (``Agreement``: ``n`` compared items, ``same`` equal, ``near`` within 1,
``mean_abs_diff``):

- ``fact_support`` and ``fact_coverage``: per (fact, chunk) and per fact, the yes/no value.
- ``faithfulness``: per case, the share of supported claims (the runs may extract different claims, so none are paired).
- ``contradiction`` and ``contact_routing``: per case, the yes/no value. ``correctness``: per case, the level.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..contracts import Verdict
from ..metrics import CaseRow

PAIRED: tuple[str, ...] = ("fact_support", "fact_coverage")
PER_CASE: tuple[str, ...] = ("contradiction", "correctness", "contact_routing")


@dataclass(frozen=True)
class Agreement:
    n: int
    same: int
    near: int  # within 1 (for yes/no values the same as ``same``)
    mean_abs_diff: float | None

    @property
    def share_same(self) -> float | None:
        return self.same / self.n if self.n else None

    @property
    def share_near(self) -> float | None:
        return self.near / self.n if self.n else None


def _number(verdict: Verdict) -> float | None:
    value = verdict.value
    if verdict.status != "ok" or value is None or isinstance(value, str):
        return None
    return float(value)


def _summary(pairs: Sequence[tuple[float, float]], near: float = 0.0) -> Agreement:
    diffs: list[float] = [abs(a - b) for a, b in pairs]
    return Agreement(
        n=len(pairs),
        same=sum(1 for d in diffs if d < 1e-9),
        near=sum(1 for d in diffs if d <= near + 1e-9),
        mean_abs_diff=sum(diffs) / len(diffs) if diffs else None,
    )


def agreement(first: Mapping[str, Sequence[Verdict]], second: Mapping[str, Sequence[Verdict]]) -> dict[str, Agreement]:
    """The agreement per judgement over the cases that both judgings have. Keys are case ids."""

    common: list[str] = sorted(set(first) & set(second))
    pairs: dict[str, list[tuple[float, float]]] = {}
    for case_id in common:
        for judgement in PAIRED:
            left = {(v.subject, v.source): _number(v) for v in first[case_id] if v.judgement == judgement}
            right = {(v.subject, v.source): _number(v) for v in second[case_id] if v.judgement == judgement}
            pairs.setdefault(judgement, []).extend(
                (a, b) for key, a in left.items() if a is not None and (b := right.get(key)) is not None
            )
        for judgement in PER_CASE:
            a_values = [x for v in first[case_id] if v.judgement == judgement and (x := _number(v)) is not None]
            b_values = [x for v in second[case_id] if v.judgement == judgement and (x := _number(v)) is not None]
            if a_values and b_values:
                pairs.setdefault(judgement, []).append((a_values[0], b_values[0]))
        shares: list[float | None] = []
        for verdicts in (first[case_id], second[case_id]):
            claims = [v for v in verdicts if v.judgement == "faithfulness" and v.status == "ok"]
            shares.append(sum(1 for v in claims if v.value is True) / len(claims) if claims else None)
        if shares[0] is not None and shares[1] is not None:
            pairs.setdefault("faithfulness", []).append((shares[0], shares[1]))
    return {
        judgement: _summary(items, 1.0 if judgement == "correctness" else 0.0)
        for judgement, items in pairs.items()
        if items
    }


def pass_agreement(first: Sequence[CaseRow], second: Sequence[CaseRow]) -> Agreement:
    """The agreement on the verdict of the pass policy, over the cases judged in both."""

    left = {r.case_id: r.passed for r in first}
    right = {r.case_id: r.passed for r in second}
    return _summary(
        [
            (float(a), float(b))
            for i in sorted(set(left) & set(right))
            if (a := left[i]) is not None and (b := right[i]) is not None
        ]
    )


def within_noise(cross: Agreement | None, noise: Sequence[Agreement | None], tolerance: float = 0.1) -> bool | None:
    """Whether the cross agreement is at least the lower self-agreement, less ``tolerance``. ``None`` if unknown."""

    shares: list[float] = [a.share_same for a in noise if a is not None and a.share_same is not None]
    if cross is None or cross.share_same is None or not shares:
        return None
    return cross.share_same >= min(shares) - tolerance
