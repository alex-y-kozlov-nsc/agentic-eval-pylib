"""The measures of a calibration, pure functions of labelled questions: agreement, kappa, the reliability curve and the
expected calibration error, the error and escalation rate of a band, and the choice of the band.

An ``Item`` is one question that has a label: the probability the decider gave (the gating probability: P(true) of a
yes/no question, the probability of the best option of a choice or a scale), what it decided, and the right answer.
People label a sample that over-represents the questions where the decider and the LLM disagree, so every item has a
weight (the number of questions it stands for), and every measure is weighted.

The rule of the band is the one of the cascade: a question escalates when its probability is inside the band, ends
included (``decision.cascade``). A yes/no band must contain 0.5; the band of a choice is ``[0, high]``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

from ..contracts import CalibrationTargets, Measures, ReliabilityBin
from ..contracts.calibration import target_misses
from ..contracts.verdict import Scalar

BINS: int = 10
GRID: int = 100  # band edges are searched at multiples of 1/GRID


@dataclass(frozen=True)
class Item:
    form: str  # noul, choice or scale
    probability: float
    decision: Scalar
    label: Scalar
    weight: float = 1.0

    @property
    def correct(self) -> bool:
        return self.decision == self.label

    @property
    def label_true(self) -> bool:
        return bool(self.label)


@dataclass(frozen=True)
class BandChoice:
    band: tuple[float, float]
    escalation_rate: float
    error_rate: float | None  # among the questions that stay with the decider; None when none stays


def _total(items: Sequence[Item]) -> float:
    return sum(i.weight for i in items)


def _share(part: float, whole: float) -> float | None:
    return part / whole if whole > 0 else None


def agreement(items: Sequence[Item]) -> float | None:
    return _share(sum(i.weight for i in items if i.correct), _total(items))


def kappa(items: Sequence[Item]) -> float | None:
    """Cohen's kappa between the decider's verdicts and the labels, weighted. ``None`` when chance is the only thing."""

    whole: float = _total(items)
    if whole <= 0:
        return None
    rows: dict[Scalar, float] = defaultdict(float)
    columns: dict[Scalar, float] = defaultdict(float)
    agree: float = 0.0
    for item in items:
        rows[item.decision] += item.weight
        columns[item.label] += item.weight
        agree += item.weight if item.correct else 0.0
    observed: float = agree / whole
    expected: float = sum(rows[k] * columns.get(k, 0.0) for k in rows) / whole**2
    return None if expected >= 1.0 else (observed - expected) / (1 - expected)


def reliability(items: Sequence[Item], bins: int = BINS) -> list[ReliabilityBin]:
    """Per bin of probability: what was said, and how often it was right (yes/no: how often the label is true)."""

    groups: list[list[Item]] = [[] for _ in range(bins)]
    for item in items:
        groups[min(int(item.probability * bins), bins - 1)].append(item)
    curve: list[ReliabilityBin] = []
    for index, group in enumerate(groups):
        if not group:
            continue
        weight: float = _total(group)
        observed: float = sum(i.weight for i in group if (i.label_true if i.form == "noul" else i.correct)) / weight
        said: float = sum(i.weight * i.probability for i in group) / weight
        curve.append(
            ReliabilityBin(
                low=index / bins, high=(index + 1) / bins, n=round(weight, 4), mean_probability=round(said, 4),
                observed=round(observed, 4),
            )
        )  # fmt: skip
    return curve


def ece(curve: Sequence[ReliabilityBin]) -> float | None:
    """The expected calibration error: the bins' gaps between what was said and what happened, weighted by size."""

    whole: float = sum(b.n for b in curve)
    return sum(b.n * abs(b.mean_probability - b.observed) for b in curve) / whole if whole > 0 else None


def escalated(item: Item, band: tuple[float, float]) -> bool:
    return band[0] <= item.probability <= band[1]


def evaluate_band(items: Sequence[Item], band: tuple[float, float]) -> BandChoice:
    whole: float = _total(items)
    kept: list[Item] = [i for i in items if not escalated(i, band)]
    kept_weight: float = _total(kept)
    errors: float = sum(i.weight for i in kept if not i.correct)
    return BandChoice(
        band=band, escalation_rate=1 - kept_weight / whole if whole > 0 else 0.0, error_rate=_share(errors, kept_weight)
    )


def select_band(items: Sequence[Item], error_target: float) -> BandChoice:
    """The band with the lowest escalation rate whose kept verdicts err at most ``error_target`` of the time.

    With no band that does the job short of escalating everything, that is what is returned: the record then fails
    the escalation target, which is the honest result for a decider that is not good enough for the question.
    """

    if not items:
        return BandChoice(band=(0.0, 1.0), escalation_rate=1.0, error_rate=None)
    choice: BandChoice = (
        _select_noul(items, error_target) if items[0].form == "noul" else _select_choice(items, error_target)
    )
    return _valid(items, choice)


def _valid(items: Sequence[Item], choice: BandChoice) -> BandChoice:
    """Make a band usable in a profile, where ``low < high``.

    A search can end on a single point (0.5, or 0 for a choice). It is widened by one grid step and measured again.
    """

    low, high = choice.band
    if low < high:
        return choice
    step: float = 1 / GRID
    return evaluate_band(items, (max(0.0, round(low - step, 4)), min(1.0, round(high + step, 4))))


def _edges(values: Sequence[float]) -> list[float]:
    return sorted({round(round(v * GRID) / GRID, 4) for v in values})


def _select_noul(items: Sequence[Item], error_target: float) -> BandChoice:
    below: list[Item] = sorted((i for i in items if i.probability < 0.5), key=lambda i: i.probability)
    above: list[Item] = sorted((i for i in items if i.probability > 0.5), key=lambda i: i.probability)
    below_p: list[float] = [i.probability for i in below]
    above_p: list[float] = [i.probability for i in above]
    # decided False below ``low`` (an error is a true label), decided True above ``high`` (an error is a false label)
    below_w: list[float] = [0.0, *accumulate(i.weight for i in below)]
    below_e: list[float] = _prefix(below, True)
    above_w: list[float] = [0.0, *accumulate(i.weight for i in reversed(above))]
    above_e: list[float] = _prefix(list(reversed(above)), False)
    whole: float = _total(items)
    lows: list[float] = _edges([0.0, 0.5, *below_p])
    highs: list[float] = _edges([1.0, 0.5, *above_p])
    best: BandChoice | None = None
    for low in lows:
        n_low: int = bisect_left(below_p, low)  # the items with a probability below ``low``
        for high in highs:
            n_high: int = len(above_p) - bisect_right(above_p, high)  # the items with a probability above ``high``
            kept: float = below_w[n_low] + above_w[n_high]
            errors: float = below_e[n_low] + above_e[n_high]
            if kept > 0 and errors / kept > error_target:
                continue
            candidate: BandChoice = BandChoice(
                band=(low, high), escalation_rate=1 - kept / whole, error_rate=_share(errors, kept)
            )
            if best is None or _better(candidate, best):
                best = candidate
    return best or BandChoice(band=(0.0, 1.0), escalation_rate=1.0, error_rate=None)


def _prefix(sorted_items: Sequence[Item], error_when_label_true: bool) -> list[float]:
    """Cumulative weight of the errors over a sorted run of items: label true is an error below 0.5, false above."""

    return [0.0, *accumulate(i.weight if i.label_true == error_when_label_true else 0.0 for i in sorted_items)]


def _select_choice(items: Sequence[Item], error_target: float) -> BandChoice:
    ordered: list[Item] = sorted(items, key=lambda i: i.probability, reverse=True)
    whole: float = _total(items)
    best: BandChoice | None = None
    for high in _edges([0.0, 1.0, *(i.probability for i in items)]):
        kept: list[Item] = [i for i in ordered if i.probability > high]
        weight: float = _total(kept)
        errors: float = sum(i.weight for i in kept if not i.correct)
        if weight > 0 and errors / weight > error_target:
            continue
        candidate: BandChoice = BandChoice(
            band=(0.0, high), escalation_rate=1 - weight / whole, error_rate=_share(errors, weight)
        )
        if best is None or _better(candidate, best):
            best = candidate
    return best or BandChoice(band=(0.0, 1.0), escalation_rate=1.0, error_rate=None)


def _better(a: BandChoice, b: BandChoice) -> bool:
    """Less escalation wins; then the lower error rate; then the narrower band (more of the probabilities decided)."""

    key_a = (round(a.escalation_rate, 9), a.error_rate or 0.0, a.band[1] - a.band[0])
    key_b = (round(b.escalation_rate, 9), b.error_rate or 0.0, b.band[1] - b.band[0])
    return key_a < key_b


def measure(items: Sequence[Item], band: tuple[float, float]) -> Measures:
    chosen: BandChoice = evaluate_band(items, band)
    curve: list[ReliabilityBin] = reliability(items)
    return Measures(
        labels=len(items), weighted_items=round(_total(items), 4), agreement=_round(agreement(items)),
        kappa=_round(kappa(items)), ece=_round(ece(curve)), error_rate=_round(chosen.error_rate),
        escalation_rate=_round(chosen.escalation_rate), curve=curve,
    )  # fmt: skip


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def misses(measures: Measures, targets: CalibrationTargets) -> list[str]:
    """The targets that the measures do not meet (``contracts.calibration.target_misses``)."""

    return target_misses(measures, targets)
