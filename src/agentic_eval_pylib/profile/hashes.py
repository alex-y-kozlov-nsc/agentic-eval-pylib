"""The two hashes of a profile. They decide what may be compared.

* ``collect_hash`` covers what shapes the conversations: the suite, the dataset, the target, how it is collected, and
  the simulated user. Two runs with the same ``collect_hash`` held comparable conversations.
* ``judge_hash`` covers what shapes the verdicts: the suite, the dataset (its facts), the judge implementation, every
  judgement with its models, prompts, bands and calibration ids, the thresholds and the pass policy. Scores of two
  runs are compared only when this hash is equal.

What is left out changes nothing about a verdict: where trajectories are read from and where verdicts are written,
gates, budgets, slices, observability, the gateway address and its concurrency limits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..contracts import content_hash

if TYPE_CHECKING:
    from .models import Profile

HASH_LENGTH: int = 16


def _dump(profile: Profile, *names: str) -> dict[str, Any]:
    data: dict[str, Any] = profile.model_dump(mode="json")
    return {name: data[name] for name in names}


COLLECT_PROMPTS: frozenset[str] = frozenset({"hr.answerer"})  # the prompts that shape the conversations
UNHASHED_PROMPTS: frozenset[str] = frozenset({"hr.facts"})  # data preparation: the dataset's facts record their prompt


def _prompt_part(profile: Profile, names: Any) -> dict[str, Any]:
    """The versions and hashes of the prompts that a hash covers.

    The label and the source do not matter: a run says which text it used, not where it looked.
    """

    spec: Any = profile.prompts
    return {
        "pins": {n: v for n, v in sorted(spec.pins.items()) if names(n)},
        "hashes": {n: h for n, h in sorted(spec.hashes.items()) if names(n)},
    }


def collect_hash(profile: Profile) -> str:
    payload: dict[str, Any] = _dump(profile, "suite", "dataset", "target", "collect", "answerer")
    payload["prompts"] = _prompt_part(profile, lambda n: n in COLLECT_PROMPTS)
    return content_hash(payload)[:HASH_LENGTH]


def judge_hash(profile: Profile) -> str:
    payload: dict[str, Any] = _dump(
        profile, "suite", "dataset", "judgements", "extras", "audit_sample", "thresholds", "pass_policy"
    )
    judging: dict[str, Any] = profile.model_dump(mode="json")["judging"]
    payload["judging"] = {"judge": judging["judge"], "overrides": judging["overrides"]}
    payload["prompts"] = _prompt_part(profile, lambda n: n not in COLLECT_PROMPTS and n not in UNHASHED_PROMPTS)
    return content_hash(payload)[:HASH_LENGTH]
