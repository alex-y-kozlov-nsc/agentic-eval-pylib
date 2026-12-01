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


def collect_hash(profile: Profile) -> str:
    payload: dict[str, Any] = _dump(profile, "suite", "dataset", "target", "collect", "answerer")
    return content_hash(payload)[:HASH_LENGTH]


def judge_hash(profile: Profile) -> str:
    payload: dict[str, Any] = _dump(
        profile, "suite", "dataset", "judgements", "extras", "audit_sample", "thresholds", "pass_policy"
    )
    judging: dict[str, Any] = profile.model_dump(mode="json")["judging"]
    payload["judging"] = {"judge": judging["judge"], "overrides": judging["overrides"]}
    return content_hash(payload)[:HASH_LENGTH]
