"""Checks that the schema cannot express: combinations of settings that cannot work together.

``check_profile`` returns issues instead of raising, so ``profile validate`` can list all of them at once. An issue
names a field path and says what is wrong. It never repeats a value.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Profile

RunType = str  # "smoke", "full", "rejudge", "calibration", "monitor", "scheduled", "gate"


@dataclass(frozen=True)
class Issue:
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


def check_profile(profile: Profile, *, run_type: RunType = "full") -> list[Issue]:
    issues: list[Issue] = []

    judging = profile.judging
    uses_langfuse_judge: bool = judging.judge in ("langfuse", "both")
    if uses_langfuse_judge and "langfuse" not in judging.sinks:
        issues.append(
            Issue("judging.sinks", "a Langfuse judge writes its scores in Langfuse, so sinks must include langfuse")
        )
    if (uses_langfuse_judge or judging.source == "langfuse" or "langfuse" in judging.sinks) and not (
        profile.observability.langfuse.enabled
    ):
        issues.append(
            Issue("observability.langfuse.enabled", "judging uses Langfuse as judge, source or sink: enable it")
        )
    if profile.collect.trajectory_source == "langfuse" and not profile.observability.langfuse.enabled:
        issues.append(Issue("collect.trajectory_source", "reading trajectories from Langfuse needs Langfuse enabled"))

    known: set[str] = set(profile.judgements) | set(profile.extras)
    for name, override in judging.overrides.items():
        if name not in known:
            issues.append(Issue(f"judging.overrides.{name}", "no judgement or extra of this name in the profile"))
        if override.judge in ("langfuse", "both") and override.evaluator is None:
            issues.append(Issue(f"judging.overrides.{name}.evaluator", "a Langfuse judge needs the evaluator to run"))

    if run_type != "calibration":
        for name, judgement in profile.judgements.items():
            if judgement.decision is not None and not judgement.decision.calibration.strip():
                issues.append(
                    Issue(
                        f"judgements.{name}.decision.calibration",
                        "a decision step needs the id of its calibration record (preflight refuses it otherwise)",
                    )
                )

    for step_name, step in (("options", profile.answerer.options), ("values", profile.answerer.values)):
        if step.tier == "decision" and step.band is None and step_name == "options":
            issues.append(Issue("answerer.options.band", "a decision step for option choices needs a band"))

    for index, gate in enumerate(profile.gates):
        if gate.use != "point" and gate.max_drop is not None:
            issues.append(Issue(f"gates.{index}.use", "a drop between runs is compared on the point value"))
        if gate.min is not None and gate.use == "ci_upper_95":
            issues.append(Issue(f"gates.{index}.use", "a minimum is held with the point or the lower bound"))
        if gate.max is not None and gate.use == "ci_lower_95":
            issues.append(Issue(f"gates.{index}.use", "a maximum is held with the point or the upper bound"))

    unknown_extras: list[str] = [e for e in profile.extras if not e.strip()]
    if unknown_extras:
        issues.append(Issue("extras", "an extra judgement needs a name"))
    return issues
