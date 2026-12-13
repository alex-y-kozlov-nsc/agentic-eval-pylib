"""The drift audit: decision verdicts that the LLM also judged, and how often the two agree.

``audit_sample`` of the decision verdicts (chosen by a hash of the case and the judgement, so the sample is the same
in every run) are judged by the LLM as well, as ``audit.<judgement>``. The agreement is tracked per run; a judgement
whose agreement is below ``calibration.drift_min_agreement`` is listed in ``demote``, to be run on the LLM tier until
it is calibrated again.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ..contracts import AuditPair, AuditSummary
from .case import AUDIT_PREFIX, CaseRow

MIN_PAIRS: int = 10  # fewer audited pairs than this say nothing about drift


def audit_pairs(rows: Sequence[CaseRow]) -> list[AuditPair]:
    pairs: list[AuditPair] = []
    for row in rows:
        audits = {
            (v.judgement, v.subject, v.source): v
            for v in row.result.verdicts
            if v.judgement.startswith(AUDIT_PREFIX) and v.status == "ok" and v.value is not None
        }
        for v in row.result.verdicts:
            if v.tier != "decision" or v.value is None:
                continue
            audit = audits.get((f"{AUDIT_PREFIX}{v.judgement}", v.subject, v.source))
            if audit is not None and audit.value is not None:
                pairs.append(
                    AuditPair(
                        judgement=v.judgement, case_id=row.case_id, subject=v.subject, decided=v.value,
                        audited=audit.value,
                    )
                )  # fmt: skip
    return pairs


def audit_summary(rows: Sequence[CaseRow], min_agreement: float) -> AuditSummary | None:
    """``None`` when the run audited nothing."""

    pairs: list[AuditPair] = audit_pairs(rows)
    if not pairs:
        return None
    agree: dict[str, int] = defaultdict(int)
    count: dict[str, int] = defaultdict(int)
    for pair in pairs:
        count[pair.judgement] += 1
        agree[pair.judgement] += 1 if pair.decided == pair.audited else 0
    by: dict[str, float | None] = {j: round(agree[j] / count[j], 4) for j in count}
    return AuditSummary(
        pairs=len(pairs), agreement=round(sum(agree.values()) / len(pairs), 4), by_judgement=by,
        pairs_by_judgement=dict(count),
        demote=sorted(
            j for j, share in by.items() if count[j] >= MIN_PAIRS and share is not None and share < min_agreement
        ),
    )  # fmt: skip
