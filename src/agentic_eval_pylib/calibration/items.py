"""The questions of a calibration run: each decision verdict with the LLM's verdict on the same question.

A calibration run is a judging run of ``run_type: calibration`` whose decision tier never escalates (the bands are
made non-escalating) and whose LLM judges every verdict as an audit (``audit_sample: 1``). So a case result holds, for
each question, the decider's verdict with its probability and ``audit.<judgement>`` with the LLM's. ``collect_items``
pairs them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..contracts import CaseResult, Verdict
from ..contracts.verdict import Scalar
from ..judge.rows import load_rows
from ..metrics.case import AUDIT_PREFIX
from ..store import Store


@dataclass(frozen=True)
class CalibrationItem:
    """One question: where it is, what the decider said and how sure it was, and what the LLM said."""

    judgement: str
    case_id: str
    subject: str | None
    source: str | None
    probability: float
    decision: Scalar
    llm: Scalar | None
    stratum: str = ""  # for sampling the questions to label: the answer type and the topic of the case
    checkpoint: str = ""
    rubric: str = ""
    extras: dict[str, str] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str | None, str | None]:
        return (self.judgement, self.case_id, self.subject, self.source)

    @property
    def disagrees(self) -> bool:
        return self.llm is not None and self.llm != self.decision


def _audit_of(result: CaseResult, judgement: str) -> dict[tuple[str | None, str | None], Verdict]:
    return {
        (v.subject, v.source): v
        for v in result.verdicts
        if v.judgement == f"{AUDIT_PREFIX}{judgement}" and v.status == "ok"
    }


def collect_items(store: Store, judge_run_id: str, judgement: str) -> list[CalibrationItem]:
    """The decision verdicts of ``judgement`` in a calibration run, each with its LLM audit when there is one."""

    manifest = store.read_judge_manifest(judge_run_id)
    items: list[CalibrationItem] = []
    for run_id in manifest.run_ids:
        for row in load_rows(store, judge_run_id, run_id, manifest.dataset.name, manifest.dataset.version):
            audits = _audit_of(row.result, judgement)
            for verdict in row.result.verdicts:
                if verdict.judgement != judgement or verdict.tier != "decision" or verdict.probability is None:
                    continue
                audit: Verdict | None = audits.get((verdict.subject, verdict.source))
                items.append(
                    CalibrationItem(
                        judgement=judgement, case_id=row.case_id, subject=verdict.subject, source=verdict.source,
                        probability=verdict.probability, decision=verdict.value if verdict.value is not None else "",
                        llm=audit.value if audit is not None else None,
                        stratum=f"{row.answer_type}/{row.topic or ''}", checkpoint=verdict.model or "",
                        rubric=verdict.rubric or "",
                    )
                )  # fmt: skip
    return items
