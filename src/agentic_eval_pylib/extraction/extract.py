"""Fact extraction for a dataset version: only what is new or changed is extracted.

``plan_extraction`` decides, case by case, between keeping what the version already has, copying the facts of an
unchanged case from the parent version, carrying an exclusion over, and extracting. ``extract_version`` runs the plan
and writes ``facts.jsonl``. A reviewed entry is never regenerated. A failure of one case does not stop the others: the
case is listed in ``failed`` and the next run picks it up.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..contracts import Case, DatasetVersion, PromptRef, ReferenceFacts
from ..dataset import exclude_cases
from ..store import NotFound, Store
from .guards import Extraction, ExtractionInvalid, validate_extraction
from .model import FactModel


class ExtractionFailed(RuntimeError):
    """The model produced no valid extraction for a case. ``reason`` names the broken rule, not the content."""

    def __init__(self, case_id: str, reason: str) -> None:
        self.case_id: str = case_id
        self.reason: str = reason
        super().__init__(f"case {case_id}: no valid extraction ({reason})")


class FactExtractor:
    def __init__(self, model: FactModel, prompt_text: str, prompt_ref: PromptRef, *, attempts: int = 2) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._model: FactModel = model
        self._prompt_text: str = prompt_text
        self._prompt_ref: PromptRef = prompt_ref
        self._attempts: int = attempts

    async def extract_case(self, case: Case) -> ReferenceFacts:
        """Extract the facts of one case. A second attempt tells the model which rule its first output broke."""

        user: str = f"Question:\n{case.user_query}\n\nGolden answer:\n{case.golden_answer}"
        problem: str = ""
        for _ in range(self._attempts):
            prompt: str = user if not problem else f"{user}\n\nYour previous output was invalid: {problem}. Try again."
            try:
                extraction: Extraction = validate_extraction(await self._model.extract(self._prompt_text, prompt))
            except ExtractionInvalid as exc:
                problem = str(exc)
                continue
            return ReferenceFacts(
                case_id=case.id,
                golden_answer_hash=case.golden_answer_hash,
                answer_type=extraction.answer_type,
                expected_department=extraction.expected_department,
                facts=extraction.facts,
                reviewed=False,
                extracted_with=self._prompt_ref,
                model=self._model.model_name,
            )
        raise ExtractionFailed(case.id, problem)


@dataclass(frozen=True)
class ExtractionPlan:
    keep: dict[str, ReferenceFacts]  # already in this version: reviewed, or unreviewed with the same golden answer
    copy: dict[str, ReferenceFacts]  # unchanged cases whose facts come from the parent version
    carry_exclusions: dict[str, str]  # unchanged cases that the parent excluded, with its reason
    extract: tuple[str, ...]  # new or changed cases (and, with force, unreviewed ones)


@dataclass(frozen=True)
class ExtractionResult:
    extracted: tuple[str, ...]
    copied: tuple[str, ...]
    kept: tuple[str, ...]
    carried_exclusions: tuple[str, ...]
    failed: dict[str, str] = field(default_factory=dict)  # case id -> the broken rule


def _read_facts(store: Store, name: str, version: str) -> dict[str, ReferenceFacts]:
    try:
        return {f.case_id: f for f in store.read_reference_facts(name, version)}
    except NotFound:
        return {}


def plan_extraction(store: Store, name: str, version: str, *, force: bool = False) -> ExtractionPlan:
    """Decide for every case: keep, copy from the parent, carry an exclusion, or extract. Reads only."""

    dataset: DatasetVersion = store.read_dataset_version(name, version)
    cases: list[Case] = store.read_cases(name, version)
    existing: dict[str, ReferenceFacts] = _read_facts(store, name, version)
    parent_cases: dict[str, Case] = {}
    parent_facts: dict[str, ReferenceFacts] = {}
    parent_excluded: dict[str, str] = {}
    if dataset.parent_version is not None:
        parent_cases = {c.id: c for c in store.read_cases(name, dataset.parent_version)}
        parent_facts = _read_facts(store, name, dataset.parent_version)
        parent_excluded = dict(store.read_dataset_version(name, dataset.parent_version).excluded)
    keep: dict[str, ReferenceFacts] = {}
    copy: dict[str, ReferenceFacts] = {}
    carry: dict[str, str] = {}
    extract: list[str] = []
    for case in cases:
        if case.id in dataset.excluded:
            continue
        entry: ReferenceFacts | None = existing.get(case.id)
        same_answer: bool = entry is not None and entry.golden_answer_hash == case.golden_answer_hash
        if entry is not None and (entry.reviewed or (same_answer and not force)):
            keep[case.id] = entry
            continue
        before: Case | None = parent_cases.get(case.id)
        if before is not None and before.golden_answer_hash == case.golden_answer_hash:
            if case.id in parent_excluded:
                carry[case.id] = parent_excluded[case.id]
                continue
            inherited: ReferenceFacts | None = parent_facts.get(case.id)
            if inherited is not None and inherited.golden_answer_hash == case.golden_answer_hash:
                copy[case.id] = inherited
                continue
        extract.append(case.id)
    return ExtractionPlan(keep=keep, copy=copy, carry_exclusions=carry, extract=tuple(extract))


async def extract_version(
    store: Store,
    name: str,
    version: str,
    extractor: FactExtractor,
    *,
    force: bool = False,
    concurrency: int = 4,
) -> ExtractionResult:
    """Run the plan and write ``facts.jsonl``. Returns what was extracted, copied, kept and what failed."""

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    plan: ExtractionPlan = plan_extraction(store, name, version, force=force)
    if plan.carry_exclusions:
        exclude_cases(store, name, version, plan.carry_exclusions)
    cases: dict[str, Case] = {c.id: c for c in store.read_cases(name, version)}
    done: dict[str, ReferenceFacts] = {}
    failed: dict[str, str] = {}
    gate: asyncio.Semaphore = asyncio.Semaphore(concurrency)

    async def work(case: Case) -> None:
        async with gate:
            try:
                done[case.id] = await extractor.extract_case(case)
            except ExtractionFailed as exc:
                failed[case.id] = exc.reason

    def write() -> None:
        merged: dict[str, ReferenceFacts] = {**plan.keep, **plan.copy, **done}
        ordered: Sequence[ReferenceFacts] = [merged[i] for i in cases if i in merged]
        if ordered:
            store.write_reference_facts(name, version, ordered)

    try:
        async with asyncio.TaskGroup() as group:
            for case_id in plan.extract:
                group.create_task(work(cases[case_id]))
    except ExceptionGroup as error:
        write()  # keep the progress made before an infrastructure error (a refused key, an unreachable gateway)
        raise error.exceptions[0] from None
    write()
    return ExtractionResult(
        extracted=tuple(i for i in plan.extract if i in done),
        copied=tuple(plan.copy),
        kept=tuple(plan.keep),
        carried_exclusions=tuple(plan.carry_exclusions),
        failed=failed,
    )
