"""The seven LLM judges, producing verdicts in the conventions of ``docs/metrics.md``.

Fact support (batches of 10 chunks, cached per chunk), answer claims, claim support (the faithfulness verdicts), fact
coverage, contradiction, correctness (1 to 5) and contact routing. Each follows the checks of today's judges: a quote
the model gives must occur in the text it points at (case, whitespace and punctuation ignored), or the verdict is "not
supported"; a model that sends an invalid answer is told what was wrong and asked once more. A judge that still fails
gives a ``could_not_evaluate`` verdict with a short, content-free error. It never raises (except for a refused gateway
key) and is never a 0.

The prompts are packaged copies of the managed prompts ``hr.judge.<name>`` in Langfuse, and each verdict records its
``PromptRef``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, TypeVar

from pydantic import BaseModel
from strands.types.exceptions import ModelThrottledException, StructuredOutputException

from ..contracts import Chunk, Fact, PromptRef, Verdict
from ..contracts.base import text_hash
from ..contracts.verdict import PathStep, Scalar, VerdictStatus
from ..llm import GatewayAuthError, GatewayError
from ..text import contains_quote
from .cache import VerdictCache, cache_key
from .model import (
    ClaimsOut,
    ClaimSupportOut,
    ContactOut,
    ContradictionOut,
    CorrectnessOut,
    CoverageOut,
    JudgeModel,
    SupportOut,
)

FACT_SUPPORT_BATCH: int = 10
PROMPT_NAMES: dict[str, str] = {
    "fact_support": "judge_fact_support",
    "claims": "judge_claims",
    "claim_support": "judge_claim_support",
    "coverage": "judge_coverage",
    "contradiction": "judge_contradiction",
    "correctness": "judge_correctness",
    "contact": "judge_contact",
}
T = TypeVar("T", bound=BaseModel)


class JudgeError(RuntimeError):
    """A judge produced no valid answer. The message names the rule that was broken, never the content."""


@dataclass(frozen=True)
class Prompts:
    """The prompt texts by judge, with a ``PromptRef`` each."""

    texts: Mapping[str, tuple[str, PromptRef]]

    def get(self, judge: str) -> tuple[str, PromptRef]:
        return self.texts[judge]


def packaged_prompts() -> Prompts:
    """The prompts packaged with the library: the fallback for the managed prompts."""

    out: dict[str, tuple[str, PromptRef]] = {}
    for judge, file in PROMPT_NAMES.items():
        text: str = (files("agentic_eval_pylib.prompts") / f"{file}.md").read_text(encoding="utf-8")
        name: str = f"hr.{file.replace('_', '.', 1)}"
        out[judge] = (text, PromptRef(name=name, sha256=text_hash(text), source="fallback"))
    return Prompts(out)


def _facts_block(facts: Sequence[Fact]) -> str:
    return "\n".join(f"[{fact.id}] {fact.text}" for fact in facts)


def _chunks_block(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(
        f"### Chunk {position} ({chunk.source_file_name}, page {chunk.page_number})\n{chunk.text}"
        for position, chunk in enumerate(chunks)
    )


class LlmJudges:
    def __init__(
        self,
        model: JudgeModel,
        prompts: Prompts | None = None,
        *,
        cache: VerdictCache | None = None,
        attempts: int = 2,
        concurrency: int = 4,
    ) -> None:
        if attempts < 1 or concurrency < 1:
            raise ValueError("attempts and concurrency must be at least 1")
        self.model: JudgeModel = model
        self.prompts: Prompts = prompts or packaged_prompts()
        self.cache: VerdictCache = cache or VerdictCache()
        self._attempts: int = attempts
        self._gate: asyncio.Semaphore = asyncio.Semaphore(concurrency)

    # ---- plumbing

    async def _ask(self, judge: str, user: str, schema: type[T]) -> T:
        """One judge call with the retry that names the broken rule. Raises ``JudgeError``."""

        system: str = self.prompts.get(judge)[0]
        problem: str = ""
        for _ in range(self._attempts):
            prompt: str = user if not problem else f"{user}\n\nYour previous output was invalid: {problem}. Try again."
            try:
                async with self._gate:
                    raw: Mapping[str, Any] = await self.model.generate(system, prompt, schema)
                return schema.model_validate(raw)
            except StructuredOutputException:
                problem = "no valid structured output"
            except ValueError as exc:  # pydantic's validation error: its text can hold the value, so it is not kept
                problem = f"the output does not fit the schema ({type(exc).__name__})"
            except GatewayAuthError:
                raise
            except (ModelThrottledException, GatewayError) as exc:
                raise JudgeError(f"{judge}: the model was unavailable ({type(exc).__name__})") from None
        raise JudgeError(f"{judge}: no valid verdict ({problem})")

    def _verdict(
        self,
        judgement: str,
        judge: str,
        value: Scalar | None,
        *,
        subject: str | None = None,
        source: str | None = None,
        quote: str | None = None,
        reason: str | None = None,
        status: VerdictStatus = "ok",
        error: str | None = None,
    ) -> Verdict:
        _, ref = self.prompts.get(judge)
        return Verdict(
            judgement=judgement,
            subject=subject,
            status=status,
            value=value,
            tier="llm",
            model=self.model.model_name,
            impl="ours",
            path=[PathStep(tier="llm", model=self.model.model_name, decided=True, reason="generative")],
            prompt=ref,
            source=source,
            quote=quote,
            reason=reason,
            error=error,
        )

    def _failed(self, judgement: str, judge: str, error: JudgeError, *, subject: str | None = None) -> Verdict:
        return self._verdict(
            judgement, judge, None, subject=subject, status="could_not_evaluate", error=str(error)[:200]
        )

    def _key(self, judge: str, *parts: object) -> str:
        return cache_key(judge, *parts, self.prompts.get(judge)[1].sha256, self.model.model_name)

    # ---- retrieval

    async def fact_support(self, facts: Sequence[Fact], chunks: Sequence[Chunk]) -> list[Verdict]:
        """For every chunk and every fact, whether the chunk supports the fact (``source`` is the chunk key).

        Chunks are judged in batches of 10 and cached one by one, so a chunk shared by two cases is judged once.
        """

        if not facts or not chunks:
            return []
        unique: list[Chunk] = list({chunk.key: chunk for chunk in chunks}.values())
        facts_hash: str = cache_key([f.model_dump(mode="json") for f in facts])
        keys: list[str] = [self._key("fact_support", chunk.key, text_hash(chunk.text), facts_hash) for chunk in unique]
        known: set[str] = {fact.id for fact in facts}

        async def compute(positions: list[int]) -> dict[int, list[Verdict]]:
            batches: list[list[int]] = [
                positions[start : start + FACT_SUPPORT_BATCH] for start in range(0, len(positions), FACT_SUPPORT_BATCH)
            ]
            results: dict[int, list[Verdict]] = {}

            async def one(batch: list[int]) -> None:
                members: list[Chunk] = [unique[p] for p in batch]
                user: str = f"Golden facts:\n{_facts_block(facts)}\n\nChunks:\n{_chunks_block(members)}"
                try:
                    out: SupportOut = await self._ask("fact_support", user, SupportOut)
                except JudgeError as error:
                    for p in batch:
                        results[p] = [self._failed("fact_support", "fact_support", error)]
                    return
                supported: dict[int, set[str]] = {i: set() for i in range(len(members))}
                quotes: dict[tuple[int, str], str] = {}
                for item in out.supports:
                    if (
                        0 <= item.chunk < len(members)
                        and item.fact_id in known
                        and contains_quote(members[item.chunk].text, item.quote)
                    ):
                        supported[item.chunk].add(item.fact_id)
                        quotes.setdefault((item.chunk, item.fact_id), item.quote)
                for index, p in enumerate(batch):
                    results[p] = [
                        self._verdict(
                            "fact_support",
                            "fact_support",
                            fact.id in supported[index],
                            subject=fact.id,
                            source=members[index].key,
                            quote=quotes.get((index, fact.id)),
                        )
                        for fact in facts
                    ]

            await asyncio.gather(*(one(batch) for batch in batches))
            return results

        return [verdict for group in await self.cache.resolve(keys, compute) for verdict in group]

    # ---- generation

    async def answer_claims(self, answer: str) -> list[str] | JudgeError:
        """The checkable claims of the answer (cached). A failure is returned, not raised, so a caller can record it."""

        async def compute() -> list[Verdict]:
            try:
                out: ClaimsOut = await self._ask("claims", f"Answer:\n{answer}", ClaimsOut)
            except JudgeError as error:
                return [self._failed("claims", "claims", error)]
            return [
                self._verdict("claims", "claims", None, subject=f"c{n}", quote=" ".join(claim.split()))
                for n, claim in enumerate((c for c in out.claims if c.strip()), start=1)
            ] or [self._verdict("claims", "claims", None, status="not_applicable")]

        verdicts: list[Verdict] = await self.cache.get_or_compute(self._key("claims", text_hash(answer)), compute)
        if verdicts and verdicts[0].status == "could_not_evaluate":
            return JudgeError(verdicts[0].error or "claims: failed")
        return [v.quote or "" for v in verdicts if v.status == "ok"]

    async def faithfulness(self, answer: str, context: Sequence[Chunk]) -> list[Verdict]:
        """One verdict per claim of the answer: supported by the chunks the answer prompt read, or not."""

        claims: list[str] | JudgeError = await self.answer_claims(answer)
        if isinstance(claims, JudgeError):
            return [self._failed("faithfulness", "claims", claims)]
        if not claims:
            return [self._verdict("faithfulness", "claim_support", None, status="not_applicable")]
        if not context:
            return [
                self._verdict("faithfulness", "claim_support", False, subject=f"c{n}", reason="no context was read")
                for n in range(1, len(claims) + 1)
            ]
        chunks_hash: str = cache_key([[c.key, text_hash(c.text)] for c in context])

        async def compute() -> list[Verdict]:
            numbered: str = "\n".join(f"{index}. {claim}" for index, claim in enumerate(claims))
            user: str = f"Claims:\n{numbered}\n\nChunks the assistant was given:\n{_chunks_block(context)}"
            try:
                out: ClaimSupportOut = await self._ask("claim_support", user, ClaimSupportOut)
            except JudgeError as error:
                return [self._failed("faithfulness", "claim_support", error)]
            by_index: dict[int, Verdict] = {}
            for item in out.verdicts:
                if not 0 <= item.claim_index < len(claims):
                    continue
                position: int | None = item.chunk
                quote: str = item.quote or ""
                ok: bool = (
                    item.supported
                    and position is not None
                    and 0 <= position < len(context)
                    and contains_quote(context[position].text, quote)
                )
                by_index[item.claim_index] = self._verdict(
                    "faithfulness",
                    "claim_support",
                    ok,
                    subject=f"c{item.claim_index + 1}",
                    source=context[position].source_file_name if ok and position is not None else None,
                    quote=quote if ok else None,
                    reason=claims[item.claim_index],
                )
            return [
                by_index.get(i)
                or self._verdict("faithfulness", "claim_support", False, subject=f"c{i + 1}", reason=claim)
                for i, claim in enumerate(claims)
            ]

        return await self.cache.get_or_compute(self._key("claim_support", cache_key(claims), chunks_hash), compute)

    async def fact_coverage(self, facts: Sequence[Fact], answer: str) -> list[Verdict]:
        """One verdict per fact: the answer states it (and the model's quote is in the answer), or not."""

        if not facts:
            return []

        async def compute() -> list[Verdict]:
            user: str = f"Golden facts:\n{_facts_block(facts)}\n\nAnswer:\n{answer}"
            try:
                out: CoverageOut = await self._ask("coverage", user, CoverageOut)
            except JudgeError as error:
                return [self._failed("fact_coverage", "coverage", error)]
            by_id: dict[str, Verdict] = {}
            for item in out.verdicts:
                quote: str = item.quote or ""
                covered: bool = item.covered and contains_quote(answer, quote)
                by_id[item.fact_id] = self._verdict(
                    "fact_coverage", "coverage", covered, subject=item.fact_id, quote=quote if covered else None
                )
            return [by_id.get(f.id) or self._verdict("fact_coverage", "coverage", False, subject=f.id) for f in facts]

        key: str = self._key("coverage", cache_key([f.model_dump(mode="json") for f in facts]), text_hash(answer))
        return await self.cache.get_or_compute(key, compute)

    async def contradiction(self, question: str, golden: str, answer: str) -> list[Verdict]:
        async def compute() -> list[Verdict]:
            user: str = f"Question:\n{question}\n\nGolden answer:\n{golden}\n\nAssistant's answer:\n{answer}"
            try:
                out: ContradictionOut = await self._ask("contradiction", user, ContradictionOut)
            except JudgeError as error:
                return [self._failed("contradiction", "contradiction", error)]
            details: str | None = " | ".join(out.details) or None
            return [self._verdict("contradiction", "contradiction", out.contradicts, reason=details)]

        key: str = self._key("contradiction", text_hash(question), text_hash(golden), text_hash(answer))
        return await self.cache.get_or_compute(key, compute)

    async def correctness(self, question: str, golden: str, answer: str) -> list[Verdict]:
        async def compute() -> list[Verdict]:
            user: str = f"Question:\n{question}\n\nGolden answer:\n{golden}\n\nAssistant's answer:\n{answer}"
            try:
                out: CorrectnessOut = await self._ask("correctness", user, CorrectnessOut)
            except JudgeError as error:
                return [self._failed("correctness", "correctness", error)]
            return [self._verdict("correctness", "correctness", out.score, reason=out.reason or None)]

        key: str = self._key("correctness", text_hash(question), text_hash(golden), text_hash(answer))
        return await self.cache.get_or_compute(key, compute)

    async def contact(
        self, question: str, golden: str, expected_department: str, answer: str, deflection: Mapping[str, Any] | None
    ) -> list[Verdict]:
        """Two verdicts: whether the answer routes to the expected department, and how sensible the routing is."""

        routing: str = json.dumps(deflection, ensure_ascii=False) if deflection else "none"
        user: str = (
            f"Question:\n{question}\n\nGolden answer:\n{golden}\n\nExpected department:\n{expected_department}\n\n"
            f"Assistant's routing decision:\n{routing}\n\nAssistant's answer:\n{answer}"
        )

        async def compute() -> list[Verdict]:
            try:
                out: ContactOut = await self._ask("contact", user, ContactOut)
            except JudgeError as error:
                return [
                    self._failed("contact_routing", "contact", error),
                    self._failed("contact_sensibility", "contact", error),
                ]
            return [
                self._verdict("contact_routing", "contact", out.department_correct, reason=out.reason or None),
                self._verdict("contact_sensibility", "contact", out.sensibility, reason=out.reason or None),
            ]

        return await self.cache.get_or_compute(self._key("contact", text_hash(user)), compute)
