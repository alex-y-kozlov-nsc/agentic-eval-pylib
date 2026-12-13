"""``CascadeJudges``: the judges of the decision tier, with the LLM judges as the fallback.

A judgement whose profile has a ``decision`` step asks the Strands Decider first. A question whose probability is
outside the band is decided there (the verdict has tier ``decision``, the probability and the path); a question inside
the band, or one that the decider could not answer, goes to the LLM judge (the verdict is the LLM's, with the decision
steps in front of its path). A judgement without a decision step runs as before: ``CascadeJudges`` is an
``LlmJudges``.

Requests: every question about one state goes in one request. A case needs one request per distinct passage (fact
support), one for the answer-level questions of each decider (coverage per fact, contradiction, correctness as a choice,
the department), one for correctness when it is a native scale, and one for the claims of faithfulness (claim extraction
is always the LLM). The decider's own concurrency limit (``gateway.limits``, 1 for E4B) is kept by the limiter that the
deciders share.

What the decision tier does not produce: quotes, reasons, the supporting file of a claim and the sensibility of a
routing. A decided verdict has none, and ``contact_sensibility`` is measured on escalated cases only.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from strands.decisions import DecisionResult, Question
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
    StructuredOutputException,
)

from ..contracts import Case, Chunk, Fact, ReferenceFacts, Trajectory, Turn, Verdict
from ..contracts.base import text_hash
from ..contracts.verdict import PathStep, Scalar
from ..judge.cache import VerdictCache, cache_key
from ..judge.llm_judges import JudgeError, LlmJudges, Prompts
from ..judge.model import JudgeModel
from ..judge.orchestrate import judge_one
from ..llm import GatewayAuthError, GatewayError
from ..metrics.case import AUDIT_PREFIX
from .cascade import DecisionConfig, Outcome, choice_outcome, noul_outcome
from .rubrics import (
    CORRECTNESS_INSTRUCTIONS,
    CORRECTNESS_LEVELS,
    NO_DEPARTMENT,
    answer_state,
    claim_questions,
    claim_state,
    contradiction_question,
    correctness_question,
    coverage_questions,
    department_question,
    rubric_id,
    support_questions,
    support_state,
)

# The judge-phase name of a judgement and its name in a profile.
PROFILE_NAME: dict[str, str] = {
    "fact_support": "fact_support",
    "faithfulness": "faithfulness",
    "fact_coverage": "fact_coverage",
    "contradiction": "contradiction",
    "correctness": "correctness",
    "contact": "contact_routing",
}
ANSWER_LEVEL: tuple[str, ...] = ("fact_coverage", "contradiction", "correctness", "contact")
UNAVAILABLE: tuple[type[BaseException], ...] = (
    ModelThrottledException,
    GatewayError,
    StructuredOutputException,
    ContextWindowOverflowException,
)


class Decider(Protocol):
    """What the cascade needs of a decision model: ``SystemOneDecisionModel`` is one."""

    @property
    def model(self) -> str: ...

    async def ask(self, state: str, questions: dict[str, Question]) -> DecisionResult: ...

    async def ask_scale(self, state: str, instructions: str, levels: list[str]) -> Any: ...


@dataclass(frozen=True)
class Resolved:
    """The result of the cascade for one question: decided (``outcome``) or sent to the LLM (``outcome`` is None)."""

    outcome: Outcome | None
    steps: list[PathStep]


class CascadeJudges(LlmJudges):
    def __init__(
        self,
        model: JudgeModel,
        deciders: Mapping[str, Decider],
        configs: Mapping[str, DecisionConfig],
        *,
        departments: Sequence[str] = (),
        prompts: Prompts | None = None,
        cache: VerdictCache | None = None,
        attempts: int = 2,
        concurrency: int = 4,
        audit_sample: float = 0.0,
    ) -> None:
        super().__init__(model, prompts, cache=cache, attempts=attempts, concurrency=concurrency)
        self.audit_sample: float = audit_sample
        # The LLM judges alone, sharing the model and the cache: what the drift audit and a calibration compare with.
        self._plain: LlmJudges = LlmJudges(model, prompts, cache=self.cache, attempts=attempts, concurrency=concurrency)
        self.deciders: Mapping[str, Decider] = deciders
        self.configs: dict[str, DecisionConfig] = dict(configs)  # by profile name
        self.departments: list[str] = sorted(set(departments))
        # The judge-phase judgements that are answered together, per case, by ``answer_level``.
        self.bundled_judgements: tuple[str, ...] = tuple(
            j for j in ANSWER_LEVEL if PROFILE_NAME[j] in self.configs and (j != "contact" or self.departments)
        )

    def _config(self, judgement: str) -> DecisionConfig | None:
        return self.configs.get(PROFILE_NAME[judgement])

    # ---- the drift audit

    def _audited(self, case_id: str, judgement: str) -> bool:
        """Whether this judgement of this case is in the audit sample.

        It is chosen by a hash of the case and the judgement, so the sample is the same in every run.
        """

        if self.audit_sample <= 0:
            return False
        if self.audit_sample >= 1:
            return True
        digest: str = hashlib.sha256(f"{case_id}:{judgement}".encode()).hexdigest()
        return int(digest[:8], 16) / 16**8 < self.audit_sample

    async def audit(
        self,
        judgement: str,
        trajectory: Trajectory,
        case: Case,
        facts: ReferenceFacts | None,
        verdicts: Sequence[Verdict],
    ) -> list[Verdict]:
        """The LLM's own verdicts for a judgement that the decider answered, as ``audit.<judgement>``. Replaces none."""

        if self._config(judgement) is None or not self._audited(case.id, judgement):
            return []
        if not any(v.tier == "decision" for v in verdicts):
            return []
        llm: list[Verdict] = await judge_one(self._plain, judgement, trajectory, case, facts)
        return [v.model_copy(update={"judgement": f"{AUDIT_PREFIX}{v.judgement}"}) for v in llm if v.status == "ok"]

    # ---- asking the deciders

    async def _ask_outcomes(
        self, model: str, state: str, questions: dict[str, Question], bands: Mapping[str, tuple[float, float]]
    ) -> dict[str, Outcome] | None:
        """One request with every question of a state. ``None`` when the decider could not answer."""

        try:
            result: DecisionResult = await self.deciders[model].ask(state, questions)
        except GatewayAuthError:
            raise
        except UNAVAILABLE:
            return None
        probabilities: dict[str, dict[str, float]] = result.metadata.probabilities or {}
        checkpoint: str = result.metadata.model_id or model
        outcomes: dict[str, Outcome] = {}
        for qid, question in questions.items():
            if qid not in probabilities:
                return None
            outcomes[qid] = (
                noul_outcome(probabilities[qid], bands[qid], checkpoint)
                if question["choices"] == "boolean"
                else choice_outcome(probabilities[qid], bands[qid], checkpoint)
            )
        return outcomes

    async def _ask_scale(self, model: str, state: str, band: tuple[float, float]) -> dict[str, Outcome] | None:
        try:
            result: Any = await self.deciders[model].ask_scale(
                state, CORRECTNESS_INSTRUCTIONS, list(CORRECTNESS_LEVELS)
            )
        except GatewayAuthError:
            raise
        except UNAVAILABLE:
            return None
        return {"correctness": choice_outcome(result.probabilities, band, result.model_id)}

    async def _cascade(
        self,
        model: str,
        second: str | None,
        qids: Sequence[str],
        bands: Mapping[str, tuple[float, float]],
        ask: Callable[[str, Sequence[str]], Awaitable[dict[str, Outcome] | None]],
    ) -> dict[str, Resolved]:
        """Ask ``model``; the uncertain questions go to ``second`` if there is one; what is left goes to the LLM."""

        first: dict[str, Outcome] | None = await ask(model, qids)
        if first is None:
            gone: list[PathStep] = [PathStep(tier="decision", model=model, decided=False, reason="unavailable")]
            return {q: Resolved(None, list(gone)) for q in qids}
        resolved: dict[str, Resolved] = {}
        pending: list[str] = []
        for q in qids:
            outcome: Outcome = first[q]
            if outcome.uncertain:
                pending.append(q)
            else:
                resolved[q] = Resolved(outcome, [outcome.step(model, bands[q])])
        if not pending:
            return resolved
        again: dict[str, Outcome] | None = (
            await ask(second, pending) if second is not None and second in self.deciders else None
        )
        for q in pending:
            steps: list[PathStep] = [first[q].step(model, bands[q])]
            if second is None or second not in self.deciders:
                resolved[q] = Resolved(None, steps)
            elif again is None:
                resolved[q] = Resolved(
                    None, [*steps, PathStep(tier="decision", model=second, decided=False, reason="unavailable")]
                )
            else:
                other: Outcome = again[q]
                if not other.uncertain and other.value == first[q].value:  # the larger decider is sure and agrees
                    resolved[q] = Resolved(other, [*steps, other.step(second, bands[q])])
                else:
                    reason: Any = "in_band" if other.uncertain else "disagreement"
                    resolved[q] = Resolved(
                        None,
                        [*steps, PathStep(tier="decision", model=second, probability=other.probability,
                                          band=bands[q], decided=False, reason=reason)],
                    )  # fmt: skip
        return resolved

    async def _decide(
        self, model: str, second: str | None, state: str, questions: dict[str, Question],
        bands: Mapping[str, tuple[float, float]],
    ) -> dict[str, Resolved]:  # fmt: skip
        async def ask(name: str, qids: Sequence[str]) -> dict[str, Outcome] | None:
            return await self._ask_outcomes(name, state, {q: questions[q] for q in qids}, bands)

        return await self._cascade(model, second, list(questions), bands, ask)

    # ---- verdicts

    def _decided(
        self, judgement: str, outcome: Outcome, steps: list[PathStep], value: Scalar, *,
        subject: str | None = None, source: str | None = None,
    ) -> Verdict:  # fmt: skip
        return Verdict(
            judgement=judgement, subject=subject, status="ok", value=value, probability=round(outcome.probability, 4),
            tier="decision", model=outcome.checkpoint or None, impl="ours", path=steps,
            rubric=rubric_id(judgement), source=source,
        )  # fmt: skip

    @staticmethod
    def _escalated(verdict: Verdict, steps: list[PathStep]) -> Verdict:
        return verdict.model_copy(update={"path": [*steps, *verdict.path]})

    # ---- fact support: one request per passage

    async def fact_support(self, facts: Sequence[Fact], chunks: Sequence[Chunk]) -> list[Verdict]:
        config: DecisionConfig | None = self._config("fact_support")
        if config is None or not facts or not chunks:
            return await super().fact_support(facts, chunks)
        unique: list[Chunk] = list({chunk.key: chunk for chunk in chunks}.values())
        facts_hash: str = cache_key([f.model_dump(mode="json") for f in facts])
        keys: list[str] = [
            self._key("fact_support", chunk.key, text_hash(chunk.text), facts_hash, config.signature())
            for chunk in unique
        ]
        questions: dict[str, Question] = support_questions(facts)
        bands: dict[str, tuple[float, float]] = dict.fromkeys(questions, config.band)

        async def compute(positions: list[int]) -> dict[int, list[Verdict]]:
            resolved: dict[int, dict[str, Resolved]] = {}

            async def one(position: int) -> None:
                resolved[position] = await self._decide(
                    config.model, config.second_opinion, support_state(unique[position]), questions, bands
                )

            await asyncio.gather(*(one(p) for p in positions))
            escalate: list[int] = [p for p in positions if any(r.outcome is None for r in resolved[p].values())]
            by_pair: dict[tuple[str, str], Verdict] = {}
            if escalate:
                for verdict in await super(CascadeJudges, self).fact_support(facts, [unique[p] for p in escalate]):
                    by_pair[(verdict.source or "", verdict.subject or "")] = verdict
            results: dict[int, list[Verdict]] = {}
            for p in positions:
                row: list[Verdict] = []
                for fact in facts:
                    r: Resolved = resolved[p][f"s_{fact.id}"]
                    if r.outcome is not None:
                        row.append(self._decided("fact_support", r.outcome, r.steps, bool(r.outcome.value),
                                                 subject=fact.id, source=unique[p].key))  # fmt: skip
                    else:
                        row.append(self._escalated(by_pair[(unique[p].key, fact.id)], r.steps))
                results[p] = row
            return results

        return [verdict for group in await self.cache.resolve(keys, compute) for verdict in group]

    # ---- faithfulness: one request for the claims of the answer

    async def faithfulness(self, answer: str, context: Sequence[Chunk]) -> list[Verdict]:
        config: DecisionConfig | None = self._config("faithfulness")
        if config is None:
            return await super().faithfulness(answer, context)
        claims: list[str] | JudgeError = await self.answer_claims(answer)  # the claims are always the LLM's
        if isinstance(claims, JudgeError) or not claims or not context:
            return await super().faithfulness(answer, context)
        chunks_hash: str = cache_key([[c.key, text_hash(c.text)] for c in context])
        key: str = self._key("claim_support", cache_key(claims), chunks_hash, config.signature())
        questions: dict[str, Question] = claim_questions(claims)
        bands: dict[str, tuple[float, float]] = dict.fromkeys(questions, config.band)

        async def compute() -> list[Verdict]:
            resolved: dict[str, Resolved] = await self._decide(
                config.model, config.second_opinion, claim_state(context), questions, bands
            )
            llm: list[Verdict] = []
            if any(r.outcome is None for r in resolved.values()):
                llm = await super(CascadeJudges, self).faithfulness(answer, context)
            by_subject: dict[str | None, Verdict] = {v.subject: v for v in llm}
            verdicts: list[Verdict] = []
            for number in range(1, len(claims) + 1):
                r: Resolved = resolved[f"k_c{number}"]
                if r.outcome is not None:
                    verdicts.append(
                        self._decided("faithfulness", r.outcome, r.steps, bool(r.outcome.value), subject=f"c{number}")
                    )
                else:
                    verdicts.append(self._escalated(by_subject[f"c{number}"], r.steps))
            return verdicts

        return await self.cache.get_or_compute(key, compute)

    # ---- the answer-level questions of a case, together

    async def answer_level(
        self, case: Case, facts: ReferenceFacts | None, live: Sequence[Fact], turn: Turn
    ) -> list[Verdict]:
        """The verdicts of coverage, contradiction, correctness and contact for one answered case, as a flat list."""

        answer: str = turn.emitted_text
        wants: list[str] = [j for j in self.bundled_judgements if self._applies(j, facts, live)]
        if not wants:
            return []
        expected: str = (facts.expected_department or "") if facts else ""
        deflection: Mapping[str, Any] | None = turn.deflection
        parts: list[object] = [
            text_hash(case.user_query), text_hash(case.golden_answer), text_hash(answer),
            [f.model_dump(mode="json") for f in live], self.departments, expected, repr(deflection),
            [[j, self.configs[PROFILE_NAME[j]].signature(), self.prompts.get(_PROMPT[j])[1].sha256] for j in wants],
            self.model.model_name,
        ]  # fmt: skip
        return await self.cache.get_or_compute(
            cache_key("decision_answer_level", *parts), lambda: self._answer_level(case, facts, live, turn, wants)
        )

    def _applies(self, judgement: str, facts: ReferenceFacts | None, live: Sequence[Fact]) -> bool:
        if judgement == "fact_coverage":
            return bool(live)
        if judgement == "contact":
            return facts is not None and facts.answer_type in ("contact", "mixed") and bool(self.departments)
        return True

    async def _answer_level(
        self, case: Case, facts: ReferenceFacts | None, live: Sequence[Fact], turn: Turn, wants: list[str]
    ) -> list[Verdict]:
        answer: str = turn.emitted_text
        expected: str = (facts.expected_department or "") if facts else ""
        state: str = answer_state(
            case.user_query, case.golden_answer, answer, live if "fact_coverage" in wants else [],
            self.departments if "contact" in wants else [], turn.deflection,
        )  # fmt: skip
        questions: dict[str, dict[str, Question]] = {}
        if "fact_coverage" in wants:
            questions["fact_coverage"] = coverage_questions(live)
        if "contradiction" in wants:
            questions["contradiction"] = contradiction_question()
        scale: bool = "correctness" in wants and self.configs["correctness"].form == "scale"
        if "correctness" in wants and not scale:
            questions["correctness"] = correctness_question()
        if "contact" in wants:
            questions["contact"] = department_question(self.departments)
        # One request per pair of deciders; the questions of every judgement that uses the pair travel together.
        groups: dict[tuple[str, str | None], list[str]] = {}
        for judgement in questions:
            config: DecisionConfig = self.configs[PROFILE_NAME[judgement]]
            groups.setdefault((config.model, config.second_opinion), []).append(judgement)
        resolved: dict[str, Resolved] = {}
        owner: dict[str, str] = {}

        async def group(model: str, second: str | None, judgements: list[str]) -> None:
            merged: dict[str, Question] = {}
            bands: dict[str, tuple[float, float]] = {}
            for judgement in judgements:
                for qid, question in questions[judgement].items():
                    merged[qid] = question
                    bands[qid] = self.configs[PROFILE_NAME[judgement]].band
                    owner[qid] = judgement
            resolved.update(await self._decide(model, second, state, merged, bands))

        async def scaled() -> None:
            config = self.configs["correctness"]

            async def ask(name: str, qids: Sequence[str]) -> dict[str, Outcome] | None:
                return await self._ask_scale(name, state, config.band)

            resolved.update(
                await self._cascade(
                    config.model, config.second_opinion, ["correctness"], {"correctness": config.band}, ask
                )
            )
            owner["correctness"] = "correctness"

        await asyncio.gather(*(group(m, s, js) for (m, s), js in groups.items()), *([scaled()] if scale else []))
        verdicts: list[Verdict] = []
        if "fact_coverage" in wants:
            verdicts += await self._coverage_verdicts(live, answer, resolved)
        if "contradiction" in wants:
            verdicts += await self._contradiction_verdicts(case, answer, resolved["contradiction"])
        if "correctness" in wants:
            verdicts += await self._correctness_verdicts(case, answer, resolved["correctness"])
        if "contact" in wants:
            verdicts += await self._contact_verdicts(case, expected, answer, turn.deflection, resolved["department"])
        return verdicts

    async def _coverage_verdicts(
        self, live: Sequence[Fact], answer: str, resolved: dict[str, Resolved]
    ) -> list[Verdict]:
        uncertain: list[Fact] = [f for f in live if resolved[f"c_{f.id}"].outcome is None]
        llm: dict[str | None, Verdict] = (
            {v.subject: v for v in await super().fact_coverage(uncertain, answer)} if uncertain else {}
        )
        out: list[Verdict] = []
        for fact in live:
            r: Resolved = resolved[f"c_{fact.id}"]
            out.append(
                self._decided("fact_coverage", r.outcome, r.steps, bool(r.outcome.value), subject=fact.id)
                if r.outcome is not None
                else self._escalated(llm[fact.id], r.steps)
            )
        return out

    async def _contradiction_verdicts(self, case: Case, answer: str, r: Resolved) -> list[Verdict]:
        if r.outcome is not None:
            return [self._decided("contradiction", r.outcome, r.steps, bool(r.outcome.value))]
        return [
            self._escalated(v, r.steps)
            for v in await super().contradiction(case.user_query, case.golden_answer, answer)
        ]

    async def _correctness_verdicts(self, case: Case, answer: str, r: Resolved) -> list[Verdict]:
        if r.outcome is not None:
            return [self._decided("correctness", r.outcome, r.steps, int(str(r.outcome.value)))]
        return [
            self._escalated(v, r.steps) for v in await super().correctness(case.user_query, case.golden_answer, answer)
        ]

    async def _contact_verdicts(
        self, case: Case, expected: str, answer: str, deflection: Mapping[str, Any] | None, r: Resolved
    ) -> list[Verdict]:
        if r.outcome is not None:
            chosen: str = str(r.outcome.value)
            correct: bool = chosen != NO_DEPARTMENT and chosen.strip().lower() == expected.strip().lower()
            return [self._decided("contact_routing", r.outcome, r.steps, correct)]  # no sensibility: the LLM's alone
        verdicts: list[Verdict] = await super().contact(
            case.user_query, case.golden_answer, expected, answer, deflection
        )
        return [self._escalated(v, r.steps) for v in verdicts]


_PROMPT: dict[str, str] = {
    "fact_coverage": "coverage", "contradiction": "contradiction", "correctness": "correctness", "contact": "contact",
}  # fmt: skip
