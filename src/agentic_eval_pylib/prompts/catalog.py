"""The definition of a managed prompt, and the catalog an application passes to the machinery.

``PromptDef`` says what the code that uses a prompt expects: the output model it validates (or none for free text) and
the ``{{variables}}`` it fills. The ``config`` of a prompt in Langfuse names the output model, so that an edit made for
another output cannot be picked up by code that validates this one: the check is in ``resolve.check_compatibility``.

**Who owns the prompts.** An application knows its prompts and builds its own ``Catalog`` with ``catalog_of``; the
library does not. The module-level ``CATALOG`` below holds the nine evaluation prompts that the library still ships
and is a **shim for removal**: it goes when the prompts have moved to the applications that own them
(``docs/prompts.md``, section 8). New code passes its catalog to every function that takes one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from importlib.resources import files

from ..contracts.base import text_hash

Catalog = Mapping[str, "PromptDef"]  # prompt name -> definition; an application builds it with ``catalog_of``


@dataclass(frozen=True)
class PromptDef:
    name: str  # in Langfuse
    file: str  # the packaged copy: ``<file>.md`` in the application's prompts folder (``export_managed`` writes it)
    kind: str  # what the prompt is for: ``judge``, ``agent``, ... (free text)
    output_model: str | None  # what the code validates the model's output with; None for free text
    judge: str | None = None  # the key of the judge in ``Prompts``
    note: str = ""
    variables: tuple[str, ...] = ()  # the ``{{variables}}`` that the code fills; any other one is refused
    loader: Callable[[], str] | None = None  # reads the packaged copy; the default reads the library's own folder

    def packaged(self) -> str:
        if self.loader is not None:
            return self.loader()
        return (files("agentic_eval_pylib.prompts") / f"{self.file}.md").read_text(encoding="utf-8")

    @property
    def packaged_sha256(self) -> str:
        return text_hash(self.packaged())

    def config(self) -> dict[str, str]:
        """What is published as the prompt's ``config``."""

        config: dict[str, str] = {"kind": self.kind, "role": "system"}
        if self.output_model is not None:
            config["output_model"] = self.output_model
        return config


_DEFS: tuple[PromptDef, ...] = (
    PromptDef("hr.facts", "facts", "facts", "ExtractionSchema", note="turns a golden answer into atomic facts"),
    PromptDef("hr.answerer", "answerer", "answerer", "ReplySchema", note="the simulated user's reply"),
    PromptDef("hr.judge.fact_support", "judge_fact_support", "judge", "SupportOut", "fact_support"),
    PromptDef("hr.judge.claims", "judge_claims", "judge", "ClaimsOut", "claims"),
    PromptDef("hr.judge.claim_support", "judge_claim_support", "judge", "ClaimSupportOut", "claim_support"),
    PromptDef("hr.judge.coverage", "judge_coverage", "judge", "CoverageOut", "coverage"),
    PromptDef("hr.judge.contradiction", "judge_contradiction", "judge", "ContradictionOut", "contradiction"),
    PromptDef("hr.judge.correctness", "judge_correctness", "judge", "CorrectnessOut", "correctness"),
    PromptDef("hr.judge.contact", "judge_contact", "judge", "ContactOut", "contact"),
)


def catalog_of(definitions: Iterable[PromptDef]) -> dict[str, PromptDef]:
    """A catalog from definitions; a name that appears twice is an error."""

    out: dict[str, PromptDef] = {}
    for definition in definitions:
        if definition.name in out:
            raise ValueError(f"prompt defined twice: {definition.name}")
        out[definition.name] = definition
    return out


CATALOG: dict[str, PromptDef] = catalog_of(_DEFS)  # SHIM for removal: see the module docstring
JUDGE_PROMPTS: tuple[str, ...] = tuple(d.name for d in _DEFS if d.kind == "judge")
ANSWERER: str = "hr.answerer"
FACTS: str = "hr.facts"
