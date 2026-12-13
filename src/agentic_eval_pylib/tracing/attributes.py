"""Attribute names of the spans: Langfuse's, the GenAI conventions', and ours (``hr.``)."""

from __future__ import annotations

SESSION: str = "langfuse.session.id"
TRACE_NAME: str = "langfuse.trace.name"
TRACE_TAGS: str = "langfuse.trace.tags"
TRACE_METADATA: str = "langfuse.trace.metadata."
ENVIRONMENT: str = "langfuse.environment"
OBSERVATION_TYPE: str = "langfuse.observation.type"
OBSERVATION_INPUT: str = "langfuse.observation.input"
OBSERVATION_OUTPUT: str = "langfuse.observation.output"
OBSERVATION_METADATA: str = "langfuse.observation.metadata."

EVAL_NAME: str = "gen_ai.evaluation.name"
EVAL_SCORE: str = "gen_ai.evaluation.score.value"
EVAL_LABEL: str = "gen_ai.evaluation.score.label"
EVAL_PASS: str = "gen_ai.evaluation.test_pass"
GEN_AI_MODEL: str = "gen_ai.request.model"
GEN_AI_OPERATION: str = "gen_ai.operation.name"

# An experiment item: Langfuse treats a root observation that carries these as the root of one item of an experiment
# (a dataset run), and an evaluator can read the item's expected output from it.
EXPERIMENT_ID: str = "langfuse.experiment.id"
EXPERIMENT_NAME: str = "langfuse.experiment.name"
EXPERIMENT_DATASET_ID: str = "langfuse.experiment.dataset.id"
EXPERIMENT_ITEM_ID: str = "langfuse.experiment.item.id"
EXPERIMENT_ITEM_EXPECTED_OUTPUT: str = "langfuse.experiment.item.expected_output"
EXPERIMENT_ITEM_METADATA: str = "langfuse.experiment.item.metadata"
EXPERIMENT_ITEM_ROOT_OBSERVATION_ID: str = "langfuse.experiment.item.root_observation_id"

RECONSTRUCTED: str = "hr.reconstructed"  # a span rebuilt from stored data: its times are placed, not measured
