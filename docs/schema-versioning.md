# Schema versioning of the contracts

Every object that is stored (a case, reference facts, a dataset version, a trajectory, a case result, a run or judge
manifest) is a `Versioned` contract with an integer `schema_version`. The class attribute `SCHEMA_VERSION` is the one
version of that class which this library reads. Today every contract is at version 1.

## What changes and what it costs

| Change | Version | What to do |
|---|---|---|
| A new optional field with a default | no bump | Release the library first, then the writers. Contracts are strict (`extra="forbid"`): an older library refuses a file that sets the new field. |
| A rename, a removal, a new type, or a new meaning | bump `SCHEMA_VERSION` | Write a migration from the old version, keep a fixture of the old shape, and release the library before any writer. |
| A new value of an enumeration that readers branch on | bump | Same as the line above: an older reader would misjudge it. |

A reader never guesses. `read_json` raises `UnsupportedSchemaVersion` naming both versions, and Pydantic validation fails for
a wrong `schema_version`. Neither message contains the offending value, because values can be HR content.

## Data from the RAG app

The models that mirror the app's `hr.eval_trace` frame (`Chunk`, `Hit`, `Query`, `Clarification`) are `Tolerant`: unknown
fields from a newer app are dropped when the frame becomes a `Turn`. The frame has its own `schema_version` (today 1). A
different one raises `UnsupportedFrameSchema`. Everything the library writes is strict.

## Files and checks

- `schemas/*.schema.json` are generated from the models by `make schemas` and committed. `tests/test_schemas.py` fails when
  they differ from what the models generate, so every model change shows up in a reviewed file.
- `content_hash` is the SHA-256 of the canonical JSON (sorted keys, no spaces) of a model. It is used for dataset content
  hashes and cache keys. `text_hash` is the 16-character hash that the current tool stores as `golden_answer_hash`.
- Fixtures are synthetic: every text is marked `SYNTHETIC`.

## Not in this version

The evaluation profile (thresholds, judges, gates) is a separate model that arrives with story 4. The manifests carry only a
`ProfileRef`: the profile's name and its two hashes.
