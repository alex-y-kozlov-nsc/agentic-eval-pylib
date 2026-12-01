# AGENTS.md (agentic-eval-pylib)

Shared Python library of agentic-eval: the contracts, the store, state, model and Langfuse access, and the statistics. The
tester and the judge apps depend on it. Work is tracked as issues in
[agentic-eval](https://github.com/alex-y-kozlov-nsc/agentic-eval/issues); the design is in
`nsc-kb-docs/nsiq/hr-eval/`.

## Commands

```bash
make setup          # mise + uv, creates .venv and uv.lock on a clean checkout
make lint           # ruff + mypy --strict (must be clean)
make lint-logs      # no print(), lazy logging only (the library never configures logging)
make test           # pytest; includes a built-wheel test (needs uv)
make build          # wheel and sdist into dist/
make lock-check     # strict: uv.lock must match pyproject.toml
```

Run from the repository root. Prefer `make` over ad-hoc commands.

## Rules

- Explicit type annotations everywhere (parameters, returns, locals, attributes), `mypy --strict` clean. No bare `except`.
  No swallowed exceptions.
- The library never configures logging and never calls `print()`. It uses `logging.getLogger(__name__)` with lazy arguments
  (`%s`, no f-strings). The apps own the log events, with `agentic-logging` and their own catalog.
- Nothing from a prompt, an answer, a golden answer or a chunk goes into a log line or an exception message.
- The core depends only on `pydantic`. Anything that talks to a service sits behind an extra (`s3`, `redis`, `otel`,
  `langfuse`, `strands`), and `import agentic_eval_pylib` must import no third-party module (a test checks it).
- Contracts are versioned. A change to a stored model needs: a `schema_version` decision, the regenerated JSON Schema, a
  test, and the design page in `nsc-kb-docs/nsiq/hr-eval/` updated, all in the same change.
- No secrets, tokens, personal data or HR content in code, tests or fixtures. Fixtures are synthetic.
- Unit tests use `moto` (S3) and `fakeredis` (Redis), never a real service. Anything against a real service is a script that
  a person runs by hand, and its recorded result goes in the issue.
- A path source in `pyproject.toml` is for development only. `make check-no-path-deps` finds it.
- Do not commit or push unless asked.
- The shared document rules are in `/Users/e3ito/program/repos/alex-y-kozlov-nsc/nsc-kb-docs/how-agents-should-work/` (its
  `README.md` says which file applies). Read them before writing or restructuring a document.

## Map

| Path | Role |
|------|------|
| `src/agentic_eval_pylib/` | the package (modules arrive with the stories of the milestones) |
| `src/agentic_eval_pylib/contracts/` | the typed, versioned models; `schemas/` holds their JSON Schemas (`make schemas`) |
| `src/agentic_eval_pylib/store/` | the S3 layout behind one API: `layout`, `LocalBackend`, `S3Backend`, `Store` |
| `src/agentic_eval_pylib/profile/` | the evaluation profile: models, YAML loader with layers, hashes, combination checks |
| `src/agentic_eval_pylib/llm/` | model access through LiteLLM: settings, limiter, retry, `make_model`, `SystemOneDecisionModel` |
| `src/agentic_eval_pylib/extraction/` | fact extraction (guards, extractor, plan) and the Excel review loop |
| `src/agentic_eval_pylib/prompts/` | packaged copies of the prompts (`facts.md`), the fallback for Langfuse |
| `src/agentic_eval_pylib/dataset/` | golden workbooks to dataset versions: loader, import, diff, review status, freeze, hash |
| `src/agentic_eval_pylib/langfuse_facade/` | Langfuse over the SDK: settings, client and filter, prompt resolver, v2 reads, REST helper |
| `src/agentic_eval_pylib/testing/` | fakes for tests that apps may import (`FakeLiteLLM`, `FakeLangfuse`, `ScriptedFactModel`, synthetic workbooks) |
| `src/agentic_eval_pylib/cli.py` | `agentic-eval profile validate` |
| `examples/profiles/` | example profiles that the tests load |
| `tests/` | pytest; `test_wheel.py` builds the wheel and checks it in an empty virtualenv |
| `scripts/s3_smoke.py` | by hand, against a real dev bucket; never in CI |
| `scripts/litellm_smoke.py` | by hand, against the real proxy; never in CI |
| `scripts/extraction_smoke.py` | by hand, fact extraction through the real proxy; counts only |
| `scripts/langfuse_smoke.py` | by hand, against a real Langfuse; never in CI |
| `.github/workflows/` | `ci.yml` on `main` and pull requests, `release.yml` on a `v*` tag |
