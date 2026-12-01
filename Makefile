SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON := .venv/bin/python
UV := uv

.PHONY: help setup sync lock lock-check ci-setup test lint lint-logs check-no-path-deps schemas format build reset doctor clean

help:
	@echo "Targets: setup sync lock lock-check ci-setup test lint lint-logs check-no-path-deps schemas format build reset doctor clean"
	@echo "  Dev time (may update uv.lock):   setup sync lock"
	@echo "  Strict (never update uv.lock):   lock-check ci-setup reset   (fail if pyproject.toml and uv.lock disagree)"

# --- Environment and lock management ---

# First-time setup on a clean checkout. Dev time: creates or updates uv.lock if needed.
setup:
	mise install
	$(UV) venv .venv
	$(UV) sync --dev

# Dev time: bring .venv in line with pyproject.toml. Re-locks if uv.lock is stale or missing.
sync:
	$(UV) sync --dev

# Dev time: re-resolve dependencies after changing pyproject.toml, without installing.
lock:
	$(UV) lock

# Strict: fail if uv.lock does not match pyproject.toml. Never writes uv.lock.
lock-check:
	$(UV) lock --check

# Strict install for CI, release and any reproducible build. Fails if uv.lock is stale.
ci-setup:
	$(UV) sync --locked --dev

# --- Library targets ---

test:
	$(PYTHON) -m pytest -q tests

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

# The library never configures logging and never prints: it only uses logging.getLogger(__name__) with lazy arguments.
# The apps own the log events, with agentic-logging and their own catalog.
lint-logs:
	$(PYTHON) -m ruff check --select G,T20 src

# The libraries must not point at a sibling folder when they are released (see story 23). Not run in CI yet.
check-no-path-deps:
	@if grep -nE 'path *=|editable *= *true' pyproject.toml; then echo "path dependency found in pyproject.toml"; exit 1; fi

# Regenerate schemas/*.schema.json from the contract models. Review and commit the change (a test checks they are current).
schemas:
	$(PYTHON) scripts/export_schemas.py

format:
	$(PYTHON) -m ruff format src tests

# Build the wheel and sdist into dist/.
build:
	$(UV) build

# Strict: recreate .venv exactly from uv.lock. Fails if uv.lock is stale or missing.
reset:
	rm -rf .venv
	$(UV) venv .venv
	$(UV) sync --locked --dev

doctor:
	@echo "== mise ==" && mise current || true
	@echo "== python ==" && which python && python --version
	@echo "== project python ==" && $(PYTHON) --version
	@echo "== uv ==" && $(UV) --version

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
