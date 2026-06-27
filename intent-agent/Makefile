.PHONY: install run test test-unit test-integration eval format lint type-check fix check ci

install:
	uv sync --group dev

run:
	PYTHONPATH=src uv run python -m intent_agent.cli

test:
	uv run pytest

test-unit:
	uv run pytest tests/unit

test-integration:
	uv run pytest tests/integration

eval:
	uv run python tests/eval_metrics.py

format:
	uv run ruff format src tests

lint:
	uv run ruff check src tests

type-check:
	uv run mypy

fix:
	uv run ruff check --fix src tests
	uv run ruff format src tests

# Non-mutating checks (CI-safe)
check:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

ci: check test
