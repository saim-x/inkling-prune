.PHONY: sync lint format typecheck test cov check inspect-synthetic clean

sync:
	uv sync --extra dev

lint:
	uv run ruff check src tests eval benchmarks

format:
	uv run ruff format src tests eval benchmarks

typecheck:
	uv run mypy src

test:
	uv run pytest

cov:
	uv run pytest --cov=inkling_prune --cov-report=term-missing

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage dist build
