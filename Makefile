.PHONY: sync format-check lint typecheck test run-all

sync:
	uv sync

format-check:
	uv run ruff format --check .

lint:
	uv run ruff check .

typecheck:
	uv run mypy src

test:
	uv run pytest

run-all:
	uv run f1-strategy run-all --config configs/development.yaml
