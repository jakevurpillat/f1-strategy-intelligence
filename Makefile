.PHONY: sync format-check lint typecheck test demo verify-release run-all

sync:
	uv sync --frozen

format-check:
	uv run ruff format --check .

lint:
	uv run ruff check .

typecheck:
	uv run mypy src

test:
	uv run pytest

demo:
	uv run f1-strategy demo

verify-release:
	uv run f1-strategy verify-release

run-all:
	uv run f1-strategy run-all --config configs/development.yaml
