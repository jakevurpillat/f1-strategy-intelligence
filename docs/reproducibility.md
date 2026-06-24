# Reproducibility

Install uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Set up the project:

```bash
uv sync
uv run pytest
```

Build the cached development corpus:

```bash
uv run f1-strategy ingest-corpus --config configs/portfolio.yaml
uv run f1-strategy build-corpus --config configs/portfolio.yaml
uv run f1-strategy build-model-dataset --config configs/portfolio.yaml
uv run f1-strategy validate-model-dataset --config configs/portfolio.yaml
uv run f1-strategy evaluate-baselines --config configs/portfolio.yaml
```

CI uses `astral-sh/setup-uv`, `uv sync`, Ruff, mypy, and pytest. Tests use local
fixtures and do not require live OpenF1 access.
