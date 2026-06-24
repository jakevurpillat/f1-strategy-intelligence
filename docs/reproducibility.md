# Reproducibility

Install uv with the official Astral installer:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Set up the project:

```bash
uv sync --frozen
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

Phase 3B model runs record:

- run ID and UTC timestamp
- Git commit and dirty-working-tree status
- Python version and platform
- `uv.lock` checksum
- configuration checksum
- model-dataset checksum
- feature-registry checksum
- split-manifest checksum
- random seed

Dirty working-tree runs are marked in the run manifest rather than presented as
fully reproducible. CI pins uv to version `0.8.17`, uses the committed
`uv.lock`, runs `uv sync --frozen`, and avoids live OpenF1 requests.

The Phase 3B commands are:

```bash
uv run f1-strategy benchmark-report --config configs/modeling.yaml
uv run f1-strategy audit-features --config configs/modeling.yaml
uv run f1-strategy train-boosted --config configs/modeling.yaml
uv run f1-strategy tune-boosted --config configs/modeling.yaml
uv run f1-strategy run-ablations --config configs/modeling.yaml
uv run f1-strategy evaluate-model --config configs/modeling.yaml
uv run f1-strategy explain-model --config configs/modeling.yaml
uv run f1-strategy validate-model-artifacts --config configs/modeling.yaml
```

On macOS, LightGBM may require OpenMP runtime support. If importing LightGBM
fails with a missing `libomp.dylib`, install `libomp` with Homebrew before
running the boosted-model commands.

Phase 3C uses the expanded config:

```bash
uv run f1-strategy ingest-corpus --config configs/modeling_phase3c.yaml
uv run f1-strategy build-corpus --config configs/modeling_phase3c.yaml
uv run f1-strategy build-model-dataset --config configs/modeling_phase3c.yaml
uv run f1-strategy validate-model-dataset --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-holdout-manifest --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-evaluate-robustness --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-evaluate-holdout --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-validate-artifacts --config configs/modeling_phase3c.yaml
```
