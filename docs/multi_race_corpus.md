# Multi-Race Corpus Guide

Use the lightweight development corpus:

```bash
uv run f1-strategy discover-sessions --config configs/portfolio.yaml
uv run f1-strategy ingest-corpus --config configs/portfolio.yaml
uv run f1-strategy build-corpus --config configs/portfolio.yaml
```

The current development corpus selects four 2023 Grand Prix Race sessions:
Italy, Singapore, Japan, and Abu Dhabi. Discovery writes
`data/processed/corpus_manifest.json`
with session metadata, endpoint statuses, raw record counts, validation status,
processed status, warehouse status, and failure reason.

Use the expanded modeling corpus:

```bash
uv run f1-strategy discover-sessions --config configs/modeling.yaml
uv run f1-strategy ingest-corpus --config configs/modeling.yaml
uv run f1-strategy build-corpus --config configs/modeling.yaml
uv run f1-strategy test-marts --config configs/modeling.yaml
uv run f1-strategy build-model-dataset --config configs/modeling.yaml
uv run f1-strategy validate-model-dataset --config configs/modeling.yaml
uv run f1-strategy audit-eligibility --config configs/modeling.yaml
uv run f1-strategy evaluate-baselines --config configs/modeling.yaml
```

`configs/modeling.yaml` currently selects 24 completed Grand Prix Race sessions:
22 from 2023 plus Bahrain and Saudi Arabia 2024. Discovery filters OpenF1
`session_type=Race` records to `session_name=Race` so Sprint races are not
silently included.

Corpus ingestion is resumable. Raw cache keys include API version, endpoint, and
sorted query parameters, so reruns reuse existing artifacts. Optional event
endpoints that return 404 are recorded as empty cached responses rather than
corrupting completed sessions.

The cached offline rebuild path is:

```bash
uv run f1-strategy ingest-corpus --config configs/portfolio.yaml
uv run f1-strategy build-corpus --config configs/portfolio.yaml
uv run f1-strategy build-model-dataset --config configs/portfolio.yaml
uv run f1-strategy validate-model-dataset --config configs/portfolio.yaml
```

The expanded corpus writes `data/warehouse/corpus_coverage_report.json` with
session, circuit, driver, team, compound, wet-weather, neutralized-lap, and
failure counts.
