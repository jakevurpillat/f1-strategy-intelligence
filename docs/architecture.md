# Architecture

This Phase 1 MVP has three local data layers.

## Raw Layer

The raw layer stores each successful OpenF1 response unchanged as JSON. Each raw
file is paired with metadata containing source name, endpoint, sorted request
parameters, request fingerprint, response checksum, record count, response
status, ingestion timestamp, and source file path.

The raw layer is immutable by default. Existing raw files are reused unless
`--force` is supplied.

## Processed Layer

The processed layer converts each endpoint response into a tabular Parquet file.
Timestamp-like columns such as `date`, `date_start`, and `date_end` are
standardized to UTC. Nested OpenF1 fields, such as lap mini-sector arrays, are
preserved as JSON strings in Parquet and are not silently dropped.

Unexpected columns are preserved in Parquet. The warehouse only selects reviewed
columns.

## Validation

Validation checks include:

- Required identifier columns
- Endpoint-specific duplicate candidate keys
- Invalid lap numbers
- Impossible positions
- Negative pit durations
- Invalid timestamps
- Empty required datasets
- Session-to-meeting referential integrity
- Lap-to-driver referential integrity

Failures are written to `validation_report.json` with fatal and warning
severity. Sparse endpoints such as `race_control` and `starting_grid` can be
warnings when empty for a given session.

## Warehouse

The warehouse is a local DuckDB database. Python registers reviewed processed
columns as source views, and SQL files in `sql/marts` create the dimensional and
fact tables. This avoids creating warehouse tables directly from unreviewed
DataFrames while still preserving all raw and processed source fields upstream.

`pipeline_metadata` stores source provenance and warehouse build timestamps.

## Analytical Marts

Phase 2 adds reviewed SQL marts in `sql/marts/strategy_marts.sql`. Marts are
built after the warehouse and tested with executable assertions through:

```bash
uv run f1-strategy build-marts --config configs/development.yaml
uv run f1-strategy test-marts --config configs/development.yaml
```

Temporal joins use backward as-of lookups or documented range overlap logic.
Marts assert their grains after build and avoid many-to-many joins that multiply
driver-lap rows.

## Modeling Layer

Phase 3A builds `mart_lap_pace_model_dataset` inside DuckDB and writes local
baseline artifacts under `data/warehouse/model_artifacts`. Baseline fitting uses
chronological session-level splits and training-only preprocessing.

Phase 3B adds an offline modeling layer on top of that dataset. It reads the
approved feature manifest, filters to residual-eligible rows, fits preprocessing
on training sessions only, tunes LightGBM on chronological complete-session
rolling-origin folds, and evaluates exactly once on the untouched test sessions.
The modeling layer writes versioned run directories under
`data/warehouse/model_artifacts/phase3b/` with run metadata, predictions,
metrics, selected parameters, explainability diagnostics, a model card, and
serialization validation.

Boosted models remain local artifacts only. There is no simulator, dashboard,
cloud job runner, live predictor, or deployment path in Phase 3B.

Phase 3C adds robustness analysis and a fresh chronological holdout. It writes
artifacts under `data/warehouse/model_artifacts/phase3c/`, including the
holdout manifest, failure audit, tuning-objective audit, robustness search,
locked candidate, fresh holdout predictions, and clean-process serialization
validation. Phase 3C still does not add the strategy simulator or dashboard.
