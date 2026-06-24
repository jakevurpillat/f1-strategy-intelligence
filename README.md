# F1 Strategy Intelligence Platform

The F1 Strategy Intelligence Platform is a Python data engineering and
analytical science portfolio project that turns historical Formula 1 race data
from OpenF1 into a reproducible local analytics system. It demonstrates
config-driven ingestion, immutable raw storage, Parquet processing, dimensional
DuckDB modeling, data-quality tests, leakage-safe machine-learning evaluation,
artifact governance, and a guarded historical simulator experiment. The final
release conclusion is intentionally conservative: the data platform and pace
modeling workflow work, but simulator components for pit loss, counterfactual
rejoin position, and terminal uncertainty failed the release gate, so the
project does not present strategy recommendations.

## Key Engineering Outcomes

- Built a reproducible OpenF1 ingestion pipeline with deterministic raw caching.
- Modeled a local DuckDB warehouse with dimensions, facts, and analytical marts.
- Created a leakage-safe lap-pace modeling dataset with chronological session
  splits and baseline comparisons.
- Froze and validated a conservative nonlinear pace component with serialization
  parity checks.
- Built an experimental historical replay simulator and then rejected strategy
  recommendation claims when component validation failed.
- Added release verification, offline demo, documentation, CI checks, static
  typing, linting, and test coverage.

## Architecture Diagram

```mermaid
flowchart LR
  A["OpenF1 API<br/>unofficial community data"] --> B["Immutable raw JSON<br/>fingerprinted requests"]
  B --> C["Validated Parquet<br/>endpoint-specific grains"]
  C --> D["DuckDB warehouse<br/>dimensions and facts"]
  D --> E["Analytical marts<br/>race state, stints, pit stops"]
  E --> F["Model dataset<br/>feature cutoff before target lap"]
  F --> G["Baselines and nonlinear evaluation<br/>session-aware metrics"]
  G --> H["Frozen pace artifact<br/>validated serialization"]
  H --> I["Experimental simulator diagnostics<br/>component release gate"]
```

## Data Flow

1. Configuration selects one race or a historical corpus.
2. OpenF1 responses are cached unchanged in `data/raw/` with request
   fingerprints and metadata.
3. Processed endpoint tables are written as Parquet in `data/processed/`.
4. DuckDB warehouse tables are built from reviewed SQL definitions.
5. Analytical marts combine lap, stint, pit, position, interval, weather, race
   control, grid, and result data at documented grains.
6. The modeling dataset only uses features available before the target lap
   begins.
7. Model and simulator artifacts are written under ignored warehouse artifact
   directories and validated by checksum.

## Main Warehouse Tables And Marts

```mermaid
erDiagram
  DIM_MEETING ||--o{ DIM_SESSION : contains
  DIM_SESSION ||--o{ DIM_DRIVER : has
  DIM_SESSION ||--o{ FACT_LAP : records
  DIM_SESSION ||--o{ FACT_STINT : records
  DIM_SESSION ||--o{ FACT_PIT_STOP : records
  DIM_SESSION ||--o{ FACT_POSITION : records
  DIM_SESSION ||--o{ FACT_INTERVAL : records
  DIM_SESSION ||--o{ FACT_WEATHER : records
  DIM_SESSION ||--o{ FACT_RACE_CONTROL : records
  DIM_SESSION ||--o{ FACT_SESSION_RESULT : records
  DIM_SESSION ||--o{ FACT_STARTING_GRID : records
  FACT_LAP ||--o{ MART_RACE_STATE_BY_LAP : feeds
  FACT_STINT ||--o{ MART_DRIVER_STINTS : feeds
  FACT_PIT_STOP ||--o{ MART_PIT_STOP_ANALYSIS : feeds
  MART_RACE_STATE_BY_LAP ||--o{ MART_LAP_PACE_MODEL_DATASET : feeds
```

Principal marts:

- `mart_clean_race_laps`
- `mart_driver_stints`
- `mart_pit_stop_analysis`
- `mart_compound_pace_baseline`
- `mart_race_control_periods`
- `mart_race_state_by_lap`
- `mart_lap_pace_model_dataset`

## Machine-Learning Task

The modeling task predicts:

```text
target_pace_residual_seconds
```

using only information available immediately before the target lap begins.
Absolute lap time is reconstructed as:

```text
predicted_lap_duration_seconds =
  prior_pace_anchor_seconds + predicted_pace_residual_seconds
```

The release pace component is a conservative
`HistGradientBoostingRegressor` using the approved 31-feature Feature Set D
from Phase 3C. It is treated as a pace component, not a race-strategy model.

```mermaid
flowchart LR
  A["Feature cutoff<br/>before target lap"] --> B["Leakage-safe dataset"]
  B --> C["Chronological<br/>session split"]
  C --> D["Baselines<br/>anchor, previous lap, ridge"]
  C --> E["Nonlinear models<br/>HGB and LightGBM experiments"]
  D --> F["Session-aware evaluation"]
  E --> F
  F --> G["Frozen conservative pace artifact"]
```

## Evaluation Design

- Complete sessions are split chronologically.
- Preprocessing, encoders, and baseline statistics are fit on training data only.
- Model selection uses development and validation sessions.
- Fresh holdout evaluation is performed once after model configuration is
  locked.
- Metrics include row-weighted MAE/RMSE, equally weighted session metrics,
  paired session wins/losses, confidence intervals, and artifact
  serialization checks.

## Verified Results

| Area | Metric | Verified result |
| --- | --- | --- |
| Data engineering | Sessions processed | 35 race sessions |
| Data engineering | Fact-lap count | 39,074 rows |
| Data engineering | Model-dataset count | 39,074 rows |
| Data engineering | Residual-eligible targets | 20,202 rows |
| Data engineering | Data-quality status | Mart tests pass; model leakage checks pass |
| Data engineering | Idempotency status | Cached one-race workflow reruns from raw fingerprints |
| Modeling | Chronological split | Complete-session chronological split |
| Modeling | Strongest simple baseline | Previous valid lap, fresh-holdout MAE `0.680196s` |
| Modeling | Selected nonlinear pace component | Conservative HGB, fresh-holdout MAE `0.721094s` |
| Modeling | Anchor comparison | HGB beat zero-residual anchor on 8 of 8 sessions |
| Modeling | Previous-lap comparison | HGB won 4 and lost 4 sessions versus previous lap |
| Modeling | Serialization | Clean-process Phase 3C validation passed |
| Simulator diagnostics | Accounting oracle | Max absolute error `1.82e-12s` |
| Simulator diagnostics | Frozen-model parity | Passed, max prediction delta `0.0s` |
| Simulator diagnostics | Counterfactual rejoin MAE | `9.0722` positions |
| Simulator diagnostics | Pit-loss error | Median absolute `0.6000s`; mean absolute `114.7834s` |
| Simulator diagnostics | Uncertainty coverage | `0.0` in Phase 4C calibration audit |
| Simulator diagnostics | Readiness decision | Release gate failed; no recommendation UI |

## Simulator Experiment And Release Gate

The simulator is an experimental historical replay system. It simulates one
selected driver's future laps with the frozen pace component while competitors
remain observed historical trajectories. It does not predict competitor
responses, safety cars, mechanical failures, or live race decisions.

```mermaid
flowchart TD
  A["Frozen Phase 3C pace model"] --> B["Recursive rollout"]
  C["Pit-loss component"] --> F["Component validation"]
  D["Observed competitor replay"] --> F
  B --> F
  E["Uncertainty interval"] --> F
  F --> G{"Release gate"}
  G -->|failed| H["No strategy recommendation UI"]
  G -->|requires fixes| I["Pit loss, rejoin, uncertainty"]
```

Release-gate result:

- Accounting and frozen-model parity checks passed.
- Pit-loss estimation failed robustness checks because outliers dominate mean
  error.
- Counterfactual rejoin prediction was not directionally reliable enough.
- Terminal uncertainty intervals were under-calibrated.
- No fresh simulator holdout was available in the cached corpus.

The simulator is therefore documented as an engineering experiment, not a
strategy recommender.

## Reproducibility Instructions

Install dependencies:

```bash
uv sync --frozen
```

Run the offline portfolio demo:

```bash
uv run f1-strategy demo
```

Run release verification:

```bash
uv run f1-strategy verify-release
```

Run quality checks:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

Run the one-race workflow:

```bash
uv run f1-strategy run-all --config configs/development.yaml
```

Run cached corpus and modeling checks:

```bash
uv run f1-strategy build-corpus --config configs/portfolio.yaml
uv run f1-strategy build-model-dataset --config configs/modeling.yaml
uv run f1-strategy test-marts --config configs/portfolio.yaml
uv run f1-strategy validate-model-dataset --config configs/modeling.yaml
```

## Repository Structure

```text
src/f1_strategy/
  config/        Pydantic settings and YAML loading
  ingestion/     OpenF1 client, raw caching, corpus ingestion
  validation/    endpoint and processed-data quality checks
  warehouse/     DuckDB tables and analytical marts
  modeling/      dataset, baselines, Phase 3B/3C modeling
  simulation/    guarded replay simulator and component diagnostics
  release.py     offline demo and release verification
tests/
  unit/ integration/ fixtures/
sql/
  staging/ marts/
configs/
docs/
data/
  raw/ processed/ warehouse/   ignored except .gitkeep
```

## Example CLI Commands

```bash
uv run f1-strategy ingest --config configs/development.yaml
uv run f1-strategy validate --config configs/development.yaml
uv run f1-strategy build-warehouse --config configs/development.yaml
uv run f1-strategy build-marts --config configs/development.yaml
uv run f1-strategy test-marts --config configs/portfolio.yaml
uv run f1-strategy benchmark-report --config configs/modeling.yaml
uv run f1-strategy audit-features --config configs/modeling.yaml
uv run f1-strategy phase3c-validate-artifacts --config configs/modeling.yaml
uv run f1-strategy phase4c-feature-parity --config configs/simulation.yaml
uv run f1-strategy phase4c-component-gates --config configs/simulation.yaml
uv run f1-strategy release-manifest
```

## Testing And Data-Quality Controls

- Endpoint-specific candidate keys and duplicate checks.
- Pandera and custom validation for identifiers, lap numbers, positions,
  timestamps, pit durations, and referential consistency.
- Mart grain tests for every analytical mart.
- Leakage tests for model-dataset feature timing.
- Model serialization round-trip validation.
- Simulator component parity and release-gate checks.
- CI runs uv sync, Ruff format, Ruff lint, mypy, pytest, and release
  verification.
- Project-owned warnings are treated as test failures; a narrow third-party
  joblib/NumPy deprecation warning is documented and filtered.

## Limitations

- OpenF1 is an unofficial community data source and can contain missing,
  delayed, or inconsistent observations.
- The pace component is not consistently better than the previous-valid-lap
  baseline.
- Simulator competitor behavior is replayed from history, not predicted.
- Pit-loss and counterfactual rejoin components are not reliable enough for
  strategy ranking.
- The system is not suitable for live race operations.

## Future Work

- Improve pit-loss target construction and exclude timing-disrupted stops.
- Improve rejoin-clock alignment, lapped-car handling, and traffic features.
- Build component-specific uncertainty intervals for pace, pit loss, traffic,
  and rejoin position.
- Expand the cached corpus before declaring another fresh simulator holdout.
- Add a dashboard only after the simulator passes component release gates.

## Data-Source Attribution

OpenF1 is an unofficial, community-maintained Formula 1 data API. This project
uses OpenF1 for educational, non-commercial analysis and preserves source
attribution in raw metadata and warehouse provenance.

## License

Project code and documentation are released under the MIT License. The license
does not grant rights to redistribute third-party Formula 1 data, OpenF1 API
responses, trademarks, team marks, driver likenesses, or other external data.
