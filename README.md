# F1 Strategy Intelligence Platform

The project is a staged Formula 1 data engineering and analytical science
portfolio project. Phase 1 established one-race OpenF1 ingestion and a local
warehouse; Phase 3A/3A.5 adds a leakage-safe multi-race modeling corpus and
transparent baselines; Phase 3B/3C adds disciplined residual modeling and
model-artifact governance; Phase 4A adds a guarded historical replay simulator;
Phase 4B/4C audit simulator errors and component readiness.

OpenF1 is an unofficial, community-maintained Formula 1 data API. This project
uses OpenF1 for educational, non-commercial analysis and preserves source
attribution in raw metadata and the DuckDB `pipeline_metadata` table.

## Scope

Implemented:

- Config-driven historical Grand Prix race ingestion
- Immutable raw JSON responses with canonical request fingerprints
- Processed Parquet datasets
- Endpoint-specific validation checks
- Local DuckDB warehouse tables
- Analytical strategy marts and mart data-quality tests
- Leakage-safe modeling corpus and baseline benchmark
- Feature audit, boosted residual models, rolling-origin tuning, ablations, and
  model-card artifacts
- Guarded semi-counterfactual historical strategy replay for one selected driver
- Simulator component audits for frozen-model parity, recursive drift, pit-loss
  robustness, rejoin reconstruction, candidate feasibility, fallback behavior,
  and uncertainty calibration
- CLI commands, tests, linting, typing, and CI

Not implemented:

- Streamlit or dashboarding
- Cloud orchestration
- Live-race prediction or automated deployment
- Safety-car forecasting, mechanical-failure modeling, or live race operations

## Setup

```bash
uv sync
```

## Run

The default config targets the completed 2023 Singapore Grand Prix Race session.
Session discovery fails if the configured meeting/session filters return zero or
multiple rows.

```bash
uv run f1-strategy ingest --config configs/development.yaml
uv run f1-strategy validate --config configs/development.yaml
uv run f1-strategy build-warehouse --config configs/development.yaml
uv run f1-strategy run-all --config configs/development.yaml
uv run f1-strategy build-marts --config configs/development.yaml
uv run f1-strategy test-marts --config configs/development.yaml
uv run f1-strategy discover-sessions --config configs/portfolio.yaml
uv run f1-strategy ingest-corpus --config configs/portfolio.yaml
uv run f1-strategy build-corpus --config configs/portfolio.yaml
uv run f1-strategy build-model-dataset --config configs/portfolio.yaml
uv run f1-strategy validate-model-dataset --config configs/portfolio.yaml
uv run f1-strategy evaluate-baselines --config configs/portfolio.yaml
uv run f1-strategy benchmark-report --config configs/modeling.yaml
uv run f1-strategy audit-features --config configs/modeling.yaml
uv run f1-strategy train-boosted --config configs/modeling.yaml
uv run f1-strategy tune-boosted --config configs/modeling.yaml
uv run f1-strategy run-ablations --config configs/modeling.yaml
uv run f1-strategy evaluate-model --config configs/modeling.yaml
uv run f1-strategy explain-model --config configs/modeling.yaml
uv run f1-strategy validate-model-artifacts --config configs/modeling.yaml
uv run f1-strategy build-simulation-dataset --config configs/simulation.yaml
uv run f1-strategy validate-simulation-dataset --config configs/simulation.yaml
uv run f1-strategy estimate-pit-loss --config configs/simulation.yaml
uv run f1-strategy simulate-strategy --config configs/simulation.yaml --session-key 7953 --driver-number 1 --decision-lap 3
uv run f1-strategy backtest-simulator --config configs/simulation.yaml
uv run f1-strategy evaluate-simulator-test --config configs/simulation.yaml
uv run f1-strategy validate-simulator-artifacts --config configs/simulation.yaml
uv run f1-strategy phase4b-time-spec --config configs/simulation.yaml
uv run f1-strategy phase4b-build-dataset --config configs/simulation.yaml
uv run f1-strategy phase4b-accounting-oracle --config configs/simulation.yaml
uv run f1-strategy phase4b-error-decomposition --config configs/simulation.yaml
uv run f1-strategy phase4b-rollout-comparison --config configs/simulation.yaml
uv run f1-strategy phase4b-pit-loss-validation --config configs/simulation.yaml
uv run f1-strategy phase4b-rejoin-evaluation --config configs/simulation.yaml
uv run f1-strategy phase4b-competitor-validation --config configs/simulation.yaml
uv run f1-strategy phase4b-candidate-support --config configs/simulation.yaml
uv run f1-strategy phase4b-fallback-audit --config configs/simulation.yaml
uv run f1-strategy phase4b-traffic-sensitivity --config configs/simulation.yaml
uv run f1-strategy phase4b-uncertainty-validation --config configs/simulation.yaml
uv run f1-strategy phase4b-ranking-stability --config configs/simulation.yaml
uv run f1-strategy phase4b-fresh-holdout --config configs/simulation.yaml
uv run f1-strategy phase4c-feature-parity --config configs/simulation.yaml
uv run f1-strategy phase4c-teacher-forced-parity --config configs/simulation.yaml
uv run f1-strategy phase4c-lap-type-policy --config configs/simulation.yaml
uv run f1-strategy phase4c-recursive-state-audit --config configs/simulation.yaml
uv run f1-strategy phase4c-recursive-ablations --config configs/simulation.yaml
uv run f1-strategy phase4c-pit-loss-outliers --config configs/simulation.yaml
uv run f1-strategy phase4c-pit-loss-estimator --config configs/simulation.yaml
uv run f1-strategy phase4c-pit-transition --config configs/simulation.yaml
uv run f1-strategy phase4c-rejoin-oracles --config configs/simulation.yaml
uv run f1-strategy phase4c-counterfactual-rejoin --config configs/simulation.yaml
uv run f1-strategy phase4c-candidate-feasibility --config configs/simulation.yaml
uv run f1-strategy phase4c-fallback-classification --config configs/simulation.yaml
uv run f1-strategy phase4c-uncertainty-calibration --config configs/simulation.yaml
uv run f1-strategy phase4c-component-gates --config configs/simulation.yaml
uv run f1-strategy phase4c-validate-artifacts --config configs/simulation.yaml
```

Use `--force` to overwrite existing raw and processed outputs for the same
canonical request fingerprint.

## Quality Commands

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

Install uv from a fresh machine with the official installer or package manager
documented by Astral:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

## Data Layout

Raw responses:

```text
data/raw/openf1/year=YYYY/meeting_key=XXXX/session_key=YYYY/endpoint=name/<fingerprint>.json
data/raw/openf1/year=YYYY/meeting_key=XXXX/session_key=YYYY/endpoint=name/<fingerprint>.metadata.json
```

Processed Parquet:

```text
data/processed/openf1/year=YYYY/meeting_key=XXXX/session_key=YYYY/<endpoint>.parquet
```

Warehouse:

```text
data/warehouse/f1_strategy.duckdb
```

## Endpoint Grain and Candidate Keys

The pipeline validates duplicates with endpoint-specific candidate keys:

| Dataset | Grain | Candidate key |
| --- | --- | --- |
| meetings / dim_meeting | One row per meeting | `meeting_key` |
| sessions / dim_session | One row per session | `session_key` |
| drivers / dim_driver | One row per session-driver | `session_key`, `driver_number` |
| dim_driver_identity | One row per meeting-driver identity observed in drivers, result, or grid | `meeting_key`, `driver_number` |
| laps / fact_lap | One row per driver lap | `session_key`, `driver_number`, `lap_number` |
| stints / fact_stint | One row per driver tyre stint | `session_key`, `driver_number`, `stint_number` |
| pit / fact_pit_stop | One row per driver pit event lap | `session_key`, `driver_number`, `lap_number` |
| position / fact_position | One timestamped driver position observation | `session_key`, `driver_number`, `date` |
| intervals / fact_interval | One timestamped driver interval observation | `session_key`, `driver_number`, `date` |
| weather / fact_weather | One timestamped session weather observation | `session_key`, `date` |
| race_control / fact_race_control | One race-control message event | `session_key`, `date`, `category`, `message`, `_source_row_hash` |
| session_result / fact_session_result | One result row per classified driver | `session_key`, `driver_number` |
| starting_grid / fact_starting_grid | One starting-grid row per grid-defining session-driver | `session_key`, `driver_number` |

OpenF1 does not expose a guaranteed event id for race-control messages; the
listed race-control key includes deterministic source-row identity because
actual responses can repeat timestamp/category/message combinations.

For `starting_grid`, actual OpenF1 responses can return the qualifying
`session_key` rather than the race `session_key`. Sprint weekends can return
multiple grid sessions for one meeting, so the processed candidate key is
`session_key + driver_number`.

The default Singapore 2023 race has 19 race-session drivers/results and 20
starting-grid rows. Driver 18 is preserved as a grid-only identity in
`dim_driver_identity`.

## Phase 2 Marts

Analytical marts are documented in [docs/sql_marts.md](docs/sql_marts.md):

- `mart_clean_race_laps`
- `mart_driver_stints`
- `mart_pit_stop_analysis`
- `mart_compound_pace_baseline`
- `mart_race_control_periods`
- `mart_race_state_by_lap`

The primary mart, `mart_race_state_by_lap`, has exactly one row per
`session_key + driver_number + lap_number`.

## Phase 3A/3A.5

Phase 3A adds a multi-race corpus, cross-race identity tables, a leakage-safe
lap-pace modeling dataset, chronological session splits, and transparent
baselines. Phase 3A.5 expands the default modeling corpus to 24 completed Grand
Prix Race sessions from 2023-2024 and changes the target to a residual against
strictly prior in-session pace. It does not add boosted models, simulation, or a
dashboard. See:

- [docs/identity_model.md](docs/identity_model.md)
- [docs/multi_race_corpus.md](docs/multi_race_corpus.md)
- [docs/modeling_dataset.md](docs/modeling_dataset.md)
- [docs/leakage_prevention.md](docs/leakage_prevention.md)
- [docs/baseline_evaluation.md](docs/baseline_evaluation.md)
- [docs/reproducibility.md](docs/reproducibility.md)

## Phase 3B

Phase 3B predicts `target_pace_residual_seconds` using only information
available immediately before the target lap begins. Absolute predictions are
reconstructed as:

```text
predicted_lap_duration_seconds =
  prior_pace_anchor_seconds + predicted_pace_residual_seconds
```

The current selected LightGBM model did not pass the final success gate: it
improved mean session MAE and won 2 of 3 test sessions versus the
zero-residual anchor, but its row-weighted reconstructed absolute MAE was worse
than the anchor. The project therefore does not yet proceed to uncertainty
models, strategy simulation, or dashboarding.

See:

- [docs/boosted_model_design.md](docs/boosted_model_design.md)
- [docs/feature_audit_report.md](docs/feature_audit_report.md)
- [docs/rolling_origin_validation_report.md](docs/rolling_origin_validation_report.md)
- [docs/ablation_report.md](docs/ablation_report.md)
- [docs/final_model_evaluation_report.md](docs/final_model_evaluation_report.md)
- [docs/model_card.md](docs/model_card.md)

## Phase 3C

Phase 3C expands the corpus with later 2024 races, labels the old Phase 3B test
set as historical observed data, and creates a fresh chronological holdout. It
selects a conservative HistGradientBoosting residual model with feature set D,
residual shrinkage, and deterministic fallbacks.

The fresh holdout result supports an initial Phase 4 pace component with
guardrails: the model beats the zero-residual anchor on all residual-eligible
fresh holdout sessions, but it is only roughly competitive with the previous-lap
baseline. It is still not a complete strategy model.

```bash
uv run f1-strategy phase3c-holdout-manifest --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-audit-lightgbm --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-audit-tuning --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-evaluate-robustness --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-evaluate-holdout --config configs/modeling_phase3c.yaml
uv run f1-strategy phase3c-validate-artifacts --config configs/modeling_phase3c.yaml
```

See:

- [docs/phase3b_failure_analysis.md](docs/phase3b_failure_analysis.md)
- [docs/tuning_objective_audit.md](docs/tuning_objective_audit.md)
- [docs/fresh_holdout_protocol.md](docs/fresh_holdout_protocol.md)
- [docs/conservative_model_design.md](docs/conservative_model_design.md)
- [docs/shrinkage_clipping_fallback_report.md](docs/shrinkage_clipping_fallback_report.md)
- [docs/robustness_evaluation_report.md](docs/robustness_evaluation_report.md)
- [docs/phase3c_fresh_holdout_report.md](docs/phase3c_fresh_holdout_report.md)
- [docs/phase3c_model_card.md](docs/phase3c_model_card.md)
- [docs/strategy_simulation_readiness.md](docs/strategy_simulation_readiness.md)

## Phase 4C

Phase 4C does not add a dashboard or expand simulator scope. It introduces
component-correction diagnostics and a hard component gate. The frozen Phase 3C
model parity checks pass exactly, but the simulator is not cleared for strategy
ranking: pit-loss estimation remains too fragile, uncertainty intervals are
under-calibrated, and the cached corpus has no fresh simulator holdout beyond
the already observed sessions.

See:

- [docs/phase4c_component_validation.md](docs/phase4c_component_validation.md)
- [docs/phase4c_component_readiness_decision.md](docs/phase4c_component_readiness_decision.md)

## Phase 4A

Phase 4A is a guarded historical replay simulator. Given a historical race,
selected driver, decision lap, candidate pit lap, and next dry compound, it
simulates the selected driver's future laps with the frozen Phase 3C pace
component while replaying all competitors from observed historical trajectories.

The simulator is semi-counterfactual only: competitor behavior is historically
replayed, not predicted; alternative strategy outcomes are model-based
estimates, not causal facts; historical future weather/race-control information
is used only in `historical_replay` mode; traffic and overtaking are simplified.
The project remains educational and is not suitable for live race operations.

See:

- [docs/simulator_architecture.md](docs/simulator_architecture.md)
- [docs/simulation_contract.md](docs/simulation_contract.md)
- [docs/pit_loss_methodology.md](docs/pit_loss_methodology.md)
- [docs/competitor_replay_methodology.md](docs/competitor_replay_methodology.md)
- [docs/strategy_rules.md](docs/strategy_rules.md)
- [docs/uncertainty_methodology.md](docs/uncertainty_methodology.md)
- [docs/simulator_evaluation_report.md](docs/simulator_evaluation_report.md)

## Phase 4B

Phase 4B diagnoses Phase 4A replay drift. It formalizes simulation time
semantics, adds a historical accounting oracle, decomposes replay error,
compares teacher-forced and recursive rollout, validates pit loss and rejoin
position estimates, audits candidate support and fallback behavior, and checks
traffic/ranking/uncertainty stability.

The historical accounting oracle passes, which means the large replay errors
are not explained by a basic clock-origin mismatch. The simulator is still not
dashboard-ready: recursive drift, rejoin-position error, candidate support, and
uncertainty calibration remain too weak for honest comparative visualization.

See:

- [docs/simulation_time_specification.md](docs/simulation_time_specification.md)
- [docs/phase4a_failure_analysis.md](docs/phase4a_failure_analysis.md)
- [docs/replay_error_decomposition_report.md](docs/replay_error_decomposition_report.md)
- [docs/teacher_forced_vs_recursive_report.md](docs/teacher_forced_vs_recursive_report.md)
- [docs/replay_baseline_report.md](docs/replay_baseline_report.md)
- [docs/pit_loss_validation_report.md](docs/pit_loss_validation_report.md)
- [docs/rejoin_position_evaluation.md](docs/rejoin_position_evaluation.md)
- [docs/competitor_replay_validation.md](docs/competitor_replay_validation.md)
- [docs/candidate_support_report.md](docs/candidate_support_report.md)
- [docs/fallback_report.md](docs/fallback_report.md)
- [docs/traffic_sensitivity_report.md](docs/traffic_sensitivity_report.md)
- [docs/uncertainty_validation_report.md](docs/uncertainty_validation_report.md)
- [docs/ranking_stability_report.md](docs/ranking_stability_report.md)
- [docs/fresh_simulator_holdout_protocol.md](docs/fresh_simulator_holdout_protocol.md)
- [docs/dashboard_readiness_decision.md](docs/dashboard_readiness_decision.md)

## Raw Caching

Raw cache fingerprints are SHA-256 hashes over:

- API version
- Endpoint
- Sorted query parameters

Different filters for the same endpoint therefore write separate raw files and
metadata. Re-running without `--force` reuses matching cached raw responses and
does not make another API call.
