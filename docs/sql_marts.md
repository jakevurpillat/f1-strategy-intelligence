# SQL Mart Documentation

All marts are built by `uv run f1-strategy build-marts --config configs/development.yaml`
from the local DuckDB warehouse.

## Temporal Join Rules

`mart_clean_race_laps` uses explicit backward as-of lookups:

- Position: latest `fact_position.date_utc <= lap_end_timestamp`, tolerance 2 minutes, tie broken by latest timestamp.
- Intervals: latest `fact_interval.date_utc <= lap_end_timestamp`, tolerance 2 minutes, tie broken by latest timestamp and `source_row_hash`.
- Weather: latest `fact_weather.date_utc <= lap_start_timestamp`, tolerance 10 minutes, tie broken by latest timestamp.
- Race-control periods: range overlap between lap start/end and inferred period start/end. Open-ended periods remain uncertain.

When no acceptable temporal observation exists, the mart field is null. All
temporal features are backward-looking or current-lap summaries and are safe for
end-of-lap analysis. Pre-lap modeling must exclude fields only known after lap
completion, such as current lap duration and end-of-lap position.

## mart_clean_race_laps

Purpose: one reviewed row per driver lap for pace analysis.

Grain and key: `session_key + driver_number + lap_number`.

Sources: `fact_lap`, `fact_stint`, `fact_pit_stop`, `fact_position`,
`fact_interval`, `fact_weather`, `mart_race_control_periods`.

Invalid laps are preserved and marked. A lap is invalid for clean-lap modeling
when it has missing start/duration, duration outside 60-180 seconds, pit in/out,
safety car, virtual safety car, or red-flag/suspension influence.

## mart_driver_stints

Purpose: descriptive stint-level pace summaries.

Grain and key: `session_key + driver_number + stint_number`.

Sources: `mart_clean_race_laps`.

The pace-change field is descriptive only. It must not be described as pure tyre
degradation because fuel burn, traffic, track evolution, weather, and driver
behavior are confounders.

Every source stint is preserved. Stints with missing or invalid lap ranges, or
with no matching laps, receive `has_matching_laps`, `summary_available`, and
`quality_reason` fields rather than disappearing from the mart.

## mart_pit_stop_analysis

Purpose: pit-event context for pit-loss estimation.

Grain and key: `session_key + driver_number + pit_lap + source_row_hash`.

Sources: `fact_pit_stop`, `mart_clean_race_laps`, `fact_stint`.

OpenF1 documents `lane_duration` as pit-lane time, `pit_duration` as deprecated
and equivalent to `lane_duration`, and `stop_duration` as stationary stop time
available only from the 2024 US GP onward. This mart does not label stationary
stop duration as total pit-lane loss.

When source stint ranges overlap a pit lap, the mart picks one before/after
stint deterministically to avoid join fan-out while preserving the source pit
event row.

## mart_compound_pace_baseline

Purpose: robust descriptive compound pace baselines for later modeling.

Grain and key: `session_key + compound + tyre_age_bucket_start`.

Sources: `mart_clean_race_laps`.

Only valid green-flag laps are used. Buckets with fewer than five observations
are marked `low_sample`. This is not a causal degradation model.

## mart_race_control_periods

Purpose: convert race-control point messages into uncertain event periods.

Grain and key: `session_key + period_type + source_row_hash`.

Sources: `fact_race_control`.

When the source only provides partial evidence, period boundaries are inferred
and `quality_flag` records the uncertainty. Exact boundaries are not invented.

## mart_race_state_by_lap

Purpose: one row per driver lap with race state and leakage-aware rolling pace
features.

Grain and key: `session_key + driver_number + lap_number`.

Sources: `mart_clean_race_laps`, `fact_session_result`.

Rolling pace features use only lap N and earlier for a row representing the end
of lap N. Final position and finish status are included for evaluation/reporting
only and must not be used as predictor inputs.

## mart_lap_pace_model_dataset

Purpose: leakage-safe lap-pace modeling dataset.

Grain and key: `session_key + driver_id + target_lap_number`.

Prediction timestamp: immediately before target lap N begins. Predictor fields
use only observations available at or before `feature_cutoff_timestamp`. The
primary target is a residual against a strictly prior in-session pace anchor.
Target duration and target sectors are not predictor columns.
