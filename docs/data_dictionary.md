# Data Dictionary

Warehouse tables are built from OpenF1 data for one configured race session or a
configured multi-race corpus.
Timestamps are stored in UTC.

## dim_meeting

Grain: one row per meeting. Candidate key: `meeting_key`.

Reviewed columns include meeting name, official name, location, country,
circuit, start timestamp, GMT offset, and year.

## dim_session

Grain: one row per session. Candidate key: `session_key`.

Reviewed columns include session name/type, meeting key, start/end timestamps,
location, country, circuit, GMT offset, and year.

## dim_driver

Grain: one row per driver in a session. Candidate key: `session_key`,
`driver_number`.

Reviewed columns include driver names, acronym, team, team colour, headshot URL,
and country code when supplied by OpenF1.

## dim_driver_identity

Grain: one row per observed meeting-driver identity. Candidate key:
`meeting_key`, `driver_number`.

This table unions drivers from session participation, session results, and the
starting grid. It preserves grid-only participants such as driver 18 in the 2023
Singapore GP, where OpenF1 has a starting-grid row but no race-session driver or
result row.

## fact_lap

Grain: one row per driver lap. Candidate key: `session_key`, `driver_number`,
`lap_number`.

Reviewed columns include lap start timestamp, lap duration, sector durations,
speed trap values, and pit-out flag. Nested mini-sector arrays remain in
processed Parquet and are intentionally excluded from the warehouse.

## fact_stint

Grain: one row per driver tyre stint. Candidate key: `session_key`,
`driver_number`, `stint_number`.

Reviewed columns include lap start/end, compound, and tyre age at stint start.

## fact_pit_stop

Grain: one row per pit event per driver and lap. Candidate key: `session_key`,
`driver_number`, `lap_number`.

Reviewed columns include pit timestamp and pit duration.

## fact_position

Grain: one timestamped race-position observation per driver. Candidate key:
`session_key`, `driver_number`, `date`.

Reviewed columns include observation timestamp and position.

## fact_interval

Grain: one timestamped interval/gap observation per driver. Candidate key:
`session_key`, `driver_number`, `date`.

Reviewed columns include observation timestamp, gap to leader, and interval to
car ahead. Gaps may be numeric strings, `+1 LAP`, or null depending on OpenF1.

## fact_weather

Grain: one timestamped weather observation per session. Candidate key:
`session_key`, `date`.

Reviewed columns include air temperature, humidity, pressure, rainfall, track
temperature, wind direction, and wind speed.

## fact_race_control

Grain: one race-control message event. Candidate key: `session_key`, `date`,
`category`, `message`, `source_row_hash`.

OpenF1 does not expose a guaranteed event id, and actual responses can repeat
timestamp/category/message combinations. Deterministic source-row identity is
therefore part of the project candidate key. Reviewed columns include category,
message, flag, scope, sector, driver number, and lap number.

## fact_session_result

Grain: one result row per driver. Candidate key: `session_key`, `driver_number`.

Reviewed columns include finishing position, classification flags, laps
completed, duration, and gap to leader.

## fact_starting_grid

Grain: one starting-grid row per grid-defining session-driver. Candidate key:
`session_key`,
`driver_number`.

Reviewed columns include grid position and qualifying lap duration when supplied
by OpenF1. Actual OpenF1 responses can return the qualifying `session_key` for
this endpoint. Sprint weekends can return multiple grid sessions for one
meeting, so `meeting_key + driver_number` is not a valid corpus-wide key.

## pipeline_metadata

Grain: one raw source response used by a warehouse build.

Columns: `source_name`, `endpoint`, `request_parameters`, `source_file_path`,
`source_checksum`, `ingestion_timestamp`, `pipeline_version`,
`warehouse_build_timestamp`.

## Analytical Marts

See [sql_marts.md](sql_marts.md) for full field semantics and temporal join
rules.

- `mart_clean_race_laps`: one row per driver lap.
- `mart_driver_stints`: one row per driver stint.
- `mart_pit_stop_analysis`: one row per pit-stop event.
- `mart_compound_pace_baseline`: one row per compound and tyre-age bucket.
- `mart_race_control_periods`: one row per inferred race-control period/event.
- `mart_race_state_by_lap`: one row per driver lap, primary Phase 2 output.
- `mart_lap_pace_model_dataset`: one row per `session_key + driver_id +
  target_lap_number`, primary Phase 3A modeling dataset.
