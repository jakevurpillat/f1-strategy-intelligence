# Phase 1 Audit

Audit date: 2026-06-23.

## Driver, Result, and Starting-Grid Counts

For the default 2023 Singapore Grand Prix race:

- `dim_driver`: 19 race-session participants returned by OpenF1 `drivers?session_key=9165`
- `fact_session_result`: 19 race-session result rows
- `fact_starting_grid`: 20 grid rows from `starting_grid?meeting_key=1219`

The extra grid participant is driver number `18`, Lance Stroll. OpenF1 preserves
the grid entry even though the driver did not participate in the race session and
there is no race-session `drivers` or `session_result` row.

Correction: `dim_driver` remains the race-session participation dimension, and a
new `dim_driver_identity` table represents every driver number observed in
drivers, session results, or the starting grid. Grid-only identities are
preserved with `is_identity_detail_missing=true` when OpenF1 does not provide
race-session driver details.

No valid starting-grid row is dropped. Analytical joins that need grid coverage
must join through `meeting_key + driver_number` and avoid inner-joining grid rows
to race-session results.

## Validation Warnings

The current validation report contains five warnings and zero fatal failures.

| Dataset | Column | Rows | Candidate key component? | Identity policy | Warehouse representation |
| --- | ---: | ---: | --- | --- | --- |
| `laps` | `date_start` | 4 | No | Candidate key remains `session_key + driver_number + lap_number` | `fact_lap.date_start_utc` is null; marts preserve rows and mark invalid reason `missing_lap_start_timestamp` |
| `intervals` | `date` | 28 | Yes | `_source_row_hash` provides deterministic row identity for null-key rows | `fact_interval.date_utc` is null and `source_row_hash` is populated |
| `intervals` | candidate key | 28 | Yes | Null natural-key components are warnings only when `_source_row_hash` is present and unique | Rows are preserved; timestamp as-of joins ignore null timestamps |
| `race_control` | `date` | 2 | Yes | `_source_row_hash` provides deterministic event identity | `fact_race_control.date_utc` is null and `source_row_hash` is populated |
| `race_control` | candidate key | 2 | Yes | Null natural-key components are warnings only when `_source_row_hash` is present and unique | Rows are preserved; period inference marks missing timestamp as low confidence |

Sample affected rows:

- `laps`: driver 24 lap 1, driver 24 lap 16, driver 14 lap 28, driver 63 lap 55.
- `intervals`: null-date rows include drivers 24, 63, 31, 44, 16, 27, 10, 2, 77, and 4.
- `race_control`: `SESSION STARTED` lap 1 and `SESSION FINISHED` lap 62 have null dates.

Uniqueness is still guaranteed for normal natural-key rows. For rows where the
natural key is incomplete, the warehouse preserves `source_row_hash` and mart
logic does not use those rows in timestamp as-of joins.

## Idempotency Semantics

Raw cache identity is a canonical fingerprint over API version, endpoint, and
sorted query parameters. Metadata stores request fingerprint, response checksum,
record count, endpoint, parameters, source path, and ingestion timestamp.

`pipeline_metadata` represents unique source artifacts used in the current
warehouse build. Rebuilding the warehouse replaces the table; it does not append
pipeline-execution rows or create duplicate provenance records.

Second cached executions should show only `openf1_cache_hit` log events for
endpoint retrieval. Processed files are self-healed from cached raw files when
the processed schema adds required provenance columns.

## Reproducibility

CI installs uv with `astral-sh/setup-uv`, uses Python 3.12, runs `uv sync`, and
then runs formatting checks, linting, type checking, and pytest. Tests use local
fixtures and mocked clients, so CI does not require live OpenF1 access.
