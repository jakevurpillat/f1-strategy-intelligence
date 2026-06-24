from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EndpointSpec:
    endpoint: str
    processed_name: str
    warehouse_table: str
    grain: str
    candidate_key: tuple[str, ...]
    required_columns: tuple[str, ...]
    fatal_if_empty: bool = True


ENDPOINT_SPECS: dict[str, EndpointSpec] = {
    "meetings": EndpointSpec(
        endpoint="meetings",
        processed_name="meetings",
        warehouse_table="dim_meeting",
        grain="One row per Formula 1 meeting / Grand Prix weekend.",
        candidate_key=("meeting_key",),
        required_columns=("meeting_key", "year"),
    ),
    "sessions": EndpointSpec(
        endpoint="sessions",
        processed_name="sessions",
        warehouse_table="dim_session",
        grain="One row per track session.",
        candidate_key=("session_key",),
        required_columns=("session_key", "meeting_key", "session_type", "year"),
    ),
    "drivers": EndpointSpec(
        endpoint="drivers",
        processed_name="drivers",
        warehouse_table="dim_driver",
        grain="One row per driver participating in a session.",
        candidate_key=("session_key", "driver_number"),
        required_columns=("session_key", "meeting_key", "driver_number"),
    ),
    "laps": EndpointSpec(
        endpoint="laps",
        processed_name="laps",
        warehouse_table="fact_lap",
        grain="One row per completed or attempted lap per driver in a session.",
        candidate_key=("session_key", "driver_number", "lap_number"),
        required_columns=("session_key", "meeting_key", "driver_number", "lap_number"),
    ),
    "stints": EndpointSpec(
        endpoint="stints",
        processed_name="stints",
        warehouse_table="fact_stint",
        grain="One row per tyre stint per driver in a session.",
        candidate_key=("session_key", "driver_number", "stint_number"),
        required_columns=("session_key", "meeting_key", "driver_number", "stint_number"),
    ),
    "pit": EndpointSpec(
        endpoint="pit",
        processed_name="pit",
        warehouse_table="fact_pit_stop",
        grain="One row per pit event per driver and lap.",
        candidate_key=("session_key", "driver_number", "lap_number"),
        required_columns=("session_key", "meeting_key", "driver_number", "lap_number"),
        fatal_if_empty=False,
    ),
    "position": EndpointSpec(
        endpoint="position",
        processed_name="position",
        warehouse_table="fact_position",
        grain="One timestamped race-position observation per driver.",
        candidate_key=("session_key", "driver_number", "date"),
        required_columns=("session_key", "meeting_key", "driver_number", "date", "position"),
    ),
    "intervals": EndpointSpec(
        endpoint="intervals",
        processed_name="intervals",
        warehouse_table="fact_interval",
        grain="One timestamped interval/gap observation per driver.",
        candidate_key=("session_key", "driver_number", "date"),
        required_columns=("session_key", "meeting_key", "driver_number", "date"),
    ),
    "weather": EndpointSpec(
        endpoint="weather",
        processed_name="weather",
        warehouse_table="fact_weather",
        grain="One timestamped weather observation for a session.",
        candidate_key=("session_key", "date"),
        required_columns=("session_key", "meeting_key", "date"),
    ),
    "race_control": EndpointSpec(
        endpoint="race_control",
        processed_name="race_control",
        warehouse_table="fact_race_control",
        grain=(
            "One race-control message event. OpenF1 does not expose a guaranteed event id, "
            "so deterministic source-row identity is included in the candidate key."
        ),
        candidate_key=("session_key", "date", "category", "message", "_source_row_hash"),
        required_columns=("session_key", "meeting_key", "date", "category", "message"),
        fatal_if_empty=False,
    ),
    "session_result": EndpointSpec(
        endpoint="session_result",
        processed_name="session_result",
        warehouse_table="fact_session_result",
        grain="One final session result row per classified driver.",
        candidate_key=("session_key", "driver_number"),
        required_columns=("session_key", "meeting_key", "driver_number"),
    ),
    "starting_grid": EndpointSpec(
        endpoint="starting_grid",
        processed_name="starting_grid",
        warehouse_table="fact_starting_grid",
        grain=(
            "One starting-grid row per driver for the grid-defining session. Sprint weekends "
            "can return multiple grid sessions for one meeting."
        ),
        candidate_key=("session_key", "driver_number"),
        required_columns=("session_key", "meeting_key", "driver_number"),
        fatal_if_empty=False,
    ),
}

INGEST_ENDPOINTS: tuple[str, ...] = (
    "drivers",
    "laps",
    "stints",
    "pit",
    "position",
    "intervals",
    "weather",
    "race_control",
    "session_result",
    "starting_grid",
)
