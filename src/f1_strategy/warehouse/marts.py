from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from f1_strategy.config.settings import AppConfig
from f1_strategy.warehouse.builder import warehouse_path

MART_TABLES: tuple[str, ...] = (
    "mart_clean_race_laps",
    "mart_driver_stints",
    "mart_pit_stop_analysis",
    "mart_compound_pace_baseline",
    "mart_race_control_periods",
    "mart_race_state_by_lap",
)

MART_KEYS: dict[str, tuple[str, ...]] = {
    "mart_clean_race_laps": ("session_key", "driver_number", "lap_number"),
    "mart_driver_stints": ("session_key", "driver_number", "stint_number"),
    "mart_pit_stop_analysis": ("session_key", "driver_number", "pit_lap", "source_row_hash"),
    "mart_compound_pace_baseline": (
        "session_key",
        "compound",
        "tyre_age_bucket_start",
    ),
    "mart_race_control_periods": ("session_key", "period_type", "source_row_hash"),
    "mart_race_state_by_lap": ("session_key", "driver_number", "lap_number"),
}


@dataclass(frozen=True)
class MartTestResult:
    check_name: str
    passed: bool
    detail: str


def _read_strategy_sql() -> str:
    return (Path("sql") / "marts" / "strategy_marts.sql").read_text(encoding="utf-8")


def build_marts(config: AppConfig) -> Path:
    path = warehouse_path(config)
    with duckdb.connect(str(path)) as connection:
        connection.execute(_read_strategy_sql())
    return path


def _scalar(connection: duckdb.DuckDBPyConnection, sql: str) -> int | float | None:
    row = connection.execute(sql).fetchone()
    if row is None:
        return None
    value = row[0]
    if value is None:
        return None
    if isinstance(value, int | float):
        return value
    return int(value)


def _table_count(connection: duckdb.DuckDBPyConnection, table: str) -> int:
    row = connection.execute(f'select count(*) from "{table}"').fetchone()  # noqa: S608
    if row is None:
        raise ValueError(f"Could not count table {table}")
    return int(row[0])


def _duplicate_count(
    connection: duckdb.DuckDBPyConnection, table: str, key: tuple[str, ...]
) -> int:
    columns = ", ".join(key)
    sql = f"""
        select count(*) from (
            select {columns}, count(*) as row_count
            from "{table}"
            group by {columns}
            having count(*) > 1
        )
    """  # noqa: S608
    row = connection.execute(sql).fetchone()
    return int(row[0]) if row is not None else 0


def run_mart_tests(config: AppConfig) -> list[MartTestResult]:
    path = warehouse_path(config)
    results: list[MartTestResult] = []
    with duckdb.connect(str(path), read_only=True) as connection:
        for table, key in MART_KEYS.items():
            duplicates = _duplicate_count(connection, table, key)
            results.append(
                MartTestResult(
                    f"{table}_grain_unique",
                    duplicates == 0,
                    f"duplicate key groups={duplicates}",
                )
            )
            null_predicates = " or ".join(f"{column} is null" for column in key)
            null_count = _scalar(
                connection,
                f'select count(*) from "{table}" where {null_predicates}',  # noqa: S608
            )
            results.append(
                MartTestResult(
                    f"{table}_key_not_null",
                    null_count == 0,
                    f"rows with null key components={null_count}",
                )
            )

        fact_lap_count = _table_count(connection, "fact_lap")
        state_count = _table_count(connection, "mart_race_state_by_lap")
        clean_count = _table_count(connection, "mart_clean_race_laps")
        results.append(
            MartTestResult(
                "race_state_row_count_matches_fact_lap",
                state_count == fact_lap_count,
                f"state={state_count}, fact_lap={fact_lap_count}",
            )
        )
        results.append(
            MartTestResult(
                "clean_lap_row_count_matches_fact_lap",
                clean_count == fact_lap_count,
                f"clean={clean_count}, fact_lap={fact_lap_count}",
            )
        )

        checks = {
            "no_negative_lap_numbers": (
                "select count(*) from mart_race_state_by_lap where lap_number < 1"
            ),
            "no_negative_stint_numbers": (
                "select count(*) from mart_driver_stints where stint_number < 1"
            ),
            "lap_duration_warning_bounds_documented": (
                "select count(*) from mart_clean_race_laps "
                "where lap_duration is not null and (lap_duration < 60 or lap_duration > 180) "
                "and (invalid_reason is null or invalid_reason = '')"
            ),
            "stint_start_not_after_end": (
                "select count(*) from mart_driver_stints where stint_start_lap > stint_end_lap"
            ),
            "tyre_age_progression_non_negative": (
                "select count(*) from mart_clean_race_laps "
                "where tyre_age is not null and tyre_age < 0"
            ),
            "position_values_plausible": (
                "select count(*) from mart_race_state_by_lap "
                "where current_position is not null "
                "and (current_position < 1 or current_position > 30)"
            ),
            "laps_remaining_non_negative": (
                "select count(*) from mart_race_state_by_lap where laps_remaining < 0"
            ),
            "pit_events_link_to_driver_session": (
                "select count(*) from mart_pit_stop_analysis p "
                "left join dim_driver d on p.session_key = d.session_key "
                "and p.driver_number = d.driver_number "
                "where d.driver_number is null"
            ),
            "invalid_laps_have_reason": (
                "select count(*) from mart_clean_race_laps "
                "where not is_valid_lap and (invalid_reason is null or invalid_reason = '')"
            ),
            "compound_low_samples_flagged": (
                "select count(*) from mart_compound_pace_baseline "
                "where observation_count < 5 and data_quality_flag <> 'low_sample'"
            ),
            "no_future_rolling_window_marker": (
                "select count(*) from mart_race_state_by_lap "
                "where lap_number < 1 "
                "or rolling_3_valid_lap_pace < 0 "
                "or rolling_5_valid_lap_pace < 0"
            ),
        }
        for name, sql in checks.items():
            failures = _scalar(connection, sql)
            results.append(MartTestResult(name, failures == 0, f"failing rows={failures}"))
    return results
