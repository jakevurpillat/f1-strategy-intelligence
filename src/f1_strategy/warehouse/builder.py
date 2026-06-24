from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from f1_strategy import __version__
from f1_strategy.config.endpoints import ENDPOINT_SPECS
from f1_strategy.config.settings import AppConfig
from f1_strategy.ingestion.cache import endpoint_raw_dir
from f1_strategy.ingestion.pipeline import RaceSession
from f1_strategy.ingestion.processed import read_processed_dataset

REVIEWED_COLUMNS: dict[str, tuple[str, ...]] = {
    "meetings": (
        "meeting_key",
        "meeting_name",
        "meeting_official_name",
        "location",
        "country_key",
        "country_code",
        "country_name",
        "circuit_key",
        "circuit_short_name",
        "date_start",
        "gmt_offset",
        "year",
    ),
    "sessions": (
        "session_key",
        "meeting_key",
        "session_name",
        "session_type",
        "date_start",
        "date_end",
        "gmt_offset",
        "country_key",
        "country_code",
        "country_name",
        "location",
        "circuit_key",
        "circuit_short_name",
        "year",
    ),
    "drivers": (
        "session_key",
        "meeting_key",
        "driver_number",
        "broadcast_name",
        "full_name",
        "first_name",
        "last_name",
        "name_acronym",
        "team_name",
        "team_colour",
        "headshot_url",
        "country_code",
    ),
    "starting_grid": (
        "session_key",
        "meeting_key",
        "driver_number",
        "position",
        "lap_duration",
        "_source_row_hash",
    ),
    "session_result": (
        "session_key",
        "meeting_key",
        "driver_number",
        "position",
        "classified",
        "number_of_laps",
        "dnf",
        "dns",
        "dsq",
        "duration",
        "gap_to_leader",
        "_source_row_hash",
    ),
    "laps": (
        "session_key",
        "meeting_key",
        "driver_number",
        "lap_number",
        "date_start",
        "lap_duration",
        "duration_sector_1",
        "duration_sector_2",
        "duration_sector_3",
        "i1_speed",
        "i2_speed",
        "st_speed",
        "is_pit_out_lap",
    ),
    "stints": (
        "session_key",
        "meeting_key",
        "driver_number",
        "stint_number",
        "lap_start",
        "lap_end",
        "compound",
        "tyre_age_at_start",
        "_source_row_hash",
    ),
    "pit": (
        "session_key",
        "meeting_key",
        "driver_number",
        "lap_number",
        "date",
        "lane_duration",
        "pit_duration",
        "stop_duration",
        "_source_row_hash",
    ),
    "position": ("session_key", "meeting_key", "driver_number", "date", "position"),
    "intervals": (
        "session_key",
        "meeting_key",
        "driver_number",
        "date",
        "gap_to_leader",
        "interval",
        "_source_row_hash",
    ),
    "weather": (
        "session_key",
        "meeting_key",
        "date",
        "air_temperature",
        "humidity",
        "pressure",
        "rainfall",
        "track_temperature",
        "wind_direction",
        "wind_speed",
    ),
    "race_control": (
        "session_key",
        "meeting_key",
        "date",
        "category",
        "message",
        "flag",
        "scope",
        "sector",
        "driver_number",
        "lap_number",
        "_source_row_hash",
    ),
}


def warehouse_path(config: AppConfig) -> Path:
    return config.paths.warehouse_dir / "f1_strategy.duckdb"


def _read_sql(name: str) -> str:
    path = Path("sql") / "marts" / name
    return path.read_text(encoding="utf-8")


def _prepare_view_frame(config: AppConfig, session: RaceSession, endpoint: str) -> pd.DataFrame:
    frame = read_processed_dataset(
        config.paths.processed_dir,
        session.year,
        session.meeting_key,
        session.session_key,
        endpoint,
    )
    for column in REVIEWED_COLUMNS[endpoint]:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame.loc[:, list(REVIEWED_COLUMNS[endpoint])]


def _prepare_view_frame_for_sessions(
    config: AppConfig, sessions: list[RaceSession], endpoint: str
) -> pd.DataFrame:
    frames = [_prepare_view_frame(config, session, endpoint) for session in sessions]
    if not frames:
        return pd.DataFrame(columns=list(REVIEWED_COLUMNS[endpoint]))
    return pd.concat(frames, ignore_index=True)


def _metadata_rows(config: AppConfig, session: RaceSession) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    build_timestamp = datetime.now(UTC).isoformat()
    for endpoint in ENDPOINT_SPECS:
        directory = endpoint_raw_dir(
            config.paths.raw_dir, session.year, session.meeting_key, session.session_key, endpoint
        )
        for metadata_path in sorted(directory.glob("*.metadata.json")):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "source_name": metadata["source_name"],
                    "endpoint": metadata["endpoint"],
                    "request_parameters": json.dumps(
                        metadata["request_parameters"], sort_keys=True
                    ),
                    "source_file_path": metadata["source_file_path"],
                    "source_checksum": metadata["response_checksum"],
                    "ingestion_timestamp": metadata["ingestion_timestamp"],
                    "pipeline_version": __version__,
                    "warehouse_build_timestamp": build_timestamp,
                }
            )
    return pd.DataFrame(rows)


def _metadata_rows_for_sessions(config: AppConfig, sessions: list[RaceSession]) -> pd.DataFrame:
    frames = [_metadata_rows(config, session) for session in sessions]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["endpoint", "request_parameters", "source_file_path", "source_checksum"]
    )


def _identity_override_rows(path: Path, key: str, columns: tuple[str, ...]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(columns))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = raw.get(key, [])
    if not isinstance(rows, list):
        raise ValueError(f"{path} field {key!r} must be a list.")
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame.loc[:, list(columns)]


def _register_identity_overrides(connection: duckdb.DuckDBPyConnection) -> None:
    identity_dir = Path("configs") / "identity"
    driver_overrides = _identity_override_rows(
        identity_dir / "driver_overrides.yaml",
        "drivers",
        (
            "source_name_key",
            "canonical_driver_key",
            "full_name",
            "first_name",
            "last_name",
            "name_acronym",
            "review_note",
        ),
    )
    team_overrides = _identity_override_rows(
        identity_dir / "team_overrides.yaml",
        "teams",
        ("source_team_name_key", "canonical_team_key", "canonical_team_name", "review_note"),
    )
    connection.register("src_driver_overrides", driver_overrides)
    connection.register("src_team_overrides", team_overrides)


def build_warehouse(config: AppConfig, session: RaceSession) -> Path:
    return build_warehouse_for_sessions(config, [session])


def build_warehouse_for_sessions(config: AppConfig, sessions: list[RaceSession]) -> Path:
    output_path = warehouse_path(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(output_path)) as connection:
        for endpoint in ENDPOINT_SPECS:
            connection.register(
                f"src_{endpoint}", _prepare_view_frame_for_sessions(config, sessions, endpoint)
            )
        metadata = _metadata_rows_for_sessions(config, sessions)
        connection.register("src_pipeline_metadata", metadata)
        _register_identity_overrides(connection)
        for sql_file in (
            "dim_meeting.sql",
            "dim_session.sql",
            "dim_driver.sql",
            "dim_driver_identity.sql",
            "identity_model.sql",
            "facts.sql",
            "pipeline_metadata.sql",
        ):
            connection.execute(_read_sql(sql_file))
    return output_path


def warehouse_row_counts(path: Path) -> dict[str, int]:
    tables = [spec.warehouse_table for spec in ENDPOINT_SPECS.values()] + [
        "dim_driver_identity",
        "dim_driver_global",
        "dim_driver_session",
        "dim_team_session",
        "pipeline_metadata",
    ]
    counts: dict[str, int] = {}
    with duckdb.connect(str(path), read_only=True) as connection:
        for table in tables:
            if not table.replace("_", "").isalnum():
                raise ValueError(f"Unsafe table name: {table}")
            quoted_table = f'"{table}"'
            row = connection.execute(f"select count(*) from {quoted_table}").fetchone()  # noqa: S608
            if row is None:
                raise ValueError(f"Could not count rows for table: {table}")
            counts[table] = int(row[0])
    return counts
