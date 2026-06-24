from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from f1_strategy.config.settings import AppConfig
from f1_strategy.ingestion.pipeline import IngestionPipeline, RaceSession
from f1_strategy.validation.quality import validate_processed
from f1_strategy.warehouse.builder import build_warehouse_for_sessions, warehouse_path
from f1_strategy.warehouse.marts import build_marts


@dataclass(frozen=True)
class ManifestSession:
    season: int
    meeting_key: int
    meeting_name: str | None
    circuit_name: str | None
    session_key: int
    session_date: str | None
    status: str = "discovered"
    endpoint_status: dict[str, str] | None = None
    raw_record_counts: dict[str, int] | None = None
    validation_status: str | None = None
    processed_status: str | None = None
    warehouse_status: str | None = None
    failure_reason: str | None = None

    @property
    def race_session(self) -> RaceSession:
        return RaceSession(
            year=self.season, meeting_key=self.meeting_key, session_key=self.session_key
        )


def manifest_path(config: AppConfig) -> Path:
    return config.paths.processed_dir / "corpus_manifest.json"


def _write_manifest(config: AppConfig, sessions: list[ManifestSession]) -> Path:
    path = manifest_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(session) for session in sessions], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def read_manifest(config: AppConfig) -> list[ManifestSession]:
    raw = json.loads(manifest_path(config).read_text(encoding="utf-8"))
    return [ManifestSession(**item) for item in raw]


def discover_corpus_sessions(config: AppConfig) -> list[ManifestSession]:
    if config.corpus is None:
        raise ValueError("Corpus configuration is required.")
    pipeline = IngestionPipeline(config)
    try:
        discovered: list[dict[str, Any]] = []
        seasons = config.corpus.seasons or [datetime.now(UTC).year]
        for season in seasons:
            records, _, _ = pipeline.client.get(
                "sessions", {"year": season, "session_type": config.corpus.session_type}
            )
            discovered.extend(records)
    finally:
        pipeline.close()

    now = datetime.now(UTC)
    rows: list[dict[str, Any]] = []
    for record in discovered:
        if record.get("is_cancelled"):
            continue
        if str(record.get("session_name", "")).strip().lower() != "race":
            continue
        if (
            config.corpus.meeting_keys
            and int(record["meeting_key"]) not in config.corpus.meeting_keys
        ):
            continue
        if int(record["meeting_key"]) in set(config.corpus.exclude_meeting_keys):
            continue
        if config.corpus.meeting_name_filters:
            haystack = " ".join(
                str(record.get(column, ""))
                for column in ("meeting_name", "country_name", "location", "circuit_short_name")
            ).lower()
            if not any(item.lower() in haystack for item in config.corpus.meeting_name_filters):
                continue
        date_end = record.get("date_end")
        if date_end:
            parsed_end = datetime.fromisoformat(str(date_end).replace("Z", "+00:00"))
            if parsed_end > now:
                continue
        rows.append(record)

    rows.sort(
        key=lambda item: (int(item["year"]), str(item.get("date_start")), int(item["session_key"]))
    )
    if config.corpus.max_sessions is not None:
        rows = rows[: config.corpus.max_sessions]
    manifest = [
        ManifestSession(
            season=int(row["year"]),
            meeting_key=int(row["meeting_key"]),
            meeting_name=row.get("meeting_name") or row.get("country_name"),
            circuit_name=row.get("circuit_short_name"),
            session_key=int(row["session_key"]),
            session_date=row.get("date_start"),
        )
        for row in rows
    ]
    _write_manifest(config, manifest)
    return manifest


def ingest_corpus(config: AppConfig, *, force: bool = False) -> list[ManifestSession]:
    sessions = (
        read_manifest(config)
        if manifest_path(config).exists()
        else discover_corpus_sessions(config)
    )
    statuses: list[ManifestSession] = []
    pipeline = IngestionPipeline(config)
    try:
        for item in sessions:
            endpoint_status: dict[str, str] = {}
            raw_counts: dict[str, int] = {}
            failure_reason: str | None = None
            status = "success"
            try:
                responses = pipeline.ingest_session(item.race_session, force=force)
                for response in responses:
                    endpoint_status[response.endpoint] = "success"
                    raw_counts[response.endpoint] = len(response.records)
                report = validate_processed(config, item.race_session)
                validation_status = "success" if report.fatal_count == 0 else "failed"
                if report.fatal_count:
                    status = "failed"
                    failure_reason = f"validation fatal_count={report.fatal_count}"
            except Exception as error:
                status = "failed"
                validation_status = "not_run"
                failure_reason = str(error)
                if config.corpus is None or not config.corpus.continue_on_error:
                    raise
            statuses.append(
                ManifestSession(
                    season=item.season,
                    meeting_key=item.meeting_key,
                    meeting_name=item.meeting_name,
                    circuit_name=item.circuit_name,
                    session_key=item.session_key,
                    session_date=item.session_date,
                    status=status,
                    endpoint_status=endpoint_status,
                    raw_record_counts=raw_counts,
                    validation_status=validation_status,
                    processed_status="success" if status == "success" else "failed",
                    warehouse_status=None,
                    failure_reason=failure_reason,
                )
            )
    finally:
        pipeline.close()
    _write_manifest(config, statuses)
    return statuses


def build_corpus(config: AppConfig) -> Path:
    manifest = read_manifest(config)
    successful = [item.race_session for item in manifest if item.status == "success"]
    path = build_warehouse_for_sessions(config, successful)
    build_marts(config)
    updated = [
        ManifestSession(
            **{**asdict(item), "warehouse_status": "success" if item.status == "success" else None}
        )
        for item in manifest
    ]
    _write_manifest(config, updated)
    write_corpus_coverage_report(config)
    return path


def write_corpus_coverage_report(config: AppConfig) -> Path:
    manifest = read_manifest(config)
    successful = [item for item in manifest if item.status == "success"]
    failed = [item for item in manifest if item.status != "success"]
    db_path = warehouse_path(config)
    table_counts: dict[str, int] = {}
    coverage: dict[str, Any] = {
        "manifest_session_count": len(manifest),
        "successful_session_count": len(successful),
        "failed_session_count": len(failed),
        "seasons": sorted({item.season for item in successful}),
        "meetings": [
            {
                "season": item.season,
                "meeting_key": item.meeting_key,
                "meeting_name": item.meeting_name,
                "session_key": item.session_key,
                "session_date": item.session_date,
            }
            for item in successful
        ],
        "failed_sessions": [
            {
                "season": item.season,
                "meeting_key": item.meeting_key,
                "session_key": item.session_key,
                "failure_reason": item.failure_reason,
            }
            for item in failed
        ],
    }
    with duckdb.connect(str(db_path), read_only=True) as connection:
        for table in (
            "dim_session",
            "dim_driver_global",
            "dim_team_session",
            "fact_lap",
            "mart_clean_race_laps",
            "mart_race_state_by_lap",
        ):
            row = connection.execute(f"select count(*) from {table}").fetchone()  # noqa: S608
            table_counts[table] = int(row[0]) if row is not None else 0
        row = connection.execute(
            """
            select
                count(distinct l.session_key),
                count(distinct s.circuit_key),
                count(distinct d.driver_id),
                count(distinct d.team_id),
                count(distinct l.compound),
                sum(case when l.is_valid_lap then 1 else 0 end),
                sum(case when l.rainfall then 1 else 0 end),
                sum(case
                    when l.is_safety_car_lap
                      or l.is_virtual_safety_car_lap
                      or l.is_red_flag_affected
                    then 1 else 0 end)
            from mart_clean_race_laps l
            left join dim_session s
                on l.session_key = s.session_key
            left join dim_driver_session d
                on l.session_key = d.session_key
                and l.driver_number = d.driver_number
            """
        ).fetchone()
    if row is not None:
        coverage.update(
            {
                "warehouse_session_count": int(row[0]),
                "circuit_count": int(row[1]),
                "driver_count": int(row[2]),
                "team_count": int(row[3]),
                "compound_count": int(row[4]),
                "valid_lap_count": int(row[5] or 0),
                "wet_weather_lap_count": int(row[6] or 0),
                "neutralized_lap_count": int(row[7] or 0),
            }
        )
    coverage["table_counts"] = table_counts
    output = config.paths.warehouse_dir / "corpus_coverage_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(coverage, indent=2, sort_keys=True), encoding="utf-8")
    return output
