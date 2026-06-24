from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa

from f1_strategy.config.endpoints import ENDPOINT_SPECS, EndpointSpec
from f1_strategy.config.settings import AppConfig
from f1_strategy.ingestion.pipeline import RaceSession
from f1_strategy.ingestion.processed import dataset_dir, read_processed_dataset

NON_NULL_IDENTIFIER_COLUMNS = {
    "meeting_key",
    "session_key",
    "driver_number",
    "lap_number",
    "stint_number",
}


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    dataset: str
    check: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    issues: list[ValidationIssue]
    report_path: Path

    @property
    def fatal_count(self) -> int:
        return sum(issue.severity == "fatal" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)


def logical_dataset_checksum(frame: pd.DataFrame) -> str:
    stable = frame.drop(
        columns=[column for column in frame.columns if column.startswith("_processed_at")],
        errors="ignore",
    )
    json_rows = stable.sort_index(axis=1).to_json(orient="records", date_format="iso")
    import hashlib

    return hashlib.sha256(json_rows.encode("utf-8")).hexdigest()


def candidate_key_values(frame: pd.DataFrame, spec: EndpointSpec) -> set[tuple[Any, ...]]:
    if not all(column in frame.columns for column in spec.candidate_key):
        return set()
    return set(map(tuple, frame.loc[:, list(spec.candidate_key)].astype("string").to_numpy()))


def _base_schema(spec: EndpointSpec, frame: pd.DataFrame) -> pa.DataFrameSchema:
    columns = {
        column: pa.Column(nullable=column not in NON_NULL_IDENTIFIER_COLUMNS, required=True)
        for column in spec.required_columns
        if column in frame.columns
    }
    if "lap_number" in frame.columns:
        columns["lap_number"] = pa.Column(nullable=False, checks=pa.Check.ge(1))
    if "position" in frame.columns:
        columns["position"] = pa.Column(
            nullable=spec.endpoint != "position", checks=pa.Check.in_range(1, 30)
        )
    if "pit_duration" in frame.columns:
        columns["pit_duration"] = pa.Column(nullable=True, checks=pa.Check.ge(0))
    if "date" in frame.columns:
        columns["date"] = pa.Column(nullable=True)
    if "date_start" in frame.columns:
        columns["date_start"] = pa.Column(nullable=True)
    if "date_end" in frame.columns:
        columns["date_end"] = pa.Column(nullable=True)
    return pa.DataFrameSchema(columns, strict=False, coerce=False)


def _validate_dataset(spec: EndpointSpec, frame: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if frame.empty:
        severity = "fatal" if spec.fatal_if_empty else "warning"
        issues.append(
            ValidationIssue(severity, spec.processed_name, "non_empty", "Dataset is empty.")
        )
        return issues

    missing = [column for column in spec.required_columns if column not in frame.columns]
    if missing:
        issues.append(
            ValidationIssue(
                "fatal",
                spec.processed_name,
                "required_columns",
                f"Missing required columns: {', '.join(missing)}.",
            )
        )
        return issues

    try:
        _base_schema(spec, frame).validate(frame, lazy=True)
    except pa.errors.SchemaErrors as error:
        issues.append(
            ValidationIssue(
                "fatal", spec.processed_name, "schema", str(error.failure_cases.head(10))
            )
        )

    null_key_rows = frame.loc[:, list(spec.candidate_key)].isna().any(axis=1)
    if null_key_rows.any():
        issues.append(
            ValidationIssue(
                "warning",
                spec.processed_name,
                "candidate_key_nulls",
                (
                    f"{int(null_key_rows.sum())} rows have null values in "
                    f"candidate key {spec.candidate_key}."
                ),
            )
        )
        if "_source_row_hash" not in frame.columns:
            issues.append(
                ValidationIssue(
                    "fatal",
                    spec.processed_name,
                    "source_row_identity",
                    "Rows with null candidate-key components require _source_row_hash.",
                )
            )
        else:
            null_key_hash_duplicates = frame.loc[null_key_rows].duplicated(
                ["_source_row_hash"], keep=False
            )
            if null_key_hash_duplicates.any():
                issues.append(
                    ValidationIssue(
                        "fatal",
                        spec.processed_name,
                        "source_row_identity",
                        (
                            "Rows with null candidate-key components have duplicate "
                            "_source_row_hash values."
                        ),
                    )
                )

    duplicate_frame = frame.loc[~null_key_rows]
    duplicates = duplicate_frame.duplicated(list(spec.candidate_key), keep=False)
    if duplicates.any():
        issues.append(
            ValidationIssue(
                "fatal",
                spec.processed_name,
                "candidate_key_duplicates",
                f"{int(duplicates.sum())} rows duplicate candidate key {spec.candidate_key}.",
            )
        )

    for column in ("date", "date_start", "date_end"):
        if column in frame.columns and frame[column].isna().any():
            issues.append(
                ValidationIssue(
                    "warning",
                    spec.processed_name,
                    "valid_timestamps",
                    f"{column} contains {int(frame[column].isna().sum())} invalid timestamps.",
                )
            )
    return issues


def _referential_checks(datasets: dict[str, pd.DataFrame]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    meetings = datasets.get("meetings", pd.DataFrame())
    sessions = datasets.get("sessions", pd.DataFrame())
    drivers = datasets.get("drivers", pd.DataFrame())
    laps = datasets.get("laps", pd.DataFrame())

    if not meetings.empty and not sessions.empty:
        missing_meetings = set(sessions["meeting_key"]) - set(meetings["meeting_key"])
        if missing_meetings:
            issues.append(
                ValidationIssue(
                    "fatal",
                    "sessions",
                    "referential_meetings",
                    f"Sessions reference missing meeting_key values: {sorted(missing_meetings)}.",
                )
            )

    if not laps.empty and not drivers.empty:
        lap_drivers = set(map(tuple, laps[["session_key", "driver_number"]].to_numpy()))
        known_drivers = set(map(tuple, drivers[["session_key", "driver_number"]].to_numpy()))
        missing_drivers = lap_drivers - known_drivers
        if missing_drivers:
            issues.append(
                ValidationIssue(
                    "fatal",
                    "laps",
                    "referential_drivers",
                    f"Laps reference missing session/driver pairs: {sorted(missing_drivers)[:10]}.",
                )
            )
    return issues


def validate_processed(config: AppConfig, session: RaceSession) -> ValidationReport:
    datasets: dict[str, pd.DataFrame] = {}
    issues: list[ValidationIssue] = []
    for endpoint, spec in ENDPOINT_SPECS.items():
        path = (
            dataset_dir(
                config.paths.processed_dir, session.year, session.meeting_key, session.session_key
            )
            / f"{endpoint}.parquet"
        )
        if not path.exists():
            issues.append(
                ValidationIssue(
                    "fatal", endpoint, "exists", f"Processed file does not exist: {path}."
                )
            )
            continue
        frame = read_processed_dataset(
            config.paths.processed_dir,
            session.year,
            session.meeting_key,
            session.session_key,
            endpoint,
        )
        datasets[endpoint] = frame
        issues.extend(_validate_dataset(spec, frame))
    issues.extend(_referential_checks(datasets))

    report_directory = (
        config.paths.processed_dir
        / "openf1"
        / f"year={session.year}"
        / f"meeting_key={session.meeting_key}"
        / f"session_key={session.session_key}"
    )
    report_directory.mkdir(parents=True, exist_ok=True)
    report_path = report_directory / "validation_report.json"
    report_payload = {
        "fatal_count": sum(issue.severity == "fatal" for issue in issues),
        "warning_count": sum(issue.severity == "warning" for issue in issues),
        "issues": [issue.__dict__ for issue in issues],
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return ValidationReport(issues=issues, report_path=report_path)
