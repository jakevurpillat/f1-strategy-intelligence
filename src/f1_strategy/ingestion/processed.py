from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd

from f1_strategy.ingestion.cache import RawResponse


def dataset_dir(processed_dir: Path, year: int, meeting_key: int, session_key: int) -> Path:
    return (
        processed_dir
        / "openf1"
        / f"year={year}"
        / f"meeting_key={meeting_key}"
        / f"session_key={session_key}"
    )


def normalize_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    for column in frame.columns:
        if column == "date" or column.startswith("date_"):
            frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
        elif frame[column].map(lambda value: isinstance(value, (list, dict))).any():
            frame[column] = frame[column].map(
                lambda value: (
                    json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                )
            )
        elif frame[column].dtype == "object":
            non_null_types = {type(value) for value in frame[column].dropna()}
            if len(non_null_types) > 1:
                frame[column] = frame[column].map(
                    lambda value: str(value) if pd.notna(value) else value
                )
    return frame


def source_row_hash(record: dict[str, Any]) -> str:
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256(encoded).hexdigest()


def write_processed_dataset(
    *,
    processed_dir: Path,
    year: int,
    meeting_key: int,
    session_key: int,
    raw_response: RawResponse,
    pipeline_version: str,
    force: bool,
) -> Path:
    directory = dataset_dir(processed_dir, year, meeting_key, session_key)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f"{raw_response.endpoint}.parquet"
    if output_path.exists() and not force:
        existing_columns = pd.read_parquet(output_path).columns
        if "_source_row_hash" in existing_columns:
            return output_path
    frame = normalize_records(raw_response.records)
    frame["_source_row_hash"] = [source_row_hash(record) for record in raw_response.records]
    frame["_source_name"] = "OpenF1"
    frame["_source_endpoint"] = raw_response.endpoint
    frame["_request_fingerprint"] = raw_response.fingerprint
    frame["_source_file_path"] = str(raw_response.data_path)
    frame["_source_metadata_path"] = str(raw_response.metadata_path)
    frame["_pipeline_version"] = pipeline_version
    frame["_processed_at_utc"] = pd.Timestamp(datetime.now(UTC))
    frame.to_parquet(output_path, index=False)
    return output_path


def read_processed_dataset(
    processed_dir: Path, year: int, meeting_key: int, session_key: int, endpoint: str
) -> pd.DataFrame:
    path = dataset_dir(processed_dir, year, meeting_key, session_key) / f"{endpoint}.parquet"
    return pd.read_parquet(path)


def processed_row_counts(
    processed_dir: Path, year: int, meeting_key: int, session_key: int, endpoints: tuple[str, ...]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for endpoint in endpoints:
        path = dataset_dir(processed_dir, year, meeting_key, session_key) / f"{endpoint}.parquet"
        counts[endpoint] = len(pd.read_parquet(path)) if path.exists() else 0
    return counts
