from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

JsonRecords = list[dict[str, Any]]


class RawCacheError(RuntimeError):
    """Raised when a cached raw response or metadata file is unreadable or inconsistent."""


@dataclass(frozen=True)
class RawResponse:
    endpoint: str
    params: dict[str, Any]
    fingerprint: str
    data_path: Path
    metadata_path: Path
    records: JsonRecords
    from_cache: bool


def canonicalize_params(params: dict[str, Any]) -> list[tuple[str, str]]:
    return sorted((key, str(value)) for key, value in params.items() if value is not None)


def request_fingerprint(api_version: str, endpoint: str, params: dict[str, Any]) -> str:
    payload = {
        "api_version": api_version,
        "endpoint": endpoint,
        "params": canonicalize_params(params),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def response_checksum(records: JsonRecords) -> str:
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def endpoint_raw_dir(
    raw_dir: Path, year: int, meeting_key: int, session_key: int, endpoint: str
) -> Path:
    return (
        raw_dir
        / "openf1"
        / f"year={year}"
        / f"meeting_key={meeting_key}"
        / f"session_key={session_key}"
        / f"endpoint={endpoint}"
    )


def write_raw_response(
    *,
    raw_dir: Path,
    year: int,
    meeting_key: int,
    session_key: int,
    api_version: str,
    endpoint: str,
    params: dict[str, Any],
    request_url: str,
    status_code: int,
    records: JsonRecords,
    force: bool,
) -> RawResponse:
    fingerprint = request_fingerprint(api_version, endpoint, params)
    directory = endpoint_raw_dir(raw_dir, year, meeting_key, session_key, endpoint)
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / f"{fingerprint}.json"
    metadata_path = directory / f"{fingerprint}.metadata.json"
    if data_path.exists() and metadata_path.exists() and not force:
        return read_raw_response(
            raw_dir=raw_dir,
            year=year,
            meeting_key=meeting_key,
            session_key=session_key,
            api_version=api_version,
            endpoint=endpoint,
            params=params,
        )

    checksum = response_checksum(records)
    data_path.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "source_name": "OpenF1",
        "api_version": api_version,
        "endpoint": endpoint,
        "request_fingerprint": fingerprint,
        "request_url": request_url,
        "request_parameters": dict(canonicalize_params(params)),
        "response_checksum": checksum,
        "record_count": len(records),
        "response_status": status_code,
        "ingestion_timestamp": datetime.now(UTC).isoformat(),
        "schema_version": None,
        "source_file_path": str(data_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return RawResponse(
        endpoint, params, fingerprint, data_path, metadata_path, records, from_cache=False
    )


def read_raw_response(
    *,
    raw_dir: Path,
    year: int,
    meeting_key: int,
    session_key: int,
    api_version: str,
    endpoint: str,
    params: dict[str, Any],
) -> RawResponse:
    fingerprint = request_fingerprint(api_version, endpoint, params)
    directory = endpoint_raw_dir(raw_dir, year, meeting_key, session_key, endpoint)
    data_path = directory / f"{fingerprint}.json"
    metadata_path = directory / f"{fingerprint}.metadata.json"
    try:
        with data_path.open("r", encoding="utf-8") as file:
            records = json.load(file)
    except json.JSONDecodeError as error:
        raise RawCacheError(f"Cached raw JSON is corrupted: {data_path}") from error
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RawCacheError(f"Cached metadata JSON is corrupted: {metadata_path}") from error
    if metadata.get("request_fingerprint") != fingerprint:
        raise RawCacheError(f"Cached metadata fingerprint mismatch: {metadata_path}")
    checksum = response_checksum(records)
    if metadata.get("response_checksum") != checksum:
        raise RawCacheError(f"Cached response checksum mismatch: {data_path}")
    if metadata.get("record_count") != len(records):
        raise RawCacheError(f"Cached metadata record_count mismatch: {metadata_path}")
    return RawResponse(
        endpoint, params, fingerprint, data_path, metadata_path, records, from_cache=True
    )


def raw_response_exists(
    *,
    raw_dir: Path,
    year: int,
    meeting_key: int,
    session_key: int,
    api_version: str,
    endpoint: str,
    params: dict[str, Any],
) -> bool:
    fingerprint = request_fingerprint(api_version, endpoint, params)
    directory = endpoint_raw_dir(raw_dir, year, meeting_key, session_key, endpoint)
    return (directory / f"{fingerprint}.json").exists() and (
        directory / f"{fingerprint}.metadata.json"
    ).exists()
