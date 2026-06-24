from __future__ import annotations

import json
from pathlib import Path

import pytest

from f1_strategy.ingestion.cache import RawCacheError, read_raw_response, write_raw_response


def test_corrupted_cached_json_raises(tmp_path: Path) -> None:
    response = write_raw_response(
        raw_dir=tmp_path,
        year=2023,
        meeting_key=1219,
        session_key=9165,
        api_version="v1",
        endpoint="laps",
        params={"session_key": 9165},
        request_url="https://api.openf1.org/v1/laps?session_key=9165",
        status_code=200,
        records=[{"session_key": 9165, "meeting_key": 1219}],
        force=False,
    )
    response.data_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(RawCacheError, match="corrupted"):
        read_raw_response(
            raw_dir=tmp_path,
            year=2023,
            meeting_key=1219,
            session_key=9165,
            api_version="v1",
            endpoint="laps",
            params={"session_key": 9165},
        )


def test_malformed_cache_metadata_raises(tmp_path: Path) -> None:
    response = write_raw_response(
        raw_dir=tmp_path,
        year=2023,
        meeting_key=1219,
        session_key=9165,
        api_version="v1",
        endpoint="laps",
        params={"session_key": 9165},
        request_url="https://api.openf1.org/v1/laps?session_key=9165",
        status_code=200,
        records=[{"session_key": 9165, "meeting_key": 1219}],
        force=False,
    )
    metadata = json.loads(response.metadata_path.read_text(encoding="utf-8"))
    metadata["record_count"] = 999
    response.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RawCacheError, match="record_count"):
        read_raw_response(
            raw_dir=tmp_path,
            year=2023,
            meeting_key=1219,
            session_key=9165,
            api_version="v1",
            endpoint="laps",
            params={"session_key": 9165},
        )


def test_cache_checksum_mismatch_raises(tmp_path: Path) -> None:
    response = write_raw_response(
        raw_dir=tmp_path,
        year=2023,
        meeting_key=1219,
        session_key=9165,
        api_version="v1",
        endpoint="laps",
        params={"session_key": 9165},
        request_url="https://api.openf1.org/v1/laps?session_key=9165",
        status_code=200,
        records=[{"session_key": 9165, "meeting_key": 1219}],
        force=False,
    )
    response.data_path.write_text(
        json.dumps([{"session_key": 9165, "meeting_key": 1219, "extra": "changed"}]),
        encoding="utf-8",
    )
    with pytest.raises(RawCacheError, match="checksum"):
        read_raw_response(
            raw_dir=tmp_path,
            year=2023,
            meeting_key=1219,
            session_key=9165,
            api_version="v1",
            endpoint="laps",
            params={"session_key": 9165},
        )
