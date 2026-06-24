from __future__ import annotations

import pandas as pd

from f1_strategy.config.endpoints import ENDPOINT_SPECS
from f1_strategy.validation.quality import _validate_dataset, candidate_key_values


def test_duplicate_detection_uses_endpoint_candidate_key() -> None:
    frame = pd.DataFrame(
        [
            {"session_key": 1, "driver_number": 55, "lap_number": 1},
            {"session_key": 1, "driver_number": 55, "lap_number": 1},
        ]
    )
    spec = ENDPOINT_SPECS["laps"]
    assert frame.duplicated(list(spec.candidate_key), keep=False).sum() == 2


def test_candidate_key_values_are_endpoint_specific() -> None:
    frame = pd.DataFrame(
        [
            {"session_key": 1, "driver_number": 55, "date": "2023-01-01T00:00:00Z"},
            {"session_key": 1, "driver_number": 4, "date": "2023-01-01T00:00:00Z"},
        ]
    )
    values = candidate_key_values(frame, ENDPOINT_SPECS["position"])
    assert values == {
        ("1", "55", "2023-01-01T00:00:00Z"),
        ("1", "4", "2023-01-01T00:00:00Z"),
    }


def test_empty_required_endpoint_is_fatal() -> None:
    issues = _validate_dataset(ENDPOINT_SPECS["laps"], pd.DataFrame())
    assert issues[0].severity == "fatal"
    assert issues[0].check == "non_empty"


def test_empty_optional_endpoint_is_warning() -> None:
    issues = _validate_dataset(ENDPOINT_SPECS["race_control"], pd.DataFrame())
    assert issues[0].severity == "warning"
    assert issues[0].check == "non_empty"


def test_nullable_candidate_key_requires_source_row_hash_identity() -> None:
    frame = pd.DataFrame(
        [
            {
                "session_key": 1,
                "meeting_key": 1,
                "driver_number": 55,
                "date": pd.NaT,
                "_source_row_hash": "abc",
            }
        ]
    )
    issues = _validate_dataset(ENDPOINT_SPECS["intervals"], frame)
    assert any(
        issue.check == "candidate_key_nulls" and issue.severity == "warning" for issue in issues
    )
    assert not any(issue.severity == "fatal" for issue in issues)
