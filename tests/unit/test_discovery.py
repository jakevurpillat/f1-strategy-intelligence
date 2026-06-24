from __future__ import annotations

from typing import Any

import pytest

from f1_strategy.config.settings import AppConfig
from f1_strategy.ingestion.pipeline import IngestionPipeline, SessionDiscoveryError


class DiscoveryClient:
    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self.responses = responses

    def close(self) -> None:
        return None

    def get(self, endpoint: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], str, int]:
        return self.responses.get(endpoint, []), f"https://api.openf1.org/v1/{endpoint}", 200


def test_zero_matching_sessions_fail_clearly(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = DiscoveryClient(
        {
            "meetings": [{"meeting_key": 1219, "year": 2023}],
            "sessions": [],
        }
    )
    pipeline = IngestionPipeline(app_config)
    monkeypatch.setattr(pipeline, "client", client)
    with pytest.raises(SessionDiscoveryError, match="Expected exactly one session"):
        pipeline.discover_session(force=True)


def test_multiple_matching_sessions_fail_clearly(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = DiscoveryClient(
        {
            "meetings": [{"meeting_key": 1219, "year": 2023}],
            "sessions": [
                {"session_key": 9165, "meeting_key": 1219},
                {"session_key": 9999, "meeting_key": 1219},
            ],
        }
    )
    pipeline = IngestionPipeline(app_config)
    monkeypatch.setattr(pipeline, "client", client)
    with pytest.raises(SessionDiscoveryError, match="Expected exactly one session"):
        pipeline.discover_session(force=True)
