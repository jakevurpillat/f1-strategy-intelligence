from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from f1_strategy.config.settings import AppConfig

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "openf1"


class FixtureOpenF1Client:
    call_count = 0
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.base_url = kwargs.get("base_url", "https://api.openf1.org/v1")

    @classmethod
    def reset(cls) -> None:
        cls.call_count = 0
        cls.calls = []

    def close(self) -> None:
        return None

    def build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        query = "&".join(f"{key}={value}" for key, value in sorted(params.items()))
        return f"{self.base_url}/{endpoint}?{query}"

    def get(self, endpoint: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], str, int]:
        type(self).call_count += 1
        type(self).calls.append((endpoint, dict(params)))
        path = FIXTURE_DIR / f"{endpoint}.json"
        with path.open("r", encoding="utf-8") as file:
            records = json.load(file)
        return records, self.build_url(endpoint, params), 200


@pytest.fixture
def app_config(tmp_path: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "race": {"year": 2023, "meeting_key": 1219, "session_type": "Race"},
            "openf1": {
                "api_base_url": "https://api.openf1.org/v1",
                "request_timeout_seconds": 5,
                "requests_per_minute": 30,
            },
            "paths": {
                "raw_dir": tmp_path / "raw",
                "processed_dir": tmp_path / "processed",
                "warehouse_dir": tmp_path / "warehouse",
            },
            "logging": {"log_level": "INFO"},
        }
    )
