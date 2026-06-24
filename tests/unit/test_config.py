from __future__ import annotations

import pytest
from pydantic import ValidationError

from f1_strategy.config.settings import AppConfig


def test_config_requires_meeting_identifier() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {
                "race": {"year": 2023, "session_type": "Race"},
                "openf1": {"api_base_url": "https://api.openf1.org/v1"},
                "paths": {},
            }
        )


def test_config_rejects_excessive_free_rate_limit(app_config: AppConfig) -> None:
    raw = app_config.model_dump()
    raw["openf1"]["requests_per_minute"] = 31
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)
