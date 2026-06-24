from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RaceConfig(BaseModel):
    year: int = Field(ge=2023)
    meeting_key: int | None = Field(default=None, ge=1)
    meeting_name: str | None = None
    session_type: str = "Race"

    @model_validator(mode="after")
    def require_meeting_identifier(self) -> Self:
        if self.meeting_key is None and not self.meeting_name:
            msg = "Either race.meeting_key or race.meeting_name must be provided."
            raise ValueError(msg)
        return self


class CorpusConfig(BaseModel):
    seasons: list[int] = Field(default_factory=list)
    meeting_keys: list[int] | None = None
    meeting_name_filters: list[str] | None = None
    session_type: str = "Race"
    exclude_meeting_keys: list[int] = Field(default_factory=list)
    continue_on_error: bool = True
    max_sessions: int | None = Field(default=None, ge=1)
    split_train_until: str | None = None
    split_validation_until: str | None = None
    split_train_fraction: float = Field(default=0.7, gt=0, lt=1)
    split_validation_fraction: float = Field(default=0.15, gt=0, lt=1)
    min_train_sessions: int = Field(default=12, ge=1)
    min_validation_sessions: int = Field(default=3, ge=1)
    min_test_sessions: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def require_corpus_selector(self) -> Self:
        if not self.seasons and not self.meeting_keys and not self.meeting_name_filters:
            msg = "corpus requires seasons, meeting_keys, or meeting_name_filters."
            raise ValueError(msg)
        return self


class OpenF1Config(BaseModel):
    api_base_url: str = Field(default="https://api.openf1.org/v1")
    request_timeout_seconds: float = Field(default=30, gt=0)
    requests_per_minute: int = Field(default=30, ge=1, le=30)

    @field_validator("api_base_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("openf1.api_base_url must be an HTTP URL.")
        return value.rstrip("/")

    @property
    def api_version(self) -> str:
        return str(self.api_base_url).rstrip("/").split("/")[-1]


class PathConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    warehouse_dir: Path = Path("data/warehouse")


class LoggingConfig(BaseModel):
    log_level: str = "INFO"


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    race: RaceConfig | None = None
    corpus: CorpusConfig | None = None
    openf1: OpenF1Config
    paths: PathConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def require_race_or_corpus(self) -> Self:
        if self.race is None and self.corpus is None:
            raise ValueError("Either race or corpus configuration must be provided.")
        return self


def load_config(path: Path) -> AppConfig:
    with path.open("r", encoding="utf-8") as file:
        raw: dict[str, Any] = yaml.safe_load(file) or {}
    return AppConfig.model_validate(raw)
