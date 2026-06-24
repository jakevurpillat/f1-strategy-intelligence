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


class SimulationConfig(BaseModel):
    model_run_dir: Path | None = None
    output_dir: Path = Path("data/warehouse/simulator_artifacts")
    environment_mode: str = "historical_replay"
    random_seed: int = Field(default=202504, ge=0)
    earliest_pit_offset: int = Field(default=1, ge=1)
    latest_pit_offset: int = Field(default=10, ge=1)
    pit_lap_interval: int = Field(default=1, ge=1)
    allowed_next_compounds: list[str] = Field(default_factory=lambda: ["SOFT", "MEDIUM", "HARD"])
    minimum_stint_length: int = Field(default=5, ge=1)
    maximum_candidate_count: int = Field(default=24, ge=1)
    include_actual_strategy: bool = True
    traffic_scenarios: list[str] = Field(
        default_factory=lambda: ["none", "low", "moderate", "high"]
    )
    default_traffic_scenario: str = "none"
    max_fallback_rate: float = Field(default=0.35, ge=0, le=1)
    uncertainty_draws: int = Field(default=100, ge=1)
    uncertainty_block_length: int = Field(default=3, ge=1)
    simulator_test_session_count: int = Field(default=3, ge=1)
    decision_points_per_session: int = Field(default=2, ge=1)
    max_backtest_decision_points: int = Field(default=24, ge=1)
    max_test_decision_points: int = Field(default=12, ge=1)

    @field_validator("environment_mode")
    @classmethod
    def validate_environment_mode(cls, value: str) -> str:
        allowed = {"historical_replay", "frozen_decision_time"}
        if value not in allowed:
            raise ValueError(f"simulation.environment_mode must be one of {sorted(allowed)}.")
        return value

    @model_validator(mode="after")
    def validate_pit_offsets(self) -> Self:
        if self.latest_pit_offset < self.earliest_pit_offset:
            raise ValueError("simulation.latest_pit_offset must be >= earliest_pit_offset.")
        return self


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    race: RaceConfig | None = None
    corpus: CorpusConfig | None = None
    openf1: OpenF1Config
    paths: PathConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)

    @model_validator(mode="after")
    def require_race_or_corpus(self) -> Self:
        if self.race is None and self.corpus is None:
            raise ValueError("Either race or corpus configuration must be provided.")
        return self


def load_config(path: Path) -> AppConfig:
    with path.open("r", encoding="utf-8") as file:
        raw: dict[str, Any] = yaml.safe_load(file) or {}
    return AppConfig.model_validate(raw)
