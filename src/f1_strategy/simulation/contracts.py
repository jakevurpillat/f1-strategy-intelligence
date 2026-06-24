from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EnvironmentMode = Literal["historical_replay", "frozen_decision_time"]
StrategySource = Literal["actual", "generated"]


@dataclass(frozen=True)
class RaceDecisionState:
    session_key: int
    meeting_key: int
    driver_number: int
    driver_name: str
    decision_lap: int
    position: int | None
    cumulative_elapsed_time: float
    current_compound: str
    current_tyre_age: int
    current_stint: int
    previous_valid_lap_time: float | None
    prior_pace_anchor_seconds: float
    weather_state: dict[str, float | int | bool | str | None]
    race_control_state: dict[str, bool]
    gaps_to_nearby_competitors: dict[str, str | None]
    prediction_quality_fields: dict[str, float | int | str | bool | None]
    supported: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class StrategyCandidate:
    candidate_id: str
    pit_lap: int
    next_compound: str
    strategy_source: StrategySource = "generated"
    optional_second_pit_lap: int | None = None
    optional_final_compound: str | None = None
    valid: bool = True
    unsupported_reason: str | None = None
    assumptions: dict[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(frozen=True)
class PitLossEstimate:
    estimate_seconds: float
    source_level: str
    observation_count: int
    lower_seconds: float
    upper_seconds: float
    mad_seconds: float
    quality_flag: str
    excluded_driver_number: int | None = None


@dataclass(frozen=True)
class SimulatedLap:
    lap_number: int
    compound: str
    tyre_age: int
    stint_number: int
    predicted_residual: float
    raw_model_lap_time: float
    shrunken_lap_time: float
    selected_lap_time: float
    prediction_source: str
    fallback_reason: str
    pit_loss_component: float
    traffic_delay_component: float
    cumulative_elapsed_time: float
    projected_position: int | None
    quality_tier: str


@dataclass(frozen=True)
class StrategyResult:
    candidate_id: str
    supported: bool
    quality_tier: str
    expected_projected_finish: int | None
    projected_total_race_time: float | None
    projected_time_delta_to_actual: float | None
    projected_position_gain_loss: int | None
    fallback_rate: float
    unsupported_condition_flags: tuple[str, ...]
    warnings: tuple[str, ...]
    assumption_summary: dict[str, str | int | float | bool | None]
    pit_loss_source: str | None
    traffic_assumption: str
    historical_environment_usage_flag: bool
    competitor_replay_usage_flag: bool
    model_version: str
    simulation_config_hash: str
    laps: tuple[SimulatedLap, ...]
    uncertainty: dict[str, float | int | str | None] = field(default_factory=dict)
