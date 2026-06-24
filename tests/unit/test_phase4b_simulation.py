from __future__ import annotations

import pandas as pd

from f1_strategy.simulation.contracts import SimulatedLap, StrategyResult
from f1_strategy.simulation.phase4b import (
    ORACLE_TOLERANCE_SECONDS,
    _decompose_result,
    _oracle_row,
    _position_metrics,
    classify_ranking_stability,
)


def test_historical_accounting_oracle_reconstructs_total_time() -> None:
    laps = pd.DataFrame(
        {
            "driver_number": [1, 1, 1],
            "lap_number": [1, 2, 3],
            "lap_duration": [90.0, 91.0, 92.0],
        }
    )
    row = _oracle_row(laps, {"driver_number": 1, "decision_lap": 1})
    assert abs(row["oracle_error_seconds"]) <= ORACLE_TOLERANCE_SECONDS
    assert row["decision_cumulative_elapsed_time"] == 90.0
    assert row["observed_remaining_time"] == 183.0


def test_decomposition_reconciles_lap_errors_to_final_error() -> None:
    laps = pd.DataFrame(
        {
            "driver_number": [1, 1],
            "lap_number": [2, 3],
            "lap_duration": [90.0, 100.0],
            "is_red_flag_affected": [False, False],
        }
    )
    result = StrategyResult(
        candidate_id="actual",
        supported=True,
        quality_tier="standard",
        expected_projected_finish=1,
        projected_total_race_time=195.0,
        projected_time_delta_to_actual=-2.0,
        projected_position_gain_loss=0,
        fallback_rate=0.0,
        unsupported_condition_flags=(),
        warnings=(),
        assumption_summary={},
        pit_loss_source="same_session_other_drivers",
        traffic_assumption="none",
        historical_environment_usage_flag=True,
        competitor_replay_usage_flag=True,
        model_version="test",
        simulation_config_hash="hash",
        laps=(
            SimulatedLap(
                2, "MEDIUM", 5, 1, 0, 92, 92, 92, "model", "model", 0, 0, 92, 1, "standard"
            ),
            SimulatedLap(
                3, "HARD", 1, 2, 0, 93, 93, 93, "model", "model", 3, 0, 188, 1, "standard"
            ),
        ),
    )
    components, rows = _decompose_result(
        laps, {"driver_number": 1, "decision_lap": 1}, result, pit_lap=3
    )
    assert sum(component["signed_error_seconds"] for component in components) == -2.0
    assert len(rows) == 2


def test_ranking_stability_classification() -> None:
    assert classify_ranking_stability(["a", "a", "a", "a"]) == "stable"
    assert classify_ranking_stability(["a", "a", "b"]) == "moderately stable"
    assert classify_ranking_stability(["a", "b", "c"]) == "unstable"
    assert classify_ranking_stability(["a"]) == "insufficient support"


def test_rejoin_position_metrics() -> None:
    frame = pd.DataFrame({"signed_position_error": [0, 1, -2, 3]})
    metrics = _position_metrics(frame)
    assert metrics["exact_position_accuracy"] == 0.25
    assert metrics["within_one_position_accuracy"] == 0.5
    assert metrics["within_two_position_accuracy"] == 0.75
