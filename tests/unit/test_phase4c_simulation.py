from __future__ import annotations

import pandas as pd

from f1_strategy.simulation.phase4c import (
    classify_fallback_event,
    classify_pit_loss_observation,
    classify_pit_loss_outlier,
    component_gate_decision,
    feasible_generated_candidates,
    feature_delta,
    lap_aware_projected_position,
    lap_prediction_policy,
    robust_eligible_pit_loss_estimate,
)
from f1_strategy.simulation.rules import StrategyCandidate


def test_feature_delta_handles_numeric_text_and_missing_values() -> None:
    assert feature_delta(1.0, 1.0) == 0.0
    assert feature_delta("SOFT", "SOFT") == 0.0
    assert feature_delta(None, None) == 0.0
    assert feature_delta("SOFT", "HARD") == float("inf")
    assert feature_delta(None, 1.0) == float("inf")


def test_lap_prediction_policy_marks_unsupported_lap_types() -> None:
    assert lap_prediction_policy("clean_green") == "supported for point pace prediction"
    assert lap_prediction_policy("red_flag_affected") == "unsupported"
    assert "unsupported" in lap_prediction_policy("wet_or_rain")


def test_pit_loss_tiers_and_outlier_classification() -> None:
    assert (
        classify_pit_loss_observation({"estimated_total_race_time_loss": 22.0})
        == "high_confidence_green_flag"
    )
    assert (
        classify_pit_loss_observation({"estimated_total_race_time_loss": 70.0})
        == "lower_confidence_review"
    )
    assert (
        classify_pit_loss_observation({"estimated_total_race_time_loss": 200.0})
        == "abnormal_or_timing_disrupted"
    )
    assert (
        classify_pit_loss_outlier({"estimated_total_race_time_loss": 200.0}, 5.0)
        == "observed_loss_extreme_timing_or_neutralization"
    )
    assert (
        classify_pit_loss_outlier({"estimated_total_race_time_loss": 25.0}, 25.0)
        == "estimator_reference_mismatch"
    )


def test_eligible_pit_loss_estimator_excludes_selected_future_stop() -> None:
    events = pd.DataFrame(
        [
            {
                "session_key": 1,
                "driver_number": 44,
                "pit_lap": 20,
                "estimated_total_race_time_loss": 80.0,
                "circuit_key": 10,
            },
            {
                "session_key": 1,
                "driver_number": 1,
                "pit_lap": 18,
                "estimated_total_race_time_loss": 20.0,
                "circuit_key": 10,
            },
            {
                "session_key": 1,
                "driver_number": 16,
                "pit_lap": 19,
                "estimated_total_race_time_loss": 22.0,
                "circuit_key": 10,
            },
        ]
    )
    estimate = robust_eligible_pit_loss_estimate(
        events, session_key=1, driver_number=44, decision_lap=10
    )
    assert estimate["estimate_seconds"] == 21.0
    assert estimate["source_level"] == "same_session_other_drivers_eligible"


def test_lap_aware_projected_position_uses_completed_lap_and_clock() -> None:
    laps = pd.DataFrame(
        {
            "driver_number": [1, 2, 2, 3, 3],
            "lap_number": [1, 1, 2, 1, 2],
            "lap_duration": [90.0, 80.0, 80.0, 100.0, 100.0],
        }
    )
    assert lap_aware_projected_position(laps, 1, 2, 170.0) == 2
    assert lap_aware_projected_position(laps, 1, 2, 250.0) == 3


def test_candidate_feasibility_rejects_duplicates_and_short_final_stints() -> None:
    first = StrategyCandidate(candidate_id="same", pit_lap=12, next_compound="HARD")
    duplicate = StrategyCandidate(candidate_id="same", pit_lap=13, next_compound="HARD")
    late = StrategyCandidate(candidate_id="late", pit_lap=19, next_compound="MEDIUM")
    rows = feasible_generated_candidates(
        [first, duplicate, late], max_lap=20, decision_lap=10, minimum_stint_length=3
    )
    assert rows[0]["supported"] is True
    assert rows[1]["unsupported_reason"] == "duplicate_candidate_id"
    assert rows[2]["unsupported_reason"] == "insufficient_remaining_stint_after_pit"


def test_fallback_classification_rejects_target_dependent_reasons() -> None:
    assert classify_fallback_event("model", controlled_case=False) == "expected_model_path"
    assert (
        classify_fallback_event("insufficient_prior_history", controlled_case=True)
        == "defensive_guardrail_test_case"
    )
    assert (
        classify_fallback_event("actual_target_error_too_high", controlled_case=False)
        == "invalid_target_dependent"
    )


def test_component_gate_stops_on_failed_components() -> None:
    decision = component_gate_decision(
        {
            "feature_parity_passed": True,
            "teacher_forced_parity_passed": True,
            "pit_loss_mae": 40.0,
            "rejoin_lap_aware_mae": 4.0,
            "uncertainty_status": "fails_component_gate",
            "fresh_holdout_available": False,
        }
    )
    assert decision["passed"] is False
    assert decision["decision"] == "stop_before_strategy_ranking"
    assert "fresh_simulator_holdout_unavailable" in decision["failures"]
