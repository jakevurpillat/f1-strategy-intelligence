from __future__ import annotations

import pandas as pd

from f1_strategy.modeling.phase3c import (
    FRESH_FINAL_HOLDOUT,
    HISTORICAL_OBSERVED_TEST,
    PHASE3B_SESSION_COUNT,
    ClipRule,
    _candidate_gate,
    _phase3c_split_map,
    apply_clipping,
    apply_fallback_policy,
    apply_shrinkage,
)


def test_tuning_objective_units_are_session_weighted_seconds() -> None:
    session_maes = [4.8115792029017515, 0.47499075500901594, 0.7693367998239816]
    objective = sum(session_maes) / len(session_maes)

    assert round(objective, 6) == 2.018636


def test_residual_shrinkage() -> None:
    residuals = pd.Series([2.0, -1.0, 0.5])

    shrunk = apply_shrinkage(residuals, 0.25)

    pd.testing.assert_series_equal(shrunk, pd.Series([0.5, -0.25, 0.125]))


def test_training_only_clipping_thresholds() -> None:
    residuals = pd.Series([2.0, -2.0, 0.25])
    rule = ClipRule("training_fixed", -1.0, 1.0, {"source": "train"})

    clipped = apply_clipping(residuals, rule)

    pd.testing.assert_series_equal(clipped, pd.Series([1.0, -1.0, 0.25]))
    assert rule.statistic["source"] == "train"


def test_fallback_policy_is_deterministic_and_target_independent() -> None:
    frame = pd.DataFrame(
        {
            "prior_pace_anchor_seconds": [90.0, 90.0, 90.0],
            "previous_valid_lap_time": [90.1, 89.0, 90.2],
            "number_of_valid_historical_laps_available": [1, 5, 5],
            "weather_observation_age_seconds": [0, 0, 1500],
            "compound": ["SOFT", "SOFT", "SOFT"],
            "selected_model_residual_prediction": [0.2, 2.0, 0.3],
            "target_pace_residual_seconds": [99.0, -99.0, 42.0],
            "target_lap_duration_seconds": [189.0, -9.0, 132.0],
        }
    )
    rule = ClipRule("train_abs_q95", -2.0, 2.0, {"abs_q95": 2.0})

    first = apply_fallback_policy(
        frame,
        residual_column="selected_model_residual_prediction",
        clip_rule=rule,
        known_categories={"compound": ["SOFT"]},
    )
    altered_target = frame.assign(
        target_pace_residual_seconds=[0.0, 0.0, 0.0],
        target_lap_duration_seconds=[90.0, 90.0, 90.0],
    )
    second = apply_fallback_policy(
        altered_target,
        residual_column="selected_model_residual_prediction",
        clip_rule=rule,
        known_categories={"compound": ["SOFT"]},
    )

    assert first["fallback_used"].tolist() == second["fallback_used"].tolist()
    assert first["fallback_reason"].tolist() == second["fallback_reason"].tolist()
    assert first["fallback_used"].tolist() == [
        "zero_residual_anchor",
        "previous_valid_lap",
        "zero_residual_anchor",
    ]


def test_phase3c_split_labels_historical_and_fresh_holdout() -> None:
    rows = []
    for index in range(PHASE3B_SESSION_COUNT + 8):
        rows.append(
            {
                "session_key": index + 1,
                "feature_cutoff_timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
            }
        )
    mapping = _phase3c_split_map(pd.DataFrame(rows))

    historical = [
        session for session, split in mapping.items() if split == HISTORICAL_OBSERVED_TEST
    ]
    fresh = [session for session, split in mapping.items() if split == FRESH_FINAL_HOLDOUT]

    assert historical == [20, 21, 22, 23, 24]
    assert fresh == list(range(25, 33))


def test_candidate_gate_blocks_catastrophic_degradation() -> None:
    trial = {
        "paired_vs_anchor": {
            "median_session_improvement": 0.2,
            "sessions_won": 3,
            "sessions_lost": 1,
            "worst_session_degradation": -1.5,
        },
        "residual_bias": 0.1,
    }

    gate = _candidate_gate(trial)

    assert not gate["passes"]
    assert not gate["no_catastrophic_degradation"]
