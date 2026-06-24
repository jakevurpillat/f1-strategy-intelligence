from __future__ import annotations

import joblib
import pandas as pd

from f1_strategy.modeling.phase3b import (
    ABLATION_FEATURE_SETS,
    EVALUATION_ONLY,
    _fold_anchor_predictions,
    encode_splits,
    paired_session_comparison,
    per_session_metrics,
    prediction_metrics,
)


class ConstantModel:
    def predict(self, frame: pd.DataFrame) -> list[float]:
        return [0.1] * len(frame)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["train", "train", "validation", "test"],
            "session_key": [1, 1, 2, 3],
            "driver_id": ["a", "b", "c", "d"],
            "target_lap_number": [2, 3, 2, 2],
            "compound": ["SOFT", "MEDIUM", "HARD", "UNKNOWN"],
            "prior_pace_anchor_seconds": [90.0, 91.0, 92.0, 93.0],
            "previous_valid_lap_time": [90.1, None, 91.5, 94.0],
            "target_pace_residual_seconds": [0.2, -0.1, 0.3, 0.5],
            "target_lap_duration_seconds": [90.2, 90.9, 92.3, 93.5],
            "predicted_pace_residual_seconds": [0.1, 0.0, 0.2, 0.4],
            "predicted_lap_duration_seconds": [90.1, 91.0, 92.2, 93.4],
            "model": ["m", "m", "m", "m"],
        }
    )


def test_evaluation_only_fields_are_not_predictor_candidates() -> None:
    assert "target_pace_residual_seconds" in EVALUATION_ONLY
    assert "target_lap_duration_seconds" in EVALUATION_ONLY
    assert "feature_cutoff_timestamp" in EVALUATION_ONLY


def test_unknown_categorical_values_encode_to_negative_one() -> None:
    encoded = encode_splits(_frame(), ["compound", "previous_valid_lap_time"])

    assert encoded.categories["compound"] == ["MEDIUM", "SOFT"]
    assert encoded.validation["compound"].iloc[0] == "HARD"
    assert encoded.validation["__encoded_compound"].iloc[0] == -1
    assert encoded.test["compound"].iloc[0] == "UNKNOWN"
    assert encoded.test["__encoded_compound"].iloc[0] == -1
    assert encoded.train["previous_valid_lap_time"].isna().sum() == 0


def test_encoding_preserves_raw_identifiers_and_separates_model_features() -> None:
    encoded = encode_splits(_frame(), ["driver_id", "compound", "previous_valid_lap_time"])

    assert encoded.features == [
        "__encoded_driver_id",
        "__encoded_compound",
        "previous_valid_lap_time",
    ]
    assert encoded.validation["driver_id"].iloc[0] == "c"
    assert encoded.validation["__encoded_driver_id"].iloc[0] == -1


def test_ablation_feature_sets_are_cumulative() -> None:
    pace = set(ABLATION_FEATURE_SETS["A_pace_history_only"])
    tyre = set(ABLATION_FEATURE_SETS["B_pace_lap_tyre_state"])
    environment = set(ABLATION_FEATURE_SETS["C_pace_tyre_environment"])
    race_state = set(ABLATION_FEATURE_SETS["D_pace_tyre_environment_race_state"])
    full = set(ABLATION_FEATURE_SETS["E_full_approved"])

    assert pace < tyre < environment < race_state < full
    assert {"driver_id", "team_id", "circuit_key", "season"}.issubset(full - race_state)


def test_fold_anchor_predictions_are_fold_local_zero_residuals() -> None:
    frame = _frame()
    anchor = _fold_anchor_predictions(None, frame)  # type: ignore[arg-type]

    assert set(anchor["model"]) == {"zero_residual_anchor"}
    assert (anchor["predicted_pace_residual_seconds"] == 0.0).all()
    pd.testing.assert_series_equal(
        anchor["predicted_lap_duration_seconds"],
        anchor["prior_pace_anchor_seconds"],
        check_names=False,
    )


def test_prediction_metrics_and_session_comparison() -> None:
    frame = _frame()
    metrics = prediction_metrics(frame)
    assert metrics["absolute_mae"] > 0
    sessions = per_session_metrics(frame)
    assert set(sessions["session_key"]) == {1, 2, 3}

    reference = frame.copy()
    reference["model"] = "anchor"
    reference["predicted_lap_duration_seconds"] = reference["prior_pace_anchor_seconds"]
    reference["predicted_pace_residual_seconds"] = 0.0
    comparison = paired_session_comparison(frame, reference)
    assert comparison["session_count"] == 3
    assert (
        comparison["sessions_won"] + comparison["sessions_tied"] + comparison["sessions_lost"] == 3
    )


def test_residual_to_absolute_reconstruction() -> None:
    frame = _frame()
    reconstructed = frame["prior_pace_anchor_seconds"] + frame["predicted_pace_residual_seconds"]
    pd.testing.assert_series_equal(
        reconstructed,
        frame["predicted_lap_duration_seconds"],
        check_names=False,
    )


def test_serialized_model_predictions_round_trip(tmp_path) -> None:
    bundle = {"model": ConstantModel(), "features": ["previous_valid_lap_time"]}
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    predictions = loaded["model"].predict(_frame()[loaded["features"]])
    assert predictions == [0.1, 0.1, 0.1, 0.1]
