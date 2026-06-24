from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.phase3b import APPROVED_FEATURE_GROUPS
from f1_strategy.modeling.phase3c import ClipRule
from f1_strategy.simulation.artifacts import sha256_path, write_json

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


@pytest.fixture
def phase3c_artifact_dir(tmp_path: Path) -> Path:
    """Build a minimal production-schema Phase 3C artifact tree for unit tests."""

    features = _phase3c_feature_set_d()
    warehouse_dir = tmp_path / "warehouse"
    artifact_root = warehouse_dir / "model_artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    write_json(
        artifact_root / "approved_feature_manifest.json",
        {
            "created_at_utc": "2026-01-01T00:00:00+00:00",
            "target": "target_pace_residual_seconds",
            "prediction_timestamp": "immediately before target lap begins",
            "features": [
                {
                    "feature_name": feature,
                    "group": _feature_group(feature),
                    "data_type": "string" if feature in _CATEGORICAL_FEATURES else "float",
                    "categorical": feature in _CATEGORICAL_FEATURES,
                }
                for feature in features
            ],
            "rejected_features": [],
        },
    )

    categories = {
        "compound": ["HARD", "MEDIUM", "SOFT"],
        "neutralization_status_before_target_lap": ["GREEN", "SC", "VSC"],
        "previous_lap_neutralization_status": ["GREEN", "SC", "VSC"],
    }
    medians = {feature: 0.0 for feature in features if feature not in categories}
    medians["prior_pace_anchor_seconds"] = 90.0
    medians["previous_valid_lap_time"] = 90.0
    model_features = [
        f"__encoded_{feature}" if feature in categories else feature for feature in features
    ]
    model_frame = pd.DataFrame([dict.fromkeys(model_features, 0.0)])
    model = DummyRegressor(strategy="constant", constant=0.25)
    model.fit(model_frame, [0.25])

    run_dir = artifact_root / "phase3c" / "pytest_phase3c_artifact"
    run_dir.mkdir(parents=True, exist_ok=True)
    validation_input = model_frame.copy()
    validation_input.to_parquet(run_dir / "serialization_validation_input.parquet", index=False)
    expected = [float(value) for value in model.predict(validation_input[model_features])]
    write_json(run_dir / "serialization_validation_predictions.json", expected)
    write_json(
        run_dir / "fresh_holdout_evaluation_report.json",
        {
            "metadata": {"git_commit": "pytest-fixture"},
            "strategy_simulation_readiness": {
                "decision": "ready_for_initial_phase4_pace_component"
            },
        },
    )
    pd.DataFrame(
        {
            "model": ["phase3c_conservative_hgb"] * 6,
            "absolute_error": [0.10, -0.05, 0.03, -0.02, 0.04, -0.01],
        }
    ).to_csv(run_dir / "fresh_holdout_predictions.csv", index=False)
    training_ranges = {
        feature: {"min": -1000.0, "max": 1000.0, "q01": -100.0, "q99": 100.0}
        for feature in features
        if feature not in categories
    }
    joblib.dump(
        {
            "model": model,
            "features": features,
            "model_features": model_features,
            "categories": categories,
            "medians": medians,
            "clip_rule": ClipRule(name="none", lower=None, upper=None, statistic={}),
            "locked_candidate": {"shrinkage_factor": 0.75},
            "training_ranges": training_ranges,
        },
        run_dir / "phase3c_model.joblib",
    )
    write_json(
        run_dir / "phase3c_artifact_validation.json",
        {
            "passed": True,
            "max_absolute_prediction_difference": 0.0,
            "tolerance": 1e-10,
            "clean_process": True,
            "model_checksum": sha256_path(run_dir / "phase3c_model.joblib"),
            "required_files_present": {
                "phase3c_model.joblib": True,
                "fresh_holdout_evaluation_report.json": True,
                "fresh_holdout_predictions.csv": True,
            },
        },
    )
    return run_dir


_CATEGORICAL_FEATURES = {
    "compound",
    "neutralization_status_before_target_lap",
    "previous_lap_neutralization_status",
}


def _phase3c_feature_set_d() -> list[str]:
    skipped_by_phase3c_manifest = {"previous_position_change", "weather_quality_flag"}
    ordered = (
        *APPROVED_FEATURE_GROUPS["pace_history"],
        *APPROVED_FEATURE_GROUPS["lap_tyre_state"],
        *APPROVED_FEATURE_GROUPS["environment"],
        *APPROVED_FEATURE_GROUPS["race_state"],
    )
    return [feature for feature in ordered if feature not in skipped_by_phase3c_manifest]


def _feature_group(feature: str) -> str:
    for group, features in APPROVED_FEATURE_GROUPS.items():
        if feature in features:
            return group
    return "unassigned"
