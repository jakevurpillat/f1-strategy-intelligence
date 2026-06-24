from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.phase3c import (
    ClipRule,
    apply_clipping,
    apply_fallback_policy,
    apply_shrinkage,
    latest_phase3c_run_pointer,
    phase3c_features,
    phase3c_frame,
)
from f1_strategy.simulation.artifacts import sha256_path


@dataclass(frozen=True)
class PacePrediction:
    raw_residual: float
    shrunken_residual: float
    selected_residual: float
    raw_lap_time: float
    shrunken_lap_time: float
    selected_lap_time: float
    fallback_used: str
    fallback_reason: str
    quality_tier: str


class PaceArtifactError(RuntimeError):
    """Raised when a frozen pace-model artifact fails integrity validation."""


class PaceComponentLoader:
    def __init__(self, config: AppConfig, run_dir: Path | None = None) -> None:
        if run_dir is None:
            run_dir = (
                config.simulation.model_run_dir
                if config.simulation.model_run_dir is not None
                else Path(latest_phase3c_run_pointer(config).read_text(encoding="utf-8"))
            )
        self.run_dir = run_dir
        self.model_path = run_dir / "phase3c_model.joblib"
        if not self.model_path.exists():
            raise FileNotFoundError(f"Phase 3C model artifact not found: {self.model_path}")
        self.bundle: dict[str, Any] = joblib.load(self.model_path)
        self.model = self.bundle["model"]
        self.features = list(self.bundle["features"])
        self.model_features = list(self.bundle["model_features"])
        self.categories: dict[str, list[str]] = {
            str(key): [str(item) for item in value]
            for key, value in self.bundle["categories"].items()
        }
        self.medians: dict[str, float] = {
            str(key): float(value) for key, value in self.bundle["medians"].items()
        }
        self.clip_rule: ClipRule = self.bundle["clip_rule"]
        self.locked_candidate = self.bundle["locked_candidate"]
        self.shrinkage_factor = float(self.locked_candidate["shrinkage_factor"])
        self.model_checksum = sha256_path(self.model_path)
        self._validate_model_checksum()
        self.model_version = self.run_dir.name
        self.git_commit = self._report_git_commit()
        self._residual_errors: np.ndarray | None = None
        expected_features = phase3c_features(config)
        if self.features != expected_features:
            raise ValueError("Phase 3C feature order does not match current approved feature set.")
        bundled_ranges = self.bundle.get("training_ranges")
        self.training_ranges = (
            {
                str(feature): {str(key): float(value) for key, value in stats.items()}
                for feature, stats in bundled_ranges.items()
            }
            if isinstance(bundled_ranges, dict)
            else training_feature_ranges(config, self.features)
        )

    def _validate_model_checksum(self) -> None:
        validation_path = self.run_dir / "phase3c_artifact_validation.json"
        if not validation_path.exists():
            return
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        expected = validation.get("model_checksum")
        artifact_checksums = validation.get("artifact_checksums")
        if expected is None and isinstance(artifact_checksums, dict):
            expected = artifact_checksums.get("phase3c_model.joblib")
        if expected is not None and str(expected) != self.model_checksum:
            raise PaceArtifactError(
                "Phase 3C model checksum mismatch: "
                f"expected {expected}, observed {self.model_checksum}"
            )

    def _report_git_commit(self) -> str | None:
        report_path = self.run_dir / "fresh_holdout_evaluation_report.json"
        if not report_path.exists():
            return None
        report = json.loads(report_path.read_text(encoding="utf-8"))
        git_commit = report.get("metadata", {}).get("git_commit")
        return str(git_commit) if git_commit is not None else None

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required Phase 3C features: {sorted(missing)}")
        transformed = frame.copy()
        for feature in self.features:
            if feature in self.categories:
                mapping = {value: index for index, value in enumerate(self.categories[feature])}
                transformed[f"__encoded_{feature}"] = (
                    transformed[feature].astype(str).map(mapping).fillna(-1).astype(int)
                )
            else:
                transformed[feature] = (
                    pd.to_numeric(transformed[feature], errors="coerce")
                    .fillna(self.medians.get(feature, 0.0))
                    .astype(float)
                )
        missing_model = set(self.model_features) - set(transformed.columns)
        if missing_model:
            raise ValueError(f"Missing encoded model features: {sorted(missing_model)}")
        return transformed

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        transformed = self.transform(frame)
        raw = pd.Series(
            self.model.predict(transformed[self.model_features]),
            index=transformed.index,
            dtype=float,
        )
        shrunk = apply_shrinkage(raw, self.shrinkage_factor)
        clipped = apply_clipping(shrunk, self.clip_rule)
        prediction = transformed.copy()
        prediction["raw_model_residual_prediction"] = raw
        prediction["shrunken_model_residual_prediction"] = shrunk
        prediction["selected_model_residual_prediction"] = clipped
        prediction["feature_missing_rate"] = frame[self.features].isna().mean(axis=1)
        if "target_pace_residual_seconds" not in prediction:
            prediction["target_pace_residual_seconds"] = 0.0
        if "target_lap_duration_seconds" not in prediction:
            prediction["target_lap_duration_seconds"] = prediction["prior_pace_anchor_seconds"]
        return apply_fallback_policy(
            prediction,
            residual_column="selected_model_residual_prediction",
            clip_rule=self.clip_rule,
            known_categories=self.categories,
        )

    def predict_one(self, row: dict[str, Any]) -> PacePrediction:
        output = self.predict_frame(pd.DataFrame([row])).iloc[0]
        anchor = float(output["prior_pace_anchor_seconds"])
        raw_residual = float(output["raw_model_residual_prediction"])
        shrunken_residual = float(output["shrunken_model_residual_prediction"])
        selected_residual = float(output["predicted_pace_residual_seconds"])
        return PacePrediction(
            raw_residual=raw_residual,
            shrunken_residual=shrunken_residual,
            selected_residual=selected_residual,
            raw_lap_time=anchor + raw_residual,
            shrunken_lap_time=anchor + shrunken_residual,
            selected_lap_time=float(output["predicted_lap_duration_seconds"]),
            fallback_used=str(output["fallback_used"]),
            fallback_reason=str(output["fallback_reason"]),
            quality_tier=str(output["prediction_quality_tier"]),
        )

    def validate_clean_process(self, tolerance: float = 1e-10) -> dict[str, Any]:
        input_path = self.run_dir / "serialization_validation_input.parquet"
        expected_path = self.run_dir / "serialization_validation_predictions.json"
        if not input_path.exists() or not expected_path.exists():
            raise FileNotFoundError("Phase 3C serialization validation artifacts are missing.")
        script = """
import json
import sys
import joblib
import pandas as pd
model_path, input_path = sys.argv[1:3]
bundle = joblib.load(model_path)
frame = pd.read_parquet(input_path)
predictions = bundle["model"].predict(frame[bundle["model_features"]])
print(json.dumps([float(value) for value in predictions]))
"""
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", script, str(self.model_path), str(input_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        clean = np.array(json.loads(proc.stdout))
        expected = np.array(json.loads(expected_path.read_text(encoding="utf-8")))
        max_diff = float(np.max(np.abs(clean - expected))) if len(clean) else 0.0
        return {
            "passed": max_diff <= tolerance,
            "max_absolute_prediction_difference": max_diff,
            "tolerance": tolerance,
            "model_checksum": self.model_checksum,
            "model_version": self.model_version,
            "git_commit": self.git_commit,
        }

    def residual_error_population(self) -> np.ndarray:
        if self._residual_errors is not None:
            return self._residual_errors
        predictions_path = self.run_dir / "fresh_holdout_predictions.csv"
        if not predictions_path.exists():
            self._residual_errors = np.array([], dtype=float)
            return self._residual_errors
        predictions = pd.read_csv(predictions_path, low_memory=False)
        selected = predictions[predictions["model"] == "phase3c_conservative_hgb"]
        self._residual_errors = (
            pd.to_numeric(selected["absolute_error"], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
        )
        return self._residual_errors


def training_feature_ranges(config: AppConfig, features: list[str]) -> dict[str, dict[str, float]]:
    frame = phase3c_frame(config, eligible_only=True)
    train = frame[frame["phase3c_split"].isin(["development_train", "development_validation"])]
    ranges: dict[str, dict[str, float]] = {}
    for feature in features:
        if feature not in train or not pd.api.types.is_numeric_dtype(train[feature]):
            continue
        series = pd.to_numeric(train[feature], errors="coerce").dropna().astype(float)
        if series.empty:
            continue
        ranges[feature] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "q01": float(series.quantile(0.01)),
            "q99": float(series.quantile(0.99)),
        }
    return ranges
