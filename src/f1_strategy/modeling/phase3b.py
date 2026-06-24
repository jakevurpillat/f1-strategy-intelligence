from __future__ import annotations

import hashlib
import itertools
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.baselines import _residual_hierarchical_predict, assign_splits
from f1_strategy.modeling.dataset import PREDICTOR_COLUMNS, artifact_dir, load_model_frame
from f1_strategy.warehouse.builder import warehouse_path

RANDOM_SEED = 202503
TARGET = "target_pace_residual_seconds"
ABSOLUTE_TARGET = "target_lap_duration_seconds"
ANCHOR = "prior_pace_anchor_seconds"
SPLIT_ORDER = ("train", "validation", "test")
BASELINE_MODELS = (
    "previous_valid_lap",
    "zero_residual_anchor",
    "hierarchical_residual_median",
    "ridge_linear_residual",
)

EVALUATION_ONLY = {
    ABSOLUTE_TARGET,
    TARGET,
    "target_is_valid_clean_lap",
    "target_invalid_reason",
    "target_compound",
    "target_tyre_age",
    "reconstructed_actual_lap_duration_seconds",
    "residual_training_eligible",
    "residual_exclusion_reason",
    "primary_exclusion_reason",
    "anchor_method",
    "anchor_oldest_lap_number",
    "anchor_newest_lap_number",
    "feature_cutoff_timestamp",
    "weather_observation_timestamp",
}

APPROVED_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "pace_history": (
        "prior_pace_anchor_seconds",
        "previous_valid_lap_time",
        "rolling_3_prior_valid_lap_median",
        "rolling_5_prior_valid_lap_median",
        "rolling_prior_lap_stddev",
        "recent_prior_lap_pace_trend",
        "prior_best_valid_lap",
        "laps_since_previous_valid_lap",
        "number_of_valid_historical_laps_available",
        "anchor_lap_count",
        "historical_lap_count",
    ),
    "lap_tyre_state": (
        "compound",
        "tyre_age_at_target_lap",
        "stint_number",
        "target_lap_number",
        "laps_remaining_before_target_lap",
    ),
    "environment": (
        "air_temperature",
        "track_temperature",
        "rainfall",
        "humidity",
        "pressure",
        "wind_speed",
        "weather_observation_age_seconds",
        "weather_quality_flag",
        "neutralization_status_before_target_lap",
        "previous_lap_neutralization_status",
    ),
    "race_state": (
        "position_before_target_lap",
        "previous_position_change",
        "gap_to_leader_before_target_lap",
        "interval_to_car_ahead_before_target_lap",
        "traffic_proxy",
        "previous_lap_was_pit_in",
        "previous_lap_was_pit_out",
    ),
    "identity_context": (
        "driver_id",
        "team_id",
        "circuit_key",
        "season",
    ),
}

ABLATION_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "A_pace_history_only": APPROVED_FEATURE_GROUPS["pace_history"],
    "B_pace_lap_tyre_state": (
        *APPROVED_FEATURE_GROUPS["pace_history"],
        *APPROVED_FEATURE_GROUPS["lap_tyre_state"],
    ),
    "C_pace_tyre_environment": (
        *APPROVED_FEATURE_GROUPS["pace_history"],
        *APPROVED_FEATURE_GROUPS["lap_tyre_state"],
        *APPROVED_FEATURE_GROUPS["environment"],
    ),
    "D_pace_tyre_environment_race_state": (
        *APPROVED_FEATURE_GROUPS["pace_history"],
        *APPROVED_FEATURE_GROUPS["lap_tyre_state"],
        *APPROVED_FEATURE_GROUPS["environment"],
        *APPROVED_FEATURE_GROUPS["race_state"],
    ),
    "E_full_approved": tuple(
        column for group in APPROVED_FEATURE_GROUPS.values() for column in group
    ),
}


@dataclass(frozen=True)
class EncodedDataset:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    features: list[str]
    categorical: list[str]
    medians: dict[str, float]
    categories: dict[str, list[str]]


def phase3b_dir(config: AppConfig) -> Path:
    path = artifact_dir(config) / "phase3b"
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_run_pointer(config: AppConfig) -> Path:
    return phase3b_dir(config) / "latest_run.txt"


def _json_default(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return str(value.isoformat())
    return str(value)


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=_json_default), encoding="utf-8"
    )
    return path


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_output(args: list[str]) -> str:
    return subprocess.run(  # noqa: S603
        args, check=True, capture_output=True, text=True
    ).stdout.strip()


def git_commit() -> str:
    return _git_output(["git", "rev-parse", "HEAD"])


def git_dirty() -> bool:
    return bool(_git_output(["git", "status", "--porcelain"]))


def _config_checksum(config: AppConfig) -> str:
    return _sha256_text(config.model_dump_json())


def _frame_checksum(frame: pd.DataFrame) -> str:
    data = frame.sort_values(["session_key", "driver_id", "target_lap_number"]).to_json(
        orient="records", date_format="iso"
    )
    return _sha256_text(data)


def _load_frame_with_splits(config: AppConfig) -> pd.DataFrame:
    frame = assign_splits(config, load_model_frame(config))
    frame["is_wet"] = frame["rainfall"].fillna(False).astype(bool)
    warehouse = warehouse_path(config)
    if warehouse.exists():
        with duckdb.connect(str(warehouse), read_only=True) as connection:
            session_context = connection.execute(
                """
                select
                    s.session_key,
                    s.date_start_utc as session_date_utc,
                    s.location,
                    coalesce(m.meeting_name, s.country_name) as meeting_name
                from dim_session s
                left join dim_meeting m
                    on s.meeting_key = m.meeting_key
                """
            ).fetch_df()
        frame = frame.merge(session_context, on="session_key", how="left")
    return frame


def _modeling_frame(config: AppConfig) -> pd.DataFrame:
    frame = _load_frame_with_splits(config)
    return frame[frame["residual_training_eligible"]].copy()


def run_metadata(config: AppConfig, frame: pd.DataFrame, *, run_id: str) -> dict[str, Any]:
    artifacts = artifact_dir(config)
    feature_registry = artifacts / "feature_registry.json"
    split_report = artifacts / "split_report.json"
    lock_path = Path("uv.lock")
    return {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "dependency_lock_checksum": _sha256_path(lock_path) if lock_path.exists() else None,
        "configuration_checksum": _config_checksum(config),
        "model_dataset_checksum": _frame_checksum(frame),
        "feature_registry_checksum": _sha256_path(feature_registry)
        if feature_registry.exists()
        else None,
        "split_manifest_checksum": _sha256_path(split_report) if split_report.exists() else None,
        "random_seed": RANDOM_SEED,
    }


def _metric_dict(actual: pd.Series, pred: pd.Series) -> dict[str, float | int]:
    errors = pred - actual
    return {
        "row_count": int(actual.notna().sum()),
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(mean_squared_error(actual, pred) ** 0.5),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "bias": float(np.mean(errors)),
    }


def prediction_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    return {
        **{
            f"residual_{key}": value
            for key, value in _metric_dict(
                frame[TARGET], frame["predicted_pace_residual_seconds"]
            ).items()
        },
        **{
            f"absolute_{key}": value
            for key, value in _metric_dict(
                frame[ABSOLUTE_TARGET], frame["predicted_lap_duration_seconds"]
            ).items()
        },
    }


def per_session_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for session_key, group in frame.groupby("session_key", dropna=False):
        metrics = prediction_metrics(group)
        rows.append(
            {
                "session_key": int(session_key),
                "model": str(group["model"].iloc[0]),
                "split": str(group["split"].iloc[0]),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def aggregate_from_session_metrics(session_frame: pd.DataFrame) -> dict[str, float]:
    return {
        "mean_session_absolute_mae": float(session_frame["absolute_mae"].mean()),
        "median_session_absolute_mae": float(session_frame["absolute_mae"].median()),
        "worst_quartile_session_absolute_mae": float(session_frame["absolute_mae"].quantile(0.75)),
        "mean_session_residual_mae": float(session_frame["residual_mae"].mean()),
        "mean_session_absolute_bias": float(session_frame["absolute_bias"].mean()),
    }


def paired_session_comparison(
    candidate: pd.DataFrame, reference: pd.DataFrame, *, tolerance: float = 1e-9
) -> dict[str, Any]:
    left = per_session_metrics(candidate)[["session_key", "absolute_mae"]].rename(
        columns={"absolute_mae": "candidate_mae"}
    )
    right = per_session_metrics(reference)[["session_key", "absolute_mae"]].rename(
        columns={"absolute_mae": "reference_mae"}
    )
    merged = left.merge(right, on="session_key", how="inner")
    improvement = merged["reference_mae"] - merged["candidate_mae"]
    return {
        "session_count": len(merged),
        "sessions_won": int((improvement > tolerance).sum()),
        "sessions_tied": int((improvement.abs() <= tolerance).sum()),
        "sessions_lost": int((improvement < -tolerance).sum()),
        "median_session_improvement": float(improvement.median()) if len(merged) else None,
        "worst_session_degradation": float(improvement.min()) if len(merged) else None,
        "best_session_improvement": float(improvement.max()) if len(merged) else None,
    }


def bootstrap_session_ci(
    frame: pd.DataFrame,
    *,
    metric_column: str = "absolute_mae",
    repetitions: int = 500,
    seed: int = RANDOM_SEED,
    confidence: float = 0.95,
) -> dict[str, Any]:
    session_metrics = per_session_metrics(frame)
    values = session_metrics[metric_column].to_numpy()
    if len(values) < 3:
        return {
            "session_count": len(values),
            "bootstrap_repetitions": repetitions,
            "random_seed": seed,
            "confidence_level": confidence,
            "meaningful": False,
            "reason": "fewer than three sessions",
        }
    rng = np.random.default_rng(seed)
    samples = [
        float(np.mean(rng.choice(values, size=len(values), replace=True)))
        for _ in range(repetitions)
    ]
    alpha = 1.0 - confidence
    return {
        "session_count": len(values),
        "bootstrap_repetitions": repetitions,
        "random_seed": seed,
        "confidence_level": confidence,
        "meaningful": True,
        "mean": float(np.mean(values)),
        "lower": float(np.quantile(samples, alpha / 2)),
        "upper": float(np.quantile(samples, 1 - alpha / 2)),
    }


def bootstrap_paired_improvement_ci(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    repetitions: int = 500,
    seed: int = RANDOM_SEED,
    confidence: float = 0.95,
) -> dict[str, Any]:
    left = per_session_metrics(candidate)[["session_key", "absolute_mae"]].rename(
        columns={"absolute_mae": "candidate_mae"}
    )
    right = per_session_metrics(reference)[["session_key", "absolute_mae"]].rename(
        columns={"absolute_mae": "reference_mae"}
    )
    merged = left.merge(right, on="session_key", how="inner")
    improvements = (merged["reference_mae"] - merged["candidate_mae"]).to_numpy()
    if len(improvements) < 3:
        return {
            "session_count": len(improvements),
            "bootstrap_repetitions": repetitions,
            "random_seed": seed,
            "confidence_level": confidence,
            "meaningful": False,
            "reason": "fewer than three sessions",
        }
    rng = np.random.default_rng(seed)
    samples = [
        float(np.mean(rng.choice(improvements, size=len(improvements), replace=True)))
        for _ in range(repetitions)
    ]
    alpha = 1.0 - confidence
    return {
        "session_count": len(improvements),
        "bootstrap_repetitions": repetitions,
        "random_seed": seed,
        "confidence_level": confidence,
        "meaningful": True,
        "mean_paired_improvement": float(np.mean(improvements)),
        "lower": float(np.quantile(samples, alpha / 2)),
        "upper": float(np.quantile(samples, 1 - alpha / 2)),
    }


def split_composition(config: AppConfig) -> list[dict[str, Any]]:
    frame = _load_frame_with_splits(config)
    rows: list[dict[str, Any]] = []
    train_circuits = set(frame.loc[frame["split"] == "train", "circuit_key"].dropna())
    for split in SPLIT_ORDER:
        group = frame[frame["split"] == split]
        if group.empty:
            continue
        eligible = group[group["residual_training_eligible"]]
        for session_key, session in group.groupby("session_key"):
            rows.append(
                {
                    "split": split,
                    "session_key": int(session_key),
                    "meeting_key": int(session["meeting_key"].iloc[0]),
                    "meeting_name": str(session.get("meeting_name", pd.Series([""])).iloc[0])
                    if "meeting_name" in session
                    else None,
                    "season": int(session["season"].iloc[0]),
                    "circuit_key": int(session["circuit_key"].iloc[0])
                    if pd.notna(session["circuit_key"].iloc[0])
                    else None,
                    "circuit_short_name": str(session["circuit_short_name"].iloc[0]),
                    "date": str(session["session_date_utc"].iloc[0])
                    if "session_date_utc" in session
                    and pd.notna(session["session_date_utc"].iloc[0])
                    else str(session["feature_cutoff_timestamp"].min()),
                    "total_rows": len(session),
                    "residual_eligible_rows": int(session["residual_training_eligible"].sum()),
                    "eligible_percentage": float(session["residual_training_eligible"].mean()),
                    "drivers": int(session["driver_id"].nunique()),
                    "teams": int(session["team_id"].nunique()),
                    "compounds": sorted(session["compound"].dropna().astype(str).unique().tolist()),
                    "wet_rows": int(session["is_wet"].sum()),
                    "dry_rows": int((~session["is_wet"]).sum()),
                    "seen_circuit_relative_to_training": bool(
                        session["circuit_key"].iloc[0] in train_circuits
                    )
                    if split != "train"
                    else True,
                    "eligible_driver_count": int(eligible["driver_id"].nunique()),
                }
            )
    return rows


def benchmark_report(config: AppConfig) -> Path:
    frame = _modeling_frame(config)
    predictions_path = artifact_dir(config) / "baseline_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError("Run evaluate-baselines before benchmark-report.")
    predictions = pd.read_csv(predictions_path)
    predictions = predictions.rename(
        columns={
            "residual_prediction": "predicted_pace_residual_seconds",
            "prediction": "predicted_lap_duration_seconds",
        }
    )
    enriched = predictions.merge(
        frame[
            [
                "session_key",
                "driver_id",
                "target_lap_number",
                "split",
                "circuit_key",
                "compound",
                "target_tyre_age",
                "is_wet",
            ]
        ],
        on=["session_key", "driver_id", "target_lap_number", "split"],
        how="left",
    )
    enriched = pd.concat([_baseline_train_predictions(config, frame), enriched], ignore_index=True)
    metrics: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    ci: dict[str, Any] = {}
    for split in SPLIT_ORDER:
        split_predictions = enriched[enriched["split"] == split]
        if split_predictions.empty:
            continue
        metrics[split] = {}
        paired[split] = {}
        ci[split] = {}
        for model, model_frame in split_predictions.groupby("model"):
            aggregate = prediction_metrics(model_frame)
            session = per_session_metrics(model_frame)
            metrics[split][model] = {
                "row_weighted": aggregate,
                "equally_weighted_sessions": aggregate_from_session_metrics(session),
                "median_session_absolute_mae": float(session["absolute_mae"].median()),
            }
            ci[split][model] = bootstrap_session_ci(model_frame)
        for model in sorted(split_predictions["model"].unique()):
            if model == "zero_residual_anchor":
                continue
            candidate = split_predictions[split_predictions["model"] == model]
            for reference_model in ("zero_residual_anchor", "previous_valid_lap"):
                reference = split_predictions[split_predictions["model"] == reference_model]
                paired[split][f"{model}_vs_{reference_model}"] = paired_session_comparison(
                    candidate, reference
                )
                ci[split][f"{model}_vs_{reference_model}_paired_improvement"] = (
                    bootstrap_paired_improvement_ci(candidate, reference)
                )
    output = artifact_dir(config) / "phase3b_baseline_benchmark.json"
    report = {
        "metadata": run_metadata(config, frame, run_id="baseline_benchmark"),
        "split_composition": split_composition(config),
        "metrics": metrics,
        "paired_session_comparisons": paired,
        "confidence_intervals": ci,
    }
    return _write_json(output, report)


def _baseline_train_predictions(config: AppConfig, frame: pd.DataFrame) -> pd.DataFrame:
    train = frame[frame["split"] == "train"].copy()
    if train.empty:
        return pd.DataFrame()
    predictions: list[pd.DataFrame] = []
    previous_residual = train["previous_valid_lap_time"] - train[ANCHOR]
    hierarchical_residual, _ = _residual_hierarchical_predict(train, train)
    for model_name, residual in (
        ("previous_valid_lap", previous_residual),
        ("zero_residual_anchor", pd.Series(0.0, index=train.index)),
        ("hierarchical_residual_median", hierarchical_residual),
    ):
        output = train.copy()
        output["model"] = model_name
        output["predicted_pace_residual_seconds"] = residual
        output["predicted_lap_duration_seconds"] = output[ANCHOR] + residual
        output["residual_error"] = output["predicted_pace_residual_seconds"] - output[TARGET]
        output["absolute_error"] = (
            output["predicted_lap_duration_seconds"] - output[ABSOLUTE_TARGET]
        )
        predictions.append(output)
    ridge_path = artifact_dir(config) / "ridge_linear_residual_baseline.joblib"
    if ridge_path.exists():
        ridge = joblib.load(ridge_path)
        residual = pd.Series(ridge.predict(train[list(PREDICTOR_COLUMNS)]), index=train.index)
        output = train.copy()
        output["model"] = "ridge_linear_residual"
        output["predicted_pace_residual_seconds"] = residual
        output["predicted_lap_duration_seconds"] = output[ANCHOR] + residual
        output["residual_error"] = output["predicted_pace_residual_seconds"] - output[TARGET]
        output["absolute_error"] = (
            output["predicted_lap_duration_seconds"] - output[ABSOLUTE_TARGET]
        )
        predictions.append(output)
    return pd.concat(predictions, ignore_index=True)


def _approved_features() -> list[str]:
    approved = list(dict.fromkeys(ABLATION_FEATURE_SETS["E_full_approved"]))
    return [feature for feature in approved if feature in PREDICTOR_COLUMNS]


def approved_feature_manifest(config: AppConfig) -> Path:
    return artifact_dir(config) / "approved_feature_manifest.json"


def audit_features(config: AppConfig) -> Path:
    frame = _load_frame_with_splits(config)
    registry_path = artifact_dir(config) / "feature_registry.json"
    registry = (
        json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else []
    )
    train = frame[frame["split"] == "train"]
    approved = set(_approved_features())
    rows: list[dict[str, Any]] = []
    manifest_features: list[dict[str, Any]] = []
    for entry in registry:
        name = str(entry["feature_name"])
        if name not in frame.columns:
            continue
        series = frame[name]
        split_missing = {
            split: float(frame.loc[frame["split"] == split, name].isna().mean())
            for split in SPLIT_ORDER
            if not frame.loc[frame["split"] == split].empty
        }
        train_values = set(train[name].dropna().astype(str))
        unseen_rates: dict[str, float] = {}
        for split in ("validation", "test"):
            split_values = frame.loc[frame["split"] == split, name].dropna().astype(str)
            unseen_rates[split] = (
                float((~split_values.isin(train_values)).mean()) if len(split_values) else 0.0
            )
        unique_count = int(series.nunique(dropna=True))
        missing_rate = float(series.isna().mean())
        constant = unique_count <= 1
        near_constant = bool(
            series.value_counts(dropna=False, normalize=True).head(1).iloc[0] > 0.995
        )
        rejected_reasons: list[str] = []
        if name in EVALUATION_ONLY or name not in PREDICTOR_COLUMNS:
            rejected_reasons.append("evaluation_or_target_only")
        if missing_rate > 0.80:
            rejected_reasons.append("excessive_missingness")
        if constant or near_constant:
            rejected_reasons.append("constant_or_near_constant")
        if name in {"meeting_key", "session_key", "feature_completeness_score"}:
            rejected_reasons.append("unstable_or_duplicate_identifier")
        approved_for_training = name in approved and not rejected_reasons
        row = {
            "feature_name": name,
            "data_type": entry.get("data_type"),
            "source_table": entry.get("source"),
            "feature_timestamp": entry.get("feature_timestamp"),
            "missing_rate_by_split": split_missing,
            "unique_value_count": unique_count,
            "unseen_validation_category_rate": unseen_rates["validation"],
            "unseen_test_category_rate": unseen_rates["test"],
            "distribution_shift_by_split": _distribution_shift(frame, name),
            "constant_or_near_constant": constant or near_constant,
            "available_before_target_lap_start": entry.get("feature_timestamp")
            == "feature_cutoff_timestamp or earlier",
            "approved_for_training": approved_for_training,
            "rejection_reasons": rejected_reasons,
        }
        rows.append(row)
        if approved_for_training:
            manifest_features.append(
                {
                    "feature_name": name,
                    "group": _feature_group(name),
                    "data_type": row["data_type"],
                    "categorical": bool(entry.get("is_categorical")),
                }
            )
    audit_path = artifact_dir(config) / "phase3b_feature_audit.json"
    manifest_path = approved_feature_manifest(config)
    _write_json(audit_path, {"features": rows})
    return _write_json(
        manifest_path,
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "target": TARGET,
            "prediction_timestamp": "immediately before target lap begins",
            "features": manifest_features,
            "rejected_features": [row for row in rows if not row["approved_for_training"]],
        },
    )


def _distribution_shift(frame: pd.DataFrame, feature: str) -> dict[str, Any]:
    if pd.api.types.is_numeric_dtype(frame[feature]) or pd.api.types.is_bool_dtype(frame[feature]):
        train = frame.loc[frame["split"] == "train", feature]
        result: dict[str, Any] = {}
        for split in ("validation", "test"):
            values = frame.loc[frame["split"] == split, feature]
            result[split] = {
                "mean_delta_vs_train": float(values.mean() - train.mean())
                if values.notna().any() and train.notna().any()
                else None,
                "median_delta_vs_train": float(values.median() - train.median())
                if values.notna().any() and train.notna().any()
                else None,
            }
        return result
    train_values = set(frame.loc[frame["split"] == "train", feature].dropna().astype(str))
    return {
        split: {
            "unseen_values": sorted(
                set(frame.loc[frame["split"] == split, feature].dropna().astype(str)) - train_values
            )[:25]
        }
        for split in ("validation", "test")
    }


def _feature_group(feature: str) -> str:
    for group, columns in APPROVED_FEATURE_GROUPS.items():
        if feature in columns:
            return group
    return "unassigned"


def load_approved_features(config: AppConfig) -> list[str]:
    path = approved_feature_manifest(config)
    if not path.exists():
        audit_features(config)
    data = json.loads(path.read_text(encoding="utf-8"))
    features = [str(item["feature_name"]) for item in data["features"]]
    forbidden = set(features) & EVALUATION_ONLY
    if forbidden:
        raise ValueError(f"Forbidden target/evaluation features approved: {sorted(forbidden)}")
    return features


def _categorical_features(frame: pd.DataFrame, features: list[str]) -> list[str]:
    return [
        feature
        for feature in features
        if not pd.api.types.is_numeric_dtype(frame[feature])
        and not pd.api.types.is_bool_dtype(frame[feature])
    ]


def encode_splits(frame: pd.DataFrame, features: list[str]) -> EncodedDataset:
    train_raw = frame[frame["split"] == "train"].copy()
    validation_raw = frame[frame["split"] == "validation"].copy()
    test_raw = frame[frame["split"] == "test"].copy()
    categorical = _categorical_features(train_raw, features)
    numeric = [feature for feature in features if feature not in categorical]
    medians = {
        feature: float(train_raw[feature].median()) if train_raw[feature].notna().any() else 0.0
        for feature in numeric
    }
    categories = {
        feature: sorted(train_raw[feature].dropna().astype(str).unique().tolist())
        for feature in categorical
    }
    model_features = [
        f"__encoded_{feature}" if feature in categorical else feature for feature in features
    ]

    def transform(raw: pd.DataFrame) -> pd.DataFrame:
        transformed = raw.copy()
        for feature in numeric:
            transformed[feature] = transformed[feature].fillna(medians[feature]).astype(float)
        for feature in categorical:
            mapping = {value: index for index, value in enumerate(categories[feature])}
            transformed[f"__encoded_{feature}"] = (
                transformed[feature].astype(str).map(mapping).fillna(-1).astype(int)
            )
        return transformed

    return EncodedDataset(
        train=transform(train_raw),
        validation=transform(validation_raw),
        test=transform(test_raw),
        features=model_features,
        categorical=[f"__encoded_{feature}" for feature in categorical],
        medians=medians,
        categories=categories,
    )


def _predict_frame(
    model: Any, frame: pd.DataFrame, features: list[str], model_name: str
) -> pd.DataFrame:
    residual = pd.Series(model.predict(frame[features]), index=frame.index, dtype=float)
    output = frame.copy()
    output["model"] = model_name
    output["predicted_pace_residual_seconds"] = residual
    output["predicted_lap_duration_seconds"] = output[ANCHOR] + residual
    output["residual_error"] = output["predicted_pace_residual_seconds"] - output[TARGET]
    output["absolute_error"] = output["predicted_lap_duration_seconds"] - output[ABSOLUTE_TARGET]
    return output


def _fit_hist(train: pd.DataFrame, features: list[str]) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        max_iter=120,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=0.1,
        random_state=RANDOM_SEED,
    )
    model.fit(train[features], train[TARGET])
    return model


def _lightgbm_model(params: dict[str, Any] | None = None) -> Any:
    import lightgbm as lgb

    base: dict[str, Any] = {
        "objective": "regression",
        "n_estimators": 180,
        "learning_rate": 0.035,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 80,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.05,
        "reg_lambda": 1.0,
        "random_state": RANDOM_SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    if params:
        base.update(params)
    return lgb.LGBMRegressor(**base)


def _fit_lightgbm(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    params: dict[str, Any] | None = None,
) -> Any:
    import lightgbm as lgb

    model = _lightgbm_model(params)
    model.fit(
        train[features],
        train[TARGET],
        eval_set=[(validation[features], validation[TARGET])],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    return model


def _fit_lightgbm_final(
    train: pd.DataFrame,
    features: list[str],
    params: dict[str, Any] | None = None,
) -> Any:
    model = _lightgbm_model(params)
    model.fit(train[features], train[TARGET])
    return model


def _baseline_reference(config: AppConfig) -> pd.DataFrame:
    path = artifact_dir(config) / "baseline_predictions.csv"
    if not path.exists():
        raise FileNotFoundError("Run evaluate-baselines before boosted modeling.")
    return pd.read_csv(path).rename(
        columns={
            "residual_prediction": "predicted_pace_residual_seconds",
            "prediction": "predicted_lap_duration_seconds",
        }
    )


def _checkpoint_gate(validation: pd.DataFrame, baseline: pd.DataFrame) -> dict[str, Any]:
    anchor = baseline[
        (baseline["split"] == "validation") & (baseline["model"] == "zero_residual_anchor")
    ]
    previous = baseline[
        (baseline["split"] == "validation") & (baseline["model"] == "previous_valid_lap")
    ]
    model_metrics = prediction_metrics(validation)
    anchor_metrics = prediction_metrics(anchor)
    previous_metrics = prediction_metrics(previous)
    anchor_pair = paired_session_comparison(validation, anchor)
    predictions_reasonable = bool(
        validation["predicted_lap_duration_seconds"].between(50, 180).mean() > 0.99
    )
    passes = (
        float(model_metrics["absolute_mae"]) <= float(anchor_metrics["absolute_mae"])
        and anchor_pair["sessions_won"] >= anchor_pair["sessions_lost"]
        and predictions_reasonable
    )
    return {
        "passes": passes,
        "model_validation": model_metrics,
        "zero_residual_anchor_validation": anchor_metrics,
        "previous_valid_lap_validation": previous_metrics,
        "paired_vs_anchor": anchor_pair,
        "predictions_reasonable": predictions_reasonable,
        "notes": (
            "Checkpoint passed; tuning may proceed."
            if passes
            else (
                "Checkpoint failed; tuning results are diagnostic and final success must "
                "be judged honestly."
            )
        ),
    }


def create_run_dir(config: AppConfig, label: str) -> Path:
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{label}"
    path = phase3b_dir(config) / run_id
    path.mkdir(parents=True, exist_ok=False)
    latest_run_pointer(config).write_text(str(path), encoding="utf-8")
    return path


def train_boosted(config: AppConfig) -> Path:
    frame = _modeling_frame(config)
    features = load_approved_features(config)
    encoded = encode_splits(frame, features)
    run_dir = create_run_dir(config, "untuned")
    metadata = run_metadata(config, frame, run_id=run_dir.name)
    hist = _fit_hist(encoded.train, encoded.features)
    lgbm = _fit_lightgbm(encoded.train, encoded.validation, encoded.features)
    baseline = _baseline_reference(config)
    hist_validation = _predict_frame(
        hist, encoded.validation, encoded.features, "hist_gradient_boosting"
    )
    lgb_validation = _predict_frame(lgbm, encoded.validation, encoded.features, "lightgbm_untuned")
    train_predictions = _predict_frame(lgbm, encoded.train, encoded.features, "lightgbm_untuned")
    checkpoint = _checkpoint_gate(lgb_validation, baseline)
    predictions = pd.concat([train_predictions, hist_validation, lgb_validation], ignore_index=True)
    predictions.to_csv(run_dir / "untuned_predictions.csv", index=False)
    _write_json(
        run_dir / "untuned_checkpoint_report.json",
        {
            "metadata": metadata,
            "feature_count": len(features),
            "features": features,
            "model_features": encoded.features,
            "hist_validation": prediction_metrics(hist_validation),
            "lightgbm_train": prediction_metrics(train_predictions),
            "lightgbm_validation": prediction_metrics(lgb_validation),
            "learning_curve": getattr(lgbm, "evals_result_", {}),
            "checkpoint_gate": checkpoint,
            "largest_errors": lgb_validation.reindex(
                lgb_validation["absolute_error"].abs().sort_values(ascending=False).index
            )
            .head(25)
            .to_dict(orient="records"),
        },
    )
    joblib.dump(
        {
            "model": lgbm,
            "hist_model": hist,
            "features": features,
            "model_features": encoded.features,
            "categorical": encoded.categorical,
            "medians": encoded.medians,
            "categories": encoded.categories,
            "metadata": metadata,
        },
        run_dir / "untuned_model.joblib",
    )
    return run_dir


def rolling_origin_folds(
    config: AppConfig, min_train_sessions: int = 10, validation_size: int = 3
) -> list[dict[str, Any]]:
    frame = _modeling_frame(config)
    non_test = frame[frame["split"].isin(["train", "validation"])]
    session_dates = non_test.groupby("session_key")["feature_cutoff_timestamp"].min().sort_values()
    sessions = [int(session) for session in session_dates.index]
    folds: list[dict[str, Any]] = []
    start = min_train_sessions
    while start + validation_size <= len(sessions):
        folds.append(
            {
                "fold": len(folds) + 1,
                "train_sessions": sessions[:start],
                "validation_sessions": sessions[start : start + validation_size],
            }
        )
        start += validation_size
    if not folds and len(sessions) >= min_train_sessions + 1:
        folds.append(
            {
                "fold": 1,
                "train_sessions": sessions[:min_train_sessions],
                "validation_sessions": sessions[min_train_sessions:],
            }
        )
    return folds


def _fit_fold(
    frame: pd.DataFrame,
    features: list[str],
    fold: dict[str, Any],
    params: dict[str, Any],
    model_name: str,
) -> pd.DataFrame:
    fold_frame = frame.copy()
    fold_frame["split"] = np.where(
        fold_frame["session_key"].isin(fold["train_sessions"]),
        "train",
        np.where(
            fold_frame["session_key"].isin(fold["validation_sessions"]), "validation", "ignore"
        ),
    )
    fold_frame = fold_frame[fold_frame["split"].isin(["train", "validation"])]
    encoded = encode_splits(fold_frame, features)
    model = _fit_lightgbm(encoded.train, encoded.validation, encoded.features, params)
    return _predict_frame(model, encoded.validation, encoded.features, model_name)


def tune_boosted(config: AppConfig) -> Path:
    frame = _modeling_frame(config)
    features = load_approved_features(config)
    folds = rolling_origin_folds(config)
    run_dir = create_run_dir(config, "tuning")
    search_space = [
        {
            "learning_rate": lr,
            "n_estimators": rounds,
            "num_leaves": leaves,
            "max_depth": depth,
            "min_child_samples": child,
            "colsample_bytree": colsample,
            "subsample": subsample,
            "reg_alpha": alpha,
            "reg_lambda": lambd,
        }
        for lr, rounds, leaves, depth, child, colsample, subsample, alpha, lambd in (
            itertools.product(
                (0.025, 0.04),
                (160, 260),
                (7, 15),
                (3, 4),
                (60, 100),
                (0.8,),
                (0.85,),
                (0.0, 0.05),
                (0.5, 1.5),
            )
        )
    ][:8]
    trials: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for trial_index, params in enumerate(search_space, start=1):
        started = time.perf_counter()
        fold_predictions = [
            _fit_fold(frame, features, fold, params, f"lightgbm_trial_{trial_index}")
            for fold in folds
        ]
        prediction_frame = pd.concat(fold_predictions, ignore_index=True)
        session = per_session_metrics(prediction_frame)
        objective = float(session["absolute_mae"].mean())
        anchor = _fold_anchor_predictions(config, prediction_frame)
        paired = paired_session_comparison(prediction_frame, anchor)
        trial = {
            "trial": trial_index,
            "parameters": params,
            "fold_metrics": session.to_dict(orient="records"),
            "objective_mean_session_absolute_mae": objective,
            "median_session_absolute_mae": float(session["absolute_mae"].median()),
            "paired_vs_zero_residual_anchor": paired,
            "runtime_seconds": float(time.perf_counter() - started),
            "completion_status": "complete",
            "random_seed": RANDOM_SEED,
        }
        trials.append(trial)
        if best is None or objective < float(best["objective_mean_session_absolute_mae"]):
            best = trial
    report = {
        "metadata": run_metadata(config, frame, run_id=run_dir.name),
        "folds": folds,
        "trial_count": len(trials),
        "max_trials": len(search_space),
        "selection_metric": (
            "equally weighted mean reconstructed absolute MAE across validation sessions"
        ),
        "trials": trials,
        "selected_trial": best,
    }
    _write_json(run_dir / "rolling_origin_tuning_report.json", report)
    _write_json(artifact_dir(config) / "phase3b_selected_parameters.json", best or {})
    return run_dir


def _fold_anchor_predictions(_config: AppConfig, prediction_frame: pd.DataFrame) -> pd.DataFrame:
    anchor = prediction_frame.copy()
    anchor["model"] = "zero_residual_anchor"
    anchor["predicted_pace_residual_seconds"] = 0.0
    anchor["predicted_lap_duration_seconds"] = anchor[ANCHOR]
    anchor["residual_error"] = -anchor[TARGET]
    anchor["absolute_error"] = anchor["predicted_lap_duration_seconds"] - anchor[ABSOLUTE_TARGET]
    return anchor


def run_ablations(config: AppConfig) -> Path:
    frame = _modeling_frame(config)
    base_features = set(load_approved_features(config))
    params = _selected_parameters(config)
    rows: list[dict[str, Any]] = []
    for name, columns in ABLATION_FEATURE_SETS.items():
        features = [column for column in columns if column in base_features]
        encoded = encode_splits(frame, features)
        model = _fit_lightgbm(encoded.train, encoded.validation, encoded.features, params)
        validation = _predict_frame(model, encoded.validation, encoded.features, f"lightgbm_{name}")
        session = per_session_metrics(validation)
        anchor = _baseline_reference(config)
        anchor_validation = anchor[
            (anchor["split"] == "validation") & (anchor["model"] == "zero_residual_anchor")
        ]
        rows.append(
            {
                "feature_set": name,
                "feature_count": len(features),
                "features": features,
                "validation_reconstructed_mae": float(
                    prediction_metrics(validation)["absolute_mae"]
                ),
                "median_session_mae": float(session["absolute_mae"].median()),
                "paired_session_improvement_over_anchor": paired_session_comparison(
                    validation, anchor_validation
                ),
                "confidence_interval": bootstrap_session_ci(validation),
                "seen_circuit_mae": _seen_unseen_mae(validation, frame, seen=True),
                "unseen_circuit_mae": _seen_unseen_mae(validation, frame, seen=False),
            }
        )
    output = artifact_dir(config) / "phase3b_ablation_report.json"
    return _write_json(output, {"feature_sets": rows})


def _selected_parameters(config: AppConfig) -> dict[str, Any]:
    path = artifact_dir(config) / "phase3b_selected_parameters.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("parameters", {}))


def _seen_unseen_mae(
    predictions: pd.DataFrame, full_frame: pd.DataFrame, *, seen: bool
) -> float | None:
    train_circuits = set(full_frame.loc[full_frame["split"] == "train", "circuit_key"].dropna())
    mask = predictions["circuit_key"].isin(train_circuits)
    subset = predictions[mask if seen else ~mask]
    if subset.empty:
        return None
    return float(prediction_metrics(subset)["absolute_mae"])


def evaluate_model(config: AppConfig) -> Path:
    frame = _modeling_frame(config)
    features = load_approved_features(config)
    encoded = encode_splits(frame, features)
    params = _selected_parameters(config)
    run_dir = create_run_dir(config, "final")
    final_train = pd.concat([encoded.train, encoded.validation], ignore_index=True)
    model = _fit_lightgbm_final(
        final_train,
        encoded.features,
        params,
    )
    test_predictions = _predict_frame(model, encoded.test, encoded.features, "lightgbm_selected")
    hist = _fit_hist(final_train, encoded.features)
    hist_test = _predict_frame(hist, encoded.test, encoded.features, "hist_gradient_boosting")
    baseline = _baseline_reference(config)
    baseline_test = baseline[baseline["split"] == "test"].copy()
    all_test = pd.concat([baseline_test, hist_test, test_predictions], ignore_index=True)
    all_test.to_csv(run_dir / "test_predictions.csv", index=False)
    anchor = baseline_test[baseline_test["model"] == "zero_residual_anchor"]
    previous = baseline_test[baseline_test["model"] == "previous_valid_lap"]
    model_metrics = prediction_metrics(test_predictions)
    paired_anchor = paired_session_comparison(test_predictions, anchor)
    paired_previous = paired_session_comparison(test_predictions, previous)
    success_gate = {
        "absolute_mae_lower_than_anchor": float(model_metrics["absolute_mae"])
        < float(prediction_metrics(anchor)["absolute_mae"]),
        "mean_session_mae_lower_than_anchor": aggregate_from_session_metrics(
            per_session_metrics(test_predictions)
        )["mean_session_absolute_mae"]
        < aggregate_from_session_metrics(per_session_metrics(anchor))["mean_session_absolute_mae"],
        "median_paired_session_improvement_positive": (
            paired_anchor["median_session_improvement"] is not None
            and paired_anchor["median_session_improvement"] > 0
        ),
        "beats_anchor_on_more_sessions_than_losses": paired_anchor["sessions_won"]
        > paired_anchor["sessions_lost"],
        "predictions_plausible": bool(
            test_predictions["predicted_lap_duration_seconds"].between(50, 180).mean() > 0.99
        ),
    }
    success_gate["passes"] = all(bool(value) for value in success_gate.values())
    report = {
        "metadata": run_metadata(config, frame, run_id=run_dir.name),
        "selected_parameters": params,
        "test_metrics_by_model": {
            model_name: prediction_metrics(model_frame)
            for model_name, model_frame in all_test.groupby("model")
        },
        "session_metrics": per_session_metrics(all_test).to_dict(orient="records"),
        "paired_vs_zero_residual_anchor": paired_anchor,
        "paired_vs_previous_valid_lap": paired_previous,
        "confidence_intervals": {
            "lightgbm_selected": bootstrap_session_ci(test_predictions),
            "zero_residual_anchor": bootstrap_session_ci(anchor),
            "paired_improvement_vs_zero_residual_anchor": bootstrap_paired_improvement_ci(
                test_predictions, anchor
            ),
            "paired_improvement_vs_previous_valid_lap": bootstrap_paired_improvement_ci(
                test_predictions, previous
            ),
        },
        "metrics_by_race": _group_metrics(test_predictions, "meeting_name"),
        "metrics_by_circuit": _group_metrics(test_predictions, "circuit_short_name"),
        "metrics_by_compound": _group_metrics(test_predictions, "compound"),
        "metrics_by_tyre_age_bucket": _tyre_age_metrics(test_predictions),
        "metrics_by_driver": _group_metrics(test_predictions, "driver_id"),
        "metrics_by_team": _group_metrics(test_predictions, "team_id"),
        "metrics_by_wet_dry": _group_metrics(test_predictions, "is_wet"),
        "metrics_by_seen_unseen_circuit": _seen_unseen_metrics(test_predictions, frame),
        "success_gate": success_gate,
        "phase4_readiness": bool(success_gate["passes"]),
    }
    _write_json(run_dir / "final_test_evaluation_report.json", report)
    joblib.dump(
        {
            "model": model,
            "features": features,
            "model_features": encoded.features,
            "categorical": encoded.categorical,
            "medians": encoded.medians,
            "categories": encoded.categories,
            "metadata": report["metadata"],
        },
        run_dir / "selected_model.joblib",
    )
    _write_json(run_dir / "model_card.json", model_card(report))
    return run_dir


def _group_metrics(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in frame.columns:
        return {}
    return {
        str(value): prediction_metrics(group)
        for value, group in frame.groupby(column, dropna=False)
    }


def _seen_unseen_metrics(predictions: pd.DataFrame, full_frame: pd.DataFrame) -> dict[str, Any]:
    train_circuits = set(full_frame.loc[full_frame["split"] == "train", "circuit_key"].dropna())
    labeled = predictions.copy()
    labeled["seen_unseen_circuit"] = np.where(
        labeled["circuit_key"].isin(train_circuits), "seen_circuit", "unseen_circuit"
    )
    return _group_metrics(labeled, "seen_unseen_circuit")


def _tyre_age_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    bucketed = frame.copy()
    bucketed["tyre_age_bucket"] = (bucketed["target_tyre_age"].fillna(-1) // 5) * 5
    return _group_metrics(bucketed, "tyre_age_bucket")


def model_card(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "intended_use": (
            "Educational offline lap-pace residual prediction for historical F1 analysis."
        ),
        "not_intended_for": (
            "Live race operations, safety-critical decisions, automated betting, or "
            "official F1 decision support."
        ),
        "prediction_timestamp": "Immediately before target lap begins.",
        "target": TARGET,
        "absolute_reconstruction": f"{ANCHOR} + predicted_pace_residual_seconds",
        "training_corpus": (
            "24 completed Grand Prix Race sessions from OpenF1 configured in configs/modeling.yaml."
        ),
        "split_strategy": (
            "Chronological complete-session split with untouched latest test sessions."
        ),
        "metrics": report.get("test_metrics_by_model", {}),
        "baseline_comparison": {
            "paired_vs_zero_residual_anchor": report.get("paired_vs_zero_residual_anchor"),
            "paired_vs_previous_valid_lap": report.get("paired_vs_previous_valid_lap"),
        },
        "known_failure_modes": [
            "Unseen circuits and unusual race-control periods may be poorly calibrated.",
            "Driver and team identity features can memorize historical context.",
            "Lap errors are temporally correlated and not independent.",
        ],
        "limitations": [
            "Predictive model only; not a causal tyre-degradation estimator.",
            "OpenF1 is unofficial and community-maintained.",
            "No live-race deployment or simulator integration in Phase 3B.",
        ],
    }


def explain_model(config: AppConfig) -> Path:
    pointer = latest_run_pointer(config)
    if not pointer.exists():
        raise FileNotFoundError("No Phase 3B run found. Run evaluate-model first.")
    run_dir = Path(pointer.read_text(encoding="utf-8"))
    model_path = run_dir / "selected_model.joblib"
    if not model_path.exists():
        model_path = run_dir / "untuned_model.joblib"
    bundle = joblib.load(model_path)
    frame = _modeling_frame(config)
    encoded = encode_splits(frame, list(bundle["features"]))
    model_features = list(bundle.get("model_features", encoded.features))
    validation = encoded.validation
    model = bundle["model"]
    rng = np.random.default_rng(RANDOM_SEED)
    sample_index = rng.choice(
        validation.index.to_numpy(), size=min(500, len(validation)), replace=False
    )
    sample = validation.loc[sample_index]
    importance = permutation_importance(
        model,
        sample[model_features],
        sample[TARGET],
        n_repeats=5,
        random_state=RANDOM_SEED,
        scoring="neg_mean_absolute_error",
    )
    importance_rows = [
        {
            "feature": feature,
            "importance_mean": float(mean),
            "importance_std": float(std),
        }
        for feature, mean, std in zip(
            model_features, importance.importances_mean, importance.importances_std, strict=True
        )
    ]
    sanity = partial_response_checks(model, sample, model_features)
    return _write_json(
        run_dir / "explainability_report.json",
        {
            "permutation_importance": sorted(
                importance_rows, key=lambda item: abs(item["importance_mean"]), reverse=True
            ),
            "partial_response_sanity_checks": sanity,
            "shap": "Not added in Phase 3B to keep dependencies proportional.",
        },
    )


def partial_response_checks(
    model: Any, sample: pd.DataFrame, features: list[str]
) -> dict[str, Any]:
    base = sample[features].median(numeric_only=True).to_dict()
    rows: dict[str, Any] = {}
    for feature in (
        "tyre_age_at_target_lap",
        "track_temperature",
        "traffic_proxy",
        "recent_prior_lap_pace_trend",
    ):
        if feature not in features:
            continue
        values = np.linspace(
            float(sample[feature].quantile(0.1)), float(sample[feature].quantile(0.9)), 7
        )
        probe = pd.DataFrame(
            [{column: base.get(column, 0.0) for column in features} for _ in values]
        )
        probe[feature] = values
        preds = model.predict(probe[features])
        rows[feature] = {
            "values": [float(value) for value in values],
            "predicted_residuals": [float(value) for value in preds],
            "max_step_change": float(np.max(np.abs(np.diff(preds)))) if len(preds) > 1 else 0.0,
        }
    return rows


def validate_model_artifacts(config: AppConfig) -> Path:
    pointer = latest_run_pointer(config)
    if not pointer.exists():
        raise FileNotFoundError("No Phase 3B run found.")
    run_dir = Path(pointer.read_text(encoding="utf-8"))
    model_path = run_dir / "selected_model.joblib"
    if not model_path.exists():
        model_path = run_dir / "untuned_model.joblib"
    bundle = joblib.load(model_path)
    frame = _modeling_frame(config)
    encoded = encode_splits(frame, list(bundle["features"]))
    subset = encoded.test if not encoded.test.empty else encoded.validation
    model_features = list(bundle.get("model_features", encoded.features))
    first = bundle["model"].predict(subset[model_features])
    reloaded = joblib.load(model_path)
    reloaded_features = list(reloaded.get("model_features", model_features))
    second = reloaded["model"].predict(subset[reloaded_features])
    clean_input = run_dir / "serialization_validation_input.parquet"
    clean_output = run_dir / "serialization_validation_predictions.json"
    subset[model_features].to_parquet(clean_input, index=False)
    script = """
import json
import sys

import joblib
import pandas as pd

model_path, input_path, output_path = sys.argv[1:4]
bundle = joblib.load(model_path)
frame = pd.read_parquet(input_path)
features = bundle.get("model_features", bundle["features"])
predictions = bundle["model"].predict(frame[features])
with open(output_path, "w", encoding="utf-8") as file:
    json.dump([float(value) for value in predictions], file)
"""
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(model_path), str(clean_input), str(clean_output)],
        check=True,
    )
    clean_predictions = np.array(json.loads(clean_output.read_text(encoding="utf-8")))
    max_abs_diff = float(np.max(np.abs(first - clean_predictions))) if len(first) else 0.0
    same_process_diff = float(np.max(np.abs(first - second))) if len(first) else 0.0
    report = {
        "model_path": str(model_path),
        "row_count": len(subset),
        "max_absolute_prediction_difference": max_abs_diff,
        "same_process_max_absolute_prediction_difference": same_process_diff,
        "clean_process": True,
        "tolerance": 1e-10,
        "passed": max_abs_diff <= 1e-10,
        "required_files_present": {
            name: (run_dir / name).exists()
            for name in (
                "selected_model.joblib",
                "model_card.json",
                "final_test_evaluation_report.json",
            )
        },
    }
    output = run_dir / "model_artifact_validation.json"
    _write_json(output, report)
    if not report["passed"]:
        raise ValueError(f"Model artifact validation failed: {report}")
    return output
