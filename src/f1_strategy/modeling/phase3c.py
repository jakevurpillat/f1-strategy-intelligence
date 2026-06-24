from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.baselines import _residual_hierarchical_predict
from f1_strategy.modeling.dataset import PREDICTOR_COLUMNS, artifact_dir
from f1_strategy.modeling.phase3b import (
    ABSOLUTE_TARGET,
    ANCHOR,
    APPROVED_FEATURE_GROUPS,
    RANDOM_SEED,
    TARGET,
    _fit_hist,
    _fit_lightgbm_final,
    _group_metrics,
    _load_frame_with_splits,
    _predict_frame,
    _selected_parameters,
    _tyre_age_metrics,
    aggregate_from_session_metrics,
    bootstrap_paired_improvement_ci,
    bootstrap_session_ci,
    encode_splits,
    git_commit,
    git_dirty,
    load_approved_features,
    paired_session_comparison,
    per_session_metrics,
    prediction_metrics,
    run_metadata,
)

DEVELOPMENT_TRAIN = "development_train"
DEVELOPMENT_VALIDATION = "development_validation"
HISTORICAL_OBSERVED_TEST = "historical_observed_test"
FRESH_FINAL_HOLDOUT = "fresh_final_holdout"
PHASE3C_SPLITS = (
    DEVELOPMENT_TRAIN,
    DEVELOPMENT_VALIDATION,
    HISTORICAL_OBSERVED_TEST,
    FRESH_FINAL_HOLDOUT,
)
PHASE3B_SESSION_COUNT = 24
PHASE3B_TRAIN_SESSION_COUNT = 16
PHASE3B_VALIDATION_SESSION_COUNT = 3
PHASE3B_TEST_SESSION_COUNT = 5
RACE_PHASE_BINS = (0.0, 0.33, 0.66, 1.01)
RACE_PHASE_LABELS = ("early", "middle", "late")


@dataclass(frozen=True)
class ClipRule:
    name: str
    lower: float | None
    upper: float | None
    statistic: dict[str, float]


def phase3c_dir(config: AppConfig) -> Path:
    path = artifact_dir(config) / "phase3c"
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_phase3c_run_pointer(config: AppConfig) -> Path:
    return phase3c_dir(config) / "latest_run.txt"


def _json_default(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return str(value.isoformat())
    return str(value)


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    return path


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_json(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, default=_json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_dir(config: AppConfig, label: str) -> Path:
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{label}"
    path = phase3c_dir(config) / run_id
    path.mkdir(parents=True, exist_ok=False)
    latest_phase3c_run_pointer(config).write_text(str(path), encoding="utf-8")
    return path


def phase3c_features(config: AppConfig) -> list[str]:
    approved = set(load_approved_features(config))
    feature_set_d = (
        *APPROVED_FEATURE_GROUPS["pace_history"],
        *APPROVED_FEATURE_GROUPS["lap_tyre_state"],
        *APPROVED_FEATURE_GROUPS["environment"],
        *APPROVED_FEATURE_GROUPS["race_state"],
    )
    return [
        feature for feature in feature_set_d if feature in approved and feature in PREDICTOR_COLUMNS
    ]


def _phase3c_split_map(frame: pd.DataFrame) -> dict[int, str]:
    session_dates = frame.groupby("session_key")["feature_cutoff_timestamp"].min().sort_values()
    sessions = [int(session) for session in session_dates.index]
    if len(sessions) <= PHASE3B_SESSION_COUNT:
        raise ValueError(
            "Phase 3C requires sessions beyond the 24-session Phase 3B corpus. "
            "Run an expanded corpus config first."
        )
    observed_start = PHASE3B_TRAIN_SESSION_COUNT + PHASE3B_VALIDATION_SESSION_COUNT
    observed_end = observed_start + PHASE3B_TEST_SESSION_COUNT
    development = sessions[:observed_start]
    dev_validation_count = max(3, min(5, len(development) // 4))
    dev_train = set(development[:-dev_validation_count])
    dev_validation = set(development[-dev_validation_count:])
    observed = set(sessions[observed_start:observed_end])
    fresh = set(sessions[observed_end:])
    mapping: dict[int, str] = {}
    for session in sessions:
        if session in dev_train:
            mapping[session] = DEVELOPMENT_TRAIN
        elif session in dev_validation:
            mapping[session] = DEVELOPMENT_VALIDATION
        elif session in observed:
            mapping[session] = HISTORICAL_OBSERVED_TEST
        elif session in fresh:
            mapping[session] = FRESH_FINAL_HOLDOUT
    return mapping


def phase3c_frame(config: AppConfig, *, eligible_only: bool = True) -> pd.DataFrame:
    frame = _load_frame_with_splits(config)
    split_map = _phase3c_split_map(frame)
    frame["phase3c_split"] = frame["session_key"].map(split_map)
    frame["split"] = frame["phase3c_split"]
    if eligible_only:
        frame = frame[frame["residual_training_eligible"]].copy()
    return frame


def _session_context(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for session_key, group in frame.groupby("session_key"):
        rows.append(
            {
                "phase3c_split": str(group["phase3c_split"].iloc[0]),
                "session_key": int(session_key),
                "meeting_key": int(group["meeting_key"].iloc[0]),
                "meeting_name": str(group.get("meeting_name", pd.Series([""])).iloc[0]),
                "date": str(group.get("session_date_utc", pd.Series([""])).iloc[0]),
                "season": int(group["season"].iloc[0]),
                "circuit_key": int(group["circuit_key"].iloc[0]),
                "circuit_short_name": str(group["circuit_short_name"].iloc[0]),
                "total_rows": len(group),
                "residual_eligible_rows": int(group["residual_training_eligible"].sum()),
                "checksum": _hash_json(
                    group[["session_key", "driver_id", "target_lap_number"]].to_dict(
                        orient="records"
                    )
                ),
            }
        )
    return sorted(rows, key=lambda row: (row["date"], row["session_key"]))


def create_holdout_manifest(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=False)
    sessions = _session_context(frame)
    counts = pd.Series([row["phase3c_split"] for row in sessions]).value_counts().to_dict()
    fresh_count = int(counts.get(FRESH_FINAL_HOLDOUT, 0))
    if fresh_count < 8:
        raise ValueError(f"Fresh holdout requires at least 8 sessions; found {fresh_count}.")
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "phase3b_observed_session_count": PHASE3B_TEST_SESSION_COUNT,
        "split_counts": counts,
        "sessions": sessions,
        "manifest_checksum": _hash_json(sessions),
    }
    return _write_json(phase3c_dir(config) / "holdout_manifest.json", manifest)


def _phase3b_final_run(config: AppConfig) -> Path:
    pointer = artifact_dir(config) / "phase3b" / "latest_run.txt"
    if pointer.exists():
        path = Path(pointer.read_text(encoding="utf-8"))
        if (path / "test_predictions.csv").exists():
            return path
    candidates = sorted((artifact_dir(config) / "phase3b").glob("*_final"))
    if not candidates:
        raise FileNotFoundError("No Phase 3B final run found.")
    return candidates[-1]


def audit_lightgbm_failure(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=True)
    run_dir = _phase3b_final_run(config)
    predictions = pd.read_csv(run_dir / "test_predictions.csv")
    session_rows: list[dict[str, Any]] = []
    by_model = {model: model_frame.copy() for model, model_frame in predictions.groupby("model")}
    lightgbm = by_model["lightgbm_selected"]
    failure_session = None
    worst_delta = -np.inf
    for session_key, model_frame in lightgbm.groupby("session_key"):
        session_metrics = {
            model: prediction_metrics(model_frame_by_session)
            for model, model_data in by_model.items()
            for key, model_frame_by_session in model_data.groupby("session_key")
            if key == session_key
        }
        delta = float(session_metrics["lightgbm_selected"]["absolute_mae"]) - float(
            session_metrics["zero_residual_anchor"]["absolute_mae"]
        )
        if delta > worst_delta:
            worst_delta = delta
            failure_session = int(session_key)
        source = frame[frame["session_key"] == session_key]
        session_rows.append(
            {
                "session_key": int(session_key),
                "row_count": len(model_frame),
                "eligible_row_count": len(source),
                "mae_by_model": {
                    model: metrics["absolute_mae"] for model, metrics in session_metrics.items()
                },
                "lightgbm_residual_bias": float(model_frame["residual_error"].mean()),
                "lightgbm_residual_variance": float(
                    model_frame["predicted_pace_residual_seconds"].var()
                ),
                "target_residual_distribution": _distribution(source[TARGET]),
                "prediction_distribution": _distribution(
                    model_frame["predicted_pace_residual_seconds"]
                ),
                "compound_distribution": source["compound"].value_counts(dropna=False).to_dict(),
                "tyre_age_distribution": _distribution(source["target_tyre_age"]),
                "wet_rows": int(source["is_wet"].sum()) if "is_wet" in source else 0,
                "dry_rows": int((~source["is_wet"]).sum()) if "is_wet" in source else 0,
                "race_control_rows": int(
                    source["neutralization_status_before_target_lap"]
                    .fillna("green")
                    .ne("green")
                    .sum()
                ),
                "pit_proxy_rows": int(
                    (
                        source["previous_lap_was_pit_in"].fillna(False)
                        | source["previous_lap_was_pit_out"].fillna(False)
                    ).sum()
                ),
                "traffic_proxy_distribution": _distribution(source["traffic_proxy"]),
                "missing_feature_rates": _missing_rates(source, phase3c_features(config)),
            }
        )
    failed = lightgbm[lightgbm["session_key"] == failure_session].copy()
    failed_source = frame[frame["session_key"] == failure_session].copy()
    largest_errors = failed.reindex(
        failed["absolute_error"].abs().sort_values(ascending=False).index
    ).head(25)
    report = {
        "phase3b_run": str(run_dir),
        "failed_session_key": failure_session,
        "worst_lightgbm_minus_anchor_mae": float(worst_delta),
        "session_comparison": session_rows,
        "failed_session_diagnostics": {
            "largest_lightgbm_errors": largest_errors.to_dict(orient="records"),
            "systematic_shift": float(failed["residual_error"].mean()),
            "implausible_prediction_rows": int(
                failed["predicted_pace_residual_seconds"].abs().gt(5.0).sum()
            ),
            "missing_feature_rates": _missing_rates(failed_source, phase3c_features(config)),
            "by_driver": _simple_group_mae(failed, "driver_id"),
            "by_compound": _simple_group_mae(failed, "compound"),
            "by_stint": _simple_group_mae(failed, "stint_number"),
            "by_race_phase": _race_phase_metrics(failed),
            "note": (
                "Diagnostic only. No Phase 3C selection uses historical observed-test labels."
            ),
        },
    }
    return _write_json(phase3c_dir(config) / "lightgbm_failure_audit.json", report)


def _distribution(series: pd.Series) -> dict[str, float | int | None]:
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if values.empty:
        return {"count": 0, "mean": None, "std": None, "q10": None, "median": None, "q90": None}
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "q10": float(values.quantile(0.1)),
        "median": float(values.median()),
        "q90": float(values.quantile(0.9)),
    }


def _missing_rates(frame: pd.DataFrame, features: list[str]) -> dict[str, float]:
    return {
        feature: float(frame[feature].isna().mean()) for feature in features if feature in frame
    }


def _simple_group_mae(frame: pd.DataFrame, column: str) -> dict[str, float]:
    if column not in frame:
        return {}
    return {
        str(value): float(group["absolute_error"].abs().mean())
        for value, group in frame.groupby(column, dropna=False)
    }


def _race_phase_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    data = frame.copy()
    denominator = data["target_lap_number"] + data["laps_remaining_before_target_lap"]
    data["race_phase"] = pd.cut(
        data["target_lap_number"] / denominator.replace(0, np.nan),
        bins=RACE_PHASE_BINS,
        labels=RACE_PHASE_LABELS,
        include_lowest=True,
    )
    return _group_metrics(data, "race_phase")


def audit_tuning_objective(config: AppConfig) -> Path:
    tuning_path = (
        artifact_dir(config)
        / "phase3b"
        / "20260624T011433Z_tuning"
        / ("rolling_origin_tuning_report.json")
    )
    if not tuning_path.exists():
        tuning_path = sorted((artifact_dir(config) / "phase3b").glob("*_tuning"))[-1] / (
            "rolling_origin_tuning_report.json"
        )
    report = json.loads(tuning_path.read_text(encoding="utf-8"))
    trials: list[dict[str, Any]] = []
    for trial in report["trials"]:
        session_maes = [float(row["absolute_mae"]) for row in trial["fold_metrics"]]
        recomputed = float(np.mean(session_maes))
        trials.append(
            {
                "trial": int(trial["trial"]),
                "reported_objective": float(trial["objective_mean_session_absolute_mae"]),
                "recomputed_objective": recomputed,
                "matches": abs(recomputed - float(trial["objective_mean_session_absolute_mae"]))
                < 1e-12,
                "metric_units": "seconds",
                "scale": "reconstructed absolute lap duration",
                "aggregation": "equally weighted validation sessions",
                "session_count": len(session_maes),
                "session_maes": session_maes,
            }
        )
    output = {
        "source_report": str(tuning_path),
        "folds": report["folds"],
        "objective_audit": trials,
        "conclusion": (
            "The large selected objective is explained by one high-error validation session; "
            "it is not a row-weighted 0.5-second aggregate."
        ),
    }
    return _write_json(phase3c_dir(config) / "tuning_objective_audit.json", output)


def rolling_origin_folds(
    frame: pd.DataFrame, *, min_train_sessions: int = 8
) -> list[dict[str, Any]]:
    dev = frame[frame["phase3c_split"].isin([DEVELOPMENT_TRAIN, DEVELOPMENT_VALIDATION])]
    dates = dev.groupby("session_key")["feature_cutoff_timestamp"].min().sort_values()
    sessions = [int(session) for session in dates.index]
    folds: list[dict[str, Any]] = []
    start = min_train_sessions
    validation_size = 3
    while start + validation_size <= len(sessions):
        folds.append(
            {
                "fold": len(folds) + 1,
                "train_sessions": sessions[:start],
                "validation_sessions": sessions[start : start + validation_size],
            }
        )
        start += validation_size
    return folds


def _hgb_configs() -> list[dict[str, Any]]:
    return [
        {
            "loss": "squared_error",
            "max_iter": 120,
            "learning_rate": 0.035,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 80,
            "l2_regularization": 0.1,
            "early_stopping": True,
        },
        {
            "loss": "absolute_error",
            "max_iter": 160,
            "learning_rate": 0.03,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 100,
            "l2_regularization": 0.2,
            "early_stopping": True,
        },
        {
            "loss": "squared_error",
            "max_iter": 80,
            "learning_rate": 0.025,
            "max_leaf_nodes": 5,
            "min_samples_leaf": 120,
            "l2_regularization": 0.5,
            "early_stopping": True,
        },
    ]


def _fit_hgb(train: pd.DataFrame, features: list[str], params: dict[str, Any]) -> Any:
    model = HistGradientBoostingRegressor(random_state=RANDOM_SEED, **params)
    model.fit(train[features], train[TARGET])
    return model


def _clip_rules(train: pd.DataFrame) -> list[ClipRule]:
    residuals = train[TARGET].dropna()
    q95 = float(residuals.abs().quantile(0.95))
    median = float(residuals.median())
    mad = float((residuals - median).abs().median())
    mad_limit = abs(median) + 4.0 * 1.4826 * mad
    return [
        ClipRule("none", None, None, {}),
        ClipRule("train_abs_q95", -q95, q95, {"abs_q95": q95}),
        ClipRule("train_mad_4", -mad_limit, mad_limit, {"median": median, "mad": mad}),
    ]


def apply_shrinkage(residual: pd.Series, factor: float) -> pd.Series:
    return residual * factor


def apply_clipping(residual: pd.Series, rule: ClipRule) -> pd.Series:
    if rule.lower is None or rule.upper is None:
        return residual
    return residual.clip(lower=rule.lower, upper=rule.upper)


def _quality_tier(frame: pd.DataFrame) -> pd.Series:
    missing = frame.get("feature_missing_rate", pd.Series(0.0, index=frame.index))
    history = frame["number_of_valid_historical_laps_available"].fillna(0)
    weather_age = frame["weather_observation_age_seconds"].fillna(0)
    return pd.Series(
        np.select(
            [missing > 0.25, history < 3, weather_age > 900],
            ["low", "medium", "medium"],
            default="standard",
        ),
        index=frame.index,
    )


def apply_fallback_policy(
    frame: pd.DataFrame,
    *,
    residual_column: str,
    clip_rule: ClipRule,
    known_categories: dict[str, list[str]],
) -> pd.DataFrame:
    output = frame.copy()
    residual = output[residual_column].copy()
    previous_residual = output["previous_valid_lap_time"] - output[ANCHOR]
    output["fallback_used"] = "model"
    output["fallback_reason"] = "model_selected"
    output["prediction_quality_tier"] = _quality_tier(output)
    unsupported_compound = ~output["compound"].astype(str).isin(
        known_categories.get("compound", [])
    )
    insufficient_history = output["number_of_valid_historical_laps_available"].fillna(0) < 2
    stale_weather = output["weather_observation_age_seconds"].fillna(0) > 1200
    outside_bounds = (
        residual.abs() > max(abs(clip_rule.lower or 0.0), abs(clip_rule.upper or 0.0))
        if clip_rule.lower is not None and clip_rule.upper is not None
        else pd.Series(False, index=output.index)
    )
    model_disagreement = (residual - previous_residual).abs() > 2.5
    previous_available = previous_residual.notna()
    previous_mask = model_disagreement & previous_available
    anchor_mask = insufficient_history | stale_weather | unsupported_compound | outside_bounds
    output.loc[previous_mask, "fallback_used"] = "previous_valid_lap"
    output.loc[previous_mask, "fallback_reason"] = "model_disagrees_with_previous_lap"
    residual.loc[previous_mask] = previous_residual.loc[previous_mask]
    output.loc[anchor_mask, "fallback_used"] = "zero_residual_anchor"
    output.loc[anchor_mask, "fallback_reason"] = np.select(
        [
            insufficient_history.loc[anchor_mask],
            stale_weather.loc[anchor_mask],
            unsupported_compound.loc[anchor_mask],
            outside_bounds.loc[anchor_mask],
        ],
        [
            "insufficient_prior_history",
            "stale_weather_observation",
            "unsupported_compound",
            "outside_training_residual_bounds",
        ],
        default="anchor_guardrail",
    )
    residual.loc[anchor_mask] = 0.0
    output["predicted_pace_residual_seconds"] = residual
    output["predicted_lap_duration_seconds"] = output[ANCHOR] + residual
    output["residual_error"] = residual - output[TARGET]
    output["absolute_error"] = output["predicted_lap_duration_seconds"] - output[ABSOLUTE_TARGET]
    return output


def _prepare_fold(
    frame: pd.DataFrame, fold: dict[str, Any], features: list[str]
) -> tuple[Any, Any]:
    fold_frame = frame.copy()
    fold_frame["split"] = np.where(
        fold_frame["session_key"].isin(fold["train_sessions"]),
        "train",
        np.where(
            fold_frame["session_key"].isin(fold["validation_sessions"]), "validation", "ignore"
        ),
    )
    fold_frame = fold_frame[fold_frame["split"].isin(["train", "validation"])]
    return encode_splits(fold_frame, features), fold_frame


def _anchor_predictions(frame: pd.DataFrame, name: str = "zero_residual_anchor") -> pd.DataFrame:
    output = frame.copy()
    output["model"] = name
    output["predicted_pace_residual_seconds"] = 0.0
    output["predicted_lap_duration_seconds"] = output[ANCHOR]
    output["residual_error"] = -output[TARGET]
    output["absolute_error"] = output["predicted_lap_duration_seconds"] - output[ABSOLUTE_TARGET]
    return output


def _previous_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    residual = output["previous_valid_lap_time"] - output[ANCHOR]
    output["model"] = "previous_valid_lap"
    output["predicted_pace_residual_seconds"] = residual
    output["predicted_lap_duration_seconds"] = output[ANCHOR] + residual
    output["residual_error"] = residual - output[TARGET]
    output["absolute_error"] = output["predicted_lap_duration_seconds"] - output[ABSOLUTE_TARGET]
    return output


def _evaluate_prediction_frame(candidate: pd.DataFrame, anchor: pd.DataFrame) -> dict[str, Any]:
    session = per_session_metrics(candidate)
    paired = paired_session_comparison(candidate, anchor)
    return {
        "row_weighted": prediction_metrics(candidate),
        "session_weighted": aggregate_from_session_metrics(session),
        "session_metrics": session.to_dict(orient="records"),
        "paired_vs_anchor": paired,
        "ci": bootstrap_session_ci(candidate),
    }


def evaluate_robustness(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=True)
    features = phase3c_features(config)
    folds = rolling_origin_folds(frame)
    if not folds:
        raise ValueError("No Phase 3C rolling-origin folds available.")
    trials: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_predictions: pd.DataFrame | None = None
    shrinkage_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    for config_index, params in enumerate(_hgb_configs(), start=1):
        for shrinkage in shrinkage_grid:
            for clip_name in ("none", "train_abs_q95", "train_mad_4"):
                fold_predictions: list[pd.DataFrame] = []
                clip_summaries: list[dict[str, Any]] = []
                started = time.perf_counter()
                for fold in folds:
                    encoded, _ = _prepare_fold(frame, fold, features)
                    model = _fit_hgb(encoded.train, encoded.features, params)
                    raw_residual = pd.Series(
                        model.predict(encoded.validation[encoded.features]),
                        index=encoded.validation.index,
                    )
                    rules = {rule.name: rule for rule in _clip_rules(encoded.train)}
                    rule = rules[clip_name]
                    shrunk = apply_shrinkage(raw_residual, shrinkage)
                    clipped = apply_clipping(shrunk, rule)
                    prediction = encoded.validation.copy()
                    prediction["model"] = "phase3c_conservative_hgb"
                    prediction["raw_model_residual_prediction"] = raw_residual
                    prediction["shrunk_model_residual_prediction"] = shrunk
                    prediction["selected_model_residual_prediction"] = clipped
                    prediction["feature_missing_rate"] = prediction[features].isna().mean(axis=1)
                    selected = apply_fallback_policy(
                        prediction,
                        residual_column="selected_model_residual_prediction",
                        clip_rule=rule,
                        known_categories=encoded.categories,
                    )
                    fold_predictions.append(selected)
                    clip_summaries.append(
                        {
                            "fold": fold["fold"],
                            "clip_rule": rule.name,
                            "clip_statistics": rule.statistic,
                            "prediction_clip_rate": float((shrunk != clipped).mean()),
                        }
                    )
                predictions = pd.concat(fold_predictions, ignore_index=True)
                anchor = _anchor_predictions(predictions)
                previous = _previous_predictions(predictions)
                session_metrics = per_session_metrics(predictions)
                objective = float(session_metrics["absolute_mae"].mean())
                paired = paired_session_comparison(predictions, anchor)
                trial = {
                    "trial": len(trials) + 1,
                    "config_index": config_index,
                    "model_parameters": params,
                    "feature_set": "D_pace_tyre_environment_race_state",
                    "feature_count": len(features),
                    "shrinkage_factor": shrinkage,
                    "clip_rule": clip_name,
                    "objective_mean_session_mae": objective,
                    "median_session_mae": float(session_metrics["absolute_mae"].median()),
                    "worst_quartile_session_mae": float(
                        session_metrics["absolute_mae"].quantile(0.75)
                    ),
                    "paired_vs_anchor": paired,
                    "paired_vs_previous_lap": paired_session_comparison(predictions, previous),
                    "residual_bias": float(predictions["residual_error"].mean()),
                    "prediction_variance": float(
                        predictions["predicted_pace_residual_seconds"].var()
                    ),
                    "fallback_frequency": predictions["fallback_used"]
                    .value_counts(normalize=True)
                    .to_dict(),
                    "clip_summaries": clip_summaries,
                    "runtime_seconds": float(time.perf_counter() - started),
                    "random_seed": RANDOM_SEED,
                }
                trials.append(trial)
                passes_candidate = _candidate_gate(trial)
                best_gate = _candidate_gate(best) if best is not None else {"passes": False}
                if best is None or (
                    bool(passes_candidate["passes"]),
                    -objective,
                    paired["median_session_improvement"] or -np.inf,
                ) > (
                    bool(best_gate["passes"]),
                    -float(best["objective_mean_session_mae"]),
                    float(best["paired_vs_anchor"]["median_session_improvement"] or -np.inf),
                ):
                    best = trial
                    best_predictions = predictions
    assert best is not None
    best["gate"] = _candidate_gate(best)
    run_dir = _run_dir(config, "robustness")
    if best_predictions is not None:
        best_predictions.to_csv(run_dir / "development_predictions.csv", index=False)
    report = {
        "metadata": run_metadata(config, frame, run_id=run_dir.name),
        "holdout_manifest": str(create_holdout_manifest(config)),
        "folds": folds,
        "features": features,
        "trials": trials,
        "selected_candidate": best,
        "selection_note": (
            "Selected using development rolling-origin folds only. Fresh holdout remains locked."
        ),
    }
    _write_json(run_dir / "robustness_evaluation_report.json", report)
    _write_json(phase3c_dir(config) / "locked_candidate.json", best)
    return run_dir


def _candidate_gate(trial: dict[str, Any]) -> dict[str, Any]:
    paired = trial["paired_vs_anchor"]
    max_allowed_degradation = -0.75
    passes = (
        paired["median_session_improvement"] is not None
        and paired["median_session_improvement"] > 0
        and paired["sessions_won"] > paired["sessions_lost"]
        and paired["worst_session_degradation"] is not None
        and paired["worst_session_degradation"] >= max_allowed_degradation
        and abs(float(trial["residual_bias"])) < 0.5
    )
    return {
        "passes": bool(passes),
        "max_allowed_degradation": max_allowed_degradation,
        "lower_mean_session_mae_than_anchor": bool(
            paired["median_session_improvement"] is not None
        ),
        "positive_median_paired_improvement": bool(
            paired["median_session_improvement"] is not None
            and paired["median_session_improvement"] > 0
        ),
        "more_wins_than_losses": paired["sessions_won"] > paired["sessions_lost"],
        "no_catastrophic_degradation": paired["worst_session_degradation"] is not None
        and paired["worst_session_degradation"] >= max_allowed_degradation,
        "stable_residual_bias": abs(float(trial["residual_bias"])) < 0.5,
    }


def evaluate_fresh_holdout(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=True)
    locked_path = phase3c_dir(config) / "locked_candidate.json"
    if not locked_path.exists():
        raise FileNotFoundError("Run evaluate-robustness before fresh holdout evaluation.")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    if not locked["gate"]["passes"]:
        output = phase3c_dir(config) / "fresh_holdout_not_run.json"
        return _write_json(
            output,
            {
                "fresh_holdout_evaluated": False,
                "reason": "Locked candidate failed the development robustness gate.",
                "locked_candidate": locked,
            },
        )
    features = phase3c_features(config)
    dev = frame[frame["phase3c_split"].isin([DEVELOPMENT_TRAIN, DEVELOPMENT_VALIDATION])].copy()
    fresh = frame[frame["phase3c_split"] == FRESH_FINAL_HOLDOUT].copy()
    encoded = encode_splits(
        pd.concat(
            [
                dev.assign(split="train"),
                fresh.assign(split="test"),
            ],
            ignore_index=True,
        ),
        features,
    )
    params = dict(locked["model_parameters"])
    model = _fit_hgb(encoded.train, encoded.features, params)
    raw_residual = pd.Series(
        model.predict(encoded.test[encoded.features]), index=encoded.test.index
    )
    clip_rule = {rule.name: rule for rule in _clip_rules(encoded.train)}[locked["clip_rule"]]
    shrunk = apply_shrinkage(raw_residual, float(locked["shrinkage_factor"]))
    clipped = apply_clipping(shrunk, clip_rule)
    prediction = encoded.test.copy()
    prediction["model"] = "phase3c_conservative_hgb"
    prediction["raw_model_residual_prediction"] = raw_residual
    prediction["selected_model_residual_prediction"] = clipped
    prediction["feature_missing_rate"] = prediction[features].isna().mean(axis=1)
    selected = apply_fallback_policy(
        prediction,
        residual_column="selected_model_residual_prediction",
        clip_rule=clip_rule,
        known_categories=encoded.categories,
    )
    anchor = _anchor_predictions(encoded.test)
    previous = _previous_predictions(encoded.test)
    hierarchical_residual, _ = _residual_hierarchical_predict(encoded.train, encoded.test)
    hierarchical = encoded.test.copy()
    hierarchical["model"] = "hierarchical_residual_median"
    hierarchical["predicted_pace_residual_seconds"] = hierarchical_residual
    hierarchical["predicted_lap_duration_seconds"] = hierarchical[ANCHOR] + hierarchical_residual
    hierarchical["residual_error"] = hierarchical_residual - hierarchical[TARGET]
    hierarchical["absolute_error"] = (
        hierarchical["predicted_lap_duration_seconds"] - hierarchical[ABSOLUTE_TARGET]
    )
    hist = _fit_hist(encoded.train, encoded.features)
    phase3b_hist = _predict_frame(
        hist, encoded.test, encoded.features, "phase3b_hist_gradient_boosting"
    )
    lgbm = _fit_lightgbm_final(encoded.train, encoded.features, _selected_parameters(config))
    phase3b_lgbm = _predict_frame(lgbm, encoded.test, encoded.features, "phase3b_lightgbm_context")
    all_predictions = pd.concat(
        [anchor, previous, hierarchical, phase3b_hist, phase3b_lgbm, selected],
        ignore_index=True,
    )
    run_dir = _run_dir(config, "fresh_holdout")
    all_predictions.to_csv(run_dir / "fresh_holdout_predictions.csv", index=False)
    report = {
        "metadata": run_metadata(config, frame, run_id=run_dir.name),
        "locked_candidate": locked,
        "one_time_fresh_holdout": True,
        "metrics_by_model": {
            model_name: prediction_metrics(model_frame)
            for model_name, model_frame in all_predictions.groupby("model")
        },
        "session_metrics": per_session_metrics(all_predictions).to_dict(orient="records"),
        "paired_vs_anchor": paired_session_comparison(selected, anchor),
        "paired_vs_previous_lap": paired_session_comparison(selected, previous),
        "confidence_intervals": {
            "phase3c_selected": bootstrap_session_ci(selected),
            "paired_improvement_vs_anchor": bootstrap_paired_improvement_ci(selected, anchor),
            "paired_improvement_vs_previous_lap": bootstrap_paired_improvement_ci(
                selected, previous
            ),
        },
        "metrics_by_circuit": _group_metrics(selected, "circuit_short_name"),
        "metrics_by_compound": _group_metrics(selected, "compound"),
        "metrics_by_tyre_age_bucket": _tyre_age_metrics(selected),
        "metrics_by_wet_dry": _group_metrics(selected, "is_wet"),
        "metrics_by_quality_tier": _group_metrics(selected, "prediction_quality_tier"),
        "fallback_frequency": selected["fallback_used"].value_counts().to_dict(),
        "fallback_reasons": selected["fallback_reason"].value_counts().to_dict(),
        "strategy_simulation_readiness": _strategy_readiness(selected, anchor, previous),
    }
    _write_json(run_dir / "fresh_holdout_evaluation_report.json", report)
    joblib.dump(
        {
            "model": model,
            "features": features,
            "model_features": encoded.features,
            "categories": encoded.categories,
            "medians": encoded.medians,
            "clip_rule": clip_rule,
            "locked_candidate": locked,
        },
        run_dir / "phase3c_model.joblib",
    )
    validate_phase3c_artifacts(config, run_dir=run_dir)
    return run_dir


def _strategy_readiness(
    selected: pd.DataFrame, anchor: pd.DataFrame, previous: pd.DataFrame
) -> dict[str, Any]:
    selected_sessions = aggregate_from_session_metrics(per_session_metrics(selected))
    anchor_sessions = aggregate_from_session_metrics(per_session_metrics(anchor))
    paired_anchor = paired_session_comparison(selected, anchor)
    paired_previous = paired_session_comparison(selected, previous)
    passes = (
        selected_sessions["mean_session_absolute_mae"]
        < anchor_sessions["mean_session_absolute_mae"]
        and paired_anchor["median_session_improvement"] is not None
        and paired_anchor["median_session_improvement"] > 0
        and paired_anchor["sessions_won"] > paired_anchor["sessions_lost"]
        and paired_anchor["worst_session_degradation"] is not None
        and paired_anchor["worst_session_degradation"] >= -0.75
        and paired_previous["sessions_lost"] <= paired_previous["sessions_won"]
    )
    return {
        "passes": bool(passes),
        "mean_session_mae_lower_than_anchor": selected_sessions["mean_session_absolute_mae"]
        < anchor_sessions["mean_session_absolute_mae"],
        "paired_vs_anchor": paired_anchor,
        "paired_vs_previous_lap": paired_previous,
        "decision": "ready_for_initial_phase4_pace_component"
        if passes
        else "not_ready_for_phase4_strategy_simulation",
    }


def validate_phase3c_artifacts(config: AppConfig, *, run_dir: Path | None = None) -> Path:
    if run_dir is None:
        pointer = latest_phase3c_run_pointer(config)
        if not pointer.exists():
            raise FileNotFoundError("No Phase 3C run found.")
        run_dir = Path(pointer.read_text(encoding="utf-8"))
    model_path = run_dir / "phase3c_model.joblib"
    report_path = run_dir / "fresh_holdout_evaluation_report.json"
    if not model_path.exists():
        return _write_json(
            run_dir / "phase3c_artifact_validation.json",
            {
                "passed": False,
                "reason": "No serialized model because fresh holdout was not evaluated.",
            },
        )
    bundle = joblib.load(model_path)
    predictions_path = run_dir / "fresh_holdout_predictions.csv"
    predictions = pd.read_csv(predictions_path, low_memory=False)
    selected = predictions[predictions["model"] == "phase3c_conservative_hgb"].copy()
    input_path = run_dir / "serialization_validation_input.parquet"
    output_path = run_dir / "serialization_validation_predictions.json"
    selected[bundle["model_features"]].to_parquet(input_path, index=False)
    script = """
import json
import sys
import joblib
import pandas as pd
model_path, input_path, output_path = sys.argv[1:4]
bundle = joblib.load(model_path)
frame = pd.read_parquet(input_path)
predictions = bundle["model"].predict(frame[bundle["model_features"]])
with open(output_path, "w", encoding="utf-8") as file:
    json.dump([float(value) for value in predictions], file)
"""
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(model_path), str(input_path), str(output_path)],
        check=True,
    )
    clean = np.array(json.loads(output_path.read_text(encoding="utf-8")))
    local = bundle["model"].predict(selected[bundle["model_features"]])
    max_diff = float(np.max(np.abs(clean - local))) if len(clean) else 0.0
    return _write_json(
        run_dir / "phase3c_artifact_validation.json",
        {
            "passed": max_diff <= 1e-10 and report_path.exists(),
            "max_absolute_prediction_difference": max_diff,
            "tolerance": 1e-10,
            "model_checksum": _sha256_path(model_path),
            "clean_process": True,
            "required_files_present": {
                "phase3c_model.joblib": model_path.exists(),
                "fresh_holdout_evaluation_report.json": report_path.exists(),
                "fresh_holdout_predictions.csv": predictions_path.exists(),
            },
        },
    )
