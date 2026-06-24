from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.dataset import PREDICTOR_COLUMNS, artifact_dir, load_model_frame


@dataclass(frozen=True)
class SplitSummary:
    split: str
    session_count: int
    lap_count: int
    eligible_target_count: int


def assign_splits(config: AppConfig, frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    session_dates = data.groupby("session_key")["feature_cutoff_timestamp"].min().sort_values()
    sessions = list(session_dates.index)
    if config.corpus and config.corpus.split_train_until:
        train_until = pd.Timestamp(config.corpus.split_train_until)
        val_until = (
            pd.Timestamp(config.corpus.split_validation_until)
            if config.corpus.split_validation_until
            else None
        )
        session_split: dict[int, str] = {}
        for session_key, session_date in session_dates.items():
            timestamp = pd.Timestamp(session_date)
            if timestamp < train_until:
                session_split[int(session_key)] = "train"
            elif val_until is not None and timestamp < val_until:
                session_split[int(session_key)] = "validation"
            else:
                session_split[int(session_key)] = "test"
    else:
        total = len(sessions)
        train_count = max(
            1, int(total * (config.corpus.split_train_fraction if config.corpus else 0.7))
        )
        validation_count = max(
            1, int(total * (config.corpus.split_validation_fraction if config.corpus else 0.15))
        )
        if config.corpus and total >= (
            config.corpus.min_train_sessions
            + config.corpus.min_validation_sessions
            + config.corpus.min_test_sessions
        ):
            train_count = max(train_count, config.corpus.min_train_sessions)
            validation_count = max(validation_count, config.corpus.min_validation_sessions)
        if train_count + validation_count >= total:
            validation_count = max(1, total - train_count - 1)
        train_sessions = set(sessions[:train_count])
        validation_sessions = set(sessions[train_count : train_count + validation_count])
        session_split = {
            int(session): "train"
            if session in train_sessions
            else "validation"
            if session in validation_sessions
            else "test"
            for session in sessions
        }
    data["split"] = data["session_key"].map(session_split)
    return data


def _metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float | int]:
    errors = predicted - actual
    return {
        "observation_count": int(actual.notna().sum()),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "bias": float(np.mean(errors)),
        "error_q10": float(np.quantile(errors, 0.1)),
        "error_q90": float(np.quantile(errors, 0.9)),
    }


def _residual_hierarchical_predict(
    train: pd.DataFrame, eval_frame: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    train = train.copy()
    eval_frame = eval_frame.copy()
    train["tyre_age_bucket"] = (train["target_tyre_age"].fillna(-1) // 5) * 5
    eval_frame["tyre_age_bucket"] = (eval_frame["target_tyre_age"].fillna(-1) // 5) * 5
    levels = [
        ("circuit_compound_age", ["circuit_key", "compound", "tyre_age_bucket"]),
        ("circuit_compound", ["circuit_key", "compound"]),
        ("compound_age", ["compound", "tyre_age_bucket"]),
        ("compound", ["compound"]),
    ]
    global_median = float(train["target_pace_residual_seconds"].median())
    predictions = pd.Series(np.nan, index=eval_frame.index)
    fallback = pd.Series("global", index=eval_frame.index)
    for label, level in levels:
        stats = train.groupby(level)["target_pace_residual_seconds"].median().rename("pred")
        merged = eval_frame[level].merge(stats, left_on=level, right_index=True, how="left")
        mask = predictions.isna() & merged["pred"].notna()
        predictions.loc[mask] = merged.loc[mask, "pred"]
        fallback.loc[mask] = label
    return predictions.fillna(global_median), fallback


def _append_predictions(
    predictions: list[pd.DataFrame],
    frame: pd.DataFrame,
    split: str,
    model_name: str,
    residual_prediction: pd.Series,
) -> None:
    absolute_prediction = frame["prior_pace_anchor_seconds"] + residual_prediction
    predictions.append(
        frame[
            [
                "session_key",
                "driver_id",
                "target_lap_number",
                "target_lap_duration_seconds",
                "target_pace_residual_seconds",
                "prior_pace_anchor_seconds",
            ]
        ].assign(
            split=split,
            model=model_name,
            residual_prediction=residual_prediction,
            prediction=absolute_prediction,
            absolute_error=absolute_prediction - frame["target_lap_duration_seconds"],
            residual_error=residual_prediction - frame["target_pace_residual_seconds"],
        )
    )


def _baseline_audit(frame: pd.DataFrame, predictions: pd.DataFrame, output: Path) -> None:
    audit: dict[str, Any] = {
        "target_distribution": frame.groupby("split")["target_lap_duration_seconds"]
        .describe()
        .to_dict(),
        "residual_distribution": frame.groupby("split")["target_pace_residual_seconds"]
        .describe()
        .to_dict(),
        "missing_rates": frame.isna().mean().sort_values(ascending=False).head(30).to_dict(),
        "constant_features": [
            column
            for column in PREDICTOR_COLUMNS
            if column in frame and frame[column].nunique(dropna=False) <= 1
        ],
        "largest_prediction_errors": predictions.reindex(
            predictions["absolute_error"].abs().sort_values(ascending=False).index
        )
        .head(25)
        .to_dict(orient="records"),
    }
    (output / "baseline_audit_report.json").write_text(
        json.dumps(audit, indent=2, default=str), encoding="utf-8"
    )


def evaluate_baselines(config: AppConfig) -> Path:
    frame = assign_splits(config, load_model_frame(config))
    eligible = frame[frame["residual_training_eligible"]].copy()
    train = eligible[eligible["split"] == "train"].copy()
    eval_splits = eligible[eligible["split"].isin(["validation", "test"])].copy()
    output = artifact_dir(config)
    if train.empty or eval_splits.empty:
        raise ValueError("Need non-empty train and validation/test rows for baseline evaluation.")

    metrics: dict[str, Any] = {}
    predictions: list[pd.DataFrame] = []
    fallback_rows: list[dict[str, Any]] = []

    for split, split_frame in eval_splits.groupby("split"):
        previous_residual = (
            split_frame["previous_valid_lap_time"] - split_frame["prior_pace_anchor_seconds"]
        )
        anchor_zero = pd.Series(0.0, index=split_frame.index)
        hierarchical_residual, fallback = _residual_hierarchical_predict(train, split_frame)
        for name, residual_pred in (
            ("previous_valid_lap", previous_residual),
            ("zero_residual_anchor", anchor_zero),
            ("hierarchical_residual_median", hierarchical_residual),
        ):
            absolute_pred = split_frame["prior_pace_anchor_seconds"] + residual_pred
            metrics[f"{name}_{split}"] = {
                **{
                    f"residual_{k}": v
                    for k, v in _metrics(
                        split_frame["target_pace_residual_seconds"], residual_pred
                    ).items()
                },
                **{
                    f"absolute_{k}": v
                    for k, v in _metrics(
                        split_frame["target_lap_duration_seconds"], absolute_pred
                    ).items()
                },
            }
            _append_predictions(predictions, split_frame, split, name, residual_pred)
        fallback_rows.extend(
            {"split": split, "fallback_level": level, "row_count": int(count)}
            for level, count in fallback.value_counts().items()
        )

    predictor_frame = train[list(PREDICTOR_COLUMNS)]
    numeric = [
        column
        for column in predictor_frame.columns
        if pd.api.types.is_numeric_dtype(predictor_frame[column])
        or pd.api.types.is_bool_dtype(predictor_frame[column])
    ]
    categorical = [column for column in predictor_frame.columns if column not in numeric]
    model = Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        (
                            "num",
                            Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]),
                            numeric,
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    ("impute", SimpleImputer(strategy="most_frequent")),
                                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                                ]
                            ),
                            categorical,
                        ),
                    ]
                ),
            ),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    model.fit(train[list(PREDICTOR_COLUMNS)], train["target_pace_residual_seconds"])
    preprocessing_dimension = int(
        model.named_steps["preprocess"].transform(train[list(PREDICTOR_COLUMNS)]).shape[1]
    )
    for split, split_frame in eval_splits.groupby("split"):
        residual_pred = pd.Series(
            model.predict(split_frame[list(PREDICTOR_COLUMNS)]), index=split_frame.index
        )
        absolute_pred = split_frame["prior_pace_anchor_seconds"] + residual_pred
        metrics[f"ridge_linear_residual_{split}"] = {
            **{
                f"residual_{k}": v
                for k, v in _metrics(
                    split_frame["target_pace_residual_seconds"], residual_pred
                ).items()
            },
            **{
                f"absolute_{k}": v
                for k, v in _metrics(
                    split_frame["target_lap_duration_seconds"], absolute_pred
                ).items()
            },
        }
        _append_predictions(predictions, split_frame, split, "ridge_linear_residual", residual_pred)

    prediction_frame = pd.concat(predictions, ignore_index=True)
    anchor_metrics = {
        key: value for key, value in metrics.items() if key.startswith("zero_residual_anchor_")
    }
    for key, value in list(metrics.items()):
        split = key.rsplit("_", 1)[-1]
        anchor = anchor_metrics.get(f"zero_residual_anchor_{split}")
        previous = metrics.get(f"previous_valid_lap_{split}")
        if anchor:
            value["absolute_mae_improvement_vs_anchor"] = (
                anchor["absolute_mae"] - value["absolute_mae"]
            )
        if previous:
            value["absolute_mae_improvement_vs_previous_lap"] = (
                previous["absolute_mae"] - value["absolute_mae"]
            )

    split_summary = [
        asdict(
            SplitSummary(
                split=split,
                session_count=int(group["session_key"].nunique()),
                lap_count=len(group),
                eligible_target_count=int(group["residual_training_eligible"].sum()),
            )
        )
        for split, group in frame.groupby("split")
    ]
    prediction_frame.to_csv(output / "baseline_predictions.csv", index=False)
    (output / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "split_report.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    (output / "fallback_report.json").write_text(
        json.dumps(fallback_rows, indent=2), encoding="utf-8"
    )
    (output / "preprocessing_report.json").write_text(
        json.dumps(
            {
                "output_dimension": preprocessing_dimension,
                "numeric": numeric,
                "categorical": categorical,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output / "feature_list.json").write_text(
        json.dumps(list(PREDICTOR_COLUMNS), indent=2), encoding="utf-8"
    )
    _baseline_audit(eligible, prediction_frame, output)
    joblib.dump(model, output / "ridge_linear_residual_baseline.joblib")
    return output
