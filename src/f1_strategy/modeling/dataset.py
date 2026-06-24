from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.warehouse.builder import warehouse_path

PREDICTOR_COLUMNS: tuple[str, ...] = (
    "season",
    "meeting_key",
    "session_key",
    "circuit_key",
    "driver_id",
    "team_id",
    "target_lap_number",
    "laps_remaining_before_target_lap",
    "stint_number",
    "compound",
    "tyre_age_at_target_lap",
    "prior_pace_anchor_seconds",
    "anchor_lap_count",
    "previous_lap_was_pit_in",
    "previous_lap_was_pit_out",
    "previous_valid_lap_time",
    "rolling_3_prior_valid_lap_median",
    "rolling_5_prior_valid_lap_median",
    "rolling_prior_lap_stddev",
    "recent_prior_lap_pace_trend",
    "prior_best_valid_lap",
    "laps_since_previous_valid_lap",
    "number_of_valid_historical_laps_available",
    "position_before_target_lap",
    "previous_position_change",
    "gap_to_leader_before_target_lap",
    "interval_to_car_ahead_before_target_lap",
    "traffic_proxy",
    "neutralization_status_before_target_lap",
    "previous_lap_neutralization_status",
    "air_temperature",
    "track_temperature",
    "rainfall",
    "humidity",
    "pressure",
    "wind_speed",
    "weather_observation_age_seconds",
    "weather_quality_flag",
    "feature_completeness_score",
    "historical_lap_count",
)

TARGET_COLUMNS: tuple[str, ...] = (
    "target_lap_duration_seconds",
    "target_is_valid_clean_lap",
    "target_invalid_reason",
    "target_compound",
    "target_tyre_age",
    "target_lap_number",
    "target_pace_residual_seconds",
    "prior_pace_anchor_seconds",
    "anchor_method",
    "anchor_lap_count",
    "anchor_oldest_lap_number",
    "anchor_newest_lap_number",
    "reconstructed_actual_lap_duration_seconds",
    "residual_training_eligible",
    "residual_exclusion_reason",
)


def artifact_dir(config: AppConfig) -> Path:
    path = config.paths.warehouse_dir / "model_artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_model_dataset(config: AppConfig) -> Path:
    path = warehouse_path(config)
    sql = (Path("sql") / "marts" / "model_dataset.sql").read_text(encoding="utf-8")
    with duckdb.connect(str(path)) as connection:
        connection.execute(sql)
    write_feature_registry(config)
    return path


def write_feature_registry(config: AppConfig) -> Path:
    rows = [
        {
            "feature_name": column,
            "data_type": "categorical"
            if column in {"driver_id", "team_id", "compound", "weather_quality_flag", "circuit_key"}
            else "numeric_or_boolean",
            "source": "mart_lap_pace_model_dataset",
            "business_meaning": column.replace("_", " "),
            "feature_timestamp": "feature_cutoff_timestamp or earlier",
            "null_behavior": "preserved as null; model preprocessing handles missing values",
            "safe_for_training": column in PREDICTOR_COLUMNS,
            "is_categorical": column
            in {"driver_id", "team_id", "compound", "weather_quality_flag", "circuit_key"},
            "known_limitations": "observational F1 data; not causal tyre degradation",
        }
        for column in PREDICTOR_COLUMNS
    ]
    path = artifact_dir(config) / "feature_registry.json"
    path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    return path


def validate_model_dataset(config: AppConfig) -> list[str]:
    failures: list[str] = []
    path = warehouse_path(config)
    with duckdb.connect(str(path), read_only=True) as connection:
        checks = {
            "unique_target_grain": """
                select count(*) from (
                    select session_key, driver_id, target_lap_number, count(*) c
                    from mart_lap_pace_model_dataset
                    group by session_key, driver_id, target_lap_number
                    having count(*) > 1
                )
            """,
            "weather_not_after_cutoff": """
                select count(*) from mart_lap_pace_model_dataset
                where weather_observation_timestamp > feature_cutoff_timestamp
            """,
            "first_rows_have_limited_history": """
                select count(*) from mart_lap_pace_model_dataset
                where target_lap_number = 1 and historical_lap_count <> 0
            """,
            "training_rows_have_valid_targets": """
                select count(*) from mart_lap_pace_model_dataset
                where training_eligible and not target_is_valid_clean_lap
            """,
            "anchor_laps_strictly_prior": """
                select count(*) from mart_lap_pace_model_dataset
                where anchor_newest_lap_number >= target_lap_number
            """,
            "residual_reconstructs_absolute": """
                select count(*) from mart_lap_pace_model_dataset
                where residual_training_eligible
                  and abs(
                    reconstructed_actual_lap_duration_seconds
                    - target_lap_duration_seconds
                  ) > 0.000001
            """,
        }
        columns = {
            row[1]
            for row in connection.execute(
                "pragma table_info('mart_lap_pace_model_dataset')"
            ).fetchall()
        }
        forbidden = {
            "duration_sector_1",
            "duration_sector_2",
            "duration_sector_3",
            "final_classified_position",
            "dnf",
            "dns",
            "dsq",
            "future_pit_stop",
        }
        leaked = forbidden & columns
        if leaked:
            failures.append(f"forbidden predictor columns present: {sorted(leaked)}")
        for name, sql in checks.items():
            row = connection.execute(sql).fetchone()
            count = int(row[0]) if row is not None else 0
            if count:
                failures.append(f"{name}: failing rows={count}")
    return failures


def write_eligibility_report(config: AppConfig) -> Path:
    frame = load_model_frame(config)
    output = artifact_dir(config) / "eligibility_report.json"
    session_rows = (
        frame.groupby(["season", "meeting_key", "session_key"], dropna=False)
        .agg(
            row_count=("session_key", "size"),
            absolute_training_eligible_count=("training_eligible", "sum"),
            residual_training_eligible_count=("residual_training_eligible", "sum"),
            valid_clean_lap_count=("target_is_valid_clean_lap", "sum"),
        )
        .reset_index()
    )
    reason_counts = (
        frame.groupby("residual_exclusion_reason", dropna=False)
        .size()
        .reset_index(name="row_count")
        .sort_values("row_count", ascending=False)
    )
    primary_reason_counts = (
        frame.groupby("primary_exclusion_reason", dropna=False)
        .size()
        .reset_index(name="row_count")
        .sort_values("row_count", ascending=False)
    )
    report = {
        "row_count": len(frame),
        "session_count": int(frame["session_key"].nunique()),
        "residual_training_eligible_count": int(frame["residual_training_eligible"].sum()),
        "residual_training_eligible_rate": float(frame["residual_training_eligible"].mean()),
        "target_lap_duration_seconds": frame["target_lap_duration_seconds"].describe().to_dict(),
        "target_pace_residual_seconds": frame.loc[
            frame["residual_training_eligible"], "target_pace_residual_seconds"
        ]
        .describe()
        .to_dict(),
        "session_summary": session_rows.to_dict(orient="records"),
        "residual_exclusion_reasons": reason_counts.to_dict(orient="records"),
        "primary_exclusion_reasons": primary_reason_counts.to_dict(orient="records"),
    }
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return output


def load_model_frame(config: AppConfig) -> pd.DataFrame:
    with duckdb.connect(str(warehouse_path(config)), read_only=True) as connection:
        return connection.execute("select * from mart_lap_pace_model_dataset").fetchdf()
