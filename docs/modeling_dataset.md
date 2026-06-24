# Modeling Dataset Specification

Dataset: `mart_lap_pace_model_dataset`

Grain: one row per `session_key + driver_id + target_lap_number`.

Prediction task: predict target lap pace using only information available
immediately before target lap N begins.

Feature cutoff timestamp: `feature_cutoff_timestamp`, equal to target lap start.

Primary supervised target for Phase 3A.5:
`target_pace_residual_seconds = target_lap_duration_seconds -
prior_pace_anchor_seconds`.

`prior_pace_anchor_seconds` is calculated from strictly prior valid laps for the
same driver/session. The default anchor is the median of up to the three most
recent prior valid laps. Rows without a prior valid lap are kept in the dataset
but are not residual-training eligible.

Residual training eligibility requires a valid clean target lap, a feature
cutoff timestamp, and at least one prior valid lap anchor for that driver in
that session. Exclusion reasons are preserved in
`residual_exclusion_reason` and summarized in
`data/warehouse/model_artifacts/eligibility_report.json`.

Predictor columns exclude target lap duration, target sectors, final position,
finish status, and future pit-stop information. Weather, position, intervals,
and race-control status are selected at or before the cutoff timestamp.

Split strategy is chronological at session level. `configs/portfolio.yaml` keeps
the small four-race development split. `configs/modeling.yaml` uses proportional
chronological splits with minimum train/validation/test session counts. No random
row-level split is used.

Phase 3B uses the same dataset and filters to residual-eligible rows for model
training. The approved predictor manifest is written to
`data/warehouse/model_artifacts/approved_feature_manifest.json`; it is separate
from `feature_registry.json` so newly registered fields are not automatically
eligible for training.

The boosted-model pipeline preserves raw identifier columns such as `driver_id`,
`team_id`, and `circuit_key` for reporting, while adding deterministic
model-ready encoded columns internally. Categorical encoders and numeric
imputers are fit on training sessions only.
