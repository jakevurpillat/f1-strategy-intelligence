# Feature Audit Report

Artifact: `data/warehouse/model_artifacts/phase3b_feature_audit.json`

Approved manifest:
`data/warehouse/model_artifacts/approved_feature_manifest.json`

The audit inspected 40 registered candidate predictors and approved 35 for
training. Rejections were caused by evaluation-only fields, unstable identifiers,
or constant/near-constant behavior. The approved manifest is separate from the
broader feature registry so future engineered fields are not automatically
eligible for model training.

Approved groups:

- Pace history: prior pace anchor, previous valid lap, rolling medians,
  variability, trend, best prior lap, and prior lap counts.
- Lap and tyre state: compound, tyre age, stint number, target lap number, and
  laps remaining.
- Environment: weather, rainfall, temperature, pressure, wind, and
  neutralization state.
- Race state: prior position, gaps, intervals, traffic proxy, and prior pit
  flags.
- Identity context: driver, team, circuit, and season.

The audit explicitly rejects target and evaluation columns such as
`target_pace_residual_seconds`, `target_lap_duration_seconds`,
`target_is_valid_clean_lap`, residual eligibility fields, and feature cutoff
metadata from the predictor matrix.

Unknown categorical values are not mapped onto existing categories; they are
encoded as `-1` after fitting categories on training sessions only.
