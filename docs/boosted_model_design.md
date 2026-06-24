# Boosted Model Design

Phase 3B predicts `target_pace_residual_seconds`, not raw lap time. Absolute lap
duration is reconstructed as:

```text
predicted_lap_duration_seconds =
  prior_pace_anchor_seconds + predicted_pace_residual_seconds
```

The prediction timestamp is immediately before the target lap begins. Approved
features must be available at or before `feature_cutoff_timestamp`; target,
post-target, and evaluation-only fields are excluded.

## Model Progression

1. Preserve existing Phase 3A.5 baselines: previous valid lap, zero-residual
   prior anchor, hierarchical residual median, and Ridge residual model.
2. Train a dependency-light `HistGradientBoostingRegressor` diagnostic model.
3. Train LightGBM as the primary boosted model because it supports efficient
   tabular gradient boosting with bounded local dependencies and deterministic
   seeds.

Categorical features are encoded from training sessions only. Unknown validation
or test categories are encoded as `-1`; raw identifier columns are preserved for
joins, grouping, and reporting.

## Reproducibility

Every run records Git commit, dirty-tree status, Python version, lockfile
checksum, config checksum, dataset checksum, feature-registry checksum,
split-manifest checksum, and random seed. Model artifacts live under
`data/warehouse/model_artifacts/phase3b/<run_id>/`.

## Scope Limits

This phase does not add Monte Carlo simulation, Streamlit, cloud scheduling,
live prediction, automated deployment, Spark, Airflow, or dbt. The model is
predictive only and is not a causal tyre-degradation estimator.
