# Phase 3B Failure Analysis

Artifact: `data/warehouse/model_artifacts/phase3c/lightgbm_failure_audit.json`

Phase 3B LightGBM was retained as a diagnostic reference only. The observed
Phase 3B test labels are no longer an untouched model-selection set.

The audit compares each observed test session against the zero-residual anchor,
previous-lap baseline, HistGradientBoosting diagnostic model, and selected
LightGBM model. It records row counts, residual bias and variance, prediction
distributions, missing-feature rates, compound and tyre-age distributions,
race-control exposure, pit/traffic proxies, and the 25 largest LightGBM errors
for the failed session.

The failure audit is diagnostic only. Phase 3C model family, features,
shrinkage, clipping, fallback policy, and thresholds are selected from
development rolling-origin folds, not from the old observed test labels.
