# Baseline Evaluation

Phase 3A implements transparent baselines only:

1. Previous valid lap residual baseline.
2. Zero-residual prior-pace anchor baseline.
3. Hierarchical residual median baseline.
4. Regularized linear Ridge residual baseline with scikit-learn preprocessing.

All statistics and preprocessing are fit on training sessions only. Predictions
are residuals against `prior_pace_anchor_seconds`; absolute lap-duration
predictions are reconstructed as anchor plus residual prediction. The expanded
modeling split is session chronological and proportional:

- Train: earliest 16 sessions in `configs/modeling.yaml`
- Validation: next 3 sessions
- Test: latest 5 sessions

Artifacts are saved under `data/warehouse/model_artifacts/`:

- `baseline_metrics.json`
- `baseline_predictions.csv`
- `baseline_audit_report.json`
- `eligibility_report.json`
- `fallback_report.json`
- `feature_list.json`
- `feature_registry.json`
- `preprocessing_report.json`
- `ridge_linear_residual_baseline.joblib`
- `split_report.json`

The descriptive compound and stint pace effects are observational and should not
be interpreted as causal tyre degradation.

The linear Ridge baseline is intentionally simple and auditable. If it performs
worse than the prior-pace anchor, that is treated as a useful baseline finding,
not as a reason to add a more complex model in this phase.
