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

Phase 3B writes a consolidated benchmark report to
`data/warehouse/model_artifacts/phase3b_baseline_benchmark.json`. The revised
holdout benchmark found:

| Split | Baseline | Absolute MAE | Mean session MAE | Median session MAE |
| --- | --- | ---: | ---: | ---: |
| Validation | Previous valid lap | 0.564752 | 0.581410 | 0.581410 |
| Validation | Zero-residual anchor | 0.669514 | 0.699041 | 0.699041 |
| Validation | Hierarchical residual median | 0.606045 | 0.631030 | 0.631030 |
| Validation | Ridge residual | 4.394258 | 5.522708 | 5.522708 |
| Test | Previous valid lap | 0.508691 | 0.806364 | 0.477582 |
| Test | Zero-residual anchor | 0.629907 | 1.115547 | 0.566706 |
| Test | Hierarchical residual median | 0.554177 | 0.887053 | 0.524076 |
| Test | Ridge residual | 0.718665 | 0.962800 | 0.745502 |

The validation split has only two residual-eligible sessions, so bootstrap
confidence intervals are explicitly marked as not meaningful. The test split has
three residual-eligible sessions, which is still small; reported intervals are
session-bootstrap diagnostics rather than strong statistical guarantees.
