# Leakage Prevention

For target lap N:

- Previous-lap features use lap N-1 or earlier only.
- Rolling 3 and 5 lap features use prior valid laps only, never lap N.
- Weather observations must be at or before the target lap start.
- Position and interval observations must be at or before the target lap start.
- Race-control status is evaluated as of target lap start.
- Future pit stops are not predictor columns.
- Final position and finish status are excluded from training features.
- Feature selection uses `approved_feature_manifest.json`, not the full feature
  registry.
- Categorical encoders and imputers are fit on training sessions only.
- Rolling-origin validation uses complete chronological sessions and never
  random lap-level folds.
- Test sessions are not used for tuning, preprocessing, feature selection, or
  early stopping.

Executable checks are exposed through:

```bash
uv run f1-strategy validate-model-dataset --config configs/portfolio.yaml
```

The feature registry is written to
`data/warehouse/model_artifacts/feature_registry.json`.

The Phase 3B feature audit is written to
`data/warehouse/model_artifacts/phase3b_feature_audit.json`.
