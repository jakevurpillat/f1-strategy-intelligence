# Rolling-Origin Validation Report

Artifact:
`data/warehouse/model_artifacts/phase3b/20260624T011433Z_tuning/rolling_origin_tuning_report.json`

The tuning run used complete sessions only. Each fold trains on an expanding
chronological block and validates on the next chronological block. There is no
session overlap and no lap-level random fold.

Selection metric:
equally weighted mean reconstructed absolute MAE across validation sessions.

Search budget:

- 8 trials
- deterministic seed `202503`
- constrained LightGBM complexity
- early stopping inside each fold

Selected trial:

```json
{
  "trial": 5,
  "objective_mean_session_absolute_mae": 2.018635585911583,
  "parameters": {
    "learning_rate": 0.025,
    "n_estimators": 160,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 100,
    "colsample_bytree": 0.8,
    "subsample": 0.85,
    "reg_alpha": 0.0,
    "reg_lambda": 0.5
  }
}
```

The test sessions were not used during tuning or parameter selection.
