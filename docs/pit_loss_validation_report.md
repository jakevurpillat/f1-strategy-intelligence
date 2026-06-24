# Pit-Loss Validation Report

Phase 4B evaluates pit-loss estimates directly against
`mart_pit_stop_analysis.estimated_total_race_time_loss`. This proxy is not the
stationary stop duration and should not be double-counted with stationary stop
time.

The current validation shows the median pit-loss error is small, but aggregate
MAE/RMSE are dominated by extreme noisy observations. Same-session references
are preferable; global fallback should be treated as low-confidence.

Artifact:

```text
data/warehouse/simulator_artifacts/phase4b/pit_loss_validation_report.json
```

