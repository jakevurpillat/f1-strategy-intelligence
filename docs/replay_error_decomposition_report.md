# Replay Error Decomposition Report

Phase 4B decomposes each actual-strategy replay into signed and absolute error
components. Components include pre-stop pace, pit-in lap, pit-out lap, post-stop
pace, neutralization periods, missing/invalid lap handling, and terminal
classification/distance effects.

Generated artifact:

```text
data/warehouse/simulator_artifacts/phase4b/error_decomposition_report.json
data/warehouse/simulator_artifacts/phase4b/error_decomposition_laps.parquet
```

The current report reconciles component sums to final cumulative error for 24
actual-strategy replay decisions with max reconciliation error near numerical
zero.

