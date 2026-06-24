# Tuning Objective Audit

Artifact: `data/warehouse/model_artifacts/phase3c/tuning_objective_audit.json`

The Phase 3B selected rolling-origin objective of approximately `2.018636`
seconds is the equally weighted mean reconstructed absolute MAE across complete
validation sessions.

It is not a row-weighted aggregate. The value is large because one validation
session in the fold had a much higher session MAE than the others. The audit
recomputes every trial objective from saved session metrics and records:

- metric units: seconds
- scale: reconstructed absolute lap duration
- aggregation: equally weighted validation sessions
- session count per trial
- per-session MAE values
- exact match between reported and recomputed objectives

No correction was needed, so Phase 3B tuning results are not marked superseded.
