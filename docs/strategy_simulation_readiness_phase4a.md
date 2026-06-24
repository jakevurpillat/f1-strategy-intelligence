# Phase 4A Dashboard Readiness Decision

The simulator can proceed to a dashboard phase only after verification commands
show that:

1. Phase 3C model loading and serialization validation pass.
2. The simulation dataset is built and validated.
3. Pit-loss estimates have defensible source levels and support counts.
4. Actual-strategy replay does not show frequent catastrophic drift.
5. Guardrails reject unsupported conditions.
6. Simulator artifacts reload and reproduce summaries.
7. Untouched simulator-test results are acceptable under documented baselines.

If the gate fails, likely limiting areas are recursive pace drift, pit-loss
estimation, competitor replay alignment, simplified traffic assumptions,
insufficient uncertainty modeling, or unsupported race conditions. The response
should improve those components rather than adding new model families.

