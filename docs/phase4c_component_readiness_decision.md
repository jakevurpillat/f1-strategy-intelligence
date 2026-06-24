# Phase 4C Component Readiness Decision

Decision: stop before strategy ranking and dashboard work.

Phase 4C validates the frozen pace component interface, but the simulator as a
strategy-ranking system is not ready.

## Gate Inputs

- Frozen-model feature parity: passed
- Teacher-forced parity: passed
- Pit-loss estimator MAE: 132.5049 seconds
- Lap-aware rejoin oracle MAE: 1.1657 positions
- Uncertainty calibration: fails component gate
- Fresh simulator holdout available: false

## Gate Failures

- pit-loss component not robust
- uncertainty interval under-calibrated
- fresh simulator holdout unavailable

## Interpretation

The Phase 3C pace component is loading correctly and produces identical
predictions through the simulator path. The largest blockers are outside the
frozen pace model:

- total pit-loss proxy has extreme outliers and high mean error
- counterfactual rejoin estimation is much weaker than the historical oracle
- uncertainty intervals do not cover actual replay outcomes
- the cached corpus has no later untouched simulator sessions

## Scope Decision

Do not proceed to a Streamlit dashboard or strategy recommendation interface
from the current simulator. The simulator may continue as an offline diagnostic
tool for component development, but it should not present alternative strategy
rankings as reliable.

## Recommended Next Work

Prioritize component fixes rather than new model families:

- build a cleaner pit-loss target that separates pit-entry, stationary, and
  pit-exit timing
- exclude or model abnormal neutralization and timing-disrupted pit events
- improve rejoin-clock alignment and lapped-car handling
- create component-specific uncertainty intervals for pace, pit loss, traffic,
  and rejoin position
- expand the cached corpus before declaring a fresh simulator holdout

The project remains an educational, non-commercial retrospective simulator. It
does not predict competitor responses, safety cars, mechanical failures, or live
race operations.

