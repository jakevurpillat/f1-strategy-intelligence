# Competitor Replay Validation

Competitor replay is validated independently before injecting a counterfactual
selected-driver trajectory. Checks include monotonic cumulative time, duplicate
driver-lap rows, and reconstructed-position agreement with observed positions.

The current replay clocks are monotonic. Position reconstruction is useful but
imperfect, so replay outputs must remain labeled as observed historical replay,
not predicted competitor behavior.

