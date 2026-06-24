# Decision-State Specification

A decision at lap `N` uses the model row for target lap `N + 1` and selected
driver observations through lap `N` only. The builder computes cumulative
elapsed time, current compound, tyre age, stint, position, prior pace anchor,
previous valid lap, weather state, race-control state, and nearby gap fields
from pre-target information.

The selected driver's observed future laps may be retained elsewhere as
evaluation labels for actual-strategy replay, but they are not used to construct
predictor fields for the simulated rollout.

Unsupported default conditions include red-flag affected decisions and wet or
rainfall decisions. Phase 4A favors a narrow support envelope over confident
guesses.

