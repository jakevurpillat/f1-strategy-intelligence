# Competitor Replay Methodology

Competitor trajectories are built from observed historical lap durations in
`mart_race_state_by_lap`. For every non-selected driver, the simulator computes
cumulative elapsed race time, observed lap duration, observed pit flags,
compound, stint, status flags, and replay quality flags.

Competitor trajectories are allowed to use historical future observations
because Phase 4A is an offline retrospective environment. These fields are
isolated from selected-driver predictor construction.

Outputs are labeled as observed competitor replay. They are not predicted
competitor behavior and do not account for competitor strategy changes that
might have followed from the selected driver's alternative strategy.

