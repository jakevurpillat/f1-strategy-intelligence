# Strategy Feature Design

Phase 2 prepares race-strategy analytical features without training a model.

## Clean Lap-Time Prediction

`mart_clean_race_laps` and `mart_race_state_by_lap` identify clean racing laps,
preserve invalid laps with reasons, and provide backward-looking rolling pace
features. Future model inputs should use only pre-lap or end-of-lap-safe fields
appropriate to the prediction time.

## Tyre Pace Analysis

`mart_driver_stints` summarizes valid laps within each stint, while
`mart_compound_pace_baseline` provides descriptive compound and tyre-age bucket
baselines. These are descriptive pace references, not causal tyre degradation
estimates.

## Pit-Loss Estimation

`mart_pit_stop_analysis` distinguishes pit-lane duration from stationary stop
duration and records position/gap context around each stop. The initial
`estimated_total_race_time_loss` is a transparent baseline using lane duration
and should be improved later with counterfactual lap-time context.

## Race-State Simulation Support

`mart_race_state_by_lap` exposes position, gaps, intervals, weather, pit status,
neutralization flags, laps remaining, and finish outcomes at driver-lap grain.
This is the natural input table for a later simulator, provided future-leaking
evaluation fields are excluded from decision features.
