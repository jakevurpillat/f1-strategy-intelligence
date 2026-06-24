# Pit-Loss Methodology

Pit loss uses `mart_pit_stop_analysis.estimated_total_race_time_loss`, not
stationary stop duration alone. The estimate is a race-time loss proxy and is
noisy, so Phase 4A stores source level, observation count, median, interquartile
range, median absolute deviation, and a quality flag.

Reference hierarchy:

1. same-session valid pit events from other drivers;
2. same-circuit historical sessions;
3. global historical fallback;
4. unsupported when no defensible reference exists.

When evaluating an alternative for a selected driver, that driver's observed
future stop after the decision lap is excluded from its own pit-loss estimate.
This prevents the actual future stop from defining the counterfactual stop.

