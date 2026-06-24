# Recursive Rollout Design

The selected driver is simulated lap by lap from the decision point to the end
of the observed race distance. Each future lap updates compound, tyre age,
stint, lap number, laps remaining, prior valid lap history, prior pace anchor,
pit-in/out flags, and position-change proxies before calling the frozen Phase
3C pace component.

Two environment modes are available:

- `historical_replay`: uses observed future weather and race-control fields for
  retrospective comparison and is labeled as future historical environment use.
- `frozen_decision_time`: holds environment fields at the decision-time values.

The rollout prevents implausibly low lap durations, records fallback use, and
downgrades results when fallback frequency exceeds the configured threshold.

