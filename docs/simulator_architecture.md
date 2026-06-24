# Phase 4A Simulator Architecture

Phase 4A implements a guarded historical replay simulator for one selected
driver. It uses the frozen Phase 3C HistGradientBoosting pace component as a
conservative lap-time component and replays all competitors from observed
historical cumulative-time trajectories.

The simulator is intentionally semi-counterfactual:

- selected-driver future laps are simulated;
- competitor pit decisions and lap times remain observed and exogenous;
- competitor behavior is labeled as observed replay, not prediction;
- alternative strategy outputs are estimates, not causal claims.

Core modules:

- `simulation.pace_loader`: validates and loads the frozen Phase 3C artifact.
- `simulation.contracts`: typed simulation objects.
- `simulation.pit_loss`: reviewed pit-loss hierarchy and leakage exclusions.
- `simulation.rules`: one-stop dry strategy generation and validation.
- `simulation.replay`: competitor cumulative-time replay and position rebuilding.
- `simulation.simulator`: decision-state construction, recursive rollout,
  backtests, uncertainty summaries, and artifact writing.

Guardrails reject or downgrade unsupported cases such as red-flag affected
decision states, insufficient pit-loss support, invalid tyre strategy, excessive
fallback use, or missing competitor replay.

