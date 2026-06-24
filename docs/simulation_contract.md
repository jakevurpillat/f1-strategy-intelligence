# Simulation Contract

`RaceDecisionState` captures information available at the end of the decision
lap or immediately before the next target lap begins. It excludes the selected
driver's future pace, future pit stops, final position, and target residuals.

`StrategyCandidate` represents an actual or generated one-stop strategy with a
candidate ID, pit lap, next compound, validity flag, unsupported reason, and
assumptions.

`SimulatedLap` records lap-by-lap simulated output: compound, tyre age, stint,
raw model lap time, shrunken lap time, selected/fallback lap time, pit-loss
component, traffic delay, cumulative elapsed time, projected position, fallback
reason, and quality tier.

`StrategyResult` records the candidate-level summary: support status, quality,
projected finish, total race time, delta to the observed actual strategy,
fallback rate, unsupported flags, replay mode labels, pit-loss source, model
version, simulation configuration hash, lap outputs, and uncertainty summary.

The contract is explicit so downstream users cannot confuse historical replay,
fallback-selected predictions, or unsupported-condition warnings with a fully
causal race simulation.

