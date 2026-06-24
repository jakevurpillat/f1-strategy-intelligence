# Simulator Backtest Protocol

The simulator dataset samples strict-support decision points from residual-
eligible dry/green rows with adequate prior history and remaining laps. Complete
sessions are split chronologically into simulator development, simulator
validation, and untouched simulator test sessions.

Actual-strategy replay evaluates the selected driver's observed future pit
timing and compound as a replay candidate. Metrics include remaining-race-time
error, projected final-position error where available, fallback frequency,
support status, and quality tier.

Alternative strategies are counterfactual and do not have observed labels.
They are evaluated through ranking stability under uncertainty, traffic, and
pit-loss assumptions rather than as directly verifiable outcomes.

