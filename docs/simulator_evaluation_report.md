# Phase 4A Simulator Evaluation Report

The command outputs are saved under `data/warehouse/simulator_artifacts/`.

Primary commands:

```bash
uv run f1-strategy build-simulation-dataset --config configs/simulation.yaml
uv run f1-strategy validate-simulation-dataset --config configs/simulation.yaml
uv run f1-strategy estimate-pit-loss --config configs/simulation.yaml
uv run f1-strategy simulate-strategy --config configs/simulation.yaml --session-key 7953 --driver-number 1 --decision-lap 3
uv run f1-strategy backtest-simulator --config configs/simulation.yaml
uv run f1-strategy evaluate-simulator-test --config configs/simulation.yaml
uv run f1-strategy validate-simulator-artifacts --config configs/simulation.yaml
```

The simulator is ready for a dashboard phase only if actual-strategy replay on
untouched simulator-test sessions shows acceptable remaining-race-time error,
useful rejoin/position behavior, no frequent catastrophic cumulative drift,
stable rankings across uncertainty and traffic assumptions, guardrail rejection
of unsupported scenarios, reproducible artifacts, and passing leakage/artifact
tests.

The current implementation provides the artifact and reporting structure for
that gate. The gate decision must be based on executed command outputs, not on
aggregate row-weighted pace-model metrics alone.

