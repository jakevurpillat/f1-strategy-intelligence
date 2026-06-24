# Teacher-Forced Versus Recursive Replay

Phase 4B adds two replay modes:

- teacher-forced replay uses observed prior driver state for each next-lap
  prediction and measures one-step pace-component error;
- recursive free-running replay uses the simulator's prior predicted state and
  measures compounding drift.

The current diagnostics show teacher-forced per-lap error is much smaller than
terminal recursive drift on long horizons, which points to recursive state
updates and pit/restart handling as the practical limiter for dashboard use.

Artifact:

```text
data/warehouse/simulator_artifacts/phase4b/teacher_forced_vs_recursive_report.json
```

