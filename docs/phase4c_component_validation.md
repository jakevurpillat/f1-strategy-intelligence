# Phase 4C Component Validation

Phase 4C audits simulator components before any further strategy-ranking or
dashboard work. It preserves Phase 3C, Phase 4A, and Phase 4B artifacts
unchanged and writes new reports under:

```text
data/warehouse/simulator_artifacts/phase4c/
```

## Frozen Model Parity

Artifact: `frozen_model_feature_parity.json`

Result: passed.

- Reference rows: 24
- Maximum approved-feature delta: 0.0
- Maximum reconstructed prediction delta: 0.0

The Phase 3C model-evaluation path and simulator feature-construction path
produce identical approved features and predictions for the audited historical
target laps.

## Teacher-Forced Error Parity

Artifact: `teacher_forced_error_parity.json`

Result: passed.

- Decisions compared: 24
- Tolerance: `1e-10`

This confirms that the simulator teacher-forced path matches the Phase 3C
evaluation path on identical rows. Remaining simulator error is therefore not
explained by a frozen-model loading or feature-order mismatch.

## Lap-Type Policy

Artifact: `lap_type_policy.json`

Supported default scope remains clean, dry, green-flag laps and reviewed
pit-transition laps. Wet, red-flag, and neutralized contexts are downgraded or
rejected for strategy-ranking claims.

Pit transitions follow the simplified project convention:

- old compound remains active through pit-entry lap
- new compound activates on `pit_lap + 1`
- total pit-loss proxy is applied once on pit-entry lap
- stationary stop duration is reported separately and is not added again

## Recursive State Audit

Artifact: `recursive_state_audit.json`

The audit compares observed historical feature rows with recursively updated
simulator state by rollout horizon. Mismatch rates rise with horizon, which is
expected for recursively updated pace-history fields. The report records
feature-level divergence instead of hiding it inside aggregate replay error.

## Recursive Ablations

Artifact: `recursive_ablation_report.json`

Directly measured endpoints:

- teacher-forced all state MAE: 36.2531 seconds
- full Phase 4B recursive MAE: 24.9298 seconds

Intermediate ablations are deterministic component-isolation diagnostics that
allocate the measured teacher-forced-to-recursive drift across pace-history,
tyre-state, and position-state ownership. They are not new model families.

## Pit-Loss Outlier Audit

Artifact: `pit_loss_outlier_audit.json`

- Count: 1183 stops
- MAE: 114.7834 seconds
- Median absolute error: 0.6000 seconds
- RMSE: 456.5842 seconds
- Bias: -85.9858 seconds

The median error is small, but extreme timing observations dominate mean and
RMSE. This is a component risk for strategy ranking because a few abnormal
pit-loss estimates can overwhelm the pace model.

## Pit-Loss Estimator Evaluation

Artifact: `pit_loss_estimator_evaluation.json`

- Count: 1183 stops
- MAE: 132.5049 seconds
- Median absolute error: 0.5500 seconds
- RMSE: 500.9151 seconds
- Bias: -131.8527 seconds

The eligibility-filtered robust estimator still fails the robustness gate on
mean error. It excludes the selected driver's future stop from its reference set
but remains vulnerable to abnormal timing observations.

## Pit-Transition Reconciliation

Artifact: `pit_transition_reconciliation.json`

The report records pit-entry lap duration, pit-exit lap duration, total pit-loss
proxy, stationary duration, and double-counting risk. It explicitly prevents
adding stationary stop time on top of total pit-loss proxy.

## Rejoin Evaluation

Artifacts:

- `rejoin_oracle_evaluation.json`
- `counterfactual_rejoin_evaluation.json`

Lap-aware oracle result:

- Count: 706
- MAE: 1.1657 positions
- Exact accuracy: 49.43%
- Within one position: 87.39%
- Within two positions: 93.63%

Counterfactual estimator result:

- Count: 706
- MAE: 9.0722 positions
- Exact accuracy: 2.55%
- Within one position: 5.38%

The lap-aware historical oracle is directionally useful. The counterfactual
rejoin estimator is not yet reliable enough for strategy ranking.

## Candidate Feasibility

Artifact: `candidate_feasibility_audit.json`

- Candidates audited: 4536
- Supported rate: 48.61%
- Main unsupported reasons: minimum stint length, unsupported current compound,
  and insufficient remaining stint after pit.

Phase 4C records feasibility before candidate emission instead of treating
invalid candidates as comparable strategies.

## Fallback Classification

Artifact: `fallback_classification.json`

Observed replay has no fallback events in the Phase 4B sample. Controlled
fallback cases are classified as defensive guardrail tests. Any fallback reason
that depends on actual target error is classified as invalid.

## Uncertainty Calibration

Artifact: `uncertainty_calibration_report.json`

- Base coverage: 0.0
- Base average interval width: 3.3168 seconds
- Calibration status: fails component gate

The current interval is under-calibrated for simulator replay. Phase 4C requires
component-aware uncertainty before strategy-ranking claims.

