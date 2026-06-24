# Strategy Simulation Readiness Decision

Decision: ready for an initial Phase 4 pace-component prototype, with guardrails.

Reasoning:

- Fresh holdout mean session MAE is lower than the zero-residual anchor.
- Median paired improvement versus anchor is positive.
- The model wins 8 of 8 residual-eligible fresh holdout sessions versus anchor.
- No fresh holdout session has catastrophic degradation versus anchor.
- Fallback frequency is low and explainable.
- Clean-process artifact validation reproduces model predictions exactly within
  tolerance.

Important caution:

The model is not decisively better than previous valid lap. It wins 4 and loses
4 versus that baseline on fresh holdout. Phase 4 should treat this as a guarded
pace component and keep the previous-lap and anchor fallbacks available.

Recommended next improvements before expanding scope:

- better traffic features
- better tyre-state representation
- improved neutralization annotations
- driver-specific recent pace features
- a limited simulator scope that explicitly represents uncertainty and fallback
  behavior

## Phase 4C Update

Phase 4C adds component-correction diagnostics after the initial Phase 4A/4B
prototype. The updated simulator-level decision is stricter:

Decision: stop before strategy ranking and dashboard work.

The frozen pace component parity checks pass, but pit-loss robustness,
counterfactual rejoin quality, uncertainty calibration, and lack of a fresh
simulator holdout prevent a reliable strategy-ranking claim. See
[phase4c_component_readiness_decision.md](phase4c_component_readiness_decision.md).
