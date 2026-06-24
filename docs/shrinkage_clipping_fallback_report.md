# Shrinkage, Clipping, And Fallback Report

Artifact:
`data/warehouse/model_artifacts/phase3c/20260624T054104Z_robustness/robustness_evaluation_report.json`

Development rolling-origin search evaluated conservative HGB configurations,
shrinkage factors, and training-derived clipping rules.

Selected:

- shrinkage factor: `0.75`
- clipping rule: `none`
- fallback policy: enabled

Development paired comparison versus zero-residual anchor:

- sessions won: `6`
- sessions lost: `0`
- median session improvement: `0.097274`
- worst degradation: `0.056547`

Fallback frequency on development predictions:

- model: `94.95%`
- previous valid lap: `2.29%`
- zero-residual anchor: `2.77%`

Fallback rules use only pre-target features: insufficient prior history, stale
weather, unsupported compound, outside training residual bounds, and excessive
model disagreement with the previous valid lap.
