# Model Card

Model: Phase 3B selected LightGBM residual model

Intended use: educational offline analysis of historical Formula 1 lap pace.

Prediction timestamp: immediately before the target lap begins.

Target: `target_pace_residual_seconds`.

Absolute reconstruction:
`prior_pace_anchor_seconds + predicted_pace_residual_seconds`.

Training corpus: 24 completed Grand Prix Race sessions from OpenF1 configured in
`configs/modeling.yaml`.

Split strategy: chronological complete-session split with untouched latest test
sessions and rolling-origin validation for tuning.

Baseline comparison: the selected model beat the zero-residual anchor on 2 of 3
test sessions, but its row-weighted reconstructed absolute MAE was worse than
the anchor.

Known failure modes:

- Unseen circuits and unusual race-control periods may be poorly calibrated.
- Identity features can memorize historical context.
- Lap errors are temporally correlated and should not be treated as independent.
- Wet sessions are sparse in the current eligible corpus.

Limitations:

- Predictive only; no causal tyre-degradation interpretation.
- OpenF1 is unofficial and community-maintained.
- Educational and non-commercial use only.
- Not suitable for live race operations, safety-critical decisions, betting, or
  automated deployment.
