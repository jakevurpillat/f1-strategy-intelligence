# Phase 3C Model Card

Model: conservative HistGradientBoosting residual model with shrinkage and
fallback policy.

Intended use: offline educational analysis of historical Formula 1 lap pace.

Prediction timestamp: immediately before the target lap begins.

Target: `target_pace_residual_seconds`.

Absolute reconstruction:
`prior_pace_anchor_seconds + predicted_pace_residual_seconds`.

Training corpus: development sessions from the expanded 2023-2024 race corpus.

Historical observed-test result: Phase 3B results are diagnostic only. The old
test set has been observed and is not used for Phase 3C selection.

Fresh untouched-holdout result: the Phase 3C model beat the zero-residual anchor
on all 8 residual-eligible fresh holdout sessions, but was only roughly
competitive with previous valid lap.

Known limitations:

- one failed 2024 session was excluded from the usable corpus
- previous-lap remains a very strong baseline
- wet and neutralized conditions remain sparse
- fallback thresholds are conservative heuristics, not causal guarantees
- the model estimates pace, not strategy outcome

Not intended for live race operations, safety-critical decisions, betting,
automated deployment, or causal tyre-degradation claims.
