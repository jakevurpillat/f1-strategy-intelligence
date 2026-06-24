# Phase 4A-4C Simulator System Card

Intended use: educational, non-commercial retrospective exploration of Formula
1 pit timing and tyre-compound alternatives for one selected historical driver.

Prediction timestamp: end of decision lap or immediately before the next target
lap begins.

Pace component: frozen Phase 3C HistGradientBoosting residual model with
31-feature feature set D, residual shrinkage factor 0.75, no residual clipping,
and deterministic fallback policy.

Not suitable for: live race operations, safety-critical decisions, causal tyre
degradation claims, competitor-response prediction, safety-car forecasting, or
automated strategy deployment.

Known limitations: recursive pace drift, noisy pit-loss proxies, simplified
traffic, historically replayed competitor behavior, limited support for wet or
red-flag conditions, and uncertainty estimates that are scenario summaries
rather than calibrated probabilities.

Phase 4C status: frozen-model feature parity and teacher-forced prediction
parity pass, but the simulator fails the component readiness gate. Pit-loss
estimation remains too sensitive to abnormal timing observations, the
counterfactual rejoin estimator is weak, uncertainty intervals are
under-calibrated, and no fresh simulator holdout exists in the cached corpus.
The simulator should not be used for strategy ranking or a dashboard phase
until those components are corrected and revalidated.
