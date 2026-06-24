# Uncertainty Methodology

Phase 4A uncertainty is based on Phase 3C residual errors from saved prediction
artifacts. The simulator samples short residual-error blocks with a fixed seed
instead of independent lap-level draws from a global normal distribution.

The current implementation reports draw count, block length, seed, mean,
median, and 10th/90th percentile projected total race time. These are
model-based scenario summaries, not calibrated real-world guarantees.

Future work should refine residual populations by quality tier, compound,
tyre-age bucket, race phase, and wet/dry state when enough support exists.

