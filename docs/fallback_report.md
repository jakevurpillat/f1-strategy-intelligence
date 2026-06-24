# Fallback Report

Phase 4B clarifies the Phase 4A fallback mean of `0.0`: normal actual-strategy
replays in the audited sample used model-selected predictions on every lap.

Controlled fallback cases confirm deterministic activation for:

- insufficient prior history;
- stale weather observations;
- unsupported compound;
- model disagreement with previous valid lap.

Fallback behavior is deterministic and leakage-safe, but real replay samples do
not currently exercise it frequently.

