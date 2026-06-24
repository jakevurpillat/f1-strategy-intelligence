# Rejoin-Position Evaluation

Phase 4B evaluates predicted rejoin position against
`mart_pit_stop_analysis.rejoin_position`. The current boundary is the
pit-entry-lap cumulative-time comparison after applying observed total pit-loss
proxy.

The current accuracy is not dashboard-ready: exact-position accuracy is low and
mean absolute position error is large. This reflects simplified cumulative-time
position reconstruction, lapped traffic, concurrent stops, and noisy pit-loss
definitions.

