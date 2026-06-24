# Replay Baseline Report

Phase 4B introduces a historical accounting oracle as the first simulator-level
baseline. The oracle uses observed selected-driver future laps and must
reproduce actual remaining race time within numerical tolerance.

The current accounting oracle passes over the expanded Phase 4B decision set,
with max absolute error near floating-point tolerance. This means future replay
improvements should focus on model rollout, pit-loss/rejoin behavior, traffic,
and uncertainty rather than basic clock-origin fixes.

