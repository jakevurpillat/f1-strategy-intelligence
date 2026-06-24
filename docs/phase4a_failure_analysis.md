# Phase 4A Failure Analysis

Phase 4A executed strategy replay artifacts but failed the dashboard-readiness
gate. The historical accounting oracle added in Phase 4B shows that basic
remaining-time accounting can reproduce observed total race time within
floating-point tolerance, so the largest Phase 4A drift is not caused by clock
origin mismatch.

The main failure modes are:

- recursive rollout drift over long horizons;
- noisy pit-loss/rejoin estimates;
- unsupported candidate generation caused mainly by minimum stint restrictions;
- sparse actual-strategy replay coverage in the original Phase 4A dataset;
- uncertainty intervals too narrow to cover actual replay outcomes.

The simulator remains a diagnostic replay tool, not a dashboard-ready strategy
recommendation engine.

