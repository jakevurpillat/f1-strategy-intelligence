# Dashboard Readiness Decision

Phase 4B is not dashboard-ready.

Passing conditions achieved:

- time semantics documented;
- historical accounting oracle passes;
- decomposition reconciles to final error;
- teacher-forced and recursive diagnostics exist;
- pit loss, rejoin position, competitor replay, fallback, support, traffic,
  uncertainty, and ranking stability artifacts exist.

Blocking issues:

- recursive drift remains material;
- rejoin-position accuracy is poor;
- candidate support is roughly half of generated candidates;
- uncertainty intervals are not calibrated;
- no fresh chronological simulator holdout exists in the current cached corpus.

The next development step should correct recursive rollout and pit/rejoin
accounting before any Streamlit or recommendation interface.

