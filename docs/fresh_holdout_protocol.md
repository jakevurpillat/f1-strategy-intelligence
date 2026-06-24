# Fresh Holdout Protocol

Phase 3C expands the modeling corpus to 36 configured chronological race
sessions. One session, Miami 2024 (`session_key=9507`), produced a validation
failure and is excluded from the usable warehouse.

Split labels:

- `development_train`
- `development_validation`
- `historical_observed_test`
- `fresh_final_holdout`

The historical Phase 3B test sessions remain labeled as observed. They are used
for diagnostics only and are not treated as untouched model-selection data.

The fresh holdout uses later 2024 races after the Phase 3B corpus. Fresh holdout
labels were not inspected until the conservative model family, feature set,
preprocessing, shrinkage factor, clipping rule, fallback policy, thresholds, and
random seed were locked.

Manifest:
`data/warehouse/model_artifacts/phase3c/holdout_manifest.json`
