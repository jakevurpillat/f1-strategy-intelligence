# Phase 3C Fresh Holdout Report

Artifact:
`data/warehouse/model_artifacts/phase3c/20260624T054123Z_fresh_holdout/fresh_holdout_evaluation_report.json`

This is the one-time fresh holdout result.

| Model | Absolute MAE | Absolute RMSE | Absolute bias |
| --- | ---: | ---: | ---: |
| Zero-residual anchor | 0.834918 | 1.924998 | 0.209899 |
| Previous valid lap | 0.680196 | 1.674812 | 0.159567 |
| Hierarchical residual median | 0.813072 | 1.765142 | 0.023834 |
| Phase 3B HistGradientBoosting context | 0.773650 | 1.693251 | -0.127664 |
| Phase 3B LightGBM context | 0.809427 | 1.651969 | -0.131729 |
| Phase 3C conservative HGB + fallback | 0.721094 | 1.710619 | 0.056376 |

Versus anchor:

- sessions won: `8`
- sessions lost: `0`
- median paired improvement: `0.107742`
- worst session degradation: `0.065500`
- paired improvement CI: `[0.090767, 0.169202]`

Versus previous lap:

- sessions won: `4`
- sessions lost: `4`
- median paired improvement: `0.007978`
- worst session degradation: `-0.469531`
- paired improvement CI: `[-0.177287, 0.018235]`

Fallback counts:

- model: `7296`
- previous valid lap: `124`
- zero-residual anchor: `158`

The pace model is suitable as an initial Phase 4 pace component, not as a
complete race strategy model.
