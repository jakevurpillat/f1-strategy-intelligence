# Final Model Evaluation Report

Artifact:
`data/warehouse/model_artifacts/phase3b/20260624T011937Z_final/final_test_evaluation_report.json`

Untouched test split results:

| Model | Absolute MAE | Absolute RMSE | Absolute bias |
| --- | ---: | ---: | ---: |
| Previous valid lap | 0.508691 | 1.177362 | 0.206096 |
| Hierarchical residual median | 0.554177 | 1.087296 | 0.100503 |
| Hist gradient boosting | 0.489197 | 0.819943 | -0.240148 |
| Zero-residual anchor | 0.629907 | 1.353890 | 0.324591 |
| Ridge residual | 0.718665 | 1.017934 | 0.147330 |
| Selected LightGBM | 0.904156 | 1.186028 | -0.685733 |

Paired session comparison for selected LightGBM:

- Versus zero-residual anchor: 2 wins, 0 ties, 1 loss; median session
  improvement `0.180083` seconds; worst degradation `-0.923639` seconds.
- Versus previous-valid-lap baseline: 2 wins, 0 ties, 1 loss; median session
  improvement `0.083956` seconds; worst degradation `-1.012763` seconds.

Success gate:

- Row-weighted reconstructed absolute MAE lower than anchor: no.
- Equally weighted mean session MAE lower than anchor: yes.
- Median paired session improvement positive: yes.
- Beats anchor on more sessions than losses: yes.
- Prediction distribution plausible: yes.

Conclusion: the boosted model does not pass Phase 3B's full success gate because
its row-weighted reconstructed absolute MAE is worse than the zero-residual
anchor. It is not strong enough yet to support Phase 4 strategy simulation.
