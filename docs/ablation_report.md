# Feature Ablation Report

Artifact: `data/warehouse/model_artifacts/phase3b_ablation_report.json`

Validation results:

| Feature set | Feature count | Validation absolute MAE | Median session MAE |
| --- | ---: | ---: | ---: |
| A pace history only | 11 | 0.522897 | 0.519234 |
| B pace + lap/tyre state | 16 | 0.522026 | 0.517678 |
| C pace + tyre + environment | 25 | 0.521429 | 0.514054 |
| D pace + tyre + environment + race state | 31 | 0.503499 | 0.496293 |
| E full approved, including identities | 35 | 0.516881 | 0.514015 |

The full identity feature set did not improve validation performance over the
race-state feature set. This is a useful caution: driver, team, and circuit
identity can memorize historical context without improving generalization.

The final selected implementation still records the full approved manifest and
the selected tuned model artifacts, but the report flags that feature set D was
the strongest ablation on validation.
