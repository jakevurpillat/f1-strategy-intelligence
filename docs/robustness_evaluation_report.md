# Robustness Evaluation Report

The selected candidate passed the development robustness gate:

- lower mean session MAE than the zero-residual anchor
- positive median paired improvement versus the anchor
- 6 wins and 0 losses versus the anchor
- no catastrophic session degradation under the documented `-0.75` second
  threshold
- stable residual bias

It was not clearly better than the previous-lap baseline on development folds:
it won 2 sessions and lost 4 versus previous lap. This is recorded as a
limitation rather than tuned away with the historical observed test set.

The fresh holdout was evaluated only after this candidate was locked.
