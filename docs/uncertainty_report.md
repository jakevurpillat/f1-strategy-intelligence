# Uncertainty Report

Conditional uncertainty models were not created in Phase 3B.

The requirement made quantile uncertainty models conditional on the
point-prediction model passing the final untouched-test success gate. The
selected LightGBM model did not pass because its row-weighted reconstructed
absolute MAE was worse than the zero-residual prior anchor, despite winning 2 of
3 test sessions. Adding quantile models on top of a failed point model would
give a false sense of readiness for simulation.
