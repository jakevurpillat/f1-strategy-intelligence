# Conservative Model Design

Phase 3C uses `HistGradientBoostingRegressor` as the provisional nonlinear
candidate because it outperformed the selected LightGBM and previous-lap
baseline on the now-observed Phase 3B test set.

Feature set:

- pace history
- lap and tyre state
- environment
- race state

Driver, team, circuit, and season identity features are excluded. Phase 3B
ablation showed the full identity feature set generalized worse than feature set
D on validation.

The selected development candidate:

- loss: `absolute_error`
- max iterations: `160`
- learning rate: `0.03`
- max leaf nodes: `7`
- min samples per leaf: `100`
- L2 regularization: `0.2`
- early stopping: enabled
- shrinkage factor: `0.75`
- clipping: none
- fallback policy: enabled
- random seed: `202503`

The model predicts residual pace only. Absolute lap time is reconstructed as the
prior pace anchor plus the predicted residual.
