# Case Study: F1 Strategy Intelligence Platform

## Problem

Formula 1 strategy analysis is an attractive portfolio domain because it forces
engineering tradeoffs that mirror real analytical science work: messy external
data, temporal joins, mixed grains, leakage risk, model selection pressure, and
the temptation to overclaim from incomplete evidence. The goal of this project
was to build a local Python platform that could ingest historical race data,
model lap pace responsibly, and test whether a semi-counterfactual replay
simulator was credible enough to support strategy exploration.

The final answer is deliberately conservative. The data platform, analytical
marts, leakage-safe modeling workflow, reproducibility controls, and frozen
pace-component integration are working. The simulator experiment passed
accounting and model-parity checks, but its pit-loss, counterfactual rejoin, and
uncertainty components failed the release gate. The project therefore does not
ship strategy recommendations.

## Why F1 Strategy Data Is Difficult

F1 race data looks tidy from a distance: drivers complete laps, tyres age, pit
stops happen, and positions change. In practice, every important entity has its
own grain. Weather is timestamped, intervals are timestamped, position is
timestamped, laps are driver-lap records, stints are driver-stint records, and
pit stops are sparse events that can affect more than one lap. Race-control
events and neutralization periods add another temporal layer. Drivers retire,
cars get lapped, sessions can be shortened, and pit-lane timing is not the same
thing as total race-time loss.

Those details matter because the core modeling task is temporal. A lap-time
prediction may only use information available before that lap begins. A feature
that appears harmless in a static table can be target leakage if it is computed
with future laps, later weather observations, final classification, or the
driver's actual future pit stop.

## Source And Data Limitations

The project uses OpenF1, an unofficial community-maintained Formula 1 data API,
for educational and non-commercial analysis. OpenF1 provides useful historical
data, but it is not a contractual data feed. Fields can be missing, event timing
can be noisy, and some concepts required for causal strategy analysis are only
partially observable. The pipeline therefore preserves raw responses unchanged,
records request metadata, and keeps processed and warehouse transformations
reviewable.

The release repo intentionally ignores generated raw data, processed Parquet,
DuckDB files, model artifacts, caches, and virtual environments. That keeps the
repository evaluable while still allowing local reproduction from configuration
and fixtures.

## ETL And Warehouse Design

The platform uses a `src/` Python layout with Pydantic configuration, an OpenF1
client, deterministic raw caching, Parquet processing, validation, and a local
DuckDB warehouse. Raw API responses are stored under deterministic paths keyed
by year, meeting, session, endpoint, and request fingerprint. Metadata includes
request parameters, checksums, timestamps, record counts, and source details.

Processed datasets preserve source identifiers such as `meeting_key`,
`session_key`, `driver_number`, `lap_number`, and `stint_number`. The warehouse
uses explicit SQL definitions instead of blindly materializing unreviewed data
frames. Core dimensions and facts feed analytical marts such as
`mart_race_state_by_lap`, `mart_driver_stints`, `mart_pit_stop_analysis`, and
`mart_lap_pace_model_dataset`.

Release metrics from the current cached corpus show 35 race sessions, 39,074
fact-lap rows, 39,074 modeling-dataset rows, and 20,202 residual-eligible
targets. Mart grain tests and model leakage checks pass.

## Temporal-Grain Challenges

The most important engineering challenge was aligning data with different
temporal grains. A driver lap has a clear lap number, but weather and race
control are timestamped. Position and interval feeds are timestamped as well.
Pit stops are sparse event records, while tyre state is stint-based. The
modeling dataset resolves this by defining a feature cutoff immediately before
the target lap and deriving features only from prior or current-at-cutoff data.

This required explicit handling of rolling pace windows, previous valid laps,
tyre age, stint number, position, intervals, weather observation age,
neutralization flags, and pit history. The project avoids high-frequency car
data and location data in this portfolio release to keep the scope explainable.

## Leakage Prevention

Leakage prevention became a central design principle. The model target is not
raw lap time alone; it is a residual against a prior pace anchor:

```text
target_pace_residual_seconds
```

The absolute prediction is reconstructed as:

```text
prior_pace_anchor_seconds + predicted_pace_residual_seconds
```

This target design makes the strongest simple baseline explicit: predict zero
residual and trust the prior pace anchor. It also allows comparison against the
previous-valid-lap baseline. Preprocessing, encoders, baseline lookup tables,
and model selection are fit on training sessions only. Complete sessions are
split chronologically so laps from one race do not leak across folds.

## Model Target Redesign

Earlier modeling experiments showed that identity-heavy features can look
appealing but do not necessarily generalize. The selected Phase 3C pace
component uses a conservative histogram gradient boosting model with Feature Set
D: pace history, lap and tyre state, environment, and race state. It excludes
driver, team, and circuit identity from the selected feature set because the
reduced set generalized more consistently.

The release component uses residual shrinkage toward zero and deterministic
fallback behavior. It is designed to avoid catastrophic corrections rather than
to maximize leaderboard complexity.

## Baseline Findings

The previous-valid-lap baseline remains very strong. On the Phase 3C fresh
holdout, previous valid lap achieved reconstructed absolute MAE of `0.680196`
seconds. The selected conservative HGB pace component achieved `0.721094`
seconds. It beat the zero-residual anchor on 8 of 8 sessions, but it won 4 and
lost 4 sessions against previous valid lap. That result is useful but not a
license to claim a superior race strategy model.

This is a good analytical outcome for a portfolio project: the platform shows
that simple baselines were respected, model comparison was session-aware, and
the project did not promote a more complex model just because it existed.

## Boosted-Model Rejection

Phase 3B tested LightGBM as the primary boosted model, but the selected LightGBM
configuration suffered a severe session failure. Rather than tuning against an
already observed test set, Phase 3C created a fresh chronological holdout and
evaluated a more conservative HGB approach with shrinkage and fallback policy.
LightGBM remains documented as an experiment, not as the selected pace
component.

The lesson is practical: model families should earn their place through robust
held-out behavior across complete sessions, not aggregate row-weighted metrics
alone.

## Simulator Architecture

The simulator experiment takes a historical race, a selected driver, a decision
lap, and candidate pit timing or tyre compound. It simulates only the selected
driver's future laps while competitors remain observed historical trajectories.
The frozen Phase 3C pace component supplies lap-level pace predictions. Pit
loss, traffic sensitivity, rejoin position, and uncertainty are separate
components.

The simulator is semi-counterfactual. It is useful for diagnosing what would be
needed to evaluate strategy alternatives, but it does not solve causal strategy
analysis. Competitor pit decisions are not changed. Overtaking resistance is
simplified. Future historical weather can only be used in retrospective replay
mode.

## Component-Validation Findings

Phase 4C added component checks before any release presentation. Frozen-model
feature parity passed on 24 audited rows with maximum prediction delta `0.0`.
Teacher-forced parity also passed. The accounting oracle reconstructed observed
race time with maximum absolute error around `1.82e-12` seconds.

The weak components were outside the pace loader. Pit-loss median absolute
error was small at `0.6000` seconds, but mean absolute error was `114.7834`
seconds because abnormal timing observations dominated the tail. The
counterfactual rejoin estimator had MAE `9.0722` positions. Uncertainty coverage
was `0.0` in the release calibration audit. No fresh simulator holdout was
available in the cached corpus.

## Decision Not To Ship Strategy Recommendations

The release gate failed. This is the most important product decision in the
project. A dashboard that ranks strategies would be easy to build, but it would
make the system look more certain than the evidence supports. The simulator is
therefore documented as an offline diagnostic experiment, not a recommendation
engine.

That decision is a feature, not a failure. It shows that the project values
reproducibility, baseline discipline, temporal correctness, and honest
communication over spectacle.

## Engineering Lessons

The project reinforced several engineering lessons:

- Good analytical systems start with grain, keys, and provenance.
- Raw immutability makes downstream debugging possible.
- Leakage prevention must be designed into feature construction, not audited as
  an afterthought.
- Simple baselines are hard to beat and should be treated as serious models.
- A simulator is only as credible as its weakest component.
- Release gates are useful only when they can stop a tempting feature.

## Potential Next Research Steps

The next useful work is component-focused, not another model family. Pit-loss
targets should separate pit-entry timing, stationary duration, pit-exit timing,
and race-time loss. Rejoin position needs better clock alignment and lapped-car
handling. Uncertainty should be component-specific, with separate treatment for
pace, pit loss, traffic, and rejoin error. A larger cached corpus is needed
before declaring a new fresh simulator holdout.

Only after those components pass validation should the project consider a
dashboard for exploratory visualization.

