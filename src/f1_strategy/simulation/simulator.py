from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.phase3c import phase3c_frame
from f1_strategy.simulation.artifacts import (
    config_hash,
    git_commit,
    git_dirty,
    hash_json,
    sha256_path,
    simulator_run_dir,
    write_json,
)
from f1_strategy.simulation.contracts import (
    EnvironmentMode,
    PitLossEstimate,
    RaceDecisionState,
    SimulatedLap,
    StrategyCandidate,
    StrategyResult,
)
from f1_strategy.simulation.data import model_rows, session_laps
from f1_strategy.simulation.pace_loader import PaceComponentLoader
from f1_strategy.simulation.pit_loss import estimate_pit_loss
from f1_strategy.simulation.replay import (
    build_competitor_replay,
    reconstruct_position,
    traffic_delay_seconds,
)
from f1_strategy.simulation.rules import generate_candidates


def build_decision_state(
    config: AppConfig,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
) -> RaceDecisionState:
    laps = session_laps(config, session_key)
    driver_laps = laps[
        (laps["driver_number"] == driver_number) & (laps["lap_number"] <= decision_lap)
    ].copy()
    if driver_laps.empty:
        raise ValueError("No selected-driver history available at the decision lap.")
    current = driver_laps.sort_values("lap_number").iloc[-1]
    future_feature = model_rows(config, session_key, driver_number)
    target = future_feature[future_feature["target_lap_number"] == decision_lap + 1]
    if target.empty:
        raise ValueError("No residual-eligible model row for the decision timestamp.")
    row = target.iloc[0]
    cumulative = float(pd.to_numeric(driver_laps["lap_duration"], errors="coerce").sum())
    warnings: list[str] = []
    if bool(current.get("is_red_flag_affected", False)):
        warnings.append("active_red_flag_or_red_flag_affected_lap")
    if bool(current.get("rainfall", 0) not in (0, False, None)):
        warnings.append("wet_or_rainfall_condition_not_default_supported")
    supported = not warnings
    return RaceDecisionState(
        session_key=session_key,
        meeting_key=int(current["meeting_key"]),
        driver_number=driver_number,
        driver_name=str(current.get("full_name") or driver_number),
        decision_lap=decision_lap,
        position=int(current["current_position"])
        if pd.notna(current["current_position"])
        else None,
        cumulative_elapsed_time=cumulative,
        current_compound=str(current["compound"]),
        current_tyre_age=int(current["tyre_age"]) if pd.notna(current["tyre_age"]) else 0,
        current_stint=int(current["stint_number"]) if pd.notna(current["stint_number"]) else 0,
        previous_valid_lap_time=_optional_float(row.get("previous_valid_lap_time")),
        prior_pace_anchor_seconds=float(row["prior_pace_anchor_seconds"]),
        weather_state={
            key: _scalar(row.get(key))
            for key in (
                "air_temperature",
                "track_temperature",
                "rainfall",
                "humidity",
                "pressure",
                "wind_speed",
                "weather_observation_age_seconds",
            )
        },
        race_control_state={
            "neutralized": bool(row.get("neutralization_status_before_target_lap", False)),
            "previous_lap_neutralized": bool(row.get("previous_lap_neutralization_status", False)),
        },
        gaps_to_nearby_competitors={
            "gap_to_leader": _optional_str(row.get("gap_to_leader_before_target_lap")),
            "interval_to_car_ahead": _optional_str(
                row.get("interval_to_car_ahead_before_target_lap")
            ),
        },
        prediction_quality_fields={
            "number_of_valid_historical_laps_available": _scalar(
                row.get("number_of_valid_historical_laps_available")
            ),
            "feature_completeness_score": _scalar(row.get("feature_completeness_score")),
            "weather_quality_flag": _scalar(row.get("weather_quality_flag")),
        },
        supported=supported,
        warnings=tuple(warnings),
    )


def simulate_strategy(
    config: AppConfig,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
    candidate: StrategyCandidate,
    environment_mode: EnvironmentMode | None = None,
    traffic_scenario: str | None = None,
    loader: PaceComponentLoader | None = None,
    pit_loss: PitLossEstimate | None = None,
) -> StrategyResult:
    mode: EnvironmentMode = environment_mode or config.simulation.environment_mode  # type: ignore[assignment]
    traffic = traffic_scenario or config.simulation.default_traffic_scenario
    loader = loader or PaceComponentLoader(config)
    pit_loss = pit_loss or estimate_pit_loss(
        config,
        session_key=session_key,
        driver_number=driver_number,
        decision_lap=decision_lap,
    )
    decision = build_decision_state(
        config,
        session_key=session_key,
        driver_number=driver_number,
        decision_lap=decision_lap,
    )
    laps = session_laps(config, session_key)
    model = model_rows(config, session_key, driver_number)
    replay = build_competitor_replay(
        laps, selected_driver_number=driver_number, decision_lap=decision_lap
    )
    actual_total = _actual_total_time(laps, driver_number)
    warnings = list(decision.warnings)
    unsupported: list[str] = []
    if not candidate.valid:
        unsupported.append(candidate.unsupported_reason or "invalid_candidate")
    if pit_loss.quality_flag == "unsupported":
        unsupported.append("pit_loss_unsupported")
    if replay.empty:
        unsupported.append("competitor_replay_unavailable")
    if not decision.supported:
        unsupported.append("decision_state_unsupported")
    selected_elapsed = decision.cumulative_elapsed_time
    current_compound = decision.current_compound
    current_tyre_age = decision.current_tyre_age
    current_stint = decision.current_stint
    prior_valid_laps = _prior_valid_laps(laps, driver_number, decision_lap)
    simulated_laps: list[SimulatedLap] = []
    fallback_count = 0
    max_lap = int(laps["lap_number"].max())
    previous_pit_in = bool(
        laps.loc[
            (laps["driver_number"] == driver_number) & (laps["lap_number"] == decision_lap),
            "is_pit_in_lap",
        ]
        .fillna(False)
        .any()
    )
    previous_pit_out = bool(
        laps.loc[
            (laps["driver_number"] == driver_number) & (laps["lap_number"] == decision_lap),
            "is_pit_out_lap",
        ]
        .fillna(False)
        .any()
    )
    last_position_change = 0
    for lap_number in range(decision_lap + 1, max_lap + 1):
        pit_component = 0.0
        if lap_number == candidate.pit_lap:
            pit_component = float(pit_loss.estimate_seconds)
            previous_pit_in = True
        elif lap_number == candidate.pit_lap + 1:
            current_compound = candidate.next_compound
            current_stint += 1
            current_tyre_age = 1
            previous_pit_out = True
            previous_pit_in = False
        else:
            current_tyre_age += 1
            previous_pit_in = False
            previous_pit_out = False
        base_row = _feature_row_for_lap(
            model=model,
            target_lap=lap_number,
            decision_lap=decision_lap,
            environment_mode=mode,
        )
        feature_row = _update_recursive_features(
            base_row,
            loader=loader,
            lap_number=lap_number,
            max_lap=max_lap,
            compound=current_compound,
            tyre_age=current_tyre_age,
            stint_number=current_stint,
            prior_valid_laps=prior_valid_laps,
            previous_pit_in=previous_pit_in,
            previous_pit_out=previous_pit_out,
            previous_position_change=last_position_change,
        )
        prediction = loader.predict_one(feature_row)
        lap_time = max(45.0, prediction.selected_lap_time) + pit_component
        tentative_elapsed = selected_elapsed + lap_time
        snapshot = reconstruct_position(
            replay, lap_number=lap_number, selected_elapsed_time=tentative_elapsed
        )
        traffic_delay = traffic_delay_seconds(traffic, snapshot)
        selected_elapsed = tentative_elapsed + traffic_delay
        snapshot = reconstruct_position(
            replay, lap_number=lap_number, selected_elapsed_time=selected_elapsed
        )
        if prediction.fallback_used != "model":
            fallback_count += 1
        if snapshot.projected_position is not None and simulated_laps:
            previous_position = simulated_laps[-1].projected_position
            if previous_position is not None:
                last_position_change = previous_position - snapshot.projected_position
        prior_valid_laps.append(prediction.selected_lap_time)
        simulated_laps.append(
            SimulatedLap(
                lap_number=lap_number,
                compound=current_compound,
                tyre_age=current_tyre_age,
                stint_number=current_stint,
                predicted_residual=prediction.selected_residual,
                raw_model_lap_time=prediction.raw_lap_time,
                shrunken_lap_time=prediction.shrunken_lap_time,
                selected_lap_time=prediction.selected_lap_time,
                prediction_source=prediction.fallback_used,
                fallback_reason=prediction.fallback_reason,
                pit_loss_component=pit_component,
                traffic_delay_component=traffic_delay,
                cumulative_elapsed_time=selected_elapsed,
                projected_position=snapshot.projected_position,
                quality_tier=prediction.quality_tier,
            )
        )
    fallback_rate = fallback_count / len(simulated_laps) if simulated_laps else 1.0
    if fallback_rate > config.simulation.max_fallback_rate:
        unsupported.append("fallback_rate_exceeds_threshold")
    projected_finish = simulated_laps[-1].projected_position if simulated_laps else None
    actual_finish = _actual_finish_position(laps, driver_number)
    delta_to_actual = selected_elapsed - actual_total if actual_total is not None else None
    return StrategyResult(
        candidate_id=candidate.candidate_id,
        supported=not unsupported,
        quality_tier=_result_quality(fallback_rate, unsupported),
        expected_projected_finish=projected_finish,
        projected_total_race_time=selected_elapsed if simulated_laps else None,
        projected_time_delta_to_actual=delta_to_actual,
        projected_position_gain_loss=(actual_finish - projected_finish)
        if actual_finish is not None and projected_finish is not None
        else None,
        fallback_rate=fallback_rate,
        unsupported_condition_flags=tuple(unsupported),
        warnings=tuple(warnings),
        assumption_summary={
            **candidate.assumptions,
            "competitor_behavior": "observed competitor replay",
            "environment_mode": mode,
            "traffic_scenario": traffic,
            "pit_loss_estimate_seconds": pit_loss.estimate_seconds,
        },
        pit_loss_source=pit_loss.source_level,
        traffic_assumption=traffic,
        historical_environment_usage_flag=mode == "historical_replay",
        competitor_replay_usage_flag=True,
        model_version=loader.model_version,
        simulation_config_hash=config_hash(config),
        laps=tuple(simulated_laps),
        uncertainty=_uncertainty_summary(config, selected_elapsed, loader),
    )


def run_strategy_simulation(
    config: AppConfig,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
) -> Path:
    loader = PaceComponentLoader(config)
    clean_validation = loader.validate_clean_process()
    decision = build_decision_state(
        config,
        session_key=session_key,
        driver_number=driver_number,
        decision_lap=decision_lap,
    )
    laps = session_laps(config, session_key)
    candidates = generate_candidates(
        config,
        laps,
        session_key=session_key,
        driver_number=driver_number,
        decision_lap=decision_lap,
        current_compound=decision.current_compound,
    )
    pit = estimate_pit_loss(
        config,
        session_key=session_key,
        driver_number=driver_number,
        decision_lap=decision_lap,
    )
    results = [
        simulate_strategy(
            config,
            session_key=session_key,
            driver_number=driver_number,
            decision_lap=decision_lap,
            candidate=candidate,
            loader=loader,
            pit_loss=pit,
        )
        for candidate in candidates
    ]
    run_dir = simulator_run_dir(config, "strategy")
    manifest = _run_manifest(config, loader)
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "model_validation.json", clean_validation)
    write_json(run_dir / "decision_state.json", asdict(decision))
    write_json(run_dir / "pit_loss_estimate.json", asdict(pit))
    write_json(
        run_dir / "strategy_candidates.json", [asdict(candidate) for candidate in candidates]
    )
    write_json(run_dir / "strategy_results.json", [asdict(result) for result in results])
    _write_lap_outputs(run_dir, results)
    write_json(run_dir / "summary.json", summarize_results(results))
    return run_dir


def build_simulation_dataset(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=True)
    sessions = (
        frame.groupby("session_key")
        .agg(
            meeting_key=("meeting_key", "first"),
            season=("season", "first"),
            circuit_key=("circuit_key", "first"),
            circuit_short_name=("circuit_short_name", "first"),
            first_timestamp=("feature_cutoff_timestamp", "min"),
            row_count=("session_key", "size"),
            drivers=("session_driver_number", "nunique"),
        )
        .reset_index()
        .sort_values("first_timestamp")
    )
    test_count = config.simulation.simulator_test_session_count
    if len(sessions) < test_count + 4:
        raise ValueError(
            "Not enough sessions to create simulator development/validation/test split."
        )
    sessions["simulator_split"] = "simulator_development"
    sessions.loc[sessions.index[-(test_count + 2) : -test_count], "simulator_split"] = (
        "simulator_validation"
    )
    sessions.loc[sessions.index[-test_count:], "simulator_split"] = "untouched_simulator_test"
    rows: list[dict[str, Any]] = []
    for _, session in sessions.iterrows():
        candidates = frame[
            (frame["session_key"] == session["session_key"])
            & (frame["residual_training_eligible"])
            & (~frame["neutralization_status_before_target_lap"].fillna(False))
            & (frame["rainfall"].fillna(0) == 0)
            & (frame["laps_remaining_before_target_lap"] >= 8)
            & (frame["number_of_valid_historical_laps_available"] >= 3)
        ]
        sampled = candidates.sort_values(["session_driver_number", "target_lap_number"]).head(
            config.simulation.decision_points_per_session
        )
        for _, row in sampled.iterrows():
            rows.append(
                {
                    "session_key": int(row["session_key"]),
                    "meeting_key": int(row["meeting_key"]),
                    "driver_number": int(row["session_driver_number"]),
                    "decision_lap": int(row["target_lap_number"]) - 1,
                    "target_lap_number": int(row["target_lap_number"]),
                    "simulator_split": str(session["simulator_split"]),
                    "season": int(session["season"]),
                    "circuit_key": int(session["circuit_key"]),
                    "circuit_short_name": str(session["circuit_short_name"]),
                    "support_reason": "residual_eligible_dry_green_with_remaining_laps",
                }
            )
    output = config.simulation.output_dir / "simulation_dataset_manifest.json"
    manifest = {
        "created_at_git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "sessions": sessions.to_dict(orient="records"),
        "decision_points": rows,
        "manifest_checksum": hash_json(rows),
        "untouched_test_note": (
            "Simulator parameters are not selected using untouched_simulator_test."
        ),
    }
    return write_json(output, manifest)


def validate_simulation_dataset(config: AppConfig) -> Path:
    manifest_path = config.simulation.output_dir / "simulation_dataset_manifest.json"
    if not manifest_path.exists():
        build_simulation_dataset(config)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    decisions = pd.DataFrame(manifest["decision_points"])
    failures: list[str] = []
    if decisions.empty:
        failures.append("no_decision_points")
    if "untouched_simulator_test" not in set(decisions.get("simulator_split", [])):
        failures.append("no_untouched_simulator_test_decisions")
    duplicate_count = int(
        decisions.duplicated(["session_key", "driver_number", "decision_lap"]).sum()
    )
    if duplicate_count:
        failures.append(f"duplicate_decision_points={duplicate_count}")
    output = config.simulation.output_dir / "simulation_dataset_validation.json"
    return write_json(output, {"passed": not failures, "failures": failures})


def evaluate_pit_loss(config: AppConfig) -> Path:
    manifest_path = config.simulation.output_dir / "simulation_dataset_manifest.json"
    if not manifest_path.exists():
        build_simulation_dataset(config)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for decision in manifest["decision_points"][:50]:
        estimate = estimate_pit_loss(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
        )
        rows.append({**decision, **asdict(estimate)})
    output = config.simulation.output_dir / "pit_loss_evaluation.json"
    return write_json(output, {"rows": rows})


def backtest_simulator(config: AppConfig) -> Path:
    manifest_path = config.simulation.output_dir / "simulation_dataset_manifest.json"
    if not manifest_path.exists():
        build_simulation_dataset(config)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loader = PaceComponentLoader(config)
    rows = []
    backtest_decisions = [
        decision
        for decision in manifest["decision_points"]
        if decision["simulator_split"] != "untouched_simulator_test"
    ][: config.simulation.max_backtest_decision_points]
    for decision in backtest_decisions:
        laps = session_laps(config, int(decision["session_key"]))
        state = build_decision_state(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
        )
        candidates = generate_candidates(
            config,
            laps,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
            current_compound=state.current_compound,
        )
        actual = next(
            (candidate for candidate in candidates if candidate.strategy_source == "actual"), None
        )
        if actual is None:
            continue
        result = simulate_strategy(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
            candidate=actual,
            loader=loader,
        )
        rows.append(_result_metric_row(result, decision))
    return _write_backtest_report(config, rows, "simulator_development_backtest")


def evaluate_untouched_simulator_test(config: AppConfig) -> Path:
    manifest_path = config.simulation.output_dir / "simulation_dataset_manifest.json"
    if not manifest_path.exists():
        build_simulation_dataset(config)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loader = PaceComponentLoader(config)
    rows = []
    test_decisions = [
        decision
        for decision in manifest["decision_points"]
        if decision["simulator_split"] == "untouched_simulator_test"
    ][: config.simulation.max_test_decision_points]
    for decision in test_decisions:
        laps = session_laps(config, int(decision["session_key"]))
        state = build_decision_state(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
        )
        candidates = generate_candidates(
            config,
            laps,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
            current_compound=state.current_compound,
        )
        actual = next(
            (candidate for candidate in candidates if candidate.strategy_source == "actual"), None
        )
        if actual is None:
            continue
        result = simulate_strategy(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
            candidate=actual,
            loader=loader,
        )
        rows.append(_result_metric_row(result, decision))
    return _write_backtest_report(config, rows, "untouched_simulator_test_evaluation")


def validate_simulator_artifacts(config: AppConfig) -> Path:
    loader = PaceComponentLoader(config)
    clean = loader.validate_clean_process()
    pointer = config.simulation.output_dir / "latest_run.txt"
    artifact_check: dict[str, Any] = {"latest_run_present": pointer.exists()}
    if pointer.exists():
        run_dir = Path(pointer.read_text(encoding="utf-8"))
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        artifact_check["summary_checksum"] = hash_json(summary)
        artifact_check["required_files_present"] = {
            name: (run_dir / name).exists()
            for name in (
                "run_manifest.json",
                "decision_state.json",
                "strategy_candidates.json",
                "strategy_results.json",
                "lap_outputs.parquet",
                "summary.json",
            )
        }
    output = config.simulation.output_dir / "simulator_artifact_validation.json"
    return write_json(
        output,
        {
            "passed": clean["passed"]
            and all(artifact_check.get("required_files_present", {}).values()),
            "phase3c_model_loading": clean,
            "artifact_check": artifact_check,
        },
    )


def summarize_results(results: list[StrategyResult]) -> dict[str, Any]:
    supported_results = [
        result
        for result in results
        if result.supported and result.projected_total_race_time is not None
    ]
    sortable = supported_results or [
        result for result in results if result.projected_total_race_time is not None
    ]
    ranked = sorted(
        sortable,
        key=lambda result: (
            result.projected_total_race_time
            if result.projected_total_race_time is not None
            else float("inf")
        ),
    )
    all_results = sorted(
        [result for result in results if result.projected_total_race_time is not None],
        key=lambda result: (
            not result.supported,
            result.projected_total_race_time
            if result.projected_total_race_time is not None
            else float("inf"),
        ),
    )
    return {
        "candidate_count": len(results),
        "supported_count": sum(result.supported for result in results),
        "best_candidate_id": ranked[0].candidate_id if ranked else None,
        "results": [
            {
                "candidate_id": result.candidate_id,
                "supported": result.supported,
                "quality_tier": result.quality_tier,
                "projected_total_race_time": result.projected_total_race_time,
                "projected_time_delta_to_actual": result.projected_time_delta_to_actual,
                "expected_projected_finish": result.expected_projected_finish,
                "fallback_rate": result.fallback_rate,
                "unsupported_condition_flags": list(result.unsupported_condition_flags),
                "pit_loss_source": result.pit_loss_source,
                "traffic_assumption": result.traffic_assumption,
            }
            for result in all_results
        ],
    }


def _feature_row_for_lap(
    *,
    model: pd.DataFrame,
    target_lap: int,
    decision_lap: int,
    environment_mode: EnvironmentMode,
) -> pd.Series:
    source_lap = target_lap if environment_mode == "historical_replay" else decision_lap + 1
    row = model[model["target_lap_number"] == source_lap]
    if row.empty:
        row = model[model["target_lap_number"] == decision_lap + 1]
    return row.iloc[0].copy()


def _update_recursive_features(
    row: pd.Series,
    *,
    loader: PaceComponentLoader,
    lap_number: int,
    max_lap: int,
    compound: str,
    tyre_age: int,
    stint_number: int,
    prior_valid_laps: list[float],
    previous_pit_in: bool,
    previous_pit_out: bool,
    previous_position_change: int,
) -> dict[str, Any]:
    updated = cast(dict[str, Any], row.to_dict())
    previous = prior_valid_laps[-1] if prior_valid_laps else row.get("previous_valid_lap_time")
    anchor_window = prior_valid_laps[-3:] if prior_valid_laps else []
    anchor = (
        float(np.median(anchor_window))
        if anchor_window
        else float(row["prior_pace_anchor_seconds"])
    )
    updated.update(
        {
            "target_lap_number": lap_number,
            "laps_remaining_before_target_lap": max_lap - lap_number,
            "compound": compound,
            "tyre_age_at_target_lap": tyre_age,
            "stint_number": stint_number,
            "prior_pace_anchor_seconds": anchor,
            "previous_valid_lap_time": previous,
            "rolling_3_prior_valid_lap_median": float(np.median(prior_valid_laps[-3:]))
            if prior_valid_laps
            else previous,
            "rolling_5_prior_valid_lap_median": float(np.median(prior_valid_laps[-5:]))
            if prior_valid_laps
            else previous,
            "rolling_prior_lap_stddev": float(np.std(prior_valid_laps[-5:]))
            if len(prior_valid_laps) >= 2
            else 0.0,
            "recent_prior_lap_pace_trend": float(prior_valid_laps[-1] - prior_valid_laps[-3])
            if len(prior_valid_laps) >= 3
            else 0.0,
            "prior_best_valid_lap": min(prior_valid_laps) if prior_valid_laps else previous,
            "laps_since_previous_valid_lap": 1 if prior_valid_laps else 99,
            "number_of_valid_historical_laps_available": len(prior_valid_laps),
            "anchor_lap_count": min(3, len(prior_valid_laps)),
            "historical_lap_count": len(prior_valid_laps),
            "previous_lap_was_pit_in": previous_pit_in,
            "previous_lap_was_pit_out": previous_pit_out,
            "previous_position_change": previous_position_change,
        }
    )
    range_flags = 0
    for feature, bounds in loader.training_ranges.items():
        value = updated.get(feature)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric < bounds["min"] or numeric > bounds["max"]:
            range_flags += 1
    updated["feature_range_violation_count"] = range_flags
    return updated


def _prior_valid_laps(laps: pd.DataFrame, driver_number: int, decision_lap: int) -> list[float]:
    prior = laps[
        (laps["driver_number"] == driver_number)
        & (laps["lap_number"] <= decision_lap)
        & (laps["is_clean_lap"].fillna(False))
    ]
    values = pd.to_numeric(prior["lap_duration"], errors="coerce").dropna().astype(float)
    return [float(value) for value in values.tolist()]


def _actual_total_time(laps: pd.DataFrame, driver_number: int) -> float | None:
    selected = laps[laps["driver_number"] == driver_number]
    values = pd.to_numeric(selected["lap_duration"], errors="coerce").dropna()
    return float(values.sum()) if not values.empty else None


def _actual_finish_position(laps: pd.DataFrame, driver_number: int) -> int | None:
    selected = laps[laps["driver_number"] == driver_number]
    values = pd.to_numeric(selected["final_classified_position"], errors="coerce").dropna()
    return int(values.iloc[-1]) if not values.empty else None


def _optional_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _optional_str(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return str(value)


def _scalar(value: Any) -> float | int | bool | str | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return cast(float | int | bool | str | None, value.item())
    return cast(float | int | bool | str | None, value)


def _result_quality(fallback_rate: float, unsupported: list[str]) -> str:
    if unsupported:
        return "unsupported"
    if fallback_rate > 0.2:
        return "low"
    if fallback_rate > 0.1:
        return "medium"
    return "standard"


def _uncertainty_summary(
    config: AppConfig, projected_total: float, loader: PaceComponentLoader
) -> dict[str, float | int | str | None]:
    errors = loader.residual_error_population()
    if len(errors) < config.simulation.uncertainty_block_length:
        return {"draw_count": 0, "reason": "insufficient_residual_population"}
    rng = np.random.default_rng(config.simulation.random_seed)
    draws = []
    block = config.simulation.uncertainty_block_length
    for _ in range(config.simulation.uncertainty_draws):
        start = int(rng.integers(0, max(1, len(errors) - block + 1)))
        draws.append(float(projected_total + errors[start : start + block].sum()))
    return {
        "draw_count": len(draws),
        "block_length": block,
        "seed": config.simulation.random_seed,
        "mean_projected_total": float(np.mean(draws)),
        "median_projected_total": float(np.median(draws)),
        "q10_projected_total": float(np.quantile(draws, 0.1)),
        "q90_projected_total": float(np.quantile(draws, 0.9)),
    }


def _run_manifest(config: AppConfig, loader: PaceComponentLoader) -> dict[str, Any]:
    lock_path = Path("uv.lock")
    return {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "config_hash": config_hash(config),
        "uv_lock_checksum": sha256_path(lock_path) if lock_path.exists() else None,
        "model_artifact_reference": str(loader.model_path),
        "model_checksum": loader.model_checksum,
        "model_version": loader.model_version,
        "model_git_commit": loader.git_commit,
        "phase4a_scope": "guarded historical replay simulator",
    }


def _write_lap_outputs(run_dir: Path, results: list[StrategyResult]) -> None:
    rows: list[dict[str, Any]] = []
    for result in results:
        for lap in result.laps:
            rows.append({"candidate_id": result.candidate_id, **asdict(lap)})
    if rows:
        pd.DataFrame(rows).to_parquet(run_dir / "lap_outputs.parquet", index=False)


def _result_metric_row(result: StrategyResult, decision: dict[str, Any]) -> dict[str, Any]:
    return {
        **decision,
        "candidate_id": result.candidate_id,
        "supported": result.supported,
        "projected_total_race_time": result.projected_total_race_time,
        "projected_time_delta_to_actual": result.projected_time_delta_to_actual,
        "absolute_remaining_time_error": abs(result.projected_time_delta_to_actual)
        if result.projected_time_delta_to_actual is not None
        else None,
        "expected_projected_finish": result.expected_projected_finish,
        "fallback_rate": result.fallback_rate,
        "quality_tier": result.quality_tier,
        "unsupported_condition_flags": list(result.unsupported_condition_flags),
    }


def _write_backtest_report(config: AppConfig, rows: list[dict[str, Any]], label: str) -> Path:
    frame = pd.DataFrame(rows)
    metrics = {
        "decision_count": len(frame),
        "supported_count": int(frame["supported"].sum()) if "supported" in frame else 0,
        "remaining_race_time_mae": float(frame["absolute_remaining_time_error"].dropna().mean())
        if "absolute_remaining_time_error" in frame
        and frame["absolute_remaining_time_error"].notna().any()
        else None,
        "fallback_rate_mean": float(frame["fallback_rate"].dropna().mean())
        if "fallback_rate" in frame and frame["fallback_rate"].notna().any()
        else None,
    }
    output = config.simulation.output_dir / f"{label}.json"
    return write_json(output, {"metrics": metrics, "rows": rows})
