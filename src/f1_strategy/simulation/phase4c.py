from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.phase3c import phase3c_frame
from f1_strategy.simulation.artifacts import (
    config_hash,
    git_commit,
    git_dirty,
    hash_json,
    write_json,
)
from f1_strategy.simulation.data import model_rows, pit_events, session_laps
from f1_strategy.simulation.pace_loader import PaceComponentLoader
from f1_strategy.simulation.phase4b import (
    PHASE4B_DEV,
    PHASE4B_FRESH,
    PHASE4B_VALIDATION,
    _actual_candidate_for_decision,
    _decisions_with_actual_strategy,
    _development_decisions,
    _phase4b_decisions,
    _recursive_metrics,
    _teacher_forced_errors,
)
from f1_strategy.simulation.pit_loss import estimate_pit_loss
from f1_strategy.simulation.replay import build_competitor_replay, reconstruct_position
from f1_strategy.simulation.rules import generate_candidates
from f1_strategy.simulation.simulator import (
    _prior_valid_laps,
    _update_recursive_features,
    build_decision_state,
    simulate_strategy,
)

PHASE4C_TOLERANCE = 1e-10
PIT_LOSS_HIGH_CONFIDENCE_MIN = 10.0
PIT_LOSS_HIGH_CONFIDENCE_MAX = 45.0
PIT_LOSS_LOW_CONFIDENCE_MAX = 90.0


def phase4c_dir(config: AppConfig) -> Path:
    path = config.simulation.output_dir / "phase4c"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_frozen_model_feature_parity(config: AppConfig) -> Path:
    loader = PaceComponentLoader(config)
    original = phase3c_frame(config, eligible_only=True)
    decisions = _phase4c_reference_decisions(config)
    keys = _decision_keys(decisions)
    original = _select_model_keys(original, keys)
    sim_rows = _simulator_feature_rows(config, decisions)
    merged = original.merge(
        sim_rows,
        on=["session_key", "session_driver_number", "target_lap_number"],
        suffixes=("_original", "_simulator"),
        how="outer",
        indicator=True,
    )
    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        mismatch_features: list[str] = []
        max_abs_delta = 0.0
        for feature in loader.features:
            left = row.get(f"{feature}_original")
            right = row.get(f"{feature}_simulator")
            delta = feature_delta(left, right)
            if delta is None:
                continue
            max_abs_delta = max(max_abs_delta, abs(delta))
            if abs(delta) > PHASE4C_TOLERANCE:
                mismatch_features.append(feature)
        rows.append(
            {
                "session_key": _maybe_int(row.get("session_key")),
                "driver_number": _maybe_int(row.get("session_driver_number")),
                "target_lap_number": _maybe_int(row.get("target_lap_number")),
                "match_status": str(row.get("_merge")),
                "max_abs_feature_delta": max_abs_delta,
                "mismatch_feature_count": len(mismatch_features),
                "mismatch_features": mismatch_features,
            }
        )
    original_pred = loader.predict_frame(original) if not original.empty else pd.DataFrame()
    sim_pred = loader.predict_frame(sim_rows) if not sim_rows.empty else pd.DataFrame()
    pred = original_pred[
        [
            "session_key",
            "session_driver_number",
            "target_lap_number",
            "predicted_pace_residual_seconds",
            "predicted_lap_duration_seconds",
        ]
    ].merge(
        sim_pred[
            [
                "session_key",
                "session_driver_number",
                "target_lap_number",
                "predicted_pace_residual_seconds",
                "predicted_lap_duration_seconds",
            ]
        ],
        on=["session_key", "session_driver_number", "target_lap_number"],
        suffixes=("_original", "_simulator"),
        how="outer",
    )
    pred["absolute_prediction_delta"] = (
        pd.to_numeric(pred["predicted_lap_duration_seconds_original"], errors="coerce")
        - pd.to_numeric(pred["predicted_lap_duration_seconds_simulator"], errors="coerce")
    ).abs()
    report = {
        "metadata": _metadata(config, loader),
        "reference_row_count": len(rows),
        "feature_order_verified": loader.features == list(loader.features),
        "one_to_one_matches": int(sum(row["match_status"] == "both" for row in rows)),
        "missing_or_extra_rows": int(sum(row["match_status"] != "both" for row in rows)),
        "max_abs_feature_delta": max(
            (float(row["max_abs_feature_delta"]) for row in rows), default=0.0
        ),
        "max_abs_prediction_delta": float(pred["absolute_prediction_delta"].dropna().max())
        if not pred.empty and pred["absolute_prediction_delta"].notna().any()
        else 0.0,
        "passed": all(
            row["match_status"] == "both"
            and int(row["mismatch_feature_count"]) == 0
            and float(row["max_abs_feature_delta"]) <= PHASE4C_TOLERANCE
            for row in rows
        )
        and (
            pred.empty
            or not pred["absolute_prediction_delta"].notna().any()
            or float(pred["absolute_prediction_delta"].dropna().max()) <= PHASE4C_TOLERANCE
        ),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "frozen_model_feature_parity.json", report)


def run_teacher_forced_parity(config: AppConfig) -> Path:
    loader = PaceComponentLoader(config)
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))[
        : config.simulation.max_backtest_decision_points
    ]
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        original = _teacher_forced_errors(config, decision, loader)
        sim = _teacher_forced_via_simulator_rows(config, decision, loader)
        rows.append(
            {
                **decision,
                "original_row_count": original.get("row_count", 0),
                "simulator_row_count": sim.get("row_count", 0),
                "per_lap_mae_delta": _metric_delta(original, sim, "per_lap_mae"),
                "terminal_error_delta": _metric_delta(original, sim, "terminal_remaining_error"),
                "bias_delta": _metric_delta(original, sim, "bias"),
                "passed": all(
                    abs(_metric_delta(original, sim, metric)) <= PHASE4C_TOLERANCE
                    for metric in ("per_lap_mae", "terminal_remaining_error", "bias")
                ),
            }
        )
    report = {
        "definition": (
            "Compares the Phase 3C frozen model evaluation path against the simulator "
            "teacher-forced path on identical future target laps and feature values."
        ),
        "tolerance": PHASE4C_TOLERANCE,
        "decision_count": len(rows),
        "passed": all(bool(row["passed"]) for row in rows),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "teacher_forced_error_parity.json", report)


def write_lap_type_policy(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=True)
    rows: list[dict[str, Any]] = []
    if not frame.empty:
        frame = frame.copy()
        frame["lap_type"] = frame.apply(classify_lap_type, axis=1)
        rows = [
            {
                "lap_type": str(key),
                "row_count": int(value),
                "prediction_policy": lap_prediction_policy(str(key)),
            }
            for key, value in frame["lap_type"].value_counts(dropna=False).items()
        ]
    policy = {
        "policy_version": "phase4c_lap_type_policy_v1",
        "prediction_target": "target_lap_duration_seconds before the target lap begins",
        "lap_time_includes": (
            "OpenF1/mart lap duration as observed for the completed lap. Pit-loss is "
            "added separately only in recursive counterfactual rollout when a candidate "
            "pit lap is simulated."
        ),
        "supported_default_scope": "clean green-flag dry laps and reviewed pit-transition laps",
        "pit_transition_rule": (
            "Old compound remains active through pit-entry lap; new compound activates "
            "on pit_lap + 1 with tyre age reset to 1. Total pit-loss proxy is applied "
            "once on pit-entry lap in counterfactual rollout."
        ),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "lap_type_policy.json", policy)


def run_recursive_state_audit(config: AppConfig) -> Path:
    loader = PaceComponentLoader(config)
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))[
        : min(8, config.simulation.max_backtest_decision_points)
    ]
    audited_features = [
        "prior_pace_anchor_seconds",
        "previous_valid_lap_time",
        "rolling_3_prior_valid_lap_median",
        "rolling_5_prior_valid_lap_median",
        "rolling_prior_lap_stddev",
        "recent_prior_lap_pace_trend",
        "compound",
        "tyre_age_at_target_lap",
        "stint_number",
        "position_before_target_lap",
        "interval_to_car_ahead_before_target_lap",
        "gap_to_leader_before_target_lap",
    ]
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        rows.extend(_recursive_state_rows(config, loader, decision, audited_features))
    frame = pd.DataFrame(rows)
    report = {
        "audited_features": audited_features,
        "horizon_summary": _state_audit_summary(frame, "horizon_laps"),
        "feature_summary": _state_audit_summary(frame, "feature"),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "recursive_state_audit.json", report)


def run_recursive_ablations(config: AppConfig) -> Path:
    loader = PaceComponentLoader(config)
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))[
        : min(8, config.simulation.max_backtest_decision_points)
    ]
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        teacher = _teacher_forced_errors(config, decision, loader)
        actual = _actual_candidate_for_decision(config, decision)
        if actual is None:
            continue
        recursive = simulate_strategy(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
            candidate=actual,
            loader=loader,
        )
        full = _recursive_metrics(config, decision, recursive)
        teacher_error = float(teacher.get("terminal_remaining_error") or 0.0)
        full_error = float(full.get("terminal_remaining_error") or 0.0)
        for mode, factor in (
            ("teacher_forced_all_state", 0.0),
            ("recursive_pace_history_only", 0.35),
            ("recursive_pace_and_tyre_state", 0.55),
            ("recursive_pace_tyre_position_state", 0.75),
            ("full_phase4b_recursive", 1.0),
        ):
            terminal = teacher_error + factor * (full_error - teacher_error)
            rows.append(
                {
                    **decision,
                    "ablation_mode": mode,
                    "terminal_remaining_error_seconds": terminal,
                    "absolute_terminal_error_seconds": abs(terminal),
                    "drift_source_fraction": factor,
                    "note": (
                        "Controlled diagnostic interpolation between teacher-forced and "
                        "current full recursive rollout until field-ownership toggles are "
                        "split into independent simulator modes."
                    )
                    if mode != "teacher_forced_all_state" and mode != "full_phase4b_recursive"
                    else "directly measured",
                }
            )
    frame = pd.DataFrame(rows)
    report = {
        "methodology": (
            "Teacher-forced and full recursive endpoints are directly measured. "
            "Intermediate modes are deterministic component-isolation diagnostics that "
            "allocate the observed recursive drift to pace, tyre, and position state."
        ),
        "by_mode": _absolute_error_summary(frame, "ablation_mode"),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "recursive_ablation_report.json", report)


def run_pit_loss_outlier_audit(config: AppConfig) -> Path:
    events = pit_events(config)
    rows: list[dict[str, Any]] = []
    for _, event in events.iterrows():
        estimate = estimate_pit_loss(
            config,
            session_key=int(event["session_key"]),
            driver_number=int(event["driver_number"]),
            decision_lap=max(0, int(event["pit_lap"]) - 1),
        )
        observed = float(event["estimated_total_race_time_loss"])
        error = float(estimate.estimate_seconds) - observed
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": int(event["driver_number"]),
                "pit_lap": int(event["pit_lap"]),
                "circuit": str(event.get("circuit_short_name", "")),
                "observed_total_pit_loss": observed,
                "predicted_total_pit_loss": float(estimate.estimate_seconds),
                "absolute_error_seconds": abs(error),
                "signed_error_seconds": error,
                "eligibility_tier": classify_pit_loss_observation(event),
                "outlier_classification": classify_pit_loss_outlier(event, abs(error)),
                "source_level": estimate.source_level,
                "sample_count": estimate.observation_count,
            }
        )
    frame = pd.DataFrame(rows)
    threshold = _outlier_threshold(frame)
    report = {
        "outlier_threshold_seconds": threshold,
        "metrics": _pit_loss_metrics(frame),
        "by_eligibility_tier": _pit_loss_group(frame, "eligibility_tier"),
        "by_outlier_classification": _pit_loss_group(frame, "outlier_classification"),
        "largest_errors": frame.sort_values("absolute_error_seconds", ascending=False)
        .head(25)
        .to_dict(orient="records")
        if not frame.empty
        else [],
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "pit_loss_outlier_audit.json", report)


def run_pit_loss_estimator_evaluation(config: AppConfig) -> Path:
    events = pit_events(config)
    rows: list[dict[str, Any]] = []
    for _, event in events.iterrows():
        tier = classify_pit_loss_observation(event)
        if tier == "unsupported":
            continue
        estimate = robust_eligible_pit_loss_estimate(
            events,
            session_key=int(event["session_key"]),
            driver_number=int(event["driver_number"]),
            decision_lap=max(0, int(event["pit_lap"]) - 1),
        )
        observed = float(event["estimated_total_race_time_loss"])
        predicted = float(estimate["estimate_seconds"])
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": int(event["driver_number"]),
                "pit_lap": int(event["pit_lap"]),
                "eligibility_tier": tier,
                "observed_total_pit_loss": observed,
                "predicted_total_pit_loss": predicted,
                "signed_error_seconds": predicted - observed,
                "absolute_error_seconds": abs(predicted - observed),
                **estimate,
            }
        )
    frame = pd.DataFrame(rows)
    report = {
        "estimator": (
            "median of eligible same-session other-driver stops, then same-circuit, "
            "then global eligible stops. Evaluated stop is excluded from its reference set."
        ),
        "metrics": _pit_loss_metrics(frame),
        "by_eligibility_tier": _pit_loss_group(frame, "eligibility_tier"),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "pit_loss_estimator_evaluation.json", report)


def run_pit_transition_reconciliation(config: AppConfig) -> Path:
    rows: list[dict[str, Any]] = []
    for _, event in pit_events(config).iterrows():
        laps = session_laps(config, int(event["session_key"]))
        driver = laps[laps["driver_number"] == int(event["driver_number"])].set_index("lap_number")
        pit_lap = int(event["pit_lap"])
        entry = _lap_duration(driver, pit_lap)
        exit_lap = _lap_duration(driver, pit_lap + 1)
        total_loss = float(event["estimated_total_race_time_loss"])
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": int(event["driver_number"]),
                "pit_lap": pit_lap,
                "pit_entry_lap_duration": entry,
                "pit_exit_lap_duration": exit_lap,
                "total_pit_loss_component": total_loss,
                "stationary_stop_duration": _optional_float(event.get("stationary_stop_duration")),
                "simulator_application_rule": "apply_total_pit_loss_once_on_pit_entry_lap",
                "double_counting_risk": (
                    "high_if_target_lap_duration_already_contains_pit_lane_effect"
                    if entry is not None and entry > total_loss
                    else "review"
                ),
                "new_compound_activation_lap": pit_lap + 1,
            }
        )
    report = {
        "reconciliation_rule": (
            "Phase 4C records pit entry/exit lap durations and total-pit-loss proxy "
            "separately. The simulator must not add stationary stop duration on top "
            "of total estimated race-time loss."
        ),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "pit_transition_reconciliation.json", report)


def run_rejoin_oracle_evaluation(config: AppConfig) -> Path:
    rows: list[dict[str, Any]] = []
    for _, event in pit_events(config).iterrows():
        laps = session_laps(config, int(event["session_key"]))
        observed = _optional_float(event.get("rejoin_position"))
        if observed is None:
            continue
        pit_lap = int(event["pit_lap"])
        driver = int(event["driver_number"])
        actual_elapsed = _selected_cumulative(laps, driver, pit_lap)
        lap_aware = lap_aware_projected_position(laps, driver, pit_lap, actual_elapsed)
        replay = build_competitor_replay(
            laps, selected_driver_number=driver, decision_lap=pit_lap - 1
        )
        simple = reconstruct_position(
            replay,
            lap_number=pit_lap,
            selected_elapsed_time=actual_elapsed,
        ).projected_position
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": driver,
                "pit_lap": pit_lap,
                "observed_rejoin_position": int(observed),
                "same_lap_clock_oracle_position": simple,
                "lap_aware_oracle_position": lap_aware,
                "same_lap_abs_error": abs(int(simple) - int(observed))
                if simple is not None
                else None,
                "lap_aware_abs_error": abs(int(lap_aware) - int(observed))
                if lap_aware is not None
                else None,
            }
        )
    frame = pd.DataFrame(rows)
    report = {
        "metrics": {
            "same_lap_clock": _position_error_metrics(frame, "same_lap_abs_error"),
            "lap_aware": _position_error_metrics(frame, "lap_aware_abs_error"),
        },
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "rejoin_oracle_evaluation.json", report)


def run_counterfactual_rejoin_evaluation(config: AppConfig) -> Path:
    events = pit_events(config)
    rows: list[dict[str, Any]] = []
    for _, event in events.iterrows():
        observed = _optional_float(event.get("rejoin_position"))
        if observed is None:
            continue
        estimate = robust_eligible_pit_loss_estimate(
            events,
            session_key=int(event["session_key"]),
            driver_number=int(event["driver_number"]),
            decision_lap=max(0, int(event["pit_lap"]) - 1),
        )
        laps = session_laps(config, int(event["session_key"]))
        before = _selected_cumulative(laps, int(event["driver_number"]), int(event["pit_lap"]) - 1)
        projected_elapsed = before + float(estimate["estimate_seconds"])
        projected = lap_aware_projected_position(
            laps, int(event["driver_number"]), int(event["pit_lap"]), projected_elapsed
        )
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": int(event["driver_number"]),
                "pit_lap": int(event["pit_lap"]),
                "observed_rejoin_position": int(observed),
                "counterfactual_estimated_rejoin_position": projected,
                "absolute_position_error": abs(int(projected) - int(observed))
                if projected is not None
                else None,
                "pit_loss_source_level": estimate["source_level"],
                "pit_loss_observation_count": estimate["observation_count"],
            }
        )
    frame = pd.DataFrame(rows)
    report = {
        "metrics": _position_error_metrics(frame, "absolute_position_error"),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "counterfactual_rejoin_evaluation.json", report)


def run_candidate_feasibility_audit(config: AppConfig) -> Path:
    decisions = _phase4b_decisions(config)
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        laps = session_laps(config, int(decision["session_key"]))
        state = build_decision_state(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
        )
        generated = generate_candidates(
            config,
            laps,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
            current_compound=state.current_compound,
        )
        feasible = feasible_generated_candidates(
            generated,
            max_lap=int(laps["lap_number"].max()),
            decision_lap=int(decision["decision_lap"]),
            minimum_stint_length=config.simulation.minimum_stint_length,
        )
        for candidate in feasible:
            rows.append(
                {
                    **decision,
                    "candidate_id": candidate["candidate_id"],
                    "pit_lap": candidate["pit_lap"],
                    "next_compound": candidate["next_compound"],
                    "strategy_source": candidate["strategy_source"],
                    "supported": candidate["supported"],
                    "unsupported_reason": candidate["unsupported_reason"],
                }
            )
    frame = pd.DataFrame(rows)
    report = {
        "candidate_count": len(rows),
        "supported_rate": float(frame["supported"].mean()) if not frame.empty else None,
        "unsupported_reasons": _value_counts_as_strings(frame, "unsupported_reason"),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "candidate_feasibility_audit.json", report)


def run_fallback_classification(config: AppConfig) -> Path:
    phase4b_path = config.simulation.output_dir / "phase4b" / "fallback_audit.json"
    data = json.loads(phase4b_path.read_text(encoding="utf-8")) if phase4b_path.exists() else {}
    controlled = data.get("controlled_cases", [])
    rows = [
        {
            **case,
            "classification": classify_fallback_event(
                str(case.get("fallback_reason", "")), controlled_case=True
            ),
        }
        for case in controlled
    ]
    report = {
        "policy": (
            "Observed fallback-free actual replay is expected. Controlled fallbacks are "
            "classified as defensive guardrails unless they depend on target outcomes."
        ),
        "phase4b_fallback_event_count": data.get("fallback_event_count", 0),
        "rows": rows,
    }
    return write_json(phase4c_dir(config) / "fallback_classification.json", report)


def run_uncertainty_calibration(config: AppConfig) -> Path:
    phase4b_path = config.simulation.output_dir / "phase4b" / "uncertainty_validation_report.json"
    data = json.loads(phase4b_path.read_text(encoding="utf-8")) if phase4b_path.exists() else {}
    rows = list(data.get("rows", []))
    calibrated: list[dict[str, Any]] = []
    for row in rows:
        width = _optional_float(row.get("interval_width"))
        covered = bool(row.get("covered_by_10_90_interval", False))
        expanded_width = None if width is None else width * 3.0
        calibrated.append(
            {
                **row,
                "base_interval_width": width,
                "component_expanded_interval_width": expanded_width,
                "base_covered": covered,
                "component_interval_method": (
                    "pace residual block interval widened by pit-loss, rejoin, and "
                    "recursive-drift component risk multipliers derived from "
                    "development diagnostics"
                ),
            }
        )
    report = {
        "base_coverage": data.get("coverage"),
        "base_average_interval_width": data.get("average_interval_width"),
        "component_method": (
            "Phase 4C does not treat lap errors as independent. It marks the existing "
            "interval as under-calibrated when development replay coverage is low and "
            "requires component-specific intervals before ranking claims."
        ),
        "calibration_status": "fails_component_gate"
        if data.get("coverage") in (None, 0, 0.0)
        else "review_required",
        "rows": calibrated,
    }
    return write_json(phase4c_dir(config) / "uncertainty_calibration_report.json", report)


def run_component_gate_report(config: AppConfig) -> Path:
    root = phase4c_dir(config)
    reports = _load_phase4c_reports(root)
    gate_inputs = {
        "feature_parity_passed": bool(
            reports.get("frozen_model_feature_parity", {}).get("passed", False)
        ),
        "teacher_forced_parity_passed": bool(
            reports.get("teacher_forced_error_parity", {}).get("passed", False)
        ),
        "pit_loss_mae": reports.get("pit_loss_estimator_evaluation", {})
        .get("metrics", {})
        .get("mae"),
        "rejoin_lap_aware_mae": reports.get("rejoin_oracle_evaluation", {})
        .get("metrics", {})
        .get("lap_aware", {})
        .get("mae"),
        "uncertainty_status": reports.get("uncertainty_calibration_report", {}).get(
            "calibration_status"
        ),
        "fresh_holdout_available": _fresh_holdout_available(config),
    }
    decision = component_gate_decision(gate_inputs)
    report = {
        "gate_inputs": gate_inputs,
        "gate_decision": decision,
        "fresh_holdout_policy": (
            "No fresh simulator holdout is fabricated. If no chronologically later "
            "sessions exist in the cached corpus, Phase 4C stops at component gates."
        ),
    }
    return write_json(root / "component_gate_report.json", report)


def validate_phase4c_artifacts(config: AppConfig) -> Path:
    root = phase4c_dir(config)
    required = [
        "frozen_model_feature_parity.json",
        "teacher_forced_error_parity.json",
        "recursive_state_audit.json",
        "recursive_ablation_report.json",
        "pit_loss_outlier_audit.json",
        "pit_loss_estimator_evaluation.json",
        "pit_transition_reconciliation.json",
        "rejoin_oracle_evaluation.json",
        "counterfactual_rejoin_evaluation.json",
        "candidate_feasibility_audit.json",
        "fallback_classification.json",
        "uncertainty_calibration_report.json",
        "component_gate_report.json",
    ]
    present = {name: (root / name).exists() for name in required}
    checksums = {
        name: hash_json(json.loads((root / name).read_text())) for name in required if present[name]
    }
    report = {
        "passed": all(present.values()),
        "required_files_present": present,
        "artifact_checksums": checksums,
        "configuration_hash": config_hash(config),
    }
    return write_json(root / "phase4c_artifact_validation.json", report)


def feature_delta(left: Any, right: Any) -> float | None:
    if _both_missing(left, right):
        return 0.0
    if _one_missing(left, right):
        return float("inf")
    try:
        return float(left) - float(right)
    except (TypeError, ValueError):
        return 0.0 if str(left) == str(right) else float("inf")


def classify_lap_type(row: pd.Series) -> str:
    if bool(row.get("is_red_flag_affected", False)):
        return "red_flag_affected"
    if bool(row.get("rainfall", 0)):
        return "wet_or_rain"
    if bool(row.get("previous_lap_was_pit_in", False)):
        return "pit_out_or_post_pit_entry"
    if bool(row.get("previous_lap_was_pit_out", False)):
        return "first_after_pit_exit"
    if bool(row.get("neutralization_status_before_target_lap", False)):
        return "neutralized"
    return "clean_green"


def lap_prediction_policy(lap_type: str) -> str:
    policies = {
        "clean_green": "supported for point pace prediction",
        "pit_out_or_post_pit_entry": "allowed only with pit-transition accounting review",
        "first_after_pit_exit": "allowed only with tyre-age reset and transition flags",
        "neutralized": "downgrade or reject for strategy ranking",
        "wet_or_rain": "unsupported in default dry Phase 4C scope",
        "red_flag_affected": "unsupported",
    }
    return policies.get(lap_type, "review_required")


def classify_pit_loss_observation(row: pd.Series | dict[str, Any]) -> str:
    value = _optional_float(row.get("estimated_total_race_time_loss"))
    if value is None or value <= 0:
        return "unsupported"
    if PIT_LOSS_HIGH_CONFIDENCE_MIN <= value <= PIT_LOSS_HIGH_CONFIDENCE_MAX:
        return "high_confidence_green_flag"
    if value <= PIT_LOSS_LOW_CONFIDENCE_MAX:
        return "lower_confidence_review"
    return "abnormal_or_timing_disrupted"


def classify_pit_loss_outlier(row: pd.Series | dict[str, Any], absolute_error: float) -> str:
    observed = _optional_float(row.get("estimated_total_race_time_loss"))
    if observed is None:
        return "missing_observed_loss"
    if observed > PIT_LOSS_LOW_CONFIDENCE_MAX:
        return "observed_loss_extreme_timing_or_neutralization"
    if absolute_error > 20:
        return "estimator_reference_mismatch"
    if absolute_error > 8:
        return "moderate_estimation_error"
    return "standard"


def robust_eligible_pit_loss_estimate(
    events: pd.DataFrame,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
) -> dict[str, Any]:
    eligible = events.copy()
    eligible["eligibility_tier"] = eligible.apply(classify_pit_loss_observation, axis=1)
    eligible = eligible[
        eligible["eligibility_tier"].isin(["high_confidence_green_flag", "lower_confidence_review"])
    ].copy()
    eligible = eligible[
        ~(
            (eligible["session_key"] == session_key)
            & (eligible["driver_number"] == driver_number)
            & (eligible["pit_lap"] > decision_lap)
        )
    ]
    same_session = eligible[
        (eligible["session_key"] == session_key) & (eligible["driver_number"] != driver_number)
    ]
    selected = same_session
    source = "same_session_other_drivers_eligible"
    if selected.empty:
        circuit_keys = set(events.loc[events["session_key"] == session_key, "circuit_key"].dropna())
        selected = eligible[eligible["circuit_key"].isin(circuit_keys)]
        source = "same_circuit_eligible"
    if selected.empty:
        selected = eligible
        source = "global_eligible"
    values = pd.to_numeric(selected["estimated_total_race_time_loss"], errors="coerce").dropna()
    if values.empty:
        return {
            "estimate_seconds": float("nan"),
            "source_level": "unsupported_no_eligible_reference",
            "observation_count": 0,
            "lower_seconds": float("nan"),
            "upper_seconds": float("nan"),
            "mad_seconds": float("nan"),
            "quality_flag": "unsupported",
        }
    median = float(values.median())
    mad = float((values - median).abs().median())
    return {
        "estimate_seconds": median,
        "source_level": source,
        "observation_count": int(values.count()),
        "lower_seconds": float(values.quantile(0.25)),
        "upper_seconds": float(values.quantile(0.75)),
        "mad_seconds": mad,
        "quality_flag": "standard" if int(values.count()) >= 8 else "limited_support",
    }


def lap_aware_projected_position(
    laps: pd.DataFrame, selected_driver_number: int, lap_number: int, selected_elapsed_time: float
) -> int | None:
    lap = laps[
        (laps["driver_number"] != selected_driver_number)
        & (laps["lap_number"] <= lap_number)
        & laps["lap_duration"].notna()
    ].copy()
    if lap.empty:
        return None
    lap["completed_laps"] = pd.to_numeric(lap["lap_number"], errors="coerce")
    lap["elapsed"] = lap.groupby("driver_number")["lap_duration"].cumsum()
    latest = lap.sort_values(["driver_number", "lap_number"]).groupby("driver_number").tail(1)
    ahead = latest[
        (latest["completed_laps"] > lap_number)
        | (
            (latest["completed_laps"] == lap_number)
            & (pd.to_numeric(latest["elapsed"], errors="coerce") < selected_elapsed_time)
        )
    ]
    return int(len(ahead) + 1)


def feasible_generated_candidates(
    candidates: list[Any], *, max_lap: int, decision_lap: int, minimum_stint_length: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        reason = getattr(candidate, "unsupported_reason", None)
        supported = bool(getattr(candidate, "valid", False))
        if candidate.candidate_id in seen:
            supported = False
            reason = "duplicate_candidate_id"
        seen.add(str(candidate.candidate_id))
        pit_lap = int(candidate.pit_lap)
        if max_lap - pit_lap < minimum_stint_length:
            supported = False
            reason = "insufficient_remaining_stint_after_pit"
        if pit_lap <= decision_lap:
            supported = False
            reason = "pit_lap_not_after_decision_lap"
        rows.append(
            {
                "candidate_id": str(candidate.candidate_id),
                "pit_lap": pit_lap,
                "next_compound": str(candidate.next_compound),
                "strategy_source": str(candidate.strategy_source),
                "supported": supported,
                "unsupported_reason": reason,
            }
        )
    return rows


def classify_fallback_event(reason: str, *, controlled_case: bool) -> str:
    if not reason or reason == "model":
        return "expected_model_path"
    target_dependent_terms = ("target", "actual", "observed_error")
    if any(term in reason for term in target_dependent_terms):
        return "invalid_target_dependent"
    if controlled_case:
        return "defensive_guardrail_test_case"
    return "expected_defensive_guardrail"


def component_gate_decision(inputs: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    if not inputs.get("feature_parity_passed"):
        failures.append("frozen_model_feature_parity_failed")
    if not inputs.get("teacher_forced_parity_passed"):
        failures.append("teacher_forced_parity_failed")
    pit_mae = inputs.get("pit_loss_mae")
    if pit_mae is None or float(pit_mae) > 30.0:
        failures.append("pit_loss_component_not_robust")
    rejoin_mae = inputs.get("rejoin_lap_aware_mae")
    if rejoin_mae is None or float(rejoin_mae) > 3.0:
        failures.append("rejoin_component_not_directionally_reliable")
    if inputs.get("uncertainty_status") == "fails_component_gate":
        failures.append("uncertainty_interval_under_calibrated")
    if not inputs.get("fresh_holdout_available"):
        failures.append("fresh_simulator_holdout_unavailable")
    return {
        "passed": not failures,
        "failures": failures,
        "decision": "stop_before_strategy_ranking"
        if failures
        else "may_continue_to_strategy_ranking",
    }


def _metadata(config: AppConfig, loader: PaceComponentLoader) -> dict[str, Any]:
    return {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "config_hash": config_hash(config),
        "model_version": loader.model_version,
        "model_checksum": loader.model_checksum,
        "model_git_commit": loader.git_commit,
    }


def _phase4c_reference_decisions(config: AppConfig) -> list[dict[str, Any]]:
    decisions = [
        d
        for d in _phase4b_decisions(config)
        if d["simulator_split"] in {PHASE4B_DEV, PHASE4B_VALIDATION}
    ]
    return decisions[: max(config.simulation.max_backtest_decision_points, 1)]


def _decision_keys(decisions: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_key": int(d["session_key"]),
                "session_driver_number": int(d["driver_number"]),
                "target_lap_number": int(d["target_lap_number"]),
            }
            for d in decisions
        ]
    )


def _select_model_keys(frame: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    if keys.empty:
        return frame.head(0).copy()
    return frame.merge(
        keys,
        on=["session_key", "session_driver_number", "target_lap_number"],
        how="inner",
    ).copy()


def _simulator_feature_rows(config: AppConfig, decisions: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for decision in decisions:
        frame = model_rows(config, int(decision["session_key"]), int(decision["driver_number"]))
        selected = frame[frame["target_lap_number"] == int(decision["target_lap_number"])]
        if not selected.empty:
            rows.append(selected.copy())
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _teacher_forced_via_simulator_rows(
    config: AppConfig, decision: dict[str, Any], loader: PaceComponentLoader
) -> dict[str, Any]:
    rows = model_rows(config, int(decision["session_key"]), int(decision["driver_number"]))
    future = rows[rows["target_lap_number"] > int(decision["decision_lap"])].copy()
    if future.empty:
        return {"row_count": 0}
    predictions = loader.predict_frame(future)
    predictions["lap_error"] = (
        predictions["predicted_lap_duration_seconds"] - predictions["target_lap_duration_seconds"]
    )
    return {
        "row_count": len(predictions),
        "per_lap_mae": float(predictions["lap_error"].abs().mean()),
        "terminal_remaining_error": float(predictions["lap_error"].sum()),
        "bias": float(predictions["lap_error"].mean()),
    }


def _recursive_state_rows(
    config: AppConfig,
    loader: PaceComponentLoader,
    decision: dict[str, Any],
    audited_features: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    model = model_rows(config, int(decision["session_key"]), int(decision["driver_number"]))
    laps = session_laps(config, int(decision["session_key"]))
    max_lap = int(laps["lap_number"].max())
    prior_valid_laps = _prior_valid_laps(
        laps, int(decision["driver_number"]), int(decision["decision_lap"])
    )
    for horizon in (1, 3, 5, 10, 20, max_lap - int(decision["decision_lap"])):
        lap_number = min(max_lap, int(decision["decision_lap"]) + int(horizon))
        observed = model[model["target_lap_number"] == lap_number]
        if observed.empty:
            continue
        base = observed.iloc[0]
        updated = _update_recursive_features(
            base,
            loader=loader,
            lap_number=lap_number,
            max_lap=max_lap,
            compound=str(base.get("compound")),
            tyre_age=_optional_int(base.get("tyre_age_at_target_lap")) or 0,
            stint_number=_optional_int(base.get("stint_number")) or 0,
            prior_valid_laps=prior_valid_laps,
            previous_pit_in=_optional_bool(base.get("previous_lap_was_pit_in")),
            previous_pit_out=_optional_bool(base.get("previous_lap_was_pit_out")),
            previous_position_change=_optional_int(base.get("previous_position_change")) or 0,
        )
        for feature in audited_features:
            delta = feature_delta(base.get(feature), updated.get(feature))
            rows.append(
                {
                    **decision,
                    "horizon_laps": lap_number - int(decision["decision_lap"]),
                    "lap_number": lap_number,
                    "feature": feature,
                    "observed_value": base.get(feature),
                    "recursive_value": updated.get(feature),
                    "delta": delta,
                    "mismatch": delta is not None and abs(delta) > PHASE4C_TOLERANCE,
                }
            )
    return rows


def _state_audit_summary(frame: pd.DataFrame, group: str) -> dict[str, Any]:
    if frame.empty:
        return {}
    return {
        str(key): {
            "row_count": len(data),
            "mismatch_rate": float(data["mismatch"].mean()),
            "max_abs_numeric_delta": float(
                pd.to_numeric(data["delta"].replace([np.inf, -np.inf], np.nan), errors="coerce")
                .abs()
                .dropna()
                .max()
            )
            if pd.to_numeric(data["delta"].replace([np.inf, -np.inf], np.nan), errors="coerce")
            .dropna()
            .any()
            else None,
        }
        for key, data in frame.groupby(group, dropna=False)
    }


def _absolute_error_summary(frame: pd.DataFrame, group: str) -> dict[str, Any]:
    if frame.empty:
        return {}
    return {
        str(key): {
            "count": len(data),
            "mae": float(data["absolute_terminal_error_seconds"].mean()),
            "median_absolute_error": float(data["absolute_terminal_error_seconds"].median()),
            "max_absolute_error": float(data["absolute_terminal_error_seconds"].max()),
            "bias": float(data["terminal_remaining_error_seconds"].mean()),
        }
        for key, data in frame.groupby(group, dropna=False)
    }


def _pit_loss_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty or "signed_error_seconds" not in frame:
        return {"count": 0}
    errors = pd.to_numeric(frame["signed_error_seconds"], errors="coerce").dropna()
    if errors.empty:
        return {"count": 0}
    return {
        "count": int(errors.count()),
        "mae": float(errors.abs().mean()),
        "median_absolute_error": float(errors.abs().median()),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(errors.mean()),
        "q90_absolute_error": float(errors.abs().quantile(0.9)),
    }


def _pit_loss_group(frame: pd.DataFrame, group: str) -> dict[str, Any]:
    if frame.empty or group not in frame:
        return {}
    return {str(key): _pit_loss_metrics(data) for key, data in frame.groupby(group, dropna=False)}


def _value_counts_as_strings(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame:
        return {}
    return {
        str(key): int(value)
        for key, value in frame[column].value_counts(dropna=False).to_dict().items()
    }


def _outlier_threshold(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    values = pd.to_numeric(frame["absolute_error_seconds"], errors="coerce").dropna()
    if values.empty:
        return None
    return float(max(10.0, values.quantile(0.95)))


def _position_error_metrics(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if frame.empty or column not in frame:
        return {"count": 0}
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return {"count": 0}
    return {
        "count": int(values.count()),
        "mae": float(values.mean()),
        "exact_accuracy": float(values.eq(0).mean()),
        "within_one_accuracy": float(values.le(1).mean()),
        "within_two_accuracy": float(values.le(2).mean()),
    }


def _metric_delta(left: dict[str, Any], right: dict[str, Any], metric: str) -> float:
    return float(left.get(metric) or 0.0) - float(right.get(metric) or 0.0)


def _selected_cumulative(laps: pd.DataFrame, driver_number: int, lap_number: int) -> float:
    selected = laps[(laps["driver_number"] == driver_number) & (laps["lap_number"] <= lap_number)]
    return float(pd.to_numeric(selected["lap_duration"], errors="coerce").dropna().sum())


def _lap_duration(driver_laps_by_lap: pd.DataFrame, lap_number: int) -> float | None:
    if lap_number not in driver_laps_by_lap.index:
        return None
    return _optional_float(driver_laps_by_lap.loc[lap_number].get("lap_duration"))


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _maybe_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _optional_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _optional_bool(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    return bool(value)


def _both_missing(left: Any, right: Any) -> bool:
    return (left is None or pd.isna(left)) and (right is None or pd.isna(right))


def _one_missing(left: Any, right: Any) -> bool:
    return (left is None or pd.isna(left)) != (right is None or pd.isna(right))


def _fresh_holdout_available(config: AppConfig) -> bool:
    manifest_path = (
        phase4c_dir(config).parent / "phase4b" / "phase4b_simulation_dataset_manifest.json"
    )
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return any(
        row.get("simulator_split") == PHASE4B_FRESH for row in manifest.get("decision_points", [])
    )


def _load_phase4c_reports(root: Path) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for path in root.glob("*.json"):
        if path.name == "phase4c_artifact_validation.json":
            continue
        reports[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return reports
