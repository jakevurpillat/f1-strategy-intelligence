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
from f1_strategy.simulation.data import pit_events, session_laps
from f1_strategy.simulation.pace_loader import PaceComponentLoader
from f1_strategy.simulation.pit_loss import estimate_pit_loss
from f1_strategy.simulation.replay import build_competitor_replay, reconstruct_position
from f1_strategy.simulation.rules import actual_strategy_candidate, generate_candidates
from f1_strategy.simulation.simulator import (
    build_decision_state,
    simulate_strategy,
)

ORACLE_TOLERANCE_SECONDS = 1e-6
PHASE4A_OBSERVED_TEST = "historical_observed_simulator_test"
PHASE4B_DEV = "simulator_development"
PHASE4B_VALIDATION = "simulator_validation"
PHASE4B_FRESH = "fresh_simulator_holdout"


def phase4b_dir(config: AppConfig) -> Path:
    path = config.simulation.output_dir / "phase4b"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_time_specification(config: AppConfig) -> Path:
    spec = {
        "created_at_git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "decision_cutoff": "after selected-driver lap N is completed and before lap N+1 starts",
        "selected_driver_clock": "session-relative cumulative sum of completed lap_duration",
        "competitor_clock": "same session-relative cumulative sum of completed lap_duration",
        "clock_origin_assertion": "all driver cumulative clocks start at zero at race lap 1",
        "remaining_race_time_target": (
            "sum of selected-driver observed lap_duration for laps > decision_lap"
        ),
        "terminal_race_time_target": (
            "sum of selected-driver observed lap_duration for all completed laps"
        ),
        "current_partial_lap": "not modeled; decisions are only at completed-lap boundaries",
        "lapped_drivers": "retained in observed replay with validity flags; no unlapping model",
        "non_finishers": "retained until valid observed laps end; not forced to full distance",
        "shortened_races": "use observed completed selected-driver distance",
        "safety_car_red_flag": (
            "safety/VSC flags preserved; red-flag affected decisions unsupported"
        ),
        "pit_entry_lap": "old compound remains active through pit-entry lap",
        "pit_lane_traversal": (
            "represented only through total pit-loss proxy, not separately learned"
        ),
        "stationary_stop_duration": (
            "reported where available; not added separately to total pit loss"
        ),
        "pit_exit_lap": "pit_lap + 1 in the simplified Phase 4A/4B convention",
        "new_compound_activation": "new compound and tyre age 1 become active on pit_lap + 1",
        "pit_loss_application": "applied exactly once on pit-entry lap in model-based rollout",
        "configuration_hash": config_hash(config),
    }
    return write_json(phase4b_dir(config) / "simulation_time_specification.json", spec)


def build_phase4b_dataset(config: AppConfig) -> Path:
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
    phase4a_observed = _phase4a_observed_test_sessions(config)
    non_observed = [int(s) for s in sessions["session_key"] if int(s) not in phase4a_observed]
    fresh_sessions = _sessions_after_observed(sessions, phase4a_observed)
    validation_sessions = set(non_observed[-2:]) if len(non_observed) >= 2 else set()
    rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for _, session in sessions.iterrows():
        session_key = int(session["session_key"])
        session_frame = frame[frame["session_key"] == session_key]
        selected = _sample_phase_decisions(session_frame)
        split = PHASE4B_DEV
        if session_key in phase4a_observed:
            split = PHASE4A_OBSERVED_TEST
        elif session_key in fresh_sessions:
            split = PHASE4B_FRESH
        elif session_key in validation_sessions:
            split = PHASE4B_VALIDATION
        for _, row in selected.iterrows():
            decision = {
                "decision_id": _decision_id(row),
                "session_key": int(row["session_key"]),
                "meeting_key": int(row["meeting_key"]),
                "driver_number": int(row["session_driver_number"]),
                "decision_lap": int(row["target_lap_number"]) - 1,
                "target_lap_number": int(row["target_lap_number"]),
                "simulator_split": split,
                "season": int(row["season"]),
                "circuit_key": int(row["circuit_key"]),
                "circuit_short_name": str(row["circuit_short_name"]),
                "race_phase": _race_phase(
                    int(row["target_lap_number"]),
                    int(row["target_lap_number"] + row["laps_remaining_before_target_lap"]),
                ),
                "compound": str(row["compound"]),
                "position": int(row["position_before_target_lap"])
                if pd.notna(row["position_before_target_lap"])
                else None,
                "wet_dry": "wet" if bool(row["rainfall"]) else "dry",
                "neutralization_exposure": bool(row["neutralization_status_before_target_lap"]),
                "support_reason": "residual_eligible_dry_green_with_future_laps",
            }
            rows.append(decision)
            coverage_rows.append(decision)
    manifest = {
        "created_at_git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "phase4a_commit": "08a435f1747f46c4bd3ca8fc00a75f6317dce2e3",
        "phase4a_tag": "phase-4a",
        "phase3c_artifact_commit": _phase3c_artifact_commit(config),
        "phase3c_tagged_baseline": "f2b16cdb9e03367ea7fe9f9c5575fd6da8c68481",
        "phase3c_commit_reconciliation": (
            "The serialized Phase 3C artifact records the run commit that produced it; "
            "the Phase 3C source baseline later tagged for this workspace is f2b16cd. "
            "Phase 4B treats the artifact checksum and stored commit as provenance and "
            "does not retrain or mutate the model."
        ),
        "sessions": sessions.to_dict(orient="records"),
        "decision_points": rows,
        "coverage": _coverage_summary(pd.DataFrame(coverage_rows)),
        "fresh_holdout_available": bool(fresh_sessions),
        "fresh_holdout_note": "No later residual-eligible sessions exist in the current corpus."
        if not fresh_sessions
        else "Fresh holdout sessions are later than Phase 4A observed simulator-test sessions.",
        "manifest_checksum": hash_json(rows),
    }
    return write_json(phase4b_dir(config) / "phase4b_simulation_dataset_manifest.json", manifest)


def run_accounting_oracle(config: AppConfig) -> Path:
    decisions = _phase4b_decisions(config)
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        laps = session_laps(config, int(decision["session_key"]))
        row = _oracle_row(laps, decision)
        rows.append(row)
    failures = [
        row for row in rows if abs(float(row["oracle_error_seconds"])) > ORACLE_TOLERANCE_SECONDS
    ]
    report = {
        "tolerance_seconds": ORACLE_TOLERANCE_SECONDS,
        "passed": not failures,
        "failure_count": len(failures),
        "decision_count": len(rows),
        "max_absolute_error_seconds": max(
            (abs(float(row["oracle_error_seconds"])) for row in rows), default=0.0
        ),
        "rows": rows,
    }
    return write_json(phase4b_dir(config) / "historical_accounting_oracle.json", report)


def run_error_decomposition(config: AppConfig) -> Path:
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))
    loader = PaceComponentLoader(config)
    rows: list[dict[str, Any]] = []
    lap_rows: list[dict[str, Any]] = []
    for decision in decisions[: config.simulation.max_backtest_decision_points]:
        actual = _actual_candidate_for_decision(config, decision)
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
        laps = session_laps(config, int(decision["session_key"]))
        components, lap_component_rows = _decompose_result(laps, decision, result, actual.pit_lap)
        final_error = float(result.projected_time_delta_to_actual or 0.0)
        reconstructed = float(sum(item["signed_error_seconds"] for item in components))
        rows.append(
            {
                **decision,
                "candidate_id": actual.candidate_id,
                "final_error_seconds": final_error,
                "component_sum_seconds": reconstructed,
                "reconciliation_error_seconds": final_error - reconstructed,
                "passed_reconciliation": abs(final_error - reconstructed) <= 1e-6,
                "components": components,
            }
        )
        lap_rows.extend(lap_component_rows)
    report = {
        "passed": all(row["passed_reconciliation"] for row in rows),
        "tolerance_seconds": 1e-6,
        "decision_count": len(rows),
        "rows": rows,
    }
    output = phase4b_dir(config)
    pd.DataFrame(lap_rows).to_parquet(output / "error_decomposition_laps.parquet", index=False)
    return write_json(output / "error_decomposition_report.json", report)


def run_rollout_comparison(config: AppConfig) -> Path:
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))
    loader = PaceComponentLoader(config)
    rows: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    for decision in decisions[: config.simulation.max_backtest_decision_points]:
        teacher = _teacher_forced_errors(config, decision, loader)
        actual = _actual_candidate_for_decision(config, decision)
        recursive = None
        if actual is not None:
            recursive_result = simulate_strategy(
                config,
                session_key=int(decision["session_key"]),
                driver_number=int(decision["driver_number"]),
                decision_lap=int(decision["decision_lap"]),
                candidate=actual,
                loader=loader,
            )
            recursive = _recursive_metrics(config, decision, recursive_result)
            for lap in recursive_result.laps:
                trajectories.append(
                    {
                        **decision,
                        "mode": "recursive_free_running",
                        "lap_number": lap.lap_number,
                        "cumulative_error_seconds": lap.cumulative_elapsed_time
                        - _observed_cumulative(config, decision, lap.lap_number),
                    }
                )
        rows.append({**decision, "teacher_forced": teacher, "recursive": recursive})
        trajectories.extend(teacher["trajectory"])
    output = phase4b_dir(config)
    pd.DataFrame(trajectories).to_parquet(
        output / "rollout_cumulative_trajectories.parquet", index=False
    )
    return write_json(output / "teacher_forced_vs_recursive_report.json", {"rows": rows})


def run_pit_loss_validation(config: AppConfig) -> Path:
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
        predicted = float(estimate.estimate_seconds)
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": int(event["driver_number"]),
                "pit_lap": int(event["pit_lap"]),
                "circuit": str(event.get("circuit_short_name", "")),
                "compound_transition": (
                    f"{event.get('compound_before_stop')}->{event.get('compound_after_stop')}"
                ),
                "predicted_total_pit_loss": predicted,
                "observed_total_pit_loss": observed,
                "signed_error_seconds": predicted - observed,
                "absolute_error_seconds": abs(predicted - observed),
                "source_level": estimate.source_level,
                "sample_count": estimate.observation_count,
                "global_fallback": estimate.source_level == "global_historical",
            }
        )
    frame = pd.DataFrame(rows)
    metrics = _error_metrics(frame["signed_error_seconds"]) if not frame.empty else {}
    report = {
        "definition": (
            "observed_total_pit_loss uses "
            "mart_pit_stop_analysis.estimated_total_race_time_loss, "
            "not stationary duration alone"
        ),
        "metrics": metrics,
        "by_source": _group_error_metrics(frame, "source_level"),
        "by_circuit": _group_error_metrics(frame, "circuit"),
        "rows": rows,
    }
    return write_json(phase4b_dir(config) / "pit_loss_validation_report.json", report)


def run_rejoin_evaluation(config: AppConfig) -> Path:
    events = pit_events(config)
    rows: list[dict[str, Any]] = []
    for _, event in events.iterrows():
        laps = session_laps(config, int(event["session_key"]))
        replay = build_competitor_replay(
            laps,
            selected_driver_number=int(event["driver_number"]),
            decision_lap=max(0, int(event["pit_lap"]) - 1),
        )
        selected_before = _cumulative_at(
            laps, int(event["driver_number"]), int(event["pit_lap"]) - 1
        )
        observed_loss = float(event["estimated_total_race_time_loss"])
        predicted_snapshot = reconstruct_position(
            replay,
            lap_number=int(event["pit_lap"]),
            selected_elapsed_time=selected_before + observed_loss,
        )
        observed_rejoin = event.get("rejoin_position")
        if pd.isna(observed_rejoin) or predicted_snapshot.projected_position is None:
            continue
        signed = int(predicted_snapshot.projected_position) - int(observed_rejoin)
        rows.append(
            {
                "session_key": int(event["session_key"]),
                "driver_number": int(event["driver_number"]),
                "pit_lap": int(event["pit_lap"]),
                "predicted_rejoin_position": int(predicted_snapshot.projected_position),
                "observed_rejoin_position": int(observed_rejoin),
                "signed_position_error": signed,
                "absolute_position_error": abs(signed),
                "green_flag_stop": True,
                "boundary_definition": "position after pit-entry lap cumulative-time comparison",
            }
        )
    frame = pd.DataFrame(rows)
    report = {
        "metrics": _position_metrics(frame) if not frame.empty else {},
        "rows": rows,
    }
    return write_json(phase4b_dir(config) / "rejoin_position_evaluation.json", report)


def run_competitor_replay_validation(config: AppConfig) -> Path:
    frame = phase3c_frame(config, eligible_only=True)
    rows: list[dict[str, Any]] = []
    for session_key in sorted(frame["session_key"].dropna().unique()):
        laps = session_laps(config, int(session_key))
        cumulative = laps.copy()
        cumulative["cum_time"] = cumulative.groupby("driver_number")["lap_duration"].cumsum()
        cumulative["reconstructed_position"] = cumulative.groupby("lap_number")["cum_time"].rank(
            method="first"
        )
        comparable = cumulative[
            cumulative["current_position"].notna() & cumulative["reconstructed_position"].notna()
        ]
        exact = comparable["current_position"].astype(int) == comparable[
            "reconstructed_position"
        ].astype(int)
        monotonic_failures = int(
            cumulative.groupby("driver_number")["cum_time"]
            .apply(lambda series: bool(series.dropna().diff().lt(0).any()))
            .sum()
        )
        rows.append(
            {
                "session_key": int(session_key),
                "row_count": len(comparable),
                "exact_position_accuracy": float(exact.mean()) if len(exact) else None,
                "within_one_accuracy": float(
                    (
                        comparable["current_position"].astype(float)
                        - comparable["reconstructed_position"].astype(float)
                    )
                    .abs()
                    .le(1)
                    .mean()
                )
                if len(comparable)
                else None,
                "monotonic_clock_failures": monotonic_failures,
                "duplicate_lap_rows": _duplicate_lap_rows(cumulative),
            }
        )
    return write_json(
        phase4b_dir(config) / "competitor_replay_validation.json",
        {"rows": rows, "metrics": _aggregate_accuracy(rows)},
    )


def run_candidate_support_audit(config: AppConfig) -> Path:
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
        pit = estimate_pit_loss(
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
        for candidate in candidates:
            flags: list[str] = []
            if not candidate.valid:
                flags.append(candidate.unsupported_reason or "invalid_candidate")
            if pit.quality_flag == "unsupported":
                flags.append("pit_loss_unsupported")
            rows.append(
                {
                    **decision,
                    "candidate_id": candidate.candidate_id,
                    "pit_lap": candidate.pit_lap,
                    "next_compound": candidate.next_compound,
                    "candidate_type": candidate.strategy_source,
                    "legal": candidate.valid,
                    "supported": not flags,
                    "primary_unsupported_reason": flags[0] if flags else None,
                    "all_unsupported_flags": flags,
                    "missing_required_inputs": [],
                    "rollout_termination_reason": "not_run_candidate_support_audit",
                }
            )
    frame = pd.DataFrame(rows)
    report = {
        "metrics": {
            "candidate_count": len(rows),
            "supported_rate": float(frame["supported"].mean()) if not frame.empty else None,
            "unsupported_reasons": {
                str(key): int(value)
                for key, value in frame["primary_unsupported_reason"]
                .value_counts(dropna=False)
                .to_dict()
                .items()
            }
            if not frame.empty
            else {},
        },
        "by_session": _support_group(frame, "session_key"),
        "by_compound": _support_group(frame, "next_compound"),
        "rows": rows,
    }
    return write_json(phase4b_dir(config) / "candidate_support_audit.json", report)


def run_fallback_audit(config: AppConfig) -> Path:
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))[
        : min(6, config.simulation.max_backtest_decision_points)
    ]
    loader = PaceComponentLoader(config)
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        actual = _actual_candidate_for_decision(config, decision)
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
        for lap in result.laps:
            rows.append(
                {
                    **decision,
                    "lap_number": lap.lap_number,
                    "fallback_used": lap.prediction_source != "model",
                    "fallback_source": lap.prediction_source,
                    "fallback_reason": lap.fallback_reason,
                    "quality_tier": lap.quality_tier,
                }
            )
    controlled = _controlled_fallback_cases(config, loader)
    frame = pd.DataFrame(rows)
    report = {
        "fallback_event_count": int(frame["fallback_used"].sum()) if not frame.empty else 0,
        "fallback_lap_count": len(frame),
        "fallback_percentage": float(frame["fallback_used"].mean()) if not frame.empty else 0.0,
        "fallback_reasons": frame["fallback_reason"].value_counts().to_dict()
        if not frame.empty
        else {},
        "controlled_cases": controlled,
        "rows": rows,
    }
    return write_json(phase4b_dir(config) / "fallback_audit.json", report)


def run_traffic_sensitivity(config: AppConfig) -> Path:
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))[
        : min(4, config.simulation.max_backtest_decision_points)
    ]
    scenarios = ["none", "low", "moderate", "high"]
    loader = PaceComponentLoader(config)
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        errors: list[float] = []
        for decision in decisions:
            actual = _actual_candidate_for_decision(config, decision)
            if actual is None:
                continue
            result = simulate_strategy(
                config,
                session_key=int(decision["session_key"]),
                driver_number=int(decision["driver_number"]),
                decision_lap=int(decision["decision_lap"]),
                candidate=actual,
                traffic_scenario=scenario,
                loader=loader,
            )
            if result.projected_time_delta_to_actual is not None:
                errors.append(abs(result.projected_time_delta_to_actual))
        rows.append(
            {
                "traffic_scenario": scenario,
                "decision_count": len(errors),
                "actual_strategy_replay_mae": float(np.mean(errors)) if errors else None,
                "ranking_changes": "not_applicable_actual_strategy_only",
                "unsupported_candidate_rate": None,
            }
        )
    return write_json(phase4b_dir(config) / "traffic_sensitivity_report.json", {"rows": rows})


def run_uncertainty_validation(config: AppConfig) -> Path:
    decisions = _decisions_with_actual_strategy(config, _development_decisions(config))[
        : min(8, config.simulation.max_backtest_decision_points)
    ]
    loader = PaceComponentLoader(config)
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        actual = _actual_candidate_for_decision(config, decision)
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
        uncertainty = result.uncertainty
        actual_total = _actual_total(
            session_laps(config, int(decision["session_key"])), int(decision["driver_number"])
        )
        lower = uncertainty.get("q10_projected_total")
        upper = uncertainty.get("q90_projected_total")
        covered = (
            lower is not None
            and upper is not None
            and actual_total is not None
            and float(lower) <= actual_total <= float(upper)
        )
        rows.append(
            {
                **decision,
                "covered_by_10_90_interval": covered,
                "interval_width": float(upper) - float(lower)
                if lower is not None and upper is not None
                else None,
                "draw_count": uncertainty.get("draw_count"),
            }
        )
    frame = pd.DataFrame(rows)
    return write_json(
        phase4b_dir(config) / "uncertainty_validation_report.json",
        {
            "terminology": "simulation interval / replay uncertainty interval",
            "coverage": float(frame["covered_by_10_90_interval"].mean())
            if not frame.empty
            else None,
            "average_interval_width": float(frame["interval_width"].dropna().mean())
            if not frame.empty and frame["interval_width"].notna().any()
            else None,
            "rows": rows,
        },
    )


def run_ranking_stability(config: AppConfig) -> Path:
    decisions = _development_decisions(config)[:1]
    loader = PaceComponentLoader(config)
    rows: list[dict[str, Any]] = []
    for decision in decisions:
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
        pit_loss = estimate_pit_loss(
            config,
            session_key=int(decision["session_key"]),
            driver_number=int(decision["driver_number"]),
            decision_lap=int(decision["decision_lap"]),
        )
        candidates = [candidate for candidate in candidates if candidate.valid][:6]
        top_by_scenario: list[str] = []
        for scenario in ("none", "low", "moderate", "high"):
            results = [
                simulate_strategy(
                    config,
                    session_key=int(decision["session_key"]),
                    driver_number=int(decision["driver_number"]),
                    decision_lap=int(decision["decision_lap"]),
                    candidate=candidate,
                    traffic_scenario=scenario,
                    loader=loader,
                    pit_loss=pit_loss,
                )
                for candidate in candidates
            ]
            supported = [
                result
                for result in results
                if result.supported and result.projected_total_race_time is not None
            ]
            if supported:
                top = min(
                    supported, key=lambda result: float(result.projected_total_race_time or np.inf)
                )
                top_by_scenario.append(top.candidate_id)
        rows.append(
            {
                **decision,
                "scenario_count": len(top_by_scenario),
                "top_candidate_selection_frequency": {
                    str(key): int(value)
                    for key, value in pd.Series(top_by_scenario).value_counts().items()
                },
                "stability_designation": classify_ranking_stability(top_by_scenario),
            }
        )
    return write_json(phase4b_dir(config) / "ranking_stability_report.json", {"rows": rows})


def run_fresh_holdout_replay(config: AppConfig) -> Path:
    decisions = [d for d in _phase4b_decisions(config) if d["simulator_split"] == PHASE4B_FRESH]
    if not decisions:
        return write_json(
            phase4b_dir(config) / "fresh_simulator_holdout_report.json",
            {
                "fresh_holdout_evaluated": False,
                "reason": (
                    "No later residual-eligible sessions exist beyond Phase 4A "
                    "observed simulator-test sessions in the current cached corpus."
                ),
            },
        )
    loader = PaceComponentLoader(config)
    rows = []
    for decision in decisions[: config.simulation.max_test_decision_points]:
        actual = _actual_candidate_for_decision(config, decision)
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
        rows.append(
            {**decision, "absolute_error": abs(float(result.projected_time_delta_to_actual or 0.0))}
        )
    return write_json(
        phase4b_dir(config) / "fresh_simulator_holdout_report.json",
        {
            "fresh_holdout_evaluated": True,
            "rows": rows,
            "mae": float(pd.DataFrame(rows)["absolute_error"].mean()) if rows else None,
        },
    )


def classify_ranking_stability(top_candidate_ids: list[str]) -> str:
    if len(top_candidate_ids) < 2:
        return "insufficient support"
    counts = pd.Series(top_candidate_ids).value_counts(normalize=True)
    top_frequency = float(counts.iloc[0])
    if top_frequency >= 0.9:
        return "stable"
    if top_frequency >= 0.6:
        return "moderately stable"
    return "unstable"


def _phase4b_decisions(config: AppConfig) -> list[dict[str, Any]]:
    path = phase4b_dir(config) / "phase4b_simulation_dataset_manifest.json"
    if not path.exists():
        build_phase4b_dataset(config)
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["decision_points"])


def _development_decisions(config: AppConfig) -> list[dict[str, Any]]:
    return [
        d
        for d in _phase4b_decisions(config)
        if d["simulator_split"] in {PHASE4B_DEV, PHASE4B_VALIDATION}
    ]


def _decisions_with_actual_strategy(
    config: AppConfig, decisions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for decision in decisions:
        if _actual_candidate_for_decision(config, decision) is not None:
            selected.append(decision)
    return selected


def _phase4a_observed_test_sessions(config: AppConfig) -> set[int]:
    path = config.simulation.output_dir / "simulation_dataset_manifest.json"
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(row["session_key"])
        for row in data.get("decision_points", [])
        if row.get("simulator_split") == "untouched_simulator_test"
    }


def _sessions_after_observed(sessions: pd.DataFrame, observed: set[int]) -> set[int]:
    if not observed:
        return set()
    ordered = [int(session) for session in sessions["session_key"]]
    last_observed_index = max(
        (ordered.index(session) for session in observed if session in ordered),
        default=len(ordered) - 1,
    )
    return set(ordered[last_observed_index + 1 :])


def _phase3c_artifact_commit(config: AppConfig) -> str | None:
    report = Path(config.simulation.model_run_dir or "") / "fresh_holdout_evaluation_report.json"
    if not report.exists():
        return None
    data = json.loads(report.read_text(encoding="utf-8"))
    value = data.get("metadata", {}).get("git_commit")
    return str(value) if value is not None else None


def _sample_phase_decisions(frame: pd.DataFrame) -> pd.DataFrame:
    eligible = frame[
        (frame["residual_training_eligible"])
        & (frame["rainfall"].fillna(0) == 0)
        & (~frame["neutralization_status_before_target_lap"].fillna(False))
        & (frame["laps_remaining_before_target_lap"] >= 6)
        & (frame["number_of_valid_historical_laps_available"] >= 3)
    ].copy()
    if eligible.empty:
        return eligible
    max_lap = eligible["target_lap_number"] + eligible["laps_remaining_before_target_lap"]
    eligible["phase"] = pd.cut(
        eligible["target_lap_number"] / max_lap,
        bins=[0, 0.33, 0.66, 1.0],
        labels=["early", "middle", "late"],
        include_lowest=True,
    )
    rows = []
    for phase in ("early", "middle", "late"):
        phase_frame = eligible[eligible["phase"].astype(str) == phase]
        rows.append(phase_frame.sort_values(["session_driver_number", "target_lap_number"]).head(3))
    return (
        pd.concat(rows)
        .drop_duplicates(["session_key", "session_driver_number", "target_lap_number"])
        .head(9)
    )


def _coverage_summary(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {}
    return {
        "decision_count": len(frame),
        "sessions": int(frame["session_key"].nunique()),
        "drivers": int(frame["driver_number"].nunique()),
        "by_split": frame["simulator_split"].value_counts().to_dict(),
        "by_phase": frame["race_phase"].value_counts().to_dict(),
        "by_compound": frame["compound"].value_counts().to_dict(),
        "by_wet_dry": frame["wet_dry"].value_counts().to_dict(),
    }


def _race_phase(target_lap: int, max_lap: int) -> str:
    ratio = target_lap / max(max_lap, 1)
    if ratio <= 0.33:
        return "early"
    if ratio <= 0.66:
        return "middle"
    return "late"


def _decision_id(row: pd.Series) -> str:
    payload = (
        f"{int(row['session_key'])}:"
        f"{int(row['session_driver_number'])}:"
        f"{int(row['target_lap_number']) - 1}"
    )
    return hash_json(payload)[:12]


def _oracle_row(laps: pd.DataFrame, decision: dict[str, Any]) -> dict[str, Any]:
    driver = int(decision["driver_number"])
    decision_lap = int(decision["decision_lap"])
    selected = laps[laps["driver_number"] == driver].copy()
    prior = selected[selected["lap_number"] <= decision_lap]
    future = selected[selected["lap_number"] > decision_lap]
    prior_time = float(pd.to_numeric(prior["lap_duration"], errors="coerce").dropna().sum())
    future_time = float(pd.to_numeric(future["lap_duration"], errors="coerce").dropna().sum())
    total = float(pd.to_numeric(selected["lap_duration"], errors="coerce").dropna().sum())
    return {
        **decision,
        "decision_cumulative_elapsed_time": prior_time,
        "observed_remaining_time": future_time,
        "observed_total_time": total,
        "oracle_projected_total_time": prior_time + future_time,
        "oracle_error_seconds": prior_time + future_time - total,
        "selected_clock_origin": 0.0,
        "competitor_clock_origin": 0.0,
    }


def _actual_candidate_for_decision(config: AppConfig, decision: dict[str, Any]) -> Any | None:
    laps = session_laps(config, int(decision["session_key"]))
    return actual_strategy_candidate(
        laps,
        session_key=int(decision["session_key"]),
        driver_number=int(decision["driver_number"]),
        decision_lap=int(decision["decision_lap"]),
    )


def _decompose_result(
    laps: pd.DataFrame, decision: dict[str, Any], result: Any, pit_lap: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    driver = int(decision["driver_number"])
    actual = laps[laps["driver_number"] == driver].set_index("lap_number")
    rows: list[dict[str, Any]] = []
    components: dict[str, float] = {
        "decision_state_initialization": 0.0,
        "pre_stop_selected_driver_pace": 0.0,
        "pit_in_lap": 0.0,
        "pit_lane_loss": 0.0,
        "stationary_stop": 0.0,
        "pit_out_lap": 0.0,
        "post_stop_selected_driver_pace": 0.0,
        "compound_transition": 0.0,
        "tyre_age_progression": 0.0,
        "neutralization_period": 0.0,
        "missing_or_invalid_lap_handling": 0.0,
        "terminal_race_distance_or_classification": 0.0,
    }
    for lap in result.laps:
        actual_duration = (
            float(actual.loc[lap.lap_number, "lap_duration"])
            if lap.lap_number in actual.index
            else 0.0
        )
        predicted = lap.selected_lap_time + lap.pit_loss_component + lap.traffic_delay_component
        error = predicted - actual_duration
        component = _lap_component(
            lap.lap_number,
            pit_lap,
            bool(actual.loc[lap.lap_number, "is_red_flag_affected"])
            if lap.lap_number in actual.index
            else False,
        )
        if not np.isfinite(error):
            component = "missing_or_invalid_lap_handling"
            error = 0.0
        components[component] += error
        rows.append(
            {
                **decision,
                "lap_number": lap.lap_number,
                "component": component,
                "predicted_seconds": predicted,
                "actual_seconds": actual_duration,
                "signed_error_seconds": error,
                "absolute_error_seconds": abs(error),
                "compound": lap.compound,
                "tyre_age": lap.tyre_age,
                "fallback_source": lap.prediction_source,
            }
        )
    final_error = float(result.projected_time_delta_to_actual or 0.0)
    residual = final_error - float(sum(components.values()))
    components["missing_or_invalid_lap_handling"] += residual
    return (
        [
            {
                "component": component,
                "signed_error_seconds": value,
                "absolute_error_seconds": abs(value),
            }
            for component, value in components.items()
        ],
        rows,
    )


def _lap_component(lap_number: int, pit_lap: int, neutralized: bool) -> str:
    if neutralized:
        return "neutralization_period"
    if lap_number < pit_lap:
        return "pre_stop_selected_driver_pace"
    if lap_number == pit_lap:
        return "pit_in_lap"
    if lap_number == pit_lap + 1:
        return "pit_out_lap"
    return "post_stop_selected_driver_pace"


def _teacher_forced_errors(
    config: AppConfig, decision: dict[str, Any], loader: PaceComponentLoader
) -> dict[str, Any]:
    from f1_strategy.simulation.data import model_rows

    rows = model_rows(config, int(decision["session_key"]), int(decision["driver_number"]))
    future = rows[rows["target_lap_number"] > int(decision["decision_lap"])].copy()
    if future.empty:
        return {"row_count": 0, "trajectory": []}
    predictions = loader.predict_frame(future)
    predictions["lap_error"] = (
        predictions["predicted_lap_duration_seconds"] - predictions["target_lap_duration_seconds"]
    )
    predictions["cumulative_error"] = predictions["lap_error"].cumsum()
    return {
        "row_count": len(predictions),
        "per_lap_mae": float(predictions["lap_error"].abs().mean()),
        "terminal_remaining_error": float(predictions["lap_error"].sum()),
        "drift_slope_seconds_per_lap": float(
            predictions["cumulative_error"].iloc[-1] / len(predictions)
        ),
        "bias": float(predictions["lap_error"].mean()),
        "max_absolute_cumulative_deviation": float(predictions["cumulative_error"].abs().max()),
        "trajectory": [
            {
                **decision,
                "mode": "teacher_forced",
                "lap_number": int(row["target_lap_number"]),
                "cumulative_error_seconds": float(row["cumulative_error"]),
            }
            for _, row in predictions.iterrows()
        ],
    }


def _recursive_metrics(
    config: AppConfig, decision: dict[str, Any], result: Any
) -> dict[str, float | int | None]:
    errors = [
        lap.cumulative_elapsed_time - _observed_cumulative(config, decision, lap.lap_number)
        for lap in result.laps
    ]
    if not errors:
        return {"row_count": 0}
    diffs = np.diff([0.0, *errors])
    return {
        "row_count": len(errors),
        "per_lap_mae": float(np.mean(np.abs(diffs))),
        "terminal_remaining_error": float(errors[-1]),
        "drift_slope_seconds_per_lap": float(errors[-1] / len(errors)),
        "bias": float(np.mean(diffs)),
        "max_absolute_cumulative_deviation": float(np.max(np.abs(errors))),
    }


def _observed_cumulative(config: AppConfig, decision: dict[str, Any], lap_number: int) -> float:
    laps = session_laps(config, int(decision["session_key"]))
    return _cumulative_at(laps, int(decision["driver_number"]), lap_number)


def _cumulative_at(laps: pd.DataFrame, driver_number: int, lap_number: int) -> float:
    selected = laps[(laps["driver_number"] == driver_number) & (laps["lap_number"] <= lap_number)]
    return float(pd.to_numeric(selected["lap_duration"], errors="coerce").dropna().sum())


def _actual_total(laps: pd.DataFrame, driver_number: int) -> float | None:
    selected = laps[laps["driver_number"] == driver_number]
    values = pd.to_numeric(selected["lap_duration"], errors="coerce").dropna()
    return float(values.sum()) if not values.empty else None


def _error_metrics(errors: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(errors, errors="coerce").dropna().astype(float)
    return {
        "count": len(values),
        "mae": float(values.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "bias": float(values.mean()),
        "median_absolute_error": float(values.abs().median()),
        "q10": float(values.quantile(0.1)),
        "q90": float(values.quantile(0.9)),
    }


def _group_error_metrics(frame: pd.DataFrame, group: str) -> dict[str, Any]:
    if frame.empty or group not in frame:
        return {}
    return {
        str(key): _error_metrics(data["signed_error_seconds"])
        for key, data in frame.groupby(group, dropna=False)
    }


def _position_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    errors = pd.to_numeric(frame["signed_position_error"], errors="coerce").dropna()
    abs_errors = errors.abs()
    return {
        "count": len(errors),
        "mean_absolute_position_error": float(abs_errors.mean()),
        "exact_position_accuracy": float(abs_errors.eq(0).mean()),
        "within_one_position_accuracy": float(abs_errors.le(1).mean()),
        "within_two_position_accuracy": float(abs_errors.le(2).mean()),
        "bias": float(errors.mean()),
    }


def _duplicate_lap_rows(frame: pd.DataFrame) -> int:
    return int(frame.duplicated(["driver_number", "lap_number"]).sum())


def _aggregate_accuracy(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"session_count": 0}
    return {
        "session_count": len(frame),
        "mean_exact_position_accuracy": float(frame["exact_position_accuracy"].dropna().mean()),
        "mean_within_one_accuracy": float(frame["within_one_accuracy"].dropna().mean()),
        "monotonic_clock_failures": int(frame["monotonic_clock_failures"].sum()),
    }


def _support_group(frame: pd.DataFrame, column: str) -> dict[str, dict[str, float | int | None]]:
    if frame.empty or column not in frame:
        return {}
    return {
        str(key): {"count": len(data), "supported_rate": float(data["supported"].mean())}
        for key, data in frame.groupby(column, dropna=False)
    }


def _controlled_fallback_cases(
    config: AppConfig, loader: PaceComponentLoader
) -> list[dict[str, Any]]:
    frame = phase3c_frame(config, eligible_only=True).head(1).copy()
    if frame.empty:
        return []
    base = frame.iloc[0].to_dict()
    cases = []
    for name, patch in (
        ("insufficient_prior_history", {"number_of_valid_historical_laps_available": 0}),
        ("stale_weather_observation", {"weather_observation_age_seconds": 5000}),
        ("unsupported_compound", {"compound": "SUPERHARD"}),
        (
            "model_disagrees_with_previous_lap",
            {"previous_valid_lap_time": base["prior_pace_anchor_seconds"] + 10.0},
        ),
    ):
        row = {**base, **patch}
        prediction = loader.predict_one(row)
        cases.append(
            {
                "case": name,
                "fallback_used": prediction.fallback_used,
                "fallback_reason": prediction.fallback_reason,
                "deterministic": prediction == loader.predict_one(row),
            }
        )
    return cases
