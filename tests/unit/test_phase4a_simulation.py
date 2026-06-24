from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from f1_strategy.config.settings import AppConfig
from f1_strategy.simulation.artifacts import config_hash, sha256_path
from f1_strategy.simulation.contracts import StrategyCandidate
from f1_strategy.simulation.pace_loader import PaceArtifactError, PaceComponentLoader
from f1_strategy.simulation.pit_loss import estimate_pit_loss, robust_pit_loss
from f1_strategy.simulation.replay import build_competitor_replay, reconstruct_position
from f1_strategy.simulation.rules import candidate_id, validate_candidate
from f1_strategy.simulation.simulator import _uncertainty_summary, _update_recursive_features


def simulation_config(tmp_path: Path, model_run_dir: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "corpus": {
                "seasons": [2023, 2024],
                "session_type": "Race",
                "max_sessions": 36,
            },
            "openf1": {"api_base_url": "https://api.openf1.org/v1"},
            "paths": {
                "raw_dir": tmp_path / "raw",
                "processed_dir": tmp_path / "processed",
                "warehouse_dir": tmp_path / "warehouse",
            },
            "simulation": {
                "model_run_dir": model_run_dir,
                "output_dir": tmp_path / "simulator",
                "environment_mode": "historical_replay",
            },
        }
    )


def test_phase3c_loader_clean_process_validation(
    tmp_path: Path, phase3c_artifact_dir: Path
) -> None:
    config = simulation_config(tmp_path, phase3c_artifact_dir)
    loader = PaceComponentLoader(config)
    report = loader.validate_clean_process()
    assert report["passed"] is True
    assert report["model_checksum"] == sha256_path(loader.model_path)
    assert len(loader.features) == 31


def test_artifact_checksum_failure_is_detectable(
    tmp_path: Path, phase3c_artifact_dir: Path
) -> None:
    source = phase3c_artifact_dir
    copied = tmp_path / "tampered"
    shutil.copytree(source, copied)
    original = sha256_path(copied / "phase3c_model.joblib")
    with (copied / "phase3c_model.joblib").open("ab") as file:
        file.write(b"tamper")
    assert sha256_path(copied / "phase3c_model.joblib") != original
    config = simulation_config(tmp_path, copied)
    with pytest.raises(PaceArtifactError, match="checksum mismatch"):
        PaceComponentLoader(config)


def test_deterministic_candidate_ids() -> None:
    first = candidate_id(9507, 1, 25, "HARD")
    second = candidate_id(9507, 1, 25, "hard")
    different = candidate_id(9507, 1, 26, "HARD")
    assert first == second
    assert first != different


def test_strategy_rule_validation_rejects_unsupported_conditions() -> None:
    candidate = StrategyCandidate(candidate_id="c1", pit_lap=4, next_compound="INTERMEDIATE")
    checked = validate_candidate(
        candidate,
        decision_lap=3,
        max_lap=50,
        current_compound="MEDIUM",
        minimum_stint_length=5,
        supported_compounds={"SOFT", "MEDIUM", "HARD"},
        dry_scope=True,
    )
    assert checked.valid is False
    assert checked.unsupported_reason == "minimum_stint_length_not_met"


def test_pit_loss_excludes_selected_driver_future_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = pd.DataFrame(
        [
            {
                "session_key": 1,
                "driver_number": 44,
                "pit_lap": 20,
                "estimated_total_race_time_loss": 99.0,
                "circuit_key": 10,
            },
            {
                "session_key": 1,
                "driver_number": 1,
                "pit_lap": 19,
                "estimated_total_race_time_loss": 21.0,
                "circuit_key": 10,
            },
            {
                "session_key": 1,
                "driver_number": 16,
                "pit_lap": 22,
                "estimated_total_race_time_loss": 23.0,
                "circuit_key": 10,
            },
        ]
    )
    monkeypatch.setattr("f1_strategy.simulation.pit_loss.pit_events", lambda _: events)
    estimate = estimate_pit_loss(
        simulation_config(tmp_path, tmp_path / "unused-model"),
        session_key=1,
        driver_number=44,
        decision_lap=10,
    )
    assert estimate.estimate_seconds == 22.0
    assert estimate.excluded_driver_number == 44


def test_pit_loss_fallback_hierarchy_uses_global_when_needed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = pd.DataFrame(
        [
            {
                "session_key": 9,
                "driver_number": 1,
                "pit_lap": 20,
                "estimated_total_race_time_loss": 20.0,
                "circuit_key": 99,
            }
        ]
    )
    monkeypatch.setattr("f1_strategy.simulation.pit_loss.pit_events", lambda _: events)
    estimate = estimate_pit_loss(
        simulation_config(tmp_path, tmp_path / "unused-model"),
        session_key=1,
        driver_number=44,
        decision_lap=10,
    )
    assert estimate.source_level == "global_historical"
    assert estimate.estimate_seconds == 20.0


def test_recursive_feature_update_progresses_tyre_and_history(
    tmp_path: Path, phase3c_artifact_dir: Path
) -> None:
    config = simulation_config(tmp_path, phase3c_artifact_dir)
    loader = PaceComponentLoader(config)
    base = pd.Series(
        {
            "prior_pace_anchor_seconds": 90.0,
            "previous_valid_lap_time": 91.0,
            "target_lap_number": 12,
            "laps_remaining_before_target_lap": 40,
        }
    )
    updated = _update_recursive_features(
        base,
        loader=loader,
        lap_number=13,
        max_lap=50,
        compound="HARD",
        tyre_age=3,
        stint_number=2,
        prior_valid_laps=[90.0, 91.0, 92.0],
        previous_pit_in=False,
        previous_pit_out=True,
        previous_position_change=-1,
    )
    assert updated["compound"] == "HARD"
    assert updated["tyre_age_at_target_lap"] == 3
    assert updated["stint_number"] == 2
    assert updated["prior_pace_anchor_seconds"] == 91.0
    assert updated["previous_lap_was_pit_out"] is True


def test_competitor_replay_and_position_reconstruction() -> None:
    laps = pd.DataFrame(
        {
            "driver_number": [1, 2, 2, 3, 3],
            "lap_number": [1, 1, 2, 1, 2],
            "lap_duration": [90.0, 91.0, 92.0, 89.0, 93.0],
            "dns": [False, False, False, False, False],
            "dnf": [False, False, False, False, False],
            "is_red_flag_affected": [False, False, False, False, False],
            "is_pit_in_lap": [False, False, False, False, False],
        }
    )
    replay = build_competitor_replay(laps, selected_driver_number=1, decision_lap=1)
    snapshot = reconstruct_position(replay, lap_number=2, selected_elapsed_time=183.5)
    assert snapshot.projected_position == 3
    assert snapshot.valid_competitor_count == 2


def test_uncertainty_draws_are_deterministic(tmp_path: Path, phase3c_artifact_dir: Path) -> None:
    config = simulation_config(tmp_path, phase3c_artifact_dir)
    loader = PaceComponentLoader(config)
    first = _uncertainty_summary(config, 5000.0, loader)
    second = _uncertainty_summary(config, 5000.0, loader)
    assert first == second
    assert first["draw_count"] == config.simulation.uncertainty_draws


def test_configuration_hash_changes_with_locked_policy(tmp_path: Path) -> None:
    config = simulation_config(tmp_path, tmp_path / "unused-model")
    changed = simulation_config(tmp_path, tmp_path / "unused-model")
    changed.simulation.max_fallback_rate = 0.1
    assert config_hash(config) != config_hash(changed)


def test_robust_pit_loss_uses_median_and_iqr() -> None:
    median, lower, upper, mad = robust_pit_loss(pd.Series([20.0, 21.0, 22.0, 100.0]))
    assert median == 21.5
    assert lower == 20.75
    assert upper == 41.5
    assert mad == 1.0
