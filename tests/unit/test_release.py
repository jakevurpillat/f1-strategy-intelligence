from __future__ import annotations

import json
from pathlib import Path

from f1_strategy.release import _check_no_machine_specific_paths, run_demo


def test_offline_demo_uses_fixtures_and_builds_sample_outputs() -> None:
    result = run_demo()
    assert result["validation"]["passed"] is True
    assert result["summary"]["clean_lap_count"] > 0
    assert "mart_lap_pace_model_dataset" in result["summary"]["tables"]


def test_release_metrics_snapshot_contains_required_sections() -> None:
    metrics = json.loads(Path("docs/release/release_metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"data_engineering", "modeling", "simulator_diagnostics"}
    assert metrics["simulator_diagnostics"]["readiness_decision"] == (
        "stop_before_strategy_ranking"
    )


def test_release_verification_uses_relative_manifest_path() -> None:
    verification = json.loads(
        Path("docs/release/release_verification.json").read_text(encoding="utf-8")
    )
    assert verification["manifest_path"] == "docs/release/release_manifest.json"
    assert "/" + "Users/" not in json.dumps(verification)


def test_release_guard_rejects_machine_specific_paths() -> None:
    check = _check_no_machine_specific_paths()
    assert check["passed"] is True, check["detail"]
