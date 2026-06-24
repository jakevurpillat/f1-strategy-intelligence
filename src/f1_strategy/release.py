from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from f1_strategy.config.settings import AppConfig
from f1_strategy.simulation.artifacts import (
    git_commit,
    git_dirty,
    hash_json,
    sha256_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures" / "openf1"
RELEASE_DIR = PROJECT_ROOT / "docs" / "release"
SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9_\-.]{20,}"),
]
DISALLOWED_CLAIMS = [
    "optimal strategy recommender",
    "production-ready simulator",
    "accurate optimal-strategy",
    "predictive of real strategy outcomes",
]


def run_demo() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="f1_strategy_demo_") as temp_name:
        temp_dir = Path(temp_name)
        warehouse = temp_dir / "demo.duckdb"
        fixtures = _load_fixtures()
        validation = _validate_fixture_shapes(fixtures)
        _build_demo_warehouse(warehouse, fixtures)
        summary = _demo_summary(warehouse)
    print("F1 Strategy demo completed without live API access.")
    print(f"Fixture endpoints: {', '.join(sorted(fixtures))}")
    print(f"Validation checks: {validation['passed_checks']} passed")
    print(f"Demo warehouse tables: {', '.join(summary['tables'])}")
    print(f"Clean laps: {summary['clean_lap_count']}")
    print(f"Model sample rows: {summary['model_sample_count']}")
    print(f"Baseline MAE seconds: {summary['baseline_mae_seconds']:.6f}")
    return {"validation": validation, "summary": summary}


def verify_release(config: AppConfig) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.append(_check_required_docs())
    checks.append(_check_mermaid_blocks())
    checks.append(_check_configs())
    checks.append(_check_demo())
    checks.append(_check_no_generated_data_tracked())
    checks.append(_check_no_secret_like_values())
    checks.append(_check_no_machine_specific_paths())
    checks.append(_check_approved_claims())
    checks.append(_check_artifact_metrics())
    checks.append(_check_readme_cli_commands())
    checks.append(_check_artifact_validation())
    failures = [check for check in checks if not check["passed"]]
    manifest_path = write_release_manifest(
        config,
        test_status={
            "verify_release": "passed" if not failures else "failed",
            "failure_count": len(failures),
        },
    )
    manifest_relative = str(manifest_path.relative_to(PROJECT_ROOT))
    report = {
        "passed": not failures,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_path": manifest_relative,
        "checks": checks,
    }
    path = RELEASE_DIR / "release_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if failures:
        for failure in failures:
            print(f"FAIL {failure['name']}: {failure['detail']}")
    else:
        print(f"Release verification passed. Manifest: {manifest_relative}")
    return report


def write_release_manifest(config: AppConfig, test_status: dict[str, Any] | None = None) -> Path:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python_version": sys.version,
        "uv_version": _uv_version(),
        "uv_lock_checksum": _checksum_if_exists(PROJECT_ROOT / "uv.lock"),
        "configuration_checksums": _configuration_checksums(),
        "test_status": test_status or {"status": "not_run_by_manifest_command"},
        "validated_artifact_checksums": _validated_artifact_checksums(),
    }
    path = RELEASE_DIR / "release_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved release manifest: {path}")
    return path


def _load_fixtures() -> dict[str, list[dict[str, Any]]]:
    fixtures: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(FIXTURE_ROOT.glob("*.json")):
        fixtures[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    if not fixtures:
        raise FileNotFoundError(f"No demo fixtures found under {FIXTURE_ROOT}")
    return fixtures


def _validate_fixture_shapes(fixtures: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    required = {
        "meetings": {"meeting_key"},
        "sessions": {"session_key", "meeting_key"},
        "drivers": {"session_key", "driver_number"},
        "laps": {"session_key", "driver_number", "lap_number"},
    }
    failures: list[str] = []
    passed = 0
    for endpoint, columns in required.items():
        rows = fixtures.get(endpoint, [])
        if not rows:
            failures.append(f"{endpoint}: empty")
            continue
        missing = columns - set(rows[0])
        if missing:
            failures.append(f"{endpoint}: missing {sorted(missing)}")
        else:
            passed += 1
    return {"passed": not failures, "passed_checks": passed, "failures": failures}


def _build_demo_warehouse(warehouse: Path, fixtures: dict[str, list[dict[str, Any]]]) -> None:
    allowed_endpoints = {
        "drivers",
        "intervals",
        "laps",
        "meetings",
        "pit",
        "position",
        "race_control",
        "session_result",
        "sessions",
        "starting_grid",
        "stints",
        "weather",
    }
    with duckdb.connect(str(warehouse)) as connection:
        for endpoint, rows in fixtures.items():
            if endpoint not in allowed_endpoints:
                raise ValueError(f"Unexpected fixture endpoint: {endpoint}")
            frame = pd.DataFrame(rows)
            connection.register("fixture_frame", frame)
            connection.execute(f"create table raw_{endpoint} as select * from fixture_frame")  # noqa: S608
            connection.unregister("fixture_frame")
        connection.execute(
            """
            create table mart_clean_race_laps as
            select
                session_key,
                driver_number,
                lap_number,
                lap_duration,
                case when lap_duration is not null and lap_duration > 0 then true else false end
                    as is_clean_lap
            from raw_laps
            """
        )
        connection.execute(
            """
            create table mart_lap_pace_model_dataset as
            select
                session_key,
                driver_number as session_driver_number,
                lap_number as target_lap_number,
                lap_duration as target_lap_duration_seconds,
                lag(lap_duration) over (
                    partition by session_key, driver_number order by lap_number
                ) as previous_valid_lap_time
            from mart_clean_race_laps
            """
        )
        connection.execute(
            """
            create table demo_baseline_predictions as
            select
                *,
                coalesce(previous_valid_lap_time, target_lap_duration_seconds)
                    as predicted_lap_duration_seconds,
                abs(
                    coalesce(previous_valid_lap_time, target_lap_duration_seconds)
                    - target_lap_duration_seconds
                ) as absolute_error_seconds
            from mart_lap_pace_model_dataset
            """
        )


def _demo_summary(warehouse: Path) -> dict[str, Any]:
    with duckdb.connect(str(warehouse), read_only=True) as connection:
        tables = [
            str(row[0])
            for row in connection.execute(
                "select table_name from information_schema.tables order by table_name"
            ).fetchall()
        ]
        clean_laps = connection.execute(
            "select count(*) from mart_clean_race_laps where is_clean_lap"
        ).fetchone()
        model_rows = connection.execute(
            "select count(*) from mart_lap_pace_model_dataset"
        ).fetchone()
        baseline_mae = connection.execute(
            "select avg(absolute_error_seconds) from demo_baseline_predictions"
        ).fetchone()
    return {
        "tables": tables,
        "clean_lap_count": int(clean_laps[0] if clean_laps is not None else 0),
        "model_sample_count": int(model_rows[0] if model_rows is not None else 0),
        "baseline_mae_seconds": float(
            baseline_mae[0] if baseline_mae is not None and baseline_mae[0] is not None else 0.0
        ),
    }


def _check_required_docs() -> dict[str, Any]:
    required = [
        "README.md",
        "docs/case_study.md",
        "docs/phase4c_component_validation.md",
        "docs/phase4c_component_readiness_decision.md",
        "docs/release/warning_audit.md",
        "docs/release/github_presentation.md",
    ]
    missing = [path for path in required if not (PROJECT_ROOT / path).exists()]
    return _check("required_documentation", not missing, f"missing={missing}")


def _check_mermaid_blocks() -> dict[str, Any]:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    count = readme.count("```mermaid")
    return _check("mermaid_blocks_present", count >= 4, f"mermaid_block_count={count}")


def _check_configs() -> dict[str, Any]:
    configs = sorted((PROJECT_ROOT / "configs").glob("*.yaml"))
    return _check("configuration_examples_exist", bool(configs), f"count={len(configs)}")


def _check_demo() -> dict[str, Any]:
    try:
        result = run_demo()
    except Exception as exc:  # pragma: no cover - release command reports detail
        return _check("fixture_demo", False, str(exc))
    return _check("fixture_demo", bool(result["validation"]["passed"]), "demo completed")


def _check_no_generated_data_tracked() -> dict[str, Any]:
    tracked = _command_output(["git", "ls-files"]).splitlines()
    generated = [
        path
        for path in tracked
        if path.startswith(("data/raw/", "data/processed/", "data/warehouse/", ".venv/"))
        and not path.endswith(".gitkeep")
    ]
    return _check("no_generated_data_tracked", not generated, f"tracked={generated[:10]}")


def _check_no_secret_like_values() -> dict[str, Any]:
    offenders: list[str] = []
    for path in _tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            offenders.append(str(path.relative_to(PROJECT_ROOT)))
    return _check("no_secret_like_values", not offenders, f"offenders={offenders[:10]}")


def _check_no_machine_specific_paths() -> dict[str, Any]:
    patterns = (
        "/" + "Users/",
        "/" + "private/var/",
        "/" + "var/folders/",
        "drive" + "-to-survive",
    )
    offenders: list[str] = []
    for path in _tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(pattern in text for pattern in patterns):
            offenders.append(str(path.relative_to(PROJECT_ROOT)))
    return _check("no_machine_specific_paths", not offenders, f"offenders={offenders[:10]}")


def _check_approved_claims() -> dict[str, Any]:
    offenders: list[str] = []
    for path in [PROJECT_ROOT / "README.md", *sorted((PROJECT_ROOT / "docs").glob("*.md"))]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").lower()
        if any(claim in text for claim in DISALLOWED_CLAIMS):
            offenders.append(str(path.relative_to(PROJECT_ROOT)))
    return _check("approved_model_and_simulator_claims", not offenders, f"offenders={offenders}")


def _check_artifact_metrics() -> dict[str, Any]:
    snapshot = PROJECT_ROOT / "docs/release/release_metrics.json"
    required = [
        PROJECT_ROOT
        / "data/warehouse/model_artifacts/phase3c/20260624T054123Z_fresh_holdout/"
        / "fresh_holdout_evaluation_report.json",
        PROJECT_ROOT / "data/warehouse/simulator_artifacts/phase4c/component_gate_report.json",
        PROJECT_ROOT
        / "data/warehouse/simulator_artifacts/phase4c/frozen_model_feature_parity.json",
    ]
    if snapshot.exists():
        data = json.loads(snapshot.read_text(encoding="utf-8"))
        required_keys = {"data_engineering", "modeling", "simulator_diagnostics"}
        missing_keys = sorted(required_keys - set(data))
        return _check(
            "referenced_artifact_metrics_exist",
            not missing_keys,
            f"snapshot={snapshot.relative_to(PROJECT_ROOT)} missing_keys={missing_keys}",
        )
    missing = [str(path) for path in required if not path.exists()]
    return _check("referenced_artifact_metrics_exist", not missing, f"missing={missing}")


def _check_readme_cli_commands() -> dict[str, Any]:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    commands = sorted(set(re.findall(r"uv run f1-strategy ([a-z0-9-]+)", readme)))
    help_text = _command_output([sys.executable, "-m", "f1_strategy.cli", "--help"])
    missing = [command for command in commands if command not in help_text]
    return _check(
        "readme_cli_commands_exist", not missing, f"commands={len(commands)} missing={missing}"
    )


def _check_artifact_validation() -> dict[str, Any]:
    snapshot = PROJECT_ROOT / "docs/release/release_metrics.json"
    paths = [
        PROJECT_ROOT
        / "data/warehouse/model_artifacts/phase3c/20260624T054123Z_fresh_holdout/"
        / "phase3c_artifact_validation.json",
        PROJECT_ROOT
        / "data/warehouse/simulator_artifacts/phase4c/phase4c_artifact_validation.json",
    ]
    if not all(path.exists() for path in paths) and snapshot.exists():
        data = json.loads(snapshot.read_text(encoding="utf-8"))
        passed = bool(data.get("modeling", {}).get("serialization_validation_passed")) and bool(
            data.get("simulator_diagnostics", {}).get("frozen_model_parity_passed")
        )
        return _check(
            "clean_artifact_validation",
            passed,
            "using committed release metric snapshot; live ignored artifacts absent",
        )
    failures = []
    for path in paths:
        if not path.exists():
            failures.append(f"missing:{path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("passed", False):
            failures.append(f"not_passed:{path}")
    return _check("clean_artifact_validation", not failures, f"failures={failures}")


def _configuration_checksums() -> dict[str, str]:
    checksums = {}
    for path in sorted((PROJECT_ROOT / "configs").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        checksums[str(path.relative_to(PROJECT_ROOT))] = hash_json(raw)
    return checksums


def _validated_artifact_checksums() -> dict[str, str]:
    paths = [
        PROJECT_ROOT / "docs/release/release_metrics.json",
        PROJECT_ROOT
        / "data/warehouse/model_artifacts/phase3c/20260624T054123Z_fresh_holdout/"
        / "phase3c_artifact_validation.json",
        PROJECT_ROOT
        / "data/warehouse/simulator_artifacts/phase4c/phase4c_artifact_validation.json",
        PROJECT_ROOT / "data/warehouse/simulator_artifacts/phase4c/component_gate_report.json",
    ]
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_path(path) for path in paths if path.exists()
    }


def _tracked_text_files() -> list[Path]:
    paths = []
    for item in _command_output(["git", "ls-files"]).splitlines():
        path = PROJECT_ROOT / item
        if path.suffix.lower() in {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json"}:
            paths.append(path)
    return paths


def _checksum_if_exists(path: Path) -> str | None:
    return sha256_path(path) if path.exists() else None


def _uv_version() -> str:
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.exists():
        return _command_output([str(local_uv), "--version"])
    return _command_output(["uv", "--version"])


def _command_output(command: list[str]) -> str:
    executable = shutil.which(command[0]) or command[0]
    resolved = [executable, *command[1:]]
    return subprocess.run(  # noqa: S603
        resolved,
        check=True,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    ).stdout.strip()


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": passed, "detail": detail}
