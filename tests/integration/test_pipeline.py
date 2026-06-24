from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from tests.conftest import FixtureOpenF1Client

from f1_strategy.config.endpoints import ENDPOINT_SPECS
from f1_strategy.config.settings import AppConfig
from f1_strategy.ingestion.pipeline import RaceSession, ingest_from_config
from f1_strategy.ingestion.processed import processed_row_counts, read_processed_dataset
from f1_strategy.modeling.dataset import build_model_dataset, validate_model_dataset
from f1_strategy.validation.quality import (
    candidate_key_values,
    logical_dataset_checksum,
    validate_processed,
)
from f1_strategy.warehouse.builder import build_warehouse, warehouse_row_counts
from f1_strategy.warehouse.marts import build_marts, run_mart_tests


def _candidate_sets(config: AppConfig, session: RaceSession) -> dict[str, set[tuple[object, ...]]]:
    values: dict[str, set[tuple[object, ...]]] = {}
    for endpoint, spec in ENDPOINT_SPECS.items():
        frame = read_processed_dataset(
            config.paths.processed_dir,
            session.year,
            session.meeting_key,
            session.session_key,
            endpoint,
        )
        values[endpoint] = candidate_key_values(frame, spec)
    return values


def _checksums(config: AppConfig, session: RaceSession) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for endpoint in ENDPOINT_SPECS:
        frame = read_processed_dataset(
            config.paths.processed_dir,
            session.year,
            session.meeting_key,
            session.session_key,
            endpoint,
        )
        checksums[endpoint] = logical_dataset_checksum(frame)
    return checksums


def _duplicate_counts(config: AppConfig, session: RaceSession) -> dict[str, int]:
    counts: dict[str, int] = {}
    for endpoint, spec in ENDPOINT_SPECS.items():
        frame = read_processed_dataset(
            config.paths.processed_dir,
            session.year,
            session.meeting_key,
            session.session_key,
            endpoint,
        )
        counts[endpoint] = int(frame.duplicated(list(spec.candidate_key), keep=False).sum())
    return counts


def test_complete_pipeline_idempotency(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)

    first_session = ingest_from_config(app_config)
    first_report = validate_processed(app_config, first_session)
    assert first_report.fatal_count == 0
    first_warehouse = build_warehouse(app_config, first_session)

    endpoints = tuple(ENDPOINT_SPECS)
    first_network_calls = FixtureOpenF1Client.call_count
    first_processed_counts = processed_row_counts(
        app_config.paths.processed_dir,
        first_session.year,
        first_session.meeting_key,
        first_session.session_key,
        endpoints,
    )
    first_warehouse_counts = warehouse_row_counts(first_warehouse)
    first_candidate_sets = _candidate_sets(app_config, first_session)
    first_checksums = _checksums(app_config, first_session)
    assert _duplicate_counts(app_config, first_session) == dict.fromkeys(endpoints, 0)

    second_session = ingest_from_config(app_config)
    second_report = validate_processed(app_config, second_session)
    assert second_report.fatal_count == 0
    second_warehouse = build_warehouse(app_config, second_session)

    assert second_session == first_session
    assert FixtureOpenF1Client.call_count == first_network_calls
    assert (
        processed_row_counts(
            app_config.paths.processed_dir,
            second_session.year,
            second_session.meeting_key,
            second_session.session_key,
            endpoints,
        )
        == first_processed_counts
    )
    assert warehouse_row_counts(second_warehouse) == first_warehouse_counts
    assert _candidate_sets(app_config, second_session) == first_candidate_sets
    assert _duplicate_counts(app_config, second_session) == dict.fromkeys(endpoints, 0)
    assert _checksums(app_config, second_session) == first_checksums


def test_duckdb_table_creation(app_config: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    path = build_warehouse(app_config, session)
    with duckdb.connect(str(path), read_only=True) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "select table_name from information_schema.tables where table_schema = 'main'"
            ).fetchall()
        }
    assert {spec.warehouse_table for spec in ENDPOINT_SPECS.values()}.issubset(tables)
    assert "pipeline_metadata" in tables
    assert "dim_driver_identity" in tables


def test_referential_integrity_failure_is_fatal(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    laps_path = (
        app_config.paths.processed_dir
        / "openf1"
        / "year=2023"
        / "meeting_key=1219"
        / "session_key=9165"
        / "laps.parquet"
    )
    laps = pd.read_parquet(laps_path)
    laps.loc[0, "driver_number"] = 999
    laps.to_parquet(laps_path, index=False)
    report = validate_processed(app_config, session)
    assert report.fatal_count >= 1
    assert any(issue.check == "referential_drivers" for issue in report.issues)


def test_pipeline_metadata_table_contains_source_provenance(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    path = build_warehouse(app_config, session)
    with duckdb.connect(str(path), read_only=True) as connection:
        source_names = connection.execute(
            "select distinct source_name from pipeline_metadata"
        ).fetchall()
    assert source_names == [("OpenF1",)]
    assert Path(path).exists()


def test_starting_grid_participant_absent_from_race_results_is_preserved(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    path = build_warehouse(app_config, session)
    with duckdb.connect(str(path), read_only=True) as connection:
        rows = connection.execute(
            """
            select
                sg.driver_number,
                sr.driver_number as result_driver,
                di.is_identity_detail_missing
            from fact_starting_grid sg
            left join fact_session_result sr
                on sg.meeting_key = sr.meeting_key
                and sg.driver_number = sr.driver_number
            left join dim_driver_identity di
                on sg.meeting_key = di.meeting_key
                and sg.driver_number = di.driver_number
            where sg.driver_number = 18
            """
        ).fetchall()
    assert rows == [(18, None, True)]


def test_build_marts_and_mart_quality_checks(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    path = build_warehouse(app_config, session)
    build_marts(app_config)
    results = run_mart_tests(app_config)
    assert all(result.passed for result in results), [
        result for result in results if not result.passed
    ]
    with duckdb.connect(str(path), read_only=True) as connection:
        state_count = connection.execute("select count(*) from mart_race_state_by_lap").fetchone()[
            0
        ]
        lap_count = connection.execute("select count(*) from fact_lap").fetchone()[0]
    assert state_count == lap_count


def test_unmatched_source_stint_is_preserved_in_mart(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    path = build_warehouse(app_config, session)
    build_marts(app_config)
    with duckdb.connect(str(path), read_only=True) as connection:
        row = connection.execute(
            """
            select has_matching_laps, matching_lap_count, summary_available, quality_reason
            from mart_driver_stints
            where session_key = 9165 and driver_number = 22 and stint_number = 1
            """
        ).fetchone()
    assert row == (False, 0, False, "missing_source_lap_range")


def test_model_dataset_leakage_checks(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    FixtureOpenF1Client.reset()
    monkeypatch.setattr("f1_strategy.ingestion.pipeline.OpenF1Client", FixtureOpenF1Client)
    session = ingest_from_config(app_config)
    path = build_warehouse(app_config, session)
    build_marts(app_config)
    build_model_dataset(app_config)
    assert validate_model_dataset(app_config) == []
    with duckdb.connect(str(path), read_only=True) as connection:
        row = connection.execute(
            """
            select
                count(*) filter (
                    where anchor_newest_lap_number >= target_lap_number
                ) as future_anchor_count,
                count(*) filter (
                    where residual_training_eligible
                      and abs(
                        reconstructed_actual_lap_duration_seconds
                        - target_lap_duration_seconds
                      ) > 0.000001
                ) as reconstruction_failure_count,
                count(*) filter (
                    where target_lap_number = 1
                      and prior_pace_anchor_seconds is not null
                ) as first_lap_anchor_count,
                count(*) filter (where residual_training_eligible) as eligible_count,
                count(*) filter (
                    where residual_exclusion_reason = 'anchor_unavailable'
                ) as anchor_unavailable_count
            from mart_lap_pace_model_dataset
            """
        ).fetchone()
    assert row is not None
    assert row[0] == 0
    assert row[1] == 0
    assert row[2] == 0
    assert row[3] == 0
    assert row[4] == 2
