from __future__ import annotations

import hashlib

import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.simulation.contracts import StrategyCandidate

DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}


def candidate_id(session_key: int, driver_number: int, pit_lap: int, compound: str) -> str:
    payload = f"{session_key}:{driver_number}:{pit_lap}:{compound.upper()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def validate_candidate(
    candidate: StrategyCandidate,
    *,
    decision_lap: int,
    max_lap: int,
    current_compound: str,
    minimum_stint_length: int,
    supported_compounds: set[str],
    dry_scope: bool,
) -> StrategyCandidate:
    reason = None
    if candidate.pit_lap <= decision_lap:
        reason = "pit_lap_not_after_decision_lap"
    elif candidate.pit_lap >= max_lap:
        reason = "pit_lap_beyond_race_finish"
    elif candidate.pit_lap - decision_lap < minimum_stint_length:
        reason = "minimum_stint_length_not_met"
    elif dry_scope and candidate.next_compound not in DRY_COMPOUNDS:
        reason = "wet_compounds_not_supported_in_phase4a_default_scope"
    elif candidate.next_compound not in supported_compounds:
        reason = "compound_without_modeling_support"
    elif current_compound not in supported_compounds:
        reason = "current_compound_without_modeling_support"
    if reason is None:
        return candidate
    return StrategyCandidate(
        candidate_id=candidate.candidate_id,
        pit_lap=candidate.pit_lap,
        next_compound=candidate.next_compound,
        strategy_source=candidate.strategy_source,
        optional_second_pit_lap=candidate.optional_second_pit_lap,
        optional_final_compound=candidate.optional_final_compound,
        valid=False,
        unsupported_reason=reason,
        assumptions=candidate.assumptions,
    )


def actual_strategy_candidate(
    laps: pd.DataFrame,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
) -> StrategyCandidate | None:
    future = laps[(laps["driver_number"] == driver_number) & (laps["lap_number"] > decision_lap)]
    pit_laps = future[future["is_pit_in_lap"].fillna(False)]
    if pit_laps.empty:
        return None
    pit_lap = int(pit_laps["lap_number"].iloc[0])
    after = future[future["lap_number"] > pit_lap]
    compound = (
        str(after["compound"].dropna().iloc[0]) if not after["compound"].dropna().empty else ""
    )
    if not compound:
        return None
    return StrategyCandidate(
        candidate_id=f"actual_{candidate_id(session_key, driver_number, pit_lap, compound)}",
        pit_lap=pit_lap,
        next_compound=compound,
        strategy_source="actual",
        assumptions={"source": "observed selected-driver future pit timing and compound"},
    )


def generate_candidates(
    config: AppConfig,
    laps: pd.DataFrame,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
    current_compound: str,
) -> list[StrategyCandidate]:
    max_lap = int(laps["lap_number"].max())
    supported = set(config.simulation.allowed_next_compounds)
    generated: list[StrategyCandidate] = []
    for pit_lap in range(
        decision_lap + config.simulation.earliest_pit_offset,
        min(max_lap, decision_lap + config.simulation.latest_pit_offset) + 1,
        config.simulation.pit_lap_interval,
    ):
        for compound in config.simulation.allowed_next_compounds:
            candidate = StrategyCandidate(
                candidate_id=candidate_id(session_key, driver_number, pit_lap, compound),
                pit_lap=pit_lap,
                next_compound=compound,
                assumptions={
                    "source": "generated_one_stop_candidate",
                    "environment_mode": config.simulation.environment_mode,
                },
            )
            generated.append(
                validate_candidate(
                    candidate,
                    decision_lap=decision_lap,
                    max_lap=max_lap,
                    current_compound=current_compound,
                    minimum_stint_length=config.simulation.minimum_stint_length,
                    supported_compounds=supported,
                    dry_scope=True,
                )
            )
    if config.simulation.include_actual_strategy:
        actual = actual_strategy_candidate(
            laps,
            session_key=session_key,
            driver_number=driver_number,
            decision_lap=decision_lap,
        )
        if actual is not None:
            generated.insert(0, actual)
    return generated[: config.simulation.maximum_candidate_count]
