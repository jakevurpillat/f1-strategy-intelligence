from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PositionSnapshot:
    lap_number: int
    projected_position: int | None
    projected_gap_to_ahead: float | None
    projected_gap_to_behind: float | None
    valid_competitor_count: int


def build_competitor_replay(
    laps: pd.DataFrame, *, selected_driver_number: int, decision_lap: int
) -> pd.DataFrame:
    competitors = laps[laps["driver_number"] != selected_driver_number].copy()
    competitors["trajectory_valid"] = (
        competitors["lap_duration"].notna()
        & ~competitors["dns"].fillna(False)
        & competitors["lap_number"].notna()
    )
    competitors["observed_lap_duration"] = pd.to_numeric(
        competitors["lap_duration"], errors="coerce"
    )
    competitors["observed_pit_loss_effect"] = competitors["is_pit_in_lap"].fillna(False)
    competitors["cumulative_elapsed_time"] = competitors.groupby("driver_number")[
        "observed_lap_duration"
    ].cumsum()
    competitors.loc[~competitors["trajectory_valid"], "cumulative_elapsed_time"] = pd.NA
    competitors["replay_label"] = "observed competitor replay"
    competitors["quality_flags"] = competitors.apply(_quality_flags, axis=1)
    return competitors[competitors["lap_number"] > decision_lap].copy()


def _quality_flags(row: pd.Series) -> str:
    flags: list[str] = []
    if pd.isna(row.get("lap_duration")):
        flags.append("missing_lap_duration")
    if bool(row.get("dnf", False)):
        flags.append("retired_or_not_classified")
    if bool(row.get("is_red_flag_affected", False)):
        flags.append("red_flag_affected")
    return ",".join(flags) if flags else "standard"


def reconstruct_position(
    replay: pd.DataFrame,
    *,
    lap_number: int,
    selected_elapsed_time: float,
) -> PositionSnapshot:
    lap = replay[
        (replay["lap_number"] == lap_number)
        & replay["trajectory_valid"]
        & replay["cumulative_elapsed_time"].notna()
    ].copy()
    if lap.empty:
        return PositionSnapshot(lap_number, None, None, None, 0)
    times = sorted(float(value) for value in lap["cumulative_elapsed_time"].dropna())
    ahead = [value for value in times if value < selected_elapsed_time]
    behind = [value for value in times if value >= selected_elapsed_time]
    position = len(ahead) + 1
    gap_ahead = selected_elapsed_time - max(ahead) if ahead else None
    gap_behind = min(behind) - selected_elapsed_time if behind else None
    return PositionSnapshot(
        lap_number=lap_number,
        projected_position=position,
        projected_gap_to_ahead=gap_ahead,
        projected_gap_to_behind=gap_behind,
        valid_competitor_count=len(times),
    )


def traffic_delay_seconds(scenario: str, snapshot: PositionSnapshot) -> float:
    if scenario == "none" or snapshot.projected_gap_to_ahead is None:
        return 0.0
    if snapshot.projected_gap_to_ahead > 1.5:
        return 0.0
    rates = {"low": 0.03, "moderate": 0.08, "high": 0.15}
    return rates.get(scenario, 0.0)
