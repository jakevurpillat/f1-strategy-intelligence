from __future__ import annotations

import numpy as np
import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.simulation.contracts import PitLossEstimate
from f1_strategy.simulation.data import pit_events


def robust_pit_loss(values: pd.Series) -> tuple[float, float, float, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if numeric.empty:
        raise ValueError("No valid pit-loss observations.")
    median = float(numeric.median())
    lower = float(numeric.quantile(0.25))
    upper = float(numeric.quantile(0.75))
    mad = float((numeric - median).abs().median())
    return median, lower, upper, mad


def estimate_pit_loss(
    config: AppConfig,
    *,
    session_key: int,
    driver_number: int,
    decision_lap: int,
) -> PitLossEstimate:
    events = pit_events(config)
    events = events[
        ~(
            (events["session_key"] == session_key)
            & (events["driver_number"] == driver_number)
            & (events["pit_lap"] > decision_lap)
        )
    ].copy()
    same_session = events[
        (events["session_key"] == session_key) & (events["driver_number"] != driver_number)
    ]
    source_level = "same_session_other_drivers"
    selected = same_session
    if selected.empty:
        circuit_keys = set(events.loc[events["session_key"] == session_key, "circuit_key"].dropna())
        selected = events[events["circuit_key"].isin(circuit_keys)]
        source_level = "same_circuit_historical"
    if selected.empty:
        selected = events
        source_level = "global_historical"
    if selected.empty:
        return PitLossEstimate(
            estimate_seconds=float("nan"),
            source_level="unsupported_no_reference",
            observation_count=0,
            lower_seconds=float("nan"),
            upper_seconds=float("nan"),
            mad_seconds=float("nan"),
            quality_flag="unsupported",
            excluded_driver_number=driver_number,
        )
    values = selected["estimated_total_race_time_loss"]
    median, lower, upper, mad = robust_pit_loss(values)
    count = int(values.notna().sum())
    quality = "standard" if count >= 8 else "limited_support"
    if not np.isfinite(median):
        quality = "unsupported"
    return PitLossEstimate(
        estimate_seconds=median,
        source_level=source_level,
        observation_count=count,
        lower_seconds=lower,
        upper_seconds=upper,
        mad_seconds=mad,
        quality_flag=quality,
        excluded_driver_number=driver_number,
    )
