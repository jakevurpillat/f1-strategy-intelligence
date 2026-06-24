from __future__ import annotations

import duckdb
import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.warehouse.builder import warehouse_path


def session_laps(config: AppConfig, session_key: int) -> pd.DataFrame:
    with duckdb.connect(str(warehouse_path(config)), read_only=True) as connection:
        return connection.execute(
            """
            select
                r.*,
                d.full_name,
                d.team_name,
                s.circuit_key,
                s.circuit_short_name,
                s.year as season,
                m.meeting_name
            from mart_race_state_by_lap r
            left join dim_driver d
                on r.session_key = d.session_key
               and r.driver_number = d.driver_number
            left join dim_session s
                on r.session_key = s.session_key
            left join dim_meeting m
                on r.meeting_key = m.meeting_key
            where r.session_key = ?
            order by r.driver_number, r.lap_number
            """,
            [session_key],
        ).fetch_df()


def model_rows(
    config: AppConfig, session_key: int, driver_number: int | None = None
) -> pd.DataFrame:
    params: list[int] = [session_key]
    sql = """
        select
            m.*,
            d.full_name,
            d.team_name,
            s.circuit_short_name,
            s.date_start_utc as session_date_utc
        from mart_lap_pace_model_dataset m
        left join dim_driver d
            on m.session_key = d.session_key
           and m.session_driver_number = d.driver_number
        left join dim_session s
            on m.session_key = s.session_key
        where m.session_key = ?
        order by m.session_driver_number, m.target_lap_number
        """
    if driver_number is not None:
        params.append(driver_number)
        sql = """
            select
                m.*,
                d.full_name,
                d.team_name,
                s.circuit_short_name,
                s.date_start_utc as session_date_utc
            from mart_lap_pace_model_dataset m
            left join dim_driver d
                on m.session_key = d.session_key
               and m.session_driver_number = d.driver_number
            left join dim_session s
                on m.session_key = s.session_key
            where m.session_key = ?
              and m.session_driver_number = ?
            order by m.session_driver_number, m.target_lap_number
            """
    with duckdb.connect(str(warehouse_path(config)), read_only=True) as connection:
        return connection.execute(sql, params).fetch_df()


def pit_events(config: AppConfig) -> pd.DataFrame:
    with duckdb.connect(str(warehouse_path(config)), read_only=True) as connection:
        return connection.execute(
            """
            select
                p.*,
                s.circuit_key,
                s.circuit_short_name,
                s.year as season
            from mart_pit_stop_analysis p
            left join dim_session s
                on p.session_key = s.session_key
            where estimated_total_race_time_loss is not null
              and estimated_total_race_time_loss > 0
            """
        ).fetch_df()
