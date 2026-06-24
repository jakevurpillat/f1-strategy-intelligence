create or replace table fact_lap as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(lap_number as integer) as lap_number,
    cast(date_start as timestamptz) as date_start_utc,
    cast(lap_duration as double) as lap_duration,
    cast(duration_sector_1 as double) as duration_sector_1,
    cast(duration_sector_2 as double) as duration_sector_2,
    cast(duration_sector_3 as double) as duration_sector_3,
    cast(i1_speed as integer) as i1_speed,
    cast(i2_speed as integer) as i2_speed,
    cast(st_speed as integer) as st_speed,
    cast(is_pit_out_lap as boolean) as is_pit_out_lap
from src_laps;

create or replace table fact_stint as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(stint_number as integer) as stint_number,
    cast(lap_start as integer) as lap_start,
    cast(lap_end as integer) as lap_end,
    cast(compound as varchar) as compound,
    cast(tyre_age_at_start as integer) as tyre_age_at_start,
    cast(_source_row_hash as varchar) as source_row_hash
from src_stints;

create or replace table fact_pit_stop as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(lap_number as integer) as lap_number,
    cast(date as timestamptz) as date_utc,
    cast(lane_duration as double) as lane_duration,
    cast(pit_duration as double) as pit_duration,
    cast(stop_duration as double) as stop_duration,
    cast(_source_row_hash as varchar) as source_row_hash
from src_pit;

create or replace table fact_position as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(date as timestamptz) as date_utc,
    cast(position as integer) as position
from src_position;

create or replace table fact_interval as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(date as timestamptz) as date_utc,
    cast(gap_to_leader as varchar) as gap_to_leader,
    cast(interval as varchar) as interval_to_ahead,
    cast(_source_row_hash as varchar) as source_row_hash
from src_intervals;

create or replace table fact_weather as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(date as timestamptz) as date_utc,
    cast(air_temperature as double) as air_temperature,
    cast(humidity as double) as humidity,
    cast(pressure as double) as pressure,
    cast(rainfall as double) as rainfall,
    cast(track_temperature as double) as track_temperature,
    cast(wind_direction as integer) as wind_direction,
    cast(wind_speed as double) as wind_speed
from src_weather;

create or replace table fact_race_control as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(date as timestamptz) as date_utc,
    cast(category as varchar) as category,
    cast(message as varchar) as message,
    cast(flag as varchar) as flag,
    cast(scope as varchar) as scope,
    cast(sector as integer) as sector,
    cast(driver_number as integer) as driver_number,
    cast(lap_number as integer) as lap_number,
    cast(_source_row_hash as varchar) as source_row_hash
from src_race_control;

create or replace table fact_session_result as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(position as integer) as position,
    cast(classified as boolean) as classified,
    cast(number_of_laps as integer) as number_of_laps,
    cast(dnf as boolean) as dnf,
    cast(dns as boolean) as dns,
    cast(dsq as boolean) as dsq,
    cast(duration as varchar) as duration,
    cast(gap_to_leader as varchar) as gap_to_leader,
    cast(_source_row_hash as varchar) as source_row_hash
from src_session_result;

create or replace table fact_starting_grid as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(position as integer) as position,
    cast(lap_duration as double) as lap_duration,
    cast(_source_row_hash as varchar) as source_row_hash
from src_starting_grid;
