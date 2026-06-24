create or replace table dim_session as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(session_name as varchar) as session_name,
    cast(session_type as varchar) as session_type,
    cast(date_start as timestamptz) as date_start_utc,
    cast(date_end as timestamptz) as date_end_utc,
    cast(gmt_offset as varchar) as gmt_offset,
    cast(country_key as integer) as country_key,
    cast(country_code as varchar) as country_code,
    cast(country_name as varchar) as country_name,
    cast(location as varchar) as location,
    cast(circuit_key as integer) as circuit_key,
    cast(circuit_short_name as varchar) as circuit_short_name,
    cast(year as integer) as year
from src_sessions;
