create or replace table dim_meeting as
select distinct
    cast(meeting_key as integer) as meeting_key,
    cast(meeting_name as varchar) as meeting_name,
    cast(meeting_official_name as varchar) as meeting_official_name,
    cast(location as varchar) as location,
    cast(country_key as integer) as country_key,
    cast(country_code as varchar) as country_code,
    cast(country_name as varchar) as country_name,
    cast(circuit_key as integer) as circuit_key,
    cast(circuit_short_name as varchar) as circuit_short_name,
    cast(date_start as timestamptz) as date_start_utc,
    cast(gmt_offset as varchar) as gmt_offset,
    cast(year as integer) as year
from src_meetings;
