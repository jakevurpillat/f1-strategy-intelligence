create or replace table dim_driver as
select distinct
    cast(session_key as integer) as session_key,
    cast(meeting_key as integer) as meeting_key,
    cast(driver_number as integer) as driver_number,
    cast(broadcast_name as varchar) as broadcast_name,
    cast(full_name as varchar) as full_name,
    cast(first_name as varchar) as first_name,
    cast(last_name as varchar) as last_name,
    cast(name_acronym as varchar) as name_acronym,
    cast(team_name as varchar) as team_name,
    cast(team_colour as varchar) as team_colour,
    cast(headshot_url as varchar) as headshot_url,
    cast(country_code as varchar) as country_code
from src_drivers;
