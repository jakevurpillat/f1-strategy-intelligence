create or replace table dim_driver_identity as
with known_driver_details as (
    select
        meeting_key,
        driver_number,
        any_value(full_name) as full_name,
        any_value(first_name) as first_name,
        any_value(last_name) as last_name,
        any_value(name_acronym) as name_acronym,
        any_value(team_name) as team_name,
        any_value(team_colour) as team_colour,
        any_value(country_code) as country_code
    from src_drivers
    group by meeting_key, driver_number
),
all_driver_numbers as (
    select meeting_key, driver_number from src_drivers
    union
    select meeting_key, driver_number from src_session_result
    union
    select meeting_key, driver_number from src_starting_grid
)
select
    cast(a.meeting_key as integer) as meeting_key,
    cast(a.driver_number as integer) as driver_number,
    cast(k.full_name as varchar) as full_name,
    cast(k.first_name as varchar) as first_name,
    cast(k.last_name as varchar) as last_name,
    cast(k.name_acronym as varchar) as name_acronym,
    cast(k.team_name as varchar) as team_name,
    cast(k.team_colour as varchar) as team_colour,
    cast(k.country_code as varchar) as country_code,
    k.driver_number is null as is_identity_detail_missing
from all_driver_numbers a
left join known_driver_details k
    on a.meeting_key = k.meeting_key
    and a.driver_number = k.driver_number;
