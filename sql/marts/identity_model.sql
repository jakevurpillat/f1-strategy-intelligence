create or replace table dim_driver_global as
with driver_name_sources as (
    select
        lower(trim(coalesce(full_name, first_name || ' ' || last_name, name_acronym))) as source_name_key,
        full_name,
        first_name,
        last_name,
        name_acronym,
        meeting_key
    from src_drivers
    where coalesce(full_name, first_name || ' ' || last_name, name_acronym) is not null
),
driver_names as (
    select
        coalesce(o.canonical_driver_key, s.source_name_key) as reviewed_name_key,
        any_value(coalesce(o.full_name, s.full_name)) as full_name,
        any_value(coalesce(o.first_name, s.first_name)) as first_name,
        any_value(coalesce(o.last_name, s.last_name)) as last_name,
        any_value(coalesce(o.name_acronym, s.name_acronym)) as name_acronym,
        count(distinct meeting_key) as observed_meeting_count
    from driver_name_sources s
    left join src_driver_overrides o
        on s.source_name_key = lower(trim(o.source_name_key))
    group by reviewed_name_key
),
grid_only_numbers as (
    select distinct
        'grid_only_unknown_' || cast(sg.driver_number as varchar) as reviewed_name_key,
        null as full_name,
        null as first_name,
        null as last_name,
        null as name_acronym,
        1 as observed_meeting_count
    from src_starting_grid sg
    left join src_drivers d
        on sg.meeting_key = d.meeting_key
        and sg.driver_number = d.driver_number
    where d.driver_number is null
)
select
    md5(reviewed_name_key) as driver_id,
    reviewed_name_key,
    cast(full_name as varchar) as full_name,
    cast(first_name as varchar) as first_name,
    cast(last_name as varchar) as last_name,
    cast(name_acronym as varchar) as name_acronym,
    cast(observed_meeting_count as integer) as observed_meeting_count,
    reviewed_name_key like 'grid_only_unknown_%' as requires_identity_review
from driver_names
union all
select
    md5(reviewed_name_key) as driver_id,
    reviewed_name_key,
    cast(full_name as varchar) as full_name,
    cast(first_name as varchar) as first_name,
    cast(last_name as varchar) as last_name,
    cast(name_acronym as varchar) as name_acronym,
    cast(observed_meeting_count as integer) as observed_meeting_count,
    true as requires_identity_review
from grid_only_numbers;

create or replace table dim_driver_session as
with driver_source as (
    select
        d.*,
        coalesce(o.canonical_driver_key, lower(trim(coalesce(
            d.full_name,
            d.first_name || ' ' || d.last_name,
            d.name_acronym
        )))) as reviewed_name_key,
        coalesce(t.canonical_team_key, lower(trim(coalesce(d.team_name, 'unknown_team')))) as reviewed_team_key
    from src_drivers d
    left join src_driver_overrides o
        on lower(trim(coalesce(d.full_name, d.first_name || ' ' || d.last_name, d.name_acronym)))
            = lower(trim(o.source_name_key))
    left join src_team_overrides t
        on lower(trim(coalesce(d.team_name, 'unknown_team'))) = lower(trim(t.source_team_name_key))
)
select
    g.driver_id,
    cast(d.meeting_key as integer) as meeting_key,
    cast(d.session_key as integer) as session_key,
    cast(d.driver_number as integer) as driver_number,
    cast(d.team_name as varchar) as team_name,
    md5(d.reviewed_team_key) as team_id,
    cast(d.team_colour as varchar) as team_colour,
    cast(d.full_name as varchar) as full_name,
    cast(d.name_acronym as varchar) as name_acronym,
    false as is_grid_only
from driver_source d
left join dim_driver_global g
    on d.reviewed_name_key = g.reviewed_name_key
union all
select
    md5('grid_only_unknown_' || cast(sg.driver_number as varchar)) as driver_id,
    cast(sg.meeting_key as integer) as meeting_key,
    null as session_key,
    cast(sg.driver_number as integer) as driver_number,
    null as team_name,
    md5('unknown_team') as team_id,
    null as team_colour,
    null as full_name,
    null as name_acronym,
    true as is_grid_only
from src_starting_grid sg
left join src_drivers d
    on sg.meeting_key = d.meeting_key
    and sg.driver_number = d.driver_number
where d.driver_number is null;

create or replace table dim_team_session as
select distinct
    md5(coalesce(t.canonical_team_key, lower(trim(coalesce(d.team_name, 'unknown_team'))))) as team_id,
    cast(d.meeting_key as integer) as meeting_key,
    cast(d.session_key as integer) as session_key,
    cast(coalesce(t.canonical_team_name, d.team_name) as varchar) as team_name,
    cast(d.team_colour as varchar) as team_colour
from src_drivers d
left join src_team_overrides t
    on lower(trim(coalesce(d.team_name, 'unknown_team'))) = lower(trim(t.source_team_name_key));
