create or replace table mart_race_control_periods as
with classified as (
    select
        session_key,
        meeting_key,
        date_utc as start_timestamp,
        case
            when upper(coalesce(message, '') || ' ' || coalesce(flag, '')) like '%VIRTUAL SAFETY CAR DEPLOYED%'
                or upper(coalesce(message, '') || ' ' || coalesce(flag, '')) like '%VIRTUAL SAFETY CAR END%'
                or upper(coalesce(flag, '')) = 'VSC' then 'VIRTUAL_SAFETY_CAR'
            when upper(coalesce(message, '') || ' ' || coalesce(flag, '')) like '%SAFETY CAR DEPLOYED%'
                or upper(coalesce(message, '') || ' ' || coalesce(flag, '')) like '%SAFETY CAR IN THIS LAP%'
                or upper(coalesce(message, '') || ' ' || coalesce(flag, '')) like '%SAFETY CAR END%'
                or upper(coalesce(flag, '')) = 'SC' then 'SAFETY_CAR'
            when upper(coalesce(category, '') || ' ' || coalesce(message, '') || ' ' || coalesce(flag, '')) like '%RED%' then 'RED_FLAG'
            when upper(coalesce(flag, '') || ' ' || coalesce(message, '')) like '%YELLOW%' then 'YELLOW_FLAG'
            when upper(coalesce(message, '')) like '%SUSPENDED%' then 'SESSION_SUSPENSION'
            when upper(coalesce(message, '')) like '%RESTART%' then 'SESSION_RESTART'
            else null
        end as period_type,
        category,
        flag,
        message,
        lap_number,
        source_row_hash
    from fact_race_control
),
periods as (
    select
        *,
        lead(start_timestamp) over (
            partition by session_key, period_type
            order by start_timestamp nulls last, source_row_hash
        ) as next_same_type_timestamp
    from classified
    where period_type is not null
)
select
    session_key,
    meeting_key,
    period_type,
    start_timestamp,
    case
        when start_timestamp is null then null
        when upper(message) like '%ENDING%' or upper(message) like '%END%' then start_timestamp
        else next_same_type_timestamp
    end as end_timestamp,
    false as is_direct_boundary_pair,
    string_agg(message, ' | ') over (
        partition by session_key, period_type, coalesce(start_timestamp, timestamp '1970-01-01')
    ) as source_messages,
    case
        when start_timestamp is null then 'low_missing_timestamp'
        when next_same_type_timestamp is null then 'medium_open_ended_point_event'
        else 'medium_inferred_until_next_same_type_event'
    end as quality_flag,
    source_row_hash
from periods;

create or replace table mart_clean_race_laps as
with lap_base as (
    select
        l.meeting_key,
        l.session_key,
        l.driver_number,
        l.lap_number,
        l.date_start_utc as lap_start_timestamp,
        case
            when l.date_start_utc is not null and l.lap_duration is not null
                then l.date_start_utc + l.lap_duration * interval '1 second'
            else null
        end as lap_end_timestamp,
        l.lap_duration,
        l.duration_sector_1,
        l.duration_sector_2,
        l.duration_sector_3,
        s.stint_number,
        s.compound,
        case
            when s.tyre_age_at_start is not null and s.lap_start is not null
                then s.tyre_age_at_start + (l.lap_number - s.lap_start)
            else null
        end as tyre_age,
        exists (
            select 1 from fact_pit_stop p
            where p.session_key = l.session_key
              and p.driver_number = l.driver_number
              and p.lap_number = l.lap_number
        ) as is_pit_in_lap,
        l.is_pit_out_lap,
        l.lap_number = 1 as is_first_lap
    from fact_lap l
    left join lateral (
        select s.*
        from fact_stint s
        where l.session_key = s.session_key
          and l.driver_number = s.driver_number
          and l.lap_number between s.lap_start and s.lap_end
        order by s.stint_number desc, s.source_row_hash
        limit 1
    ) s on true
),
annotated as (
    select
        b.*,
        (
            select p.position from fact_position p
            where p.session_key = b.session_key
              and p.driver_number = b.driver_number
              and p.date_utc is not null
              and b.lap_end_timestamp is not null
              and p.date_utc <= b.lap_end_timestamp
              and p.date_utc >= b.lap_end_timestamp - interval '2 minutes'
            order by p.date_utc desc
            limit 1
        ) as position_at_lap_end,
        (
            select i.interval_to_ahead from fact_interval i
            where i.session_key = b.session_key
              and i.driver_number = b.driver_number
              and i.date_utc is not null
              and b.lap_end_timestamp is not null
              and i.date_utc <= b.lap_end_timestamp
              and i.date_utc >= b.lap_end_timestamp - interval '2 minutes'
            order by i.date_utc desc, i.source_row_hash
            limit 1
        ) as interval_to_car_ahead,
        (
            select i.gap_to_leader from fact_interval i
            where i.session_key = b.session_key
              and i.driver_number = b.driver_number
              and i.date_utc is not null
              and b.lap_end_timestamp is not null
              and i.date_utc <= b.lap_end_timestamp
              and i.date_utc >= b.lap_end_timestamp - interval '2 minutes'
            order by i.date_utc desc, i.source_row_hash
            limit 1
        ) as gap_to_leader,
        (
            select w.air_temperature from fact_weather w
            where w.session_key = b.session_key
              and w.date_utc is not null
              and b.lap_start_timestamp is not null
              and w.date_utc <= b.lap_start_timestamp
              and w.date_utc >= b.lap_start_timestamp - interval '10 minutes'
            order by w.date_utc desc
            limit 1
        ) as air_temperature,
        (
            select w.track_temperature from fact_weather w
            where w.session_key = b.session_key
              and w.date_utc is not null
              and b.lap_start_timestamp is not null
              and w.date_utc <= b.lap_start_timestamp
              and w.date_utc >= b.lap_start_timestamp - interval '10 minutes'
            order by w.date_utc desc
            limit 1
        ) as track_temperature,
        (
            select w.humidity from fact_weather w
            where w.session_key = b.session_key
              and w.date_utc is not null
              and b.lap_start_timestamp is not null
              and w.date_utc <= b.lap_start_timestamp
              and w.date_utc >= b.lap_start_timestamp - interval '10 minutes'
            order by w.date_utc desc
            limit 1
        ) as humidity,
        (
            select w.pressure from fact_weather w
            where w.session_key = b.session_key
              and w.date_utc is not null
              and b.lap_start_timestamp is not null
              and w.date_utc <= b.lap_start_timestamp
              and w.date_utc >= b.lap_start_timestamp - interval '10 minutes'
            order by w.date_utc desc
            limit 1
        ) as pressure,
        (
            select w.wind_speed from fact_weather w
            where w.session_key = b.session_key
              and w.date_utc is not null
              and b.lap_start_timestamp is not null
              and w.date_utc <= b.lap_start_timestamp
              and w.date_utc >= b.lap_start_timestamp - interval '10 minutes'
            order by w.date_utc desc
            limit 1
        ) as wind_speed,
        (
            select w.rainfall from fact_weather w
            where w.session_key = b.session_key
              and w.date_utc is not null
              and b.lap_start_timestamp is not null
              and w.date_utc <= b.lap_start_timestamp
              and w.date_utc >= b.lap_start_timestamp - interval '10 minutes'
            order by w.date_utc desc
            limit 1
        ) as rainfall,
        exists (
            select 1 from mart_race_control_periods r
            where r.session_key = b.session_key
              and r.period_type = 'SAFETY_CAR'
              and (r.start_timestamp is null or b.lap_end_timestamp >= r.start_timestamp)
              and (r.end_timestamp is null or b.lap_start_timestamp <= r.end_timestamp)
        ) as is_safety_car_lap,
        exists (
            select 1 from mart_race_control_periods r
            where r.session_key = b.session_key
              and r.period_type = 'VIRTUAL_SAFETY_CAR'
              and (r.start_timestamp is null or b.lap_end_timestamp >= r.start_timestamp)
              and (r.end_timestamp is null or b.lap_start_timestamp <= r.end_timestamp)
        ) as is_virtual_safety_car_lap,
        exists (
            select 1 from mart_race_control_periods r
            where r.session_key = b.session_key
              and r.period_type in ('RED_FLAG', 'SESSION_SUSPENSION')
              and (r.start_timestamp is null or b.lap_end_timestamp >= r.start_timestamp)
              and (r.end_timestamp is null or b.lap_start_timestamp <= r.end_timestamp)
        ) as is_red_flag_affected
    from lap_base b
)
select
    *,
    not (
        lap_start_timestamp is null
        or lap_duration is null
        or lap_duration < 60
        or lap_duration > 180
        or coalesce(is_pit_in_lap, false)
        or coalesce(is_pit_out_lap, false)
        or coalesce(is_safety_car_lap, false)
        or coalesce(is_virtual_safety_car_lap, false)
        or coalesce(is_red_flag_affected, false)
    ) as is_valid_lap,
    concat_ws(
        ';',
        case when lap_start_timestamp is null then 'missing_lap_start_timestamp' end,
        case when lap_duration is null then 'missing_lap_duration' end,
        case when lap_duration < 60 then 'lap_duration_below_warning_threshold' end,
        case when lap_duration > 180 then 'lap_duration_above_warning_threshold' end,
        case when coalesce(is_pit_in_lap, false) then 'pit_in_lap' end,
        case when coalesce(is_pit_out_lap, false) then 'pit_out_lap' end,
        case when coalesce(is_safety_car_lap, false) then 'safety_car_lap' end,
        case when coalesce(is_virtual_safety_car_lap, false) then 'virtual_safety_car_lap' end,
        case when coalesce(is_red_flag_affected, false) then 'red_flag_or_suspension' end
    ) as invalid_reason
from annotated;

create or replace table mart_driver_stints as
with source_stints as (
    select
        s.meeting_key,
        s.session_key,
        s.driver_number,
        s.stint_number,
        s.lap_start,
        s.lap_end,
        s.compound,
        s.tyre_age_at_start,
        s.source_row_hash
    from fact_stint s
),
lap_summary as (
    select
        c.session_key,
        c.driver_number,
        c.stint_number,
        min(c.lap_number) as matched_start_lap,
        max(c.lap_number) as matched_end_lap,
        count(*) as matching_lap_count,
        count(*) filter (where c.is_valid_lap) as valid_racing_lap_count,
        median(c.lap_duration) filter (where c.is_valid_lap) as median_valid_lap_time,
        avg(c.lap_duration) filter (where c.is_valid_lap) as mean_valid_lap_time,
        min(c.lap_duration) filter (where c.is_valid_lap) as best_valid_lap_time,
        arg_min(c.lap_duration, c.lap_number) filter (where c.is_valid_lap) as first_valid_lap_pace,
        arg_max(c.lap_duration, c.lap_number) filter (where c.is_valid_lap) as final_valid_lap_pace,
        arg_max(c.lap_duration, c.lap_number) filter (where c.is_valid_lap)
            - arg_min(c.lap_duration, c.lap_number) filter (where c.is_valid_lap)
            as robust_pace_change_estimate,
        avg(c.track_temperature) as average_track_temperature,
        avg(c.position_at_lap_end) as average_position,
        bool_or(c.is_pit_in_lap) as has_pit_entry_lap,
        bool_or(c.is_pit_out_lap) as has_pit_exit_lap,
        avg(case when c.is_safety_car_lap or c.is_virtual_safety_car_lap or c.is_red_flag_affected then 1.0 else 0.0 end)
            as neutralized_lap_percentage,
        avg(case when c.position_at_lap_end is not null and c.position_at_lap_end > 10 then 1.0 else 0.0 end)
            as traffic_proxy_lap_percentage
    from mart_clean_race_laps c
    where c.stint_number is not null
    group by c.session_key, c.driver_number, c.stint_number
)
select
    s.meeting_key,
    s.session_key,
    s.driver_number,
    s.stint_number,
    case when s.lap_start is not null and s.lap_end is not null and s.lap_start > s.lap_end then null else coalesce(s.lap_start, l.matched_start_lap) end as stint_start_lap,
    case when s.lap_start is not null and s.lap_end is not null and s.lap_start > s.lap_end then null else coalesce(s.lap_end, l.matched_end_lap) end as stint_end_lap,
    s.compound,
    case
        when s.lap_start is not null and s.lap_end is not null and s.lap_start <= s.lap_end then s.lap_end - s.lap_start + 1
        when s.lap_start is not null and s.lap_end is not null and s.lap_start > s.lap_end then 0
        else l.matching_lap_count
    end as stint_length_laps,
    coalesce(l.matching_lap_count, 0) > 0 as has_matching_laps,
    coalesce(l.matching_lap_count, 0) as matching_lap_count,
    coalesce(l.valid_racing_lap_count, 0) as valid_racing_lap_count,
    coalesce(l.valid_racing_lap_count, 0) > 0 as summary_available,
    case
        when s.lap_start is null or s.lap_end is null then 'missing_source_lap_range'
        when s.lap_start > s.lap_end then 'invalid_source_lap_range'
        when coalesce(l.matching_lap_count, 0) = 0 then 'no_matching_laps'
        when coalesce(l.valid_racing_lap_count, 0) = 0 then 'no_valid_laps'
        else 'ok'
    end as quality_reason,
    l.median_valid_lap_time,
    l.mean_valid_lap_time,
    l.best_valid_lap_time,
    l.first_valid_lap_pace,
    l.final_valid_lap_pace,
    l.robust_pace_change_estimate,
    l.average_track_temperature,
    l.average_position,
    coalesce(l.has_pit_entry_lap, false) as has_pit_entry_lap,
    coalesce(l.has_pit_exit_lap, false) as has_pit_exit_lap,
    l.neutralized_lap_percentage,
    l.traffic_proxy_lap_percentage,
    s.source_row_hash
from source_stints s
left join lap_summary l
    on s.session_key = l.session_key
    and s.driver_number = l.driver_number
    and s.stint_number = l.stint_number;

create or replace table mart_pit_stop_analysis as
select
    p.meeting_key,
    p.session_key,
    p.driver_number,
    p.lap_number as pit_lap,
    before_stint.compound as compound_before_stop,
    after_stint.compound as compound_after_stop,
    before_lap.tyre_age as tyre_age_before_stop,
    p.lane_duration,
    p.pit_duration as deprecated_pit_duration,
    p.stop_duration as stationary_stop_duration,
    p.lane_duration as estimated_total_race_time_loss,
    before_lap.position_at_lap_end as position_before_stop,
    after_lap.position_at_lap_end as rejoin_position,
    after_lap.position_at_lap_end - before_lap.position_at_lap_end as positions_lost_during_stop,
    before_lap.gap_to_leader as gap_before_stop,
    after_lap.gap_to_leader as gap_after_stop,
    case
        when p.lane_duration is null then 'low_missing_lane_duration'
        when before_lap.position_at_lap_end is null or after_lap.position_at_lap_end is null then 'medium_missing_position_context'
        else 'high'
    end as calculation_quality_flag,
    p.source_row_hash
from fact_pit_stop p
left join mart_clean_race_laps before_lap
    on p.session_key = before_lap.session_key
    and p.driver_number = before_lap.driver_number
    and p.lap_number = before_lap.lap_number - 1
left join mart_clean_race_laps after_lap
    on p.session_key = after_lap.session_key
    and p.driver_number = after_lap.driver_number
    and p.lap_number = after_lap.lap_number
left join lateral (
    select compound
    from fact_stint s
    where p.session_key = s.session_key
      and p.driver_number = s.driver_number
      and p.lap_number between s.lap_start and s.lap_end
    order by s.stint_number desc
    limit 1
) before_stint on true
left join lateral (
    select compound
    from fact_stint s
    where p.session_key = s.session_key
      and p.driver_number = s.driver_number
      and p.lap_number + 1 between s.lap_start and s.lap_end
    order by s.stint_number asc
    limit 1
) after_stint on true;

create or replace table mart_compound_pace_baseline as
with baseline as (
    select median(lap_duration) as session_median_lap_duration
    from mart_clean_race_laps
    where is_valid_lap
),
bucketed as (
    select
        meeting_key,
        session_key,
        compound,
        floor(tyre_age / 5) * 5 as tyre_age_bucket_start,
        lap_duration
    from mart_clean_race_laps
    where is_valid_lap
      and compound is not null
      and tyre_age is not null
),
thresholds as (
    select
        meeting_key,
        session_key,
        compound,
        tyre_age_bucket_start,
        quantile_cont(lap_duration, 0.1) as lower_trim_bound,
        quantile_cont(lap_duration, 0.9) as upper_trim_bound,
        median(lap_duration) as bucket_median
    from bucketed
    group by meeting_key, session_key, compound, tyre_age_bucket_start
)
select
    b.meeting_key,
    b.session_key,
    b.compound,
    cast(b.tyre_age_bucket_start as integer) as tyre_age_bucket_start,
    cast(b.tyre_age_bucket_start + 4 as integer) as tyre_age_bucket_end,
    count(*) as observation_count,
    median(b.lap_duration) as median_lap_time,
    avg(b.lap_duration) filter (
        where b.lap_duration between t.lower_trim_bound and t.upper_trim_bound
    ) as trimmed_mean_lap_time,
    median(abs(b.lap_duration - t.bucket_median)) as median_absolute_deviation,
    any_value(t.lower_trim_bound) as lower_quantile_lap_time,
    any_value(t.upper_trim_bound) as upper_quantile_lap_time,
    median(b.lap_duration) - any_value(base.session_median_lap_duration) as median_pace_delta_to_session_baseline,
    case when count(*) >= 5 then 'sufficient' else 'low_sample' end as data_quality_flag
from bucketed b
join thresholds t
    on b.meeting_key = t.meeting_key
    and b.session_key = t.session_key
    and b.compound = t.compound
    and b.tyre_age_bucket_start = t.tyre_age_bucket_start
cross join baseline base
group by b.meeting_key, b.session_key, b.compound, b.tyre_age_bucket_start;

create or replace table mart_race_state_by_lap as
with enriched as (
    select
        c.*,
        lag(c.position_at_lap_end) over (
            partition by c.session_key, c.driver_number order by c.lap_number
        ) as previous_lap_position,
        avg(c.lap_duration) filter (where c.is_valid_lap) over (
            partition by c.session_key, c.driver_number
            order by c.lap_number rows between 2 preceding and current row
        ) as rolling_3_valid_lap_pace,
        avg(c.lap_duration) filter (where c.is_valid_lap) over (
            partition by c.session_key, c.driver_number
            order by c.lap_number rows between 4 preceding and current row
        ) as rolling_5_valid_lap_pace,
        avg(c.lap_duration) filter (where c.is_valid_lap) over (
            partition by c.session_key, c.driver_number
            order by c.lap_number rows between 2 preceding and current row
        ) - avg(c.lap_duration) filter (where c.is_valid_lap) over (
            partition by c.session_key, c.driver_number
            order by c.lap_number rows between 5 preceding and 3 preceding
        ) as recent_pace_trend,
        max(c.lap_number) over (partition by c.session_key) as scheduled_laps_observed
    from mart_clean_race_laps c
)
select
    e.meeting_key,
    e.session_key,
    e.driver_number,
    e.lap_number,
    e.position_at_lap_end as current_position,
    e.previous_lap_position,
    e.position_at_lap_end - e.previous_lap_position as position_change,
    e.compound,
    e.tyre_age,
    e.stint_number,
    e.lap_duration,
    (
        select previous_valid.lap_duration
        from mart_clean_race_laps previous_valid
        where previous_valid.session_key = e.session_key
          and previous_valid.driver_number = e.driver_number
          and previous_valid.lap_number < e.lap_number
          and previous_valid.is_valid_lap
        order by previous_valid.lap_number desc
        limit 1
    ) as previous_valid_lap_time,
    e.rolling_3_valid_lap_pace,
    e.rolling_5_valid_lap_pace,
    e.recent_pace_trend,
    e.gap_to_leader,
    e.interval_to_car_ahead,
    (
        select behind.interval_to_car_ahead
        from enriched behind
        where e.session_key = behind.session_key
          and e.lap_number = behind.lap_number
          and e.position_at_lap_end is not null
          and behind.position_at_lap_end = e.position_at_lap_end + 1
        order by behind.driver_number
        limit 1
    ) as interval_to_car_behind,
    e.air_temperature,
    e.track_temperature,
    e.humidity,
    e.pressure,
    e.wind_speed,
    e.rainfall,
    e.is_safety_car_lap,
    e.is_virtual_safety_car_lap,
    e.is_red_flag_affected,
    e.is_pit_in_lap,
    e.is_pit_out_lap,
    e.lap_number as laps_completed,
    greatest(e.scheduled_laps_observed - e.lap_number, 0) as laps_remaining,
    sr.position as final_classified_position,
    sr.dnf,
    sr.dns,
    sr.dsq,
    sr.number_of_laps as final_laps_completed,
    e.is_valid_lap as is_clean_lap,
    e.invalid_reason,
    case
        when e.is_valid_lap and e.rolling_3_valid_lap_pace is not null then 'model_ready'
        when not e.is_valid_lap then 'not_clean_lap'
        else 'insufficient_history'
    end as feature_quality_flag
from enriched e
left join fact_session_result sr
    on e.session_key = sr.session_key
    and e.driver_number = sr.driver_number;
