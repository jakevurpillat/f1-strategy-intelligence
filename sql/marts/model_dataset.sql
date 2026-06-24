create or replace table mart_lap_pace_model_dataset as
select
    t.meeting_key,
    t.session_key,
    coalesce(ds.driver_id, md5('unknown_driver_' || cast(t.driver_number as varchar))) as driver_id,
    coalesce(ds.team_id, md5('unknown_team')) as team_id,
    t.driver_number as session_driver_number,
    t.lap_number as target_lap_number,
    t.lap_start_timestamp as feature_cutoff_timestamp,
    t.lap_duration as target_lap_duration_seconds,
    t.is_valid_lap as target_is_valid_clean_lap,
    t.invalid_reason as target_invalid_reason,
    t.compound as target_compound,
    t.tyre_age as target_tyre_age,
    s.year as season,
    s.circuit_key,
    s.circuit_short_name,
    greatest(max_laps.max_lap_number - t.lap_number + 1, 0) as laps_remaining_before_target_lap,
    t.stint_number,
    t.compound,
    t.tyre_age as tyre_age_at_target_lap,
    coalesce(prev.is_pit_in_lap, false) as previous_lap_was_pit_in,
    coalesce(prev.is_pit_out_lap, false) as previous_lap_was_pit_out,
    (
        select p.lap_duration
        from mart_clean_race_laps p
        where p.session_key = t.session_key
          and p.driver_number = t.driver_number
          and p.lap_number < t.lap_number
          and p.is_valid_lap
        order by p.lap_number desc
        limit 1
    ) as previous_valid_lap_time,
    (
        select median(lap_duration)
        from (
            select p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        )
    ) as rolling_3_prior_valid_lap_median,
    (
        select median(lap_duration)
        from (
            select p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 5
        )
    ) as rolling_5_prior_valid_lap_median,
    (
        select stddev_samp(lap_duration)
        from (
            select p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 5
        )
    ) as rolling_prior_lap_stddev,
    (
        select arg_max(windowed.lap_duration, windowed.lap_number)
            - arg_min(windowed.lap_duration, windowed.lap_number)
        from (
            select p.lap_number, p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) windowed
    ) as recent_prior_lap_pace_trend,
    (
        select min(p.lap_duration)
        from mart_clean_race_laps p
        where p.session_key = t.session_key
          and p.driver_number = t.driver_number
          and p.lap_number < t.lap_number
          and p.is_valid_lap
    ) as prior_best_valid_lap,
    (
        select t.lap_number - max(p.lap_number)
        from mart_clean_race_laps p
        where p.session_key = t.session_key
          and p.driver_number = t.driver_number
          and p.lap_number < t.lap_number
          and p.is_valid_lap
    ) as laps_since_previous_valid_lap,
    (
        select count(*)
        from mart_clean_race_laps p
        where p.session_key = t.session_key
          and p.driver_number = t.driver_number
          and p.lap_number < t.lap_number
          and p.is_valid_lap
    ) as number_of_valid_historical_laps_available,
    (
        select median(anchor.lap_duration)
        from (
            select p.lap_number, p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) anchor
    ) as prior_pace_anchor_seconds,
    case
        when (
            select count(*)
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) >= 3 then 'median_3_prior_valid_laps'
        when (
            select count(*)
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) > 0 then 'most_recent_prior_valid_lap'
        else 'unavailable'
    end as anchor_method,
    least(3, (
        select count(*)
        from mart_clean_race_laps p
        where p.session_key = t.session_key
          and p.driver_number = t.driver_number
          and p.lap_number < t.lap_number
          and p.is_valid_lap
    )) as anchor_lap_count,
    (
        select min(anchor.lap_number)
        from (
            select p.lap_number
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) anchor
    ) as anchor_oldest_lap_number,
    (
        select max(anchor.lap_number)
        from (
            select p.lap_number
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) anchor
    ) as anchor_newest_lap_number,
    t.lap_duration - (
        select median(anchor.lap_duration)
        from (
            select p.lap_number, p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) anchor
    ) as target_pace_residual_seconds,
    (
        select median(anchor.lap_duration)
        from (
            select p.lap_number, p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) anchor
    ) + (t.lap_duration - (
        select median(anchor.lap_duration)
        from (
            select p.lap_number, p.lap_duration
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
            order by p.lap_number desc
            limit 3
        ) anchor
    )) as reconstructed_actual_lap_duration_seconds,
    prev.position_at_lap_end as position_before_target_lap,
    prev.position_at_lap_end - lag_prev.position_at_lap_end as previous_position_change,
    (
        select i.gap_to_leader
        from fact_interval i
        where i.session_key = t.session_key
          and i.driver_number = t.driver_number
          and i.date_utc is not null
          and t.lap_start_timestamp is not null
          and i.date_utc <= t.lap_start_timestamp
        order by i.date_utc desc, i.source_row_hash
        limit 1
    ) as gap_to_leader_before_target_lap,
    (
        select i.interval_to_ahead
        from fact_interval i
        where i.session_key = t.session_key
          and i.driver_number = t.driver_number
          and i.date_utc is not null
          and t.lap_start_timestamp is not null
          and i.date_utc <= t.lap_start_timestamp
        order by i.date_utc desc, i.source_row_hash
        limit 1
    ) as interval_to_car_ahead_before_target_lap,
    prev.position_at_lap_end is not null and prev.position_at_lap_end > 10 as traffic_proxy,
    exists (
        select 1
        from mart_race_control_periods r
        where r.session_key = t.session_key
          and t.lap_start_timestamp is not null
          and r.start_timestamp is not null
          and r.start_timestamp <= t.lap_start_timestamp
          and (r.end_timestamp is null or r.end_timestamp >= t.lap_start_timestamp)
          and r.period_type in ('SAFETY_CAR', 'VIRTUAL_SAFETY_CAR', 'RED_FLAG')
    ) as neutralization_status_before_target_lap,
    coalesce(prev.is_safety_car_lap or prev.is_virtual_safety_car_lap or prev.is_red_flag_affected, false)
        as previous_lap_neutralization_status,
    weather.air_temperature,
    weather.track_temperature,
    weather.rainfall,
    weather.humidity,
    weather.pressure,
    weather.wind_speed,
    weather.date_utc as weather_observation_timestamp,
    case
        when weather.date_utc is null or t.lap_start_timestamp is null then null
        else date_diff('second', weather.date_utc, t.lap_start_timestamp)
    end as weather_observation_age_seconds,
    case
        when weather.date_utc is null then 'missing'
        when date_diff('second', weather.date_utc, t.lap_start_timestamp) <= 600 then 'fresh'
        else 'stale'
    end as weather_quality_flag,
    (
        (case when exists (
            select 1
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) then 1 else 0 end)
        + (case when prev.position_at_lap_end is not null then 1 else 0 end)
        + (case when weather.date_utc is not null then 1 else 0 end)
        + (case when t.compound is not null then 1 else 0 end)
    ) / 4.0 as feature_completeness_score,
    (
        t.is_valid_lap
        and t.lap_start_timestamp is not null
        and exists (
            select 1
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        )
    ) as training_eligible,
    (
        t.is_valid_lap
        and t.lap_start_timestamp is not null
        and (
            select count(*)
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) > 0
    ) as residual_training_eligible,
    concat_ws(
        ';',
        case when not t.is_valid_lap then 'invalid_target_lap' end,
        case when t.lap_start_timestamp is null then 'missing_feature_cutoff' end,
        case when not exists (
            select 1
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) then 'missing_prior_valid_lap' end
    ) as exclusion_reason,
    concat_ws(
        ';',
        case when not t.is_valid_lap then 'invalid_target_lap' end,
        case when t.lap_start_timestamp is null then 'missing_feature_cutoff' end,
        case when (
            select count(*)
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) = 0 then 'anchor_unavailable' end
    ) as residual_exclusion_reason,
    case
        when not t.is_valid_lap then 'invalid_target_lap'
        when t.lap_start_timestamp is null then 'missing_feature_cutoff'
        when (
            select count(*)
            from mart_clean_race_laps p
            where p.session_key = t.session_key
              and p.driver_number = t.driver_number
              and p.lap_number < t.lap_number
              and p.is_valid_lap
        ) = 0 then 'anchor_unavailable'
        else 'eligible'
    end as primary_exclusion_reason,
    case
        when weather.date_utc is null then 'weather_missing'
        when weather.date_utc <= t.lap_start_timestamp then 'weather_backward_asof'
        else 'weather_future_leakage'
    end as weather_temporal_join_quality,
    (
        select count(*)
        from mart_clean_race_laps p
        where p.session_key = t.session_key
          and p.driver_number = t.driver_number
          and p.lap_number < t.lap_number
    ) as historical_lap_count
from mart_clean_race_laps t
left join mart_clean_race_laps prev
    on t.session_key = prev.session_key
    and t.driver_number = prev.driver_number
    and t.lap_number = prev.lap_number + 1
left join mart_clean_race_laps lag_prev
    on t.session_key = lag_prev.session_key
    and t.driver_number = lag_prev.driver_number
    and t.lap_number = lag_prev.lap_number + 2
left join dim_session s
    on t.session_key = s.session_key
left join dim_driver_session ds
    on t.session_key = ds.session_key
    and t.driver_number = ds.driver_number
left join (
    select session_key, max(lap_number) as max_lap_number
    from mart_clean_race_laps
    group by session_key
) max_laps
    on t.session_key = max_laps.session_key
left join lateral (
    select w.*
    from fact_weather w
    where w.session_key = t.session_key
      and w.date_utc is not null
      and t.lap_start_timestamp is not null
      and w.date_utc <= t.lap_start_timestamp
    order by w.date_utc desc
    limit 1
) weather on true;
