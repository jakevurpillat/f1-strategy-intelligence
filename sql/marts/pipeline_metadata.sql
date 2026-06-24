create or replace table pipeline_metadata as
select
    cast(source_name as varchar) as source_name,
    cast(endpoint as varchar) as endpoint,
    cast(request_parameters as varchar) as request_parameters,
    cast(source_file_path as varchar) as source_file_path,
    cast(source_checksum as varchar) as source_checksum,
    cast(ingestion_timestamp as timestamptz) as ingestion_timestamp,
    cast(pipeline_version as varchar) as pipeline_version,
    cast(warehouse_build_timestamp as timestamptz) as warehouse_build_timestamp
from src_pipeline_metadata;
