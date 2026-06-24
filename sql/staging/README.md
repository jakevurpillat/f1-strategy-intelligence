# Staging SQL

The MVP registers reviewed processed Parquet columns as DuckDB views named `src_<endpoint>`.
The explicit table-building SQL lives in `sql/marts`.
