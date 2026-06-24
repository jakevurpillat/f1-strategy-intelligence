# Warning Audit

Current release baseline: the test suite previously completed with 62 passing
tests and approximately 1551 warnings. The warning source was audited before
portfolio release.

| Warning category | Originating package/module | Unique message | Count | Project-owned | Actionable | Treatment |
| --- | --- | --- | ---: | --- | --- | --- |
| `DeprecationWarning` | `joblib.numpy_pickle` | `Setting the shape on a NumPy array has been deprecated in NumPy 2.5.` | 1551 | No | Not directly | Narrowly filtered in `pyproject.toml`; retained project-owned warning errors |

## Findings

The warning is emitted while joblib reloads serialized NumPy arrays from frozen
model artifacts. It is not caused by project code, test fixtures, SQL, timezone
handling, pandas transformations, or resource cleanup.

No project-owned deprecation, pandas, NumPy, timezone, DuckDB, resource,
unclosed-file, or invalid-fixture warnings were identified in the release run.

## Release Treatment

`pyproject.toml` now uses two scoped warning rules:

- `error::Warning:f1_strategy\..*` prevents new project-owned warnings.
- A single message/module-specific filter ignores the known third-party
  joblib/NumPy deprecation warning.

The filter is intentionally narrow. New warning categories, new project-owned
warnings, and unrelated third-party warnings remain visible.

