# Identity Model

Phase 3A separates identity from race participation.

- `dim_driver_global`: deterministic project-level driver identity. It uses reviewed
  source name fields when available. Unknown grid-only drivers receive a
  deterministic `grid_only_unknown_<driver_number>` identity and require review.
- `dim_driver_session`: driver participation in a meeting/session, including the
  car number used in that session and session-specific team attributes.
- `dim_team_session`: team participation in a session.
- `dim_driver_identity`: meeting-level compatibility table that preserves
  grid-only participants from Phase 2.

`driver_number` is never treated as a permanent cross-season identity.

Reviewed overrides live in:

- `configs/identity/driver_overrides.yaml`
- `configs/identity/team_overrides.yaml`

Driver overrides map observed lowercase name keys to canonical driver keys and
reviewed display fields. Team overrides map observed lowercase team spellings to
canonical team keys and names. The default driver override file is intentionally
empty; team overrides cover common 2023-2024 spelling/lineage changes such as
AlphaTauri/RB and Red Bull Racing spellings.

Known limitation: the global driver identity uses deterministic reviewed name
keys, not probabilistic fuzzy matching. Name collisions must be handled by an
explicit override mapping if they appear.
