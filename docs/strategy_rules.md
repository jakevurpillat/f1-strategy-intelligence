# Strategy Rules

Phase 4A supports a simplified, documented default scope:

- completed dry or predominantly dry races;
- green-flag decision points;
- one selected driver;
- generated one-stop alternatives;
- dry compounds with modeling support: `SOFT`, `MEDIUM`, `HARD`.

The rule module validates pit-lap ordering, minimum stint length, compound
support, race-lap bounds, and deterministic candidate IDs. Wet compounds,
active red flags, uncertain tyre data, and unsupported compound combinations are
rejected or marked unsupported rather than guessed.

The project does not encode the full FIA sporting regulations. The rules are
an interview-readable simulator envelope, not a regulatory engine.

