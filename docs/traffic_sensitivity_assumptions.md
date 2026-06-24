# Traffic Sensitivity Assumptions

Core position reconstruction is a cumulative-time comparison against observed
competitor replay. It does not solve overtaking resistance, dirty air, DRS, or
driver-vs-driver interaction.

Phase 4A adds a separate rule-based sensitivity layer with `none`, `low`,
`moderate`, and `high` traffic scenarios. When the selected driver is projected
within a small gap to the car ahead, the sensitivity layer can add a fixed
per-lap delay. This is not learned causal behavior and is kept separate from the
pace component.

Strategy ranking should be interpreted together with traffic-scenario stability.

