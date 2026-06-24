# Simulation Time Specification

Phase 4B locks the simulator clock convention.

A strategy decision at lap `N` occurs after the selected driver has completed
lap `N` and before lap `N + 1` starts. Selected-driver and competitor clocks use
the same session-relative origin: zero at the start of race lap 1, then the
cumulative sum of completed `lap_duration` observations.

The remaining-race-time target is the selected driver's observed lap durations
for laps greater than the decision lap. The terminal target is the selected
driver's total observed completed race time. There is no partially completed
current lap in Phase 4B.

Pit convention:

- old compound remains active through the pit-entry lap;
- total pit-loss proxy is applied once on the pit-entry lap;
- stationary duration is reported separately where available and is not added
  again;
- new compound and tyre age 1 activate on `pit_lap + 1`.

Lapped drivers, retirements, shortened races, and red-flag affected periods are
handled through explicit replay validity/status flags rather than forced into a
complete predicted race.

