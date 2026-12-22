# Changelog

All notable public changes will be recorded here.

## 0.1.0a1 — initial public prerelease

- Added deterministic, physics-based surface-to-surface drilling operations:
  BHA pickup, causal trip-in, drilling/connections/work-pipe/surveys, trip-out,
  BHA laydown, and validated terminal state.
- Added one authoritative sampled physical pipe tally with exact stand grouping,
  connection geometry, final partial footage, inventory closure, and
  `pipe_tally.csv` export.
- Added reduced-order rotary, PDM, hydraulics, axial, bit-rock, soft-string
  torque-and-drag, minimum-curvature directional, rotate/slide, survey, EM, and
  mud-pulse models.
- Added a normal project-authored PDM build-and-hold operation demonstrating
  physical rotate-to-slide braking, inclination build, EM surveys, tangent
  drilling, connections/work-pipe, and complete surface-to-surface closure.
- Added stable public surface CSV/Parquet, surveys, events, privileged ground
  truth, provenance metadata, and optional static WITSML 1.4.1.1 export.
- Kept the declared `surveys.csv` header on successful zero-survey operations.
- Added clearly separated normal bundled operations and developer
  prepositioned fixtures.
- Added attributed compact Utah FORGE field anchors and machine-readable
  calibration ledgers; comparisons are labelled in-sample calibration closure,
  not held-out validation.
- Added exact default/release test tiers, deterministic equivalence gates,
  installed wheel/sdist smoke tests, and fail-closed distribution allowlisting.
- Added a bounded immutable-geometry cache for deep directional torque-and-drag
  while preserving per-step force integration and exact physical results.

Known reduced-order boundaries are documented in
[README.md](UPSTREAM_README.md#limitations).
