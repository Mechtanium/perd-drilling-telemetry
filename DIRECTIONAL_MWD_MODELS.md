# Directional drilling and MWD models

This document is the technical authority for the current directional,
torque-and-drag, survey, and telemetry-transport implementation. Scenario field
names are in [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md); operational sequencing is
in [RIG_PROCEDURE_MODELS.md](RIG_PROCEDURE_MODELS.md).

## Ownership

A plan is an immutable objective. The rig procedure requests a drilling mode.
The physical plant owns actual surface/string rotation, contact, WOB, bit
torque, penetration, and trajectory response. A label such as `SLIDE` does not
create oriented footage before the rotary system has physically stopped.

The directional path is:

```text
plan + actual trajectory + current physical state
    -> controller request
    -> rotary/PDM/axial/T&D physical response
    -> physically eligible penetration
    -> actual trajectory update
    -> survey acquisition
    -> optional transport
```

## Plans, actual trajectory, and provenance

`WellPlan` contains ordered `DirectionalStation` values. Plans may be imported
with explicit degree/radian units or generated as `vertical`, `build_and_hold`,
`build_horizontal`, or `s_shape`. Generated plans are simple deterministic
shapes, not trajectory optimizers.

This is a user-authorable planned-trajectory objective interface, not a full
commercial well-plan interchange or planning system. V0.1 does not ingest a
proprietary planning format, optimize targets, perform anti-collision, or
geosteer. The canonical complete example is
[`build_and_hold_motor_full_operation.json`](src/rig_telemetry_sim/data/examples/build_and_hold_motor_full_operation.json).

`ActualTrajectory` is built from the existing-hole assumption and
drilled orientation states. If a directional run begins below surface, JSON
composition requires `directional.assume_existing_hole_follows_plan: true`.
That copied geometry is labelled assumed-plan-derived. Newly drilled stations
are generated actual truth. Planned, assumed-existing, generated-actual, and
received-survey records therefore remain distinct.

Coordinates use north/east/TVD-down. MD is the independent path coordinate;
azimuth is clockwise from north. The public survey file names coordinates
relative to the declared scenario reference because the generic schema does not
claim a geographic CRS, vertical datum, or magnetic/grid correction.

## Minimum-curvature geometry

`MinimumCurvatureTrajectory` calculates dogleg angle from adjacent direction
vectors and applies the conventional ratio factor. Near-parallel stations use a
stable series expansion. Exact 180-degree reversals reject because their arc
plane is not unique. Stations must have strictly increasing MD, finite
coordinates, valid inclination, and spatial chord no longer than the MD
interval.

The trajectory exposes indexed MD lookup. Interpolation is minimum-curvature
spherical interpolation of direction with the same spatial convention; callers
do not reimplement the equations.

## Soft-string torque and drag

`SoftStringTorqueAndDrag` is a quasi-static, reduced-order model. It divides the
represented string path at trajectory and tubular-component boundaries and
integrates in deterministic order. Supported modes include pickup, slack-off,
stationary, rotating, and sliding behavior.

For combined axial motion and rotation, axial direction selects pickup or
slack-off friction while rotational contact drag is also charged to the shared
surface drive budget. The selected T&D axial load enters the real string
hookload path; it is not merely a diagnostic.

The solver returns total normal force, axial friction, string surface hookload,
rotational friction torque, and model-validity status. Unsupported compression
or geometry fails explicitly rather than producing extrapolated field-looking
values.

### Geometry cache

The production optimization caches path geometry, never load results. One
bounded solver-local cache reuses unchanged historical interpolation/segment
geometry under explicit trajectory-prefix, live-geometry, tubular-topology,
and owner revisions. It rebuilds the moving endpoint and changed suffix.

Every call still integrates current motion direction, WOB, RPM, torque, support,
and friction mode. Cache invalidation covers trajectory growth, bit/trip
movement, connection/topology change, assembly/calculator/segmentation change,
and interleaved coordinator ownership. Cold and warm paths are required to be
exactly equivalent.

## Steering and mode control

The current public steering path is a bent-motor reduced-order model plus a
rule-based controller:

- `MOTOR_ROTATE` combines motor output and surface rotation. The default rotary
  tendency is zero unless `rotary_dogleg_fraction` is configured.
- `SLIDE` uses the configured slide dogleg tendency and steering efficiency.
- `ROTARY` is the surface-drive mode used by non-PDM scenarios.
- `RSS` is an enum reservation only and is rejected by scenario composition.

The controller looks ahead on the plan and requests slide when angular error
exceeds the configured entry threshold. An optional lower exit threshold gives
the rule controller deterministic slide/rotate hysteresis; the canonical public
example uses it to avoid one-second mode chatter. The request first brakes
surface/string rotation. Slide footage is zero while rotation exceeds the
explicit stopped-rotation tolerance. During that braking interval the PDM rotor
speed and residual physical stator speed both remain in the bit-speed and power
balance. The full oriented slide tendency begins only after the physical stop
boundary. A return to motor-rotate similarly follows the physical rotary ramp,
not an instantaneous label switch.

This is rule-based steering with idealized toolface behavior. It does not model
downhole orientation uncertainty, reactive torque, distributed torsion,
stick-slip, or RSS mechanics.

The canonical public build-and-hold example begins with motor-rotate footage in
the vertical section. When lookahead error requires a slide, the requested RPM
drops first and finite rotary braking produces a no-penetration transition.
Once stopped, the flowing PDM supplies bit rotation during slide footage. The
controller later resumes motor-rotate and drills the final tangent/hold interval
at nearly constant inclination. This is all one normal surface-to-surface rig
operation using the same tally, connection, work-pipe, survey, and terminal
machinery as a vertical run.

## PDM hydraulic and drivetrain behavior

JSON selects whether a PDM is installed through `drivetrain.pdm_enabled` and
chooses a reviewed complete preset through `equipment_profile`; it does not
accept arbitrary per-field motor coefficients. The generic `default` equipment
path uses the documented reduced-order D075-5095C preset. FORGE effective
profiles are limited to their bundled reference scenarios and retain separate
calibration ledgers.

Motor speed follows actual motor-through flow while the circulation path is
physically connected. Motor differential pressure resolves from current torque
demand and the preset envelope. Hydraulic input, internal motor loss, mechanical
motor output, surface-drive contribution, and bit work close within the shared
power budget. `MOTOR_ROTATE` combines actual surface and motor bit-speed paths;
`SLIDE` uses the motor path with stopped surface rotation. Pump command alone
cannot create or remove motor RPM, pressure, torque, or power. This is an
inspectable reduced-order motor, not an OEM twin or full dynamometer map.

## Survey measurement

`IdealMWDSurvey` samples the actual trajectory at the acquisition MD. It emits
MD, inclination, azimuth, relative TVD/northing/easting, DLS, quality, and a
run-unique monotonic acquisition ID. The record separately references the
physical drilling interval, stand, constituent joints, and whether it satisfies
a planned survey association.

The current ideal measurement is bit-colocated. It does not model a real MWD
sensor offset, magnetic correction, sag, uncertainty ellipse, or survey-tool
error model.

## Static survey lifecycle

A normal static survey is not active while the string is still transferring
support. Its sequence is:

```text
work_pipe / return_off_bottom
    -> stop_block
    -> set_slips
    -> transfer_to_slips
    -> survey / settle
    -> survey / tool_window
    -> survey / acquire
```

The first `survey/*` state requires latched slips, `support_mode == slips`, and
stationary block/string state. Settle, tool-window, and acquisition durations
remain independent event boundaries. Circulation policy is independent of
support: a mud-pulse survey remains slips-supported while pumps and the
circulation path remain physically active.

## Telemetry methods

### `none`

The measurement is treated as immediately received. This is the simplest
survey path and has no channel waveform or transport delay.

### EM

`EMTelemetryTransport` encodes the survey packet into a deterministic framed
BPSK waveform. It models reduced-order symbol transport and decode status, not
formation-dependent attenuation, electrode design, a vendor protocol, or a
surface receiver implementation.

### Mud-pulse QPSK

`MudPulseQPSKTelemetryTransport` encodes a deterministic framed QPSK waveform.
Transport advances one physical step at a time. Every occupied step requires:

- the transmitting BHA remains deployed in a valid downhole topology;
- the circulation path remains connected;
- actual flow remains above the transport requirement;
- actual SPP can support pulse modulation;
- rig mechanics remain compatible with the survey window.

The procedure retains circulation through preparation, acquisition, and active
transport when mud pulse is selected. If the physical channel is lost, the
current policy aborts the frame. It is not frozen for later decode, and no frame
can complete after terminal or after the BHA has been laid down.

The model does not claim a proprietary mud-pulse waveform, detailed hydraulic
propagation, downhole power model, forward-error correction, interference, or
real modem performance.

## Public output

`surveys.csv` contains only received/decoded survey measurements. Its stable
columns are documented in [README.md](README.md) and
[SCENARIO_FORMAT.md](SCENARIO_FORMAT.md). `ground_truth.json` additionally
contains actual trajectory and transport outcomes.

The declared CSV header is present even when a successful operation receives
zero surveys. Such a file has zero data rows, not a fabricated/sentinel station.

The optional WITSML 1.4.1.1 adapter writes a static received-survey trajectory
when surveys exist. Its station UIDs derive from run-unique survey identities.
It is not a WITSML server, growing-object service, ETP transport, or source of
additional physical truth.

## Determinism and extension seams

The root API exposes trajectory calculators, T&D, steering, controller, survey,
and transport protocols/configuration types as deliberate advanced extension
seams. Returned values are validated for type, units, finiteness, ordering,
identity, and physical limits. An extension must not change timestamps, bypass
slide gating, create post-terminal transport, or expose privileged trajectory
truth as ordinary surface telemetry.

## Limitations

The shared limitations list is in [README.md](README.md#limitations). The most
relevant here are reduced-order soft-string mechanics, rule-based bent-motor
steering, ideal bit-colocated surveys, simplified EM/mud-pulse transport, no
RSS, no anti-collision/geosteering or proprietary well-plan ingestion, and no
full torsional dynamics.
