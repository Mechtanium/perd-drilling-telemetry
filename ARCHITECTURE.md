# Rig Telemetry Simulator Architecture

This document describes the current production architecture. Detailed rig
procedure semantics are in [`RIG_PROCEDURE_MODELS.md`](RIG_PROCEDURE_MODELS.md),
directional and telemetry models are in
[`DIRECTIONAL_MWD_MODELS.md`](DIRECTIONAL_MWD_MODELS.md), and source provenance
is in [`REFERENCES.md`](REFERENCES.md).

## Product boundary

The simulator produces deterministic, synthetic surface drilling telemetry from
an explicit reduced-order physical operation. A normal run is complete and
surface-to-surface:

```text
surface -> pickup BHA -> trip in -> drill/connect/survey -> trip out
        -> lay down BHA -> validated terminal surface state
```

An existing wellbore does not imply a predeployed string. Reference strips
condition effective parameters; they do not change the initial deployment
state or turn synthetic surrounding operations into historical reconstruction.
Explicit downhole-prepositioned cases are developer fixtures for calibration,
bounded regression, and subsystem investigation only.

This is not a well-planning or field-safety system. It does not claim CFD,
finite-element drillstring mechanics, torsional-wave propagation, full
stick-slip dynamics, or reconstruction of unobserved field operations.

## One causal simulation

```mermaid
flowchart TD
  S[Resolved scenario] --> R[Rig procedure executor]
  R --> C[Control intent]
  C --> P[Physical plant]
  P --> I[Ideal surface values]
  I --> O[Sensor and observation models]
  O --> E[Public EDR]
  R --> G[Ground-truth events]
  P --> G
```

The `SimulationCoordinator` owns one physical clock and composes the boundaries.
The rig procedure executor requests machinery states and objectives. The plant
owns actual motion, support, flow, pressure, contact, load, torque, penetration,
and trajectory response. Observation code projects the completed physical state;
an activity name cannot create physical truth.

A directional station table or generated build-and-hold shape is therefore an
objective, not a second hole-state authority. The controller turns
plan-versus-actual error into motor-rotate/slide requests; the plant still owns
finite rotary stopping, PDM response, legal penetration, and the actual
minimum-curvature trajectory. V0.1 exposes this planned-trajectory interface,
not a commercial well-plan interchange, optimization, or anti-collision system.

The main state boundaries are:

| Model | Responsibility |
| --- | --- |
| `RunContext` | immutable run identity, resolved physical tally, scenario and provenance metadata |
| `RigStateSnapshot` | immutable procedure, support, inventory, stand, interval, and survey state |
| `ControlIntent` | current pump, rotary, hoist, slips, drilling, and baseline requests |
| `PhysicalState` | actual actuator, hydraulic, axial, rotary, drilling, and depth state |
| `IdealSurfaceValues` | pure surface-boundary projection of physical state |
| sensor state | channel-specific lag/noise memory, separate from physics |
| `GroundTruthEvent` | completed procedure/action truth and physical associations |
| `SimulationResult` | immutable snapshots, histories, surveys, transmissions, and context |

`SimulationResult` is a snapshot. Default export requires a terminal successful
operation; partial export is explicit and marked as partial.

## Physical tubular authority

Scenario composition resolves the BHA first, then generates or accepts one
immutable physical joint tally. That tally is the authority for inventory,
stand grouping, connected and deployed length, connection geometry, drilling
interval associations, and `pipe_tally.csv`.

```text
resolved BHA + physical joints -> exact stands -> rig inventory and geometry
```

Generated joint lengths use one deterministic bounded distribution owned by the
scenario seed. User-supplied tallies preserve their exact valid values. Runtime,
export, and result conversion never resample or replace the resolved tally.
Planning and survey associations reference physical joints/stands; they are not
a second tubular-length domain. Drilling interval identity and survey acquisition
identity are independent monotonic sequences, including final partial footage.

The BHA has one resolved equipment authority. Its physical component lengths,
handling/deployment length, mass, and hydraulic/T&D representation are selected
before pipe inventory is built. During trip-in the BHA is lowered causally
before pipe stands are connected; deployed BHA plus deployed physical pipe and
the bounded surface remainder reconcile with block/stand geometry. Trip-out and
laydown reverse the same ownership until inventory closes at surface.

## Rig machinery and procedure authority

`RigProfile` owns physical capabilities such as stand joint count, block travel,
speed/acceleration/braking envelopes, gross hook capacity, slips capacity, and
named machinery dynamics. `ProcedureProfile` owns requested ordering, target
commands, durations, and timeouts. `TubularInventory` owns joint/stand location,
support, and connection topology during execution; result consumers receive an
immutable `TubularInventorySnapshot`.

The procedure executor can request pumps, rotary, hoisting, drilling, slips,
and a DIFP-zero observation window. It cannot set actual SPM, flow, pressure,
RPM, WOB, torque, ROP, depth, or load directly. Action completion waits for the
corresponding physical boundary, including finite braking and support transfer.

## Fixed-step update order

The qualified normal-operation physics timestep is exactly one second. Public
EDR cadence is independently configurable as an integer multiple of that step;
changing observation cadence does not change physical evolution.

For each physical interval the coordinator:

1. obtains the current procedure's `ControlIntent`;
2. advances limited-rate pump, hoisting, and rotary actuators;
3. resolves circulation topology, actual flow, and the hydraulic pressure budget;
4. resolves support, string motion, axial contact, hookload, and WOB;
5. resolves the shared rotary torque/power budget across inertia, wellbore drag,
   and bit delivery;
6. resolves PDM and bit-rock response from current physical state;
7. integrates bit and hole depth and, when applicable, directional response;
8. validates and commits rig/procedure completion at the boundary;
9. records truth and emits observations when due.

Procedure completion is physically gated. Hold and braking obey configured
finite rates. Hole depth grows only through bit-rock penetration, while bit
depth changes through physical tubular/block movement.

## Hydraulics, PDM, and public DIFP

Connected hydraulics use one quasi-steady end-of-step pressure and power budget
at actual pump speed and flow. Pump hydraulic power is allocated across passive
losses and motor input; PDM mechanical output cannot exceed available motor
hydraulic input. A separate reduced-order surface gauge/manifold remainder may
vent after a path opens, but it is not through-flow power or a downhole pressure
storage model.

PDM state follows actual motor-through flow and physical circulation topology,
not the pump command. During pump-down, motor and bit response decay with actual
flow until the operating envelope or path is lost.

Public differential pressure is:

```text
current standpipe pressure - frozen settled off-bottom standpipe-pressure zero
```

The procedure may explicitly request a capture interval, but capture eligibility
comes only from physical state: connected circulation, adequate and stable
pump/flow, settled pressure, off-bottom and unloaded conditions, and no
incompatible topology transition. Once captured, the reference remains frozen
until a physical hydraulic lifecycle change invalidates it. Natural pump/flow
variation therefore remains visible around zero. Rotary-only drilling does not
require motor-scale differential pressure.

## Axial load and public hookload

String equilibrium and WOB use the string load path only. Public hookload is the
resolved string hookload plus the configured rig-side suspended assembly below
the modeled surface load-cell boundary. A nonzero surface baseline with no
deployed string is therefore valid. Gross hook capacity includes both terms;
string payload and slips limits retain their explicitly narrower scopes.

For directional geometry, the reduced-order soft-string torque-and-drag model
provides pickup, slack-off, stationary/rotating off-bottom, sliding, and rotating
load effects. The selected T&D result enters the authoritative axial load path;
the rig does not compute and discard it.

## Rotary and T&D ownership

The surface drive has one torque and power budget shared by acceleration,
rotational contact drag, and delivered bit torque. A returned state cannot exceed
the instantaneous envelope. Interval-applied reaction and end-state reaction are
timestamped explicitly; zero end-state RPM does not retain stale Coulomb drag.

The T&D solver integrates dynamic force/load inputs at every required physical
boundary. It may cache immutable path geometry only. Its bounded cache is owned
by coordinator, trajectory-prefix, live-geometry, and tubular-topology revisions.
It invalidates when the trajectory grows, the live endpoint changes, the bit
moves, or connected topology changes. WOB, direction, RPM, torque, and friction
mode never authorize reuse of a force result. Segment order and force summation
remain deterministic.

## Directional and MWD behavior

Trajectory calculations use ordered minimum-curvature stations with measured
depth, inclination, azimuth, TVD, north/east coordinates, and DLS. Existing-hole
geometry must be supplied explicitly or accepted as an assumed-plan-derived
geometry; generated stations retain distinct provenance.

A controller may request oriented slide mode immediately, but slide penetration
is physically gated until surface/string rotation is below the stopped-rotation
tolerance. Rotate/slide transitions therefore appear causally at one-second
truth cadence.

Static survey activity begins only after the string is stationary and supported
in slips. Settle, tool-window, and acquisition boundaries remain separate in
event truth. Mud-pulse transport is evaluated every physical step and requires
a valid downhole BHA, connected circulation, sufficient actual flow and pressure,
and compatible mechanics. A frame completes before incompatible movement or is
aborted by the defined loss policy; it cannot decode after terminal state.

## Observation, units, and deterministic randomness

Internal model quantities use SI units unless a field-facing channel explicitly
documents another unit. Configuration parsing performs explicit source-unit
conversion. Public CSV applies channel-specific display precision and numerical
zero conventions; ground truth and internal state retain full numerical values.

Ideal telemetry is a projection of plant state. Sensor models may add bounded
lag/noise but cannot forge timestamps, required fields, types, or truth meaning.
Randomness uses deterministic named streams derived from the scenario seed and
sample identity. Reordering an unrelated observed channel does not change another
channel's noise sequence.

## Provenance and calibration

Run metadata records the installed distribution/build identity, scenario hash,
seed, rig/procedure/equipment identities, formation source IDs, calibration
ledger identity and hash, reference identity, anchor and synthetic-region bounds,
and physical-tally provenance. Generated pipe lengths are labelled synthetic
inventory, never measured tally.

Calibration ledgers resolve every active conditioned parameter to its executable
path and value and classify its ownership/provenance. FORGE comparisons using the
same compact interval for fitting and scoring are labelled in-sample calibration
closure, not held-out validation. Bundled adapted FORGE target data retain their
CC BY 4.0 attribution; project source remains Apache-2.0. See
[`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md).

The runtime does not expose a general automatic calibration pipeline for
arbitrary user datasets. The calibration module is a developer seam for one
explicit bounded parameter and a caller-supplied simulation projection. The
installed FORGE scenarios consume reviewed, machine-validated ledgers produced
during development; they do not fit themselves during ordinary generation.

## Observation and export boundary

The default `field_surface_v1` projection is a stable public schema. It contains
surface-operational values and annotations, not exact trajectory, bit-side
power, string-force, or model-validity truth. `canonical_si_v1` is a deliberate
Python diagnostic projection. `surveys.csv` contains only received/decoded
surveys; its declared header remains present for a zero-survey result.
`pipe_tally.csv` is produced from the immutable physical tally plus
the exact rig stand grouping.

Default export is atomic and terminal-only: files are written into staging and
promoted only after a complete set succeeds. `run_metadata.json` describes the
schema, units, hashes, model identities, synthetic clock, and source/licence
provenance. The WITSML adapter maps the same public surface/survey rows into a
static 1.4.1.1 package; it is not a second simulation truth.

## Package and API boundary

The package root intentionally exposes scenario load/run/export functions,
typed public configuration, immutable results/snapshots, stable projections,
and selected extension protocols. Mutable rig implementation state and retired
procedure authorities are not root-public. Explicit prepositioned-fixture and
calibration helpers live in specialist modules so they cannot be mistaken for
the normal generation workflow.

The wheel contains runtime source and required JSON data. The sdist additionally
contains reviewed tests, benchmarks, tools, and public documentation under an
exact fail-closed member contract. Neither artifact includes generated outputs,
review material, raw source datasets, or local development files.

## Extension and validation boundary

The public extension seams are typed subsystem protocols and configuration
objects whose outputs are validated at composition or plant boundaries. New
models must preserve units, finite values, physical limits, timestamps, state
ownership, and deterministic replay.

Acceptance is based on mechanisms and invariants, not plausible-looking traces:

- dimensional and power closure;
- actuator and equipment-envelope bounds;
- bit/hole and tubular conservation;
- trajectory geometry and station ordering;
- lifecycle, support, survey, and terminal invariants;
- fixed-seed replay and observation-cadence independence;
- installed-artifact operation and provenance/license closure;
- explicit reduced-order limitations and in-sample calibration terminology.
