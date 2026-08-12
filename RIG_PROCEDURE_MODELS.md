# Rig procedure models

This document is the operational authority for the current rig-first procedure
system. Procedures request objectives; the physical plant owns whether and when
those objectives are achieved. Scenario fields are in
[SCENARIO_FORMAT.md](SCENARIO_FORMAT.md), and subsystem ownership is summarized
in [ARCHITECTURE.md](ARCHITECTURE.md).

## Core rule

An action name cannot directly set hole growth, contact, WOB, hookload, flow,
pressure, RPM, torque, motor load, or trajectory response. `RigProcedureExecutor`
emits `ControlIntent`; machinery and plant models advance actual state under
finite rate, topology, capacity, load, and energy limits. The executor completes
an action only when its physical predicate is true.

The current procedure system replaced earlier timing-only operation authority.
There is no installed scheduler that independently controls physical truth.

## Normal lifecycle

```text
surface
  -> pickup_bha
  -> trip_in
  -> arrive causally at existing hole bottom
  -> drilling startup
  -> drill ahead / connect / work pipe / survey
  -> finish drilling exactly at TD
  -> trip_out
  -> laydown_bha
  -> validated terminal surface state
```

An existing 600 m hole still starts with bit depth zero. The resolved BHA is
picked up and lowered first, then exact sampled physical pipe stands are
connected and lowered until the bit arrives. A prepositioned interval is a
separate explicit developer fixture with omitted history; it is never the
normal generation path.

The bundled `build_and_hold_motor_full_operation.json` uses this same normal
lifecycle. Directional objectives change controller requests during drill
ahead; they do not bypass pickup, trip, connection, work-pipe, survey, trip-out,
laydown, or terminal checks.

## BHA pickup

`pickup_bha` connects the one resolved BHA inventory object used by axial,
hydraulic, T&D, and bit-position models. Handling duration comes from the
procedure profile, while actual connection/deployment state belongs to the rig.
The BHA is lowered in bounded block strokes before pipe is needed. Pickup cannot
complete by merely advancing elapsed time if inventory/topology is wrong.

## Trip in

Trip-in consumes the actual grouped stands built from the authoritative joint
tally:

1. prepare/support the current string;
2. connect the next exact stand;
3. transfer support to the hook/top drive;
4. lower at bounded speed, acceleration, and braking;
5. stop at the physical stroke/arrival boundary;
6. repeat until the bit reaches the existing-hole target.

Stand length is the exact sum of its constituent joints, not nominal length.
Connected length, deployed BHA, deployed pipe, surface remainder, block travel,
and inventory location must reconcile at every step.

## Drilling startup

The normal startup sequence establishes machinery causally:

```text
pumps_up -> rotary_up -> re_zero_stabilize -> return_to_bottom -> establish_wob
```

Applicable modes may omit a machinery target they do not use. Pump and rotary
commands are targets; actual SPM, flow, SPP, RPM, torque, and PDM response ramp
under the selected equipment models. `establish_wob` transfers load only after
the bit reaches contact.

The DIFP baseline request is a procedure observation window, not authority to
capture. The plant independently requires connected circulation, adequate and
stable pump/flow, settled SPP, off-bottom clearance, negligible WOB/motor load,
and a compatible topology. Activity names cannot authorize it.

## Drill ahead

During `drill_ahead`, the procedure requests the selected drilling mode,
machinery targets, and surface set-down. Hole depth advances only when the
physical bit-rock solve returns positive penetration under valid contact,
rotation/drive, load, flow applicability, capacity, and energy conditions.

The current physical drilling interval has its own monotonic `INT-*` identity.
Its length is actual hole growth, not automatically a full joint or stand. At
TD, a final partial interval stops exactly at target depth without connecting an
extra stand or reusing an identifier.

## Connection

When available block/connected-string geometry is exhausted before TD, the
procedure executes a multi-action connection. In reduced form it:

- stops feed under finite braking;
- removes WOB and moves off bottom;
- handles configured rotary/pump shutdown or retained state;
- sets slips and transfers string support;
- disconnects the top drive;
- positions the block;
- connects the next exact stand;
- reconnects and transfers support back to the hook;
- restarts pumps/rotation and returns causally to bottom.

The next stand's sampled length determines the new available geometry. No
planning counter determines physical connection depth.

## Work pipe

The generic pre-survey policy can execute one or more reduced-order work-pipe
cycles. It moves the hook-supported string within the available physical
travel, then returns to the configured off-bottom survey clearance.
`maintain_circulation_during_work_pipe` and
`maintain_rotation_during_work_pipe` independently request machinery state.
Movement remains rate-limited and T&D resolves the appropriate pickup,
slack-off, and combined rotational contact loads.

This is a transparent generic procedure, not a universal field practice or a
detailed reaming/backreaming model.

## Static survey

Support preparation and survey activity are intentionally distinct:

```text
return_off_bottom
  -> stop_block
  -> set_slips
  -> transfer_to_slips
  -> survey/settle
  -> survey/tool_window
  -> survey/acquire
```

No static `survey/*` state begins until slips are latched, support mode is
`slips`, and block/string motion is within stationary tolerance. The configured
settle, tool-window, and acquisition durations retain separate event timestamps.

`static_survey_requires_pumps_down` applies to ordinary static/EM behavior. A
mud-pulse survey instead retains the physically required circulation while the
string remains slips-supported. The rig cannot enter an incompatible
connection/movement action while a valid frame is still active.

Each acquisition receives a run-unique survey ID separate from drilling
interval, stand, and joint identities. Reacquisitions and final partial
intervals therefore remain unambiguous.

## Motor and rotary transitions

PDM eligibility follows actual motor-through flow and circulation topology.
When a pump-down command is issued, actual SPM and flow decay physically; motor
and bit RPM persist until the operating flow envelope/path is lost.

The surface rotary drive shares one instantaneous torque/power envelope across
inertia, string/wellbore rotational drag, and bit delivery. A stop request uses
finite braking and integrates stopping displacement. Loaded bit response remains
loaded until the axial state physically unloads.

For a transition to `SLIDE`, the procedure/controller may change the requested
mode immediately, but drilling footage is inhibited until surface/string
rotation reaches the stopped tolerance. Returning to rotate waits for the
actual ramp before the corresponding physical response appears.

In the public build-and-hold example this produces visible initial
motor-rotate footage, finite braking with no slide penetration, flowing-PDM
slide footage, and subsequent motor-rotate tangent/hold drilling.

## Finish drilling

At target TD, the procedure stops further penetration, removes set-down/WOB,
moves off bottom as required, and resolves any configured final survey. Terminal
progress does not advance a frozen plant clock simply to complete transport. A
frame must complete under physical conditions or abort before subsequent
incompatible handling.

## Trip out

Trip-out reverses the physical inventory path in bounded pulls:

1. raise the connected string within physical travel;
2. stop under finite braking;
3. set slips and transfer support;
4. disconnect/remove the exposed exact stand;
5. reconnect/transfer as required;
6. repeat until pipe and then BHA return to surface.

Pickup/slack-off directional T&D loads enter the real axial path. Gross public
hookload includes the rig-side suspended assembly and is checked against gross
rig capacity. String payload and slips capacity keep their narrower boundaries.

## BHA laydown and terminal state

`laydown_bha` disconnects the same BHA that was picked up and used by the plant.
A successful terminal state requires, at one exact physical boundary:

- bit/BHA at surface;
- no connected or deployed tubular inventory;
- pipe stands returned to their terminal surface location;
- pumps and rotary stopped;
- safe support/topology state;
- no active telemetry transmission;
- one final terminal event and coincident terminal observation;
- `completion_status == complete` in physical and rig snapshots.

Default export cross-checks those facts and rejects a mutable/partial/forged
completion story.

## Timeouts and failure

Procedure profiles define action timeouts and safety margins. The coordinator's
`max_physics_steps` is an additional whole-run guard. An unsupported mechanics
condition, capacity breach, invalid topology, impossible tally, or timeout fails
explicitly; the simulator does not shape output to hide it.

## Procedure profiles

Public schema v2 uses exact registered profile IDs. The generic profiles are
`default_conventional_procedure_v1` and `generic_top_drive_v1`; packaged FORGE
scenarios use clearly named synthetic-conditioned profiles. Profile names
select procedure policy, not a claim that unobserved field timing was measured.

The schedule block can configure survey/work-pipe policy, pump/rotary/set-down
targets, drilling mode, handling/survey durations, and timeout guards. See
[SCENARIO_FORMAT.md](SCENARIO_FORMAT.md#schedule).

## Observable projection

Procedure activity and phase are neutral annotations in public telemetry. They
describe what the simulator is attempting/doing; they are not vendor Rig State
values and never override physical channels. The surface row is projected from
the coincident physical/rig boundary. Privileged `events.json` contains richer
action timestamps and physical associations.

## Limitations

The shared limitations list is in [README.md](README.md#limitations). Procedure-
specific reductions include generic BHA pickup/laydown, simplified connection
and work-pipe mechanics, profile-based rather than field-reconstructed timing,
and no detailed crew, iron-roughneck, elevator, casing, cementing, well-control,
or safety workflow.
