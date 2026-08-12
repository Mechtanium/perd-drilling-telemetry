# Scenario format

This is the public JSON authoring reference for scenario schema version 2.
`scenario_from_mapping()` and `load_scenario()` are the executable authority:
unknown keys are rejected instead of ignored. All numbers must be finite; a
JSON boolean is not accepted where an integer or real value is required.

## Conventions

- SI units are used unless the field name states a conventional unit such as
  `_rpm`, `_spm`, `_m_per_hr`, `_deg`, or `_kpa`.
- MD means measured depth; TVD is vertical depth positive downward.
- Imported azimuth is clockwise from north. Internal angles are radians, while
  JSON imported-plan angles explicitly select `deg` or `rad`.
- Normal public execution requires `physics_dt_ms: 1000`.
- `telemetry_dt_ms` must be a positive integer multiple of the physics step.
- Schema v1 is accepted only as a loader migration boundary. Author new files
  with schema v2.

## Top-level object

| Key | Type | Required | Default/purpose |
| --- | --- | --- | --- |
| `schema_version` | integer | yes | Must be `2` for a newly authored scenario. |
| `name` | string | no | `unnamed-scenario`; nonempty scenario identity. |
| `seed` | nonnegative integer | no | `42`; owns physical tally and deterministic random streams. |
| `simulation` | object | no | Fixed-step and output settings. |
| `well_plan` | object | yes | User-authored planned-trajectory objective: imported stations or a generated shape. |
| `run` | object | recommended | Run identity and drilling interval; otherwise inferred from plan defaults. |
| `rig` | object | yes | Required in schema v2. |
| `pipe_joints` | array | no | Strict user-supplied authoritative physical tally; omitted means generate once. |
| `schedule` | object | no | Procedure timings and command objectives. |
| `hydraulics` | object | no | Pump and pressure model. |
| `fluid` | object | no | Reduced-order fluid properties. |
| `axial` | object | no | String/hoisting mechanics. |
| `rotary` | object | no | Surface rotary envelope and inertia. |
| `bit` | object | no | Generic/reference PDC bit response. |
| `formation` | object | no | Defaults to one generic medium-strength profile. |
| `directional` | object | no | Directional selection, steering, and controller. |
| `drivetrain` | object | no | PDM installation flag. |
| `equipment_profile` | string | no | `default`; selects a complete registered assembly/equipment profile. |
| `torque_drag` | object | no | Reduced-order soft-string settings. |
| `trajectory_record_interval_m` | positive real | no | `5.0`; actual trajectory record spacing. |
| `telemetry` | object | no | Survey transport method. |

## `simulation`

| Field | Type/unit | Default | Constraint |
| --- | --- | --- | --- |
| `physics_dt_ms` | integer ms | `1000` | Normal product scenarios accept only `1000`. |
| `telemetry_dt_ms` | integer ms | `5000` | Positive multiple of `physics_dt_ms`. |
| `max_physics_steps` | integer steps | `100000` | Positive terminal-run guard. |
| `seed` | nonnegative integer | top-level `seed` | If present, must equal the top-level seed. |
| `model_version` | string | `phase8-pdm-drilling-v1` | Descriptive scenario label; not the installed package version. |

Changing only `telemetry_dt_ms` does not change physical evolution.

## `well_plan`

### Imported plan

```json
{
  "source": "imported",
  "name": "vertical-plan",
  "angle_unit": "deg",
  "stations": [
    {"md_m": 0.0, "inclination": 0.0, "azimuth": 0.0},
    {"md_m": 100.0, "inclination": 20.0, "azimuth": 90.0}
  ]
}
```

`angle_unit` is required and is `deg` or `rad`. `stations` must contain at
least two strictly increasing MD rows. Each row requires `md_m`, `inclination`,
and `azimuth`; `tvd_m`, `northing_m`, and `easting_m` are optional finite
coordinates. If supplied, coordinates describe the imported trajectory's
explicit starting reference. The plan is classified as assumed input.

### Generated plan

```json
{
  "source": "generated",
  "options": {
    "shape": "build_and_hold",
    "kickoff_md_m": 100.0,
    "build_rate_deg_per_30m": 10.0,
    "target_inclination_deg": 30.0,
    "azimuth_deg": 90.0,
    "lateral_length_m": 1000.0,
    "hold_length_m": 0.0,
    "seed": 42
  }
}
```

Allowed shapes are `vertical`, `build_and_hold`, `build_horizontal`, and
`s_shape`. Defaults are shown above except `shape`, whose default is
`build_horizontal`, `kickoff_md_m` (`300`), build rate (`3` degrees/30 m), and
target inclination (`90` degrees). Lengths are nonnegative; a nonvertical shape
requires positive build rate. Target inclination is in `[0, 180)`. This is a
deterministic shape generator, not an optimizer or anti-collision planner.
This is partial well-plan capability in ordinary language: users can author
directional stations/objectives, but v0.1 does not implement an industry
well-plan interchange format, target optimizer, anti-collision, or geosteering
workflow.

## `run`

| Field | Type/unit | Default | Meaning/constraint |
| --- | --- | --- | --- |
| `well_id` | string | `SCENARIO` | Nonempty identity. Named FORGE values also select their packaged provenance ledger. |
| `run_id` | string | `RUN-001` | Nonempty run identity. |
| `job_number` | string | `SCENARIO` | Nonempty job identity. |
| `section` | enum | `build` | `vertical`, `build`, or `lateral`. |
| `start_time` | ISO 8601 string | `2026-01-01T00:00:00` | Start of the synthetic clock. |
| `start_md_m` | m MD | plan start/inferred | Existing-hole depth and drilling interval top. |
| `end_md_m` | m MD | plan end | Final TD; must exceed start MD. |
| `rop_m_hr` | m/h | `30` | Run-plan/reference input used where applicable; positive. |
| `pipe_length_m` | m | `10` | Mean/nominal physical joint length and user-tally validation centre; positive. |

Existing hole does not mean predeployed pipe. `full_operation` still begins at
surface and physically trips into `start_md_m`.

## `rig`

```json
{
  "profile": "generic_conventional_v1",
  "procedure": "generic_top_drive_v1",
  "initialization": {
    "mode": "full_operation",
    "prehistory_omitted": false
  }
}
```

Registered generic rig profiles are `generic_conventional_v1` (single joints)
and `precision_st1200_v1` (triples). Packaged reference scenarios also use
well-specific `forge_*_synthetic_conditioned_rig_v1` profiles. Registered
procedures are `default_conventional_procedure_v1`, `generic_top_drive_v1`, and
the corresponding packaged `forge_*_synthetic_conditioned_procedure_v1`
profiles. Names are exact; a typo is rejected.

`initialization.mode` is either:

- `full_operation`: the normal public workflow. `prehistory_omitted` must be
  false in normal scenarios; BHA and pipe begin at surface.
- `prepositioned_interval`: an explicit developer/calibration fixture. The CLI
  requires `--allow-prepositioned-fixture`; it is not normal generation.

The developer mode can also specify `initial_bit_depth_m`,
`initial_connected_length_m`, `initial_deployed_length_m`,
`initial_support_mode` (`hook` or `slips`),
`initial_top_drive_connected`, and `initial_block_position_m`. Do not put those
fields in an ordinary full operation.

## `pipe_joints`

Omit this block for deterministic generated synthetic inventory. The current
public generator is `bounded_normal`: mean `run.pipe_length_m`, standard
deviation `0.6 m`, hard joint bounds `max(1 m, 0.75 × mean)` through
`1.25 × mean`, with a further upper clip when required to keep the exact stand
inside rig block travel. Sampling occurs once with the scenario seed. These
settings and the artifact hash are recorded in `run_metadata.json`.

To provide a physical tally, supply rows in physical order:

```json
[
  {
    "joint_id": "J-CUSTOM-0001",
    "joint_number": 1,
    "joint_length_m": 10.2,
    "planned_survey": false
  },
  {
    "joint_id": "J-CUSTOM-0002",
    "joint_number": 2,
    "joint_length_m": 9.8,
    "planned_survey": true
  }
]
```

Rows allow:

| Field | Type | Rule |
| --- | --- | --- |
| `joint_id` | string | Optional default `J-NNNN`; must be nonempty and unique. |
| `joint_number` | integer | Optional positional default; if present must be contiguous from 1. |
| `joint_length_m` | m | Use this or `bottom_md_m`; must be finite and within 75–125% of `run.pipe_length_m`. |
| `top_md_m`, `bottom_md_m` | m | Optional explicit cumulative coordinates; must be contiguous from zero and agree with length. |
| `planned_survey` | boolean | Default false; for a multi-joint stand, at most the final joint may request a survey. |

The complete tally must reach TD after accounting for the resolved BHA and one
handling stand, and each grouped stand must fit within selected block travel.
The source is recorded as `user_supplied`; the simulator does not claim it was
measured.

## `schedule`

All fields are optional and use these typed defaults:

| Field | Unit/default | Purpose |
| --- | --- | --- |
| `pickup_bha_duration_s`, `laydown_bha_duration_s` | s, `1200` each | Reduced-order handling durations. |
| `settle_duration_s` | s, `40` | Stationary survey settling boundary. |
| `tool_window_duration_s` | s, `60` | Survey tool window boundary. |
| `default_survey_procedure_duration_s` | s, `120` | Acquisition duration. |
| `survey_off_bottom_m` | m, `1.0` | Static-survey clearance. |
| `work_pipe_cycles_before_survey` | count, `1` | Nonnegative pre-survey cycles. |
| `maintain_circulation_during_work_pipe` | bool, `true` | Work-pipe pump policy. |
| `maintain_rotation_during_work_pipe` | bool, `true` | Work-pipe rotary policy. |
| `static_survey_requires_pumps_down` | bool, `true` | Static-survey pump policy; mud pulse overrides with required circulation. |
| `pump_speed_command_spm` | SPM, `120` | Pump target, not actual flow. |
| `rotary_speed_command_rpm` | rpm, `70` | Surface rotary target. |
| `drilling_set_down_distance_command_m` | m, `0` | Surface set-down request; positive drilling scenarios normally set it explicitly. |
| `drilling_mode` | enum, `ROTARY` | `ROTARY`, `MOTOR_ROTATE`, or `SLIDE`; `RSS` rejects. |
| `pickup_safety_margin_s` | s, `300` | Pickup completion guard margin. |
| `laydown_safety_margin_s` | s, `600` | Laydown guard margin. |
| `idle_survey_safety_margin_s` | s, `120` | Survey guard margin. |
| `circulation_transition_timeout_s` | s, `600` | Pump/path transition guard. |
| `movement_timeout_s` | s, `7200` | Physical movement guard. |
| `drilling_timeout_s` | s, `14400` | Per drilling-action guard. |

Durations/counts are nonnegative integers. Commands are finite and nonnegative;
`survey_off_bottom_m` is positive.

## Physical configuration blocks

The following are advanced physical settings. Omission selects the tested
generic defaults. Change them only with an explicit engineering basis.

### `hydraulics`

`pressure_model` is `lumped` (one `R×Q²` system resistance) or `decomposed`
(surface, string, BHA, motor, nozzle, and annular components). Important fields
and defaults:

| Field | Unit/default |
| --- | --- |
| `pump_displacement_m3_per_stroke` | m³/stroke, `0.012` |
| `volumetric_efficiency` | fraction `(0,1]`, `0.95` |
| `max_pump_spm` | SPM, `180` |
| `pump_ramp_rate_spm_per_s` | SPM/s, `30` |
| `lumped_resistance_kpa_per_m3_min_squared` | kPa/(m³/min)², `5000` |
| `surface_piping_resistance_kpa_per_m3_min_squared` | same, `0` |
| `string_inner_diameter_m` | m, `0.1086` |
| `string_friction_factor` | dimensionless, `0.02` |
| `string_effective_length_scale` | dimensionless, `1` |
| `bha_resistance_kpa_per_m3_min_squared` | kPa/(m³/min)², `0` |
| `effective_bit_nozzle_area_m2` | m², `0` |
| `bit_nozzle_discharge_coefficient` | dimensionless, `0.95` |
| `annulus_hole_diameter_m` | m, `0.22225` |
| `annulus_pipe_outer_diameter_m` | m, `0.127` |
| `annulus_friction_factor` | dimensionless, `0.03` |
| `annulus_effective_length_scale` | dimensionless, `1` |

The annular hole diameter must exceed pipe OD, and bit OD cannot exceed hole
OD. The remaining accepted fields define circulation-start/stop tolerances and
the physical DIFP zero lifecycle:
`circulation_established_speed_tolerance_spm`,
`circulation_established_min_flow_m3_per_min`,
`circulation_stopped_speed_tolerance_spm`,
`circulation_stopped_flow_tolerance_m3_per_min`,
`circulation_stopped_pressure_tolerance_kpa`,
`hydraulic_stability_duration_ms`,
`difp_baseline_settle_duration_ms`, `difp_baseline_spm_tolerance`,
`difp_baseline_flow_tolerance_m3_per_min`,
`difp_baseline_spp_rate_tolerance_kpa_per_s`, `off_bottom_clearance_m`, and
`baseline_operating_point_spm_tolerance`. Their defaults come from
`HydraulicConfig`; tolerances are nonnegative and duration values are
nonnegative integer milliseconds.

### `fluid`

| Field | Unit/default |
| --- | --- |
| `density_kg_per_m3` | kg/m³, `1200` |
| `apparent_viscosity_pa_s` | Pa·s, `0.001` |

Both must be positive. This is not a full rheology model.

### `axial`

| Field | Unit/default | Meaning |
| --- | --- | --- |
| `steel_density_kg_per_m3` | kg/m³, `7850` | String material density. |
| `steel_youngs_modulus_pa` | Pa, `197e9` | Elastic modulus. |
| `max_hoist_speed_m_per_s` | m/s, `1` | Direct component-call limit; normal rig motion also uses profile limits. |
| `max_hoist_acceleration_m_per_s2` | m/s², `1` | Direct component-call limit. |
| `max_hookload_n` | N, `3e6` | Maximum resolved **string payload** after the selected vertical/T&D solve. |
| `max_surface_string_position_m` | m, `6000` | Position bound. |
| `surface_suspended_assembly_mass_kg` | kg, `0` | Rig-side mass added at public load-cell boundary. |
| `axial_state_tolerance_m` | m, `0.001` | State consistency tolerance, not contact snapping. |

Gross public hook capacity is separately owned by the selected rig profile.

### `rotary`

| Field | Unit/default |
| --- | --- |
| `maximum_surface_rpm` | rpm, `182` |
| `maximum_continuous_torque_nm` | N m, `30218.47043241025` |
| `maximum_continuous_power_w` | W, `268980.0200206778` |
| `effective_rotary_inertia_kg_m2` | kg m², `10000` |

All values are positive. The shared budget includes inertia, string/wellbore
drag, and delivered bit torque.

### `bit`

Fields are `name`, `bit_type`, `diameter_m`, calibrated WOB/RPM minima and
maxima, `minimum_modeled_hydraulic_flow_m3_per_min`,
`reference_hydraulic_flow_m3_per_min`,
`minimum_valid_formation_ucs_pa`, `cutting_efficiency`, and
`torque_wob_radius_factor`. Generic defaults are the
`generic-8p5in-pdc-energy-balance-v1` PDC bit. Values are positive,
`cutting_efficiency` is in `(0,1]`, maxima must not be below minima, and the
reference flow must not be below the modeled minimum. Calibrated ranges are
model-validity ranges, not equipment ratings.

### `formation`

```json
{
  "name": "assumed-demo-formation",
  "intervals": [
    {
      "name": "interval-1",
      "top_md_m": 0.0,
      "bottom_md_m": 100.0,
      "ucs_pa": 3000000.0,
      "specific_energy_multiplier": 1.0,
      "torque_multiplier": 1.0,
      "source_id": "DOCS-ASSUMED"
    }
  ]
}
```

Intervals must be ordered/valid according to `FormationProfile`, cover the
complete drilling interval, and use positive material/response values. An
effective calibrated value stored in `ucs_pa` is a model proxy when its ledger
says so; it is not automatically a laboratory UCS measurement.

## Directional, drivetrain, and telemetry

### `directional`

| Field | Type/default | Rule |
| --- | --- | --- |
| `enabled` | bool, `true` | Set false for non-directional composition. |
| `drive` | `pdm` or `surface_rotary`, `pdm` | Surface rotary cannot use PDM steering/controller settings. |
| `assume_existing_hole_follows_plan` | bool, `false` | Required true for directional work when `run.start_md_m > 0` unless actual existing-hole geometry is supplied programmatically. |
| `steering.slide_dogleg_deg_per_30m` | positive real, `3` | Full nonrotating slide tendency. |
| `steering.rotary_dogleg_fraction` | fraction `[0,1]`, `0` | Fraction of slide tendency during rotary mode. |
| `steering.steering_efficiency` | fraction `[0,1]`, `0.75` | Reduced-order efficiency. |
| `steering.gravity_toolface_min_inclination_deg` | degrees, `3` | Toolface convention boundary. |
| `controller.lookahead_m` | m, `30` | Positive lookahead. |
| `controller.slide_threshold_deg` | degrees, `0.25` | Nonnegative mode threshold. |
| `controller.slide_exit_threshold_deg` | degrees or null, null | Optional slide-to-rotate hysteresis boundary in `[0, slide_threshold_deg]`; null uses the entry threshold. |
| `controller.rotary_mode` | enum, `MOTOR_ROTATE` | `MOTOR_ROTATE` or `ROTARY`; a PDM directional JSON scenario normally uses `MOTOR_ROTATE`. |

### `drivetrain`

The only JSON field is `pdm_enabled` (boolean). If omitted, it defaults true
when directional drilling selects `drive: pdm`. `MOTOR_ROTATE` and `SLIDE`
require a PDM; a PDM also requires a positive pump command.

The schema deliberately selects a complete reviewed motor preset rather than
accepting arbitrary motor coefficients. The generic `default` equipment path
uses the documented reduced-order D075-5095C preset; motor speed follows actual
flow, differential pressure follows current load, and hydraulic/mechanical
power remains bounded. See [DIRECTIONAL_MWD_MODELS.md](DIRECTIONAL_MWD_MODELS.md#pdm-hydraulic-and-drivetrain-behavior).

`equipment_profile` selects one complete registered assembly/equipment group:
`default`, `forge_16a_effective_axial_v1`, `forge_56_effective_axial_v1`, or
`forge_78b_effective_motor_v1`. The FORGE profiles are for their packaged
field-anchored scenarios, not generic equipment substitutions.

### `torque_drag`

| Field | Unit/default |
| --- | --- |
| `axial_friction_factor` | dimensionless, `0.25` |
| `rotational_friction_factor` | dimensionless or null, `null` (use axial value) |
| `maximum_segment_length_m` | m, `30` |

Coefficients are nonnegative and maximum segment length is positive.

### `telemetry`

`method` is:

- `none`: no propagation delay; surveys are available directly.
- `em`: modeled EM BPSK transmission.
- `mud_pulse_qpsk`: modeled mud-pulse QPSK requiring valid circulation, flow,
  SPP, and downhole topology at every active step.

## Cross-field validation

Composition rejects, among other cases:

- non-1-second normal physics cadence or nonintegral output cadence;
- unknown rig/procedure/equipment/telemetry/plan values;
- RSS drilling;
- PDM drilling with no positive pump command;
- bit OD larger than hole OD;
- formation that does not cover `start_md_m` through `end_md_m`;
- directional existing-hole operation without the explicit plan-as-existing-hole
  assumption;
- contradictory surface-rotary/PDM steering selections;
- initial block position beyond rig travel;
- gross rig-side suspended load above selected rig capacity;
- malformed, insufficient, or operationally unsatisfiable physical tallies.

## Complete example A: minimal vertical rotary operation

The soft formation and short timings make this a quick documentation example,
not a representative field prediction. Save it as `minimal-vertical.json`.

```json
{
  "schema_version": 2,
  "name": "minimal-vertical-rotary",
  "seed": 7,
  "simulation": {
    "physics_dt_ms": 1000,
    "telemetry_dt_ms": 5000,
    "max_physics_steps": 5000
  },
  "well_plan": {
    "source": "imported",
    "name": "vertical-plan",
    "angle_unit": "deg",
    "stations": [
      {"md_m": 0.0, "inclination": 0.0, "azimuth": 0.0},
      {"md_m": 35.0, "inclination": 0.0, "azimuth": 0.0}
    ]
  },
  "run": {
    "well_id": "DEMO",
    "run_id": "DEMO-001",
    "job_number": "DOCS",
    "section": "vertical",
    "start_time": "2026-01-01T00:00:00",
    "start_md_m": 30.0,
    "end_md_m": 35.0,
    "rop_m_hr": 120.0,
    "pipe_length_m": 10.0
  },
  "rig": {
    "profile": "generic_conventional_v1",
    "procedure": "generic_top_drive_v1",
    "initialization": {
      "mode": "full_operation",
      "prehistory_omitted": false
    }
  },
  "schedule": {
    "pickup_bha_duration_s": 10,
    "laydown_bha_duration_s": 10,
    "settle_duration_s": 5,
    "tool_window_duration_s": 5,
    "default_survey_procedure_duration_s": 10,
    "survey_off_bottom_m": 1.0,
    "pump_speed_command_spm": 120.0,
    "rotary_speed_command_rpm": 70.0,
    "drilling_set_down_distance_command_m": 0.02,
    "drilling_mode": "ROTARY",
    "movement_timeout_s": 1000,
    "drilling_timeout_s": 2000
  },
  "formation": {
    "name": "assumed-demo-formation",
    "intervals": [
      {
        "top_md_m": 0.0,
        "bottom_md_m": 100.0,
        "ucs_pa": 3000000.0,
        "source_id": "DOCS-ASSUMED"
      }
    ]
  },
  "directional": {"enabled": false},
  "telemetry": {"method": "none"}
}
```

Run it with:

```bash
rig-telemetry-sim generate minimal-vertical.json --output output/minimal-vertical
```

## Complete example B: compact PDM directional operation

This teaching case starts at surface, trips through 100 m of assumed existing
hole, uses a PDM, applies the rotate/slide controller, receives an EM survey,
and returns to surface. It is deliberately only 5 m long and demonstrates the
directional lifecycle, not a complete material build-and-hold profile. Save it
as `motor-directional.json`.

```json
{
  "schema_version": 2,
  "name": "docs-directional-motor",
  "seed": 42,
  "simulation": {
    "physics_dt_ms": 1000,
    "telemetry_dt_ms": 5000,
    "max_physics_steps": 12000,
    "model_version": "directional-mwd-v1"
  },
  "well_plan": {
    "source": "generated",
    "options": {
      "shape": "build_and_hold",
      "kickoff_md_m": 100.0,
      "build_rate_deg_per_30m": 10.0,
      "target_inclination_deg": 30.0,
      "azimuth_deg": 90.0,
      "lateral_length_m": 1000.0
    }
  },
  "run": {
    "well_id": "DOC-DIRECTIONAL",
    "run_id": "DOC-DIRECTIONAL-001",
    "job_number": "DOCS",
    "section": "build",
    "start_time": "2026-01-01T00:00:00",
    "start_md_m": 100.0,
    "end_md_m": 105.0,
    "rop_m_hr": 60.0,
    "pipe_length_m": 12.0
  },
  "rig": {
    "profile": "precision_st1200_v1",
    "procedure": "generic_top_drive_v1",
    "initialization": {
      "mode": "full_operation",
      "prehistory_omitted": false
    }
  },
  "schedule": {
    "pickup_bha_duration_s": 10,
    "laydown_bha_duration_s": 10,
    "settle_duration_s": 5,
    "tool_window_duration_s": 5,
    "default_survey_procedure_duration_s": 10,
    "survey_off_bottom_m": 1.0,
    "pump_speed_command_spm": 120.0,
    "rotary_speed_command_rpm": 70.0,
    "drilling_set_down_distance_command_m": 0.02,
    "drilling_mode": "MOTOR_ROTATE",
    "movement_timeout_s": 2000,
    "drilling_timeout_s": 5000
  },
  "formation": {
    "name": "assumed-directional-demo-formation",
    "intervals": [
      {
        "top_md_m": 0.0,
        "bottom_md_m": 2120.0,
        "ucs_pa": 3000000.0,
        "source_id": "DOCS-ASSUMED"
      }
    ]
  },
  "directional": {
    "enabled": true,
    "drive": "pdm",
    "assume_existing_hole_follows_plan": true
  },
  "drivetrain": {"pdm_enabled": true},
  "telemetry": {"method": "em"}
}
```

Run it with:

```bash
rig-telemetry-sim generate motor-directional.json --output output/motor-directional
```

## Canonical public build-and-hold operation

For the complete directional demonstration, run the bundled, project-authored
synthetic scenario:

```bash
rig-telemetry-sim examples run build_and_hold_motor_full_operation.json \
  --output output/build-hold-demo
```

[`build_and_hold_motor_full_operation.json`](src/rig_telemetry_sim/data/examples/build_and_hold_motor_full_operation.json)
is a complete runnable schema-v2 scenario, not a partial snippet. It starts at
surface, trips through a 100 m assumed existing vertical hole, drills to 250 m,
uses a generated 20°/90° build-and-hold objective, PDM motor-rotate and slide,
EM surveys, work-pipe and connections, then trips out and lays down the BHA.
Its steering values are explicit reduced-order synthetic demonstration inputs,
not an OEM motor/BHA characterization or a field plan.

## Export contracts

Default CLI generation writes the files described in [README.md](README.md).
`pipe_tally.csv` columns are exactly:

```text
joint_id,joint_number,joint_length_m,stand_id,stand_number,
position_in_stand,stand_length_m,cumulative_pipe_length_m
```

`surveys.csv` columns are exactly:

```text
survey_id,drilling_interval_id,stand_id,constituent_joint_ids,
planned_survey_association,acquired_at,received_at,md_m,inclination_deg,
azimuth_deg,tvd_from_reference_m,northing_from_reference_m,
easting_from_reference_m,dls_deg_per_30m,quality,transport_method,decode_status
```

Survey IDs, physical drilling interval IDs, stands, and joints are independent
identities. Final partial footage does not invent a joint or reuse a survey ID.
The header is always written. When no survey is acquired, `surveys.csv` has
these declared columns and zero data rows; no sentinel survey is fabricated.
