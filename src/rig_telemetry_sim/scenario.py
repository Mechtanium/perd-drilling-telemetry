"""JSON scenario loading and programmatic reference-run construction."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, cast

from ._validation import is_finite_real
from .config import (
    AxialMechanicsConfig,
    BitConfig,
    DrillingMode,
    FluidConfig,
    HydraulicConfig,
    OperationalScheduleConfig,
    RotaryDriveConfig,
    SimulationSettings,
)
from .models import FormationInterval, FormationProfile, PipeJoint, RunPlan, Section
from .mwd import SurveyModel
from .physics.steering import (
    BentMotorSteering,
    DirectionalControllerConfig,
    DirectionalController,
    RuleBasedDirectionalController,
    SteeringConfig,
    SteeringModel,
)
from .physics.torque_drag import (
    SoftStringTorqueAndDrag,
    TorqueDragConfig,
    TorqueAndDragModel,
)
from .planning import generate_physical_pipe_tally
from .reference_configs import (
    forge_16a_effective_axial_assembly,
    forge_16a_effective_directional_drive,
    forge_56_effective_axial_assembly,
    forge_78b_effective_motor_assembly,
    forge_78b_effective_motor_drive,
    generic_8p5in_pdc_bit,
    generic_medium_strength_formation_profile,
    sourced_baker_hughes_d075_5095c_pdm,
    sourced_vertical_reference_assembly,
)
from .rig import (
    ProcedureProfile,
    RigInitialization,
    RigProfile,
    procedure_profile,
    rig_profile,
)
from .simulation import SimulationCoordinator, build_run_context
from .sensors import SurfaceSensorModel
from .telemetry_transport import (
    EMTelemetryTransport,
    MudPulseQPSKTelemetryTransport,
    TelemetryTransport,
)
from .trajectory import (
    DirectionalStation,
    GeneratedWellPlanConfig,
    TrajectoryCalculator,
    WellPlan,
    generate_well_plan,
)


SCENARIO_SCHEMA_VERSION = 2
_MISSING = object()


@dataclass(frozen=True)
class Scenario:
    """Resolved user scenario.

    A normal generated scenario has ``full_operation`` initialization and is
    therefore a complete surface-to-surface rig operation.  A prepositioned
    interval remains a deliberately explicit developer/calibration fixture;
    callers must opt into executing one through
    :func:`run_prepositioned_fixture` (or the corresponding explicit flag).
    """

    name: str
    settings: SimulationSettings
    run: RunPlan
    pipe_joints: tuple[PipeJoint, ...]
    well_plan: WellPlan
    schedule: OperationalScheduleConfig
    hydraulic: HydraulicConfig
    fluid: FluidConfig
    axial: AxialMechanicsConfig
    rotary: RotaryDriveConfig
    bit: BitConfig
    formation: FormationProfile
    directional_enabled: bool
    directional_drive: str
    # A PDM is a drivetrain, not necessarily a steering system.  The default
    # preserves older directional-PDM scenarios, while a vertical motor-rotate
    # reference may explicitly select the same PDM seam without creating a
    # directional controller or torque-and-drag dependency.
    pdm_enabled: bool
    steering_config: SteeringConfig
    directional_controller_config: DirectionalControllerConfig
    assume_existing_hole_follows_plan: bool
    equipment_profile: str
    torque_drag_config: TorqueDragConfig
    trajectory_record_interval_m: float
    telemetry_method: str
    rig_profile: RigProfile
    procedure_profile: ProcedureProfile
    rig_initialization: RigInitialization
    pipe_tally_source: str
    canonical_scenario_hash: str
    calibration_ledger_id: str | None
    calibration_ledger_hash: str | None
    reference_id: str | None
    public_source_url: str | None
    public_source_license: str | None
    # The schema version belongs to the resolved input, so a result can be
    # traced to the scenario contract that created it without retaining raw
    # JSON throughout the physical models.
    schema_version: int = SCENARIO_SCHEMA_VERSION

    @property
    def is_prepositioned_fixture(self) -> bool:
        """Whether this is an intentionally downhole-focused developer fixture."""

        return self.rig_initialization.mode == "prepositioned_interval"


def load_scenario(path: object) -> Scenario:
    """Load an explicit JSON scenario with useful validation failures."""

    scenario_path = _readable_text_resource(path)
    try:
        data = json.loads(scenario_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid scenario JSON: {error.msg}") from error
    if not isinstance(data, Mapping):
        raise ValueError("Scenario root must be a JSON object")
    return scenario_from_mapping(data)


def scenario_from_mapping(data: Mapping[str, Any]) -> Scenario:
    """Resolve JSON-compatible scenario values programmatically."""

    canonical_scenario_hash = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _require_only_keys(
        data,
        {
            "schema_version",
            "name",
            "seed",
            "simulation",
            "well_plan",
            "run",
            "pipe_joints",
            "schedule",
            "hydraulics",
            "fluid",
            "axial",
            "rotary",
            "bit",
            "formation",
            "directional",
            "drivetrain",
            "equipment_profile",
            "torque_drag",
            "trajectory_record_interval_m",
            "telemetry",
            "rig",
        },
        "scenario",
    )
    schema_version = data.get("schema_version")
    if schema_version not in {1, SCENARIO_SCHEMA_VERSION}:
        raise ValueError(
            "scenario.schema_version must be 1 (migration only) or "
            f"{SCENARIO_SCHEMA_VERSION}; got {schema_version!r}"
        )
    seed = data.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    simulation_data = _dataclass_values(
        SimulationSettings,
        data.get("simulation", {}),
    )
    if "seed" in simulation_data and simulation_data["seed"] != seed:
        raise ValueError("simulation.seed must match the top-level seed")
    simulation_data["seed"] = seed
    settings = SimulationSettings(**simulation_data)
    if settings.physics_dt_ms != 1_000:
        raise ValueError(
            "Normal product scenarios require physics_dt_ms=1000; alternate "
            "timesteps are unqualified developer/component-test inputs"
        )
    well_plan = _load_well_plan(data.get("well_plan"))
    run = _load_run(data.get("run"), well_plan)
    pipe_joints_value = data.get("pipe_joints")
    schedule_data = _dataclass_values(
        OperationalScheduleConfig,
        data.get("schedule", {}),
    )
    if "drilling_mode" in schedule_data:
        schedule_data["drilling_mode"] = DrillingMode(schedule_data["drilling_mode"])
    schedule = OperationalScheduleConfig(
        **_dataclass_values(OperationalScheduleConfig, schedule_data)
    )
    resolved_rig_profile, resolved_procedure_profile, resolved_rig_initialization = (
        _load_rig(
            data.get("rig"),
            schema_version=schema_version,
            run=run,
            schedule=schedule,
        )
    )
    directional = data.get("directional", {})
    if not isinstance(directional, Mapping):
        raise ValueError("directional must be an object")
    _require_only_keys(
        directional,
        {
            "enabled",
            "drive",
            "steering",
            "controller",
            "assume_existing_hole_follows_plan",
        },
        "directional",
    )
    directional_enabled = directional.get("enabled", True)
    if not isinstance(directional_enabled, bool):
        raise ValueError("directional.enabled must be a boolean")
    directional_drive = directional.get("drive", "pdm")
    if directional_drive not in {"pdm", "surface_rotary"}:
        raise ValueError("directional.drive must be pdm or surface_rotary")
    assume_existing_hole_follows_plan = directional.get(
        "assume_existing_hole_follows_plan",
        False,
    )
    if not isinstance(assume_existing_hole_follows_plan, bool):
        raise ValueError(
            "directional.assume_existing_hole_follows_plan must be a boolean"
        )
    drivetrain = data.get("drivetrain", {})
    if not isinstance(drivetrain, Mapping):
        raise ValueError("drivetrain must be an object")
    _require_only_keys(drivetrain, {"pdm_enabled"}, "drivetrain")
    pdm_enabled = drivetrain.get(
        "pdm_enabled",
        directional_enabled and directional_drive == "pdm",
    )
    if not isinstance(pdm_enabled, bool):
        raise ValueError("drivetrain.pdm_enabled must be a boolean")
    if schedule.drilling_mode == DrillingMode.RSS:
        raise ValueError("RSS drilling_mode is not implemented")
    if schedule.drilling_mode in {DrillingMode.SLIDE, DrillingMode.MOTOR_ROTATE} and not pdm_enabled:
        raise ValueError("SLIDE and MOTOR_ROTATE drilling require drivetrain.pdm_enabled")
    if directional_enabled and directional_drive == "pdm" and not pdm_enabled:
        raise ValueError("directional.drive=pdm requires drivetrain.pdm_enabled")
    if directional_enabled and directional_drive == "surface_rotary" and pdm_enabled:
        raise ValueError("directional.drive=surface_rotary cannot enable a PDM steering drivetrain")
    if directional_drive == "surface_rotary" and (
        "steering" in directional or "controller" in directional
    ):
        raise ValueError(
            "directional steering/controller settings are inactive for "
            "surface_rotary drive and must be omitted"
        )
    if (
        directional_enabled
        and run.start_md_m > 0.0
        and not assume_existing_hole_follows_plan
    ):
        raise ValueError(
            "Directional operation in an existing hole requires explicit "
            "assume_existing_hole_follows_plan=true or supplied actual geometry"
        )
    equipment_profile = data.get("equipment_profile", "default")
    if equipment_profile not in {
        "default",
        "forge_16a_effective_axial_v1",
        "forge_56_effective_axial_v1",
        "forge_78b_effective_motor_v1",
    }:
        raise ValueError(
            "equipment_profile must be default, forge_16a_effective_axial_v1, "
            "forge_56_effective_axial_v1, or forge_78b_effective_motor_v1"
        )
    string_assembly = {
        "default": sourced_vertical_reference_assembly,
        "forge_16a_effective_axial_v1": forge_16a_effective_axial_assembly,
        "forge_56_effective_axial_v1": forge_56_effective_axial_assembly,
        "forge_78b_effective_motor_v1": forge_78b_effective_motor_assembly,
    }[equipment_profile]()
    bha_handling_length_m = sum(
        component.length_m
        for component in string_assembly.components_from_bit
        if component.is_bha_weight
    )
    pipe_joints = _load_pipe_joints(
        pipe_joints_value,
        run,
        seed,
        stand_joint_count=resolved_rig_profile.stand_joint_count,
        bha_length_m=bha_handling_length_m,
        minimum_connected_length_m=(
            resolved_rig_initialization.initial_connected_length_m or 0.0
        ),
        maximum_stand_length_m=resolved_rig_profile.block_travel_m,
    )
    trajectory_record_interval_m = _finite_float(
        data.get("trajectory_record_interval_m", 5.0),
        "trajectory_record_interval_m",
    )
    if trajectory_record_interval_m <= 0.0:
        raise ValueError("trajectory_record_interval_m must be positive")
    torque_drag_values = _dataclass_values(
        TorqueDragConfig,
        data.get("torque_drag", {}),
    )
    steering_values = _dataclass_values(
        SteeringConfig,
        directional.get("steering", {}),
    )
    controller_values = _dataclass_values(
        DirectionalControllerConfig,
        directional.get("controller", {}),
    )
    if "rotary_mode" in controller_values:
        controller_values["rotary_mode"] = DrillingMode(
            controller_values["rotary_mode"]
        )
    telemetry = data.get("telemetry", {})
    if not isinstance(telemetry, Mapping):
        raise ValueError("telemetry must be an object")
    _require_only_keys(telemetry, {"method"}, "telemetry")
    method_value = telemetry.get("method", "none")
    if not isinstance(method_value, str):
        raise ValueError("telemetry.method must be a string")
    method = method_value.lower()
    if method not in {"none", "em", "mud_pulse_qpsk"}:
        raise ValueError("telemetry.method must be none, em, or mud_pulse_qpsk")
    resolved_hydraulic = HydraulicConfig(
        **_dataclass_values(HydraulicConfig, data.get("hydraulics", {}))
    )
    resolved_bit = (
        generic_8p5in_pdc_bit()
        if "bit" not in data
        else BitConfig(**_dataclass_values(BitConfig, data["bit"]))
    )
    resolved_formation = (
        generic_medium_strength_formation_profile()
        if "formation" not in data
        else _load_formation(data["formation"])
    )
    if resolved_bit.diameter_m > resolved_hydraulic.annulus_hole_diameter_m:
        raise ValueError("bit diameter cannot exceed configured hole diameter")
    if (
        resolved_formation.intervals[0].top_md_m > run.start_md_m
        or resolved_formation.intervals[-1].bottom_md_m < run.end_md_m
    ):
        raise ValueError("formation profile must cover the complete drilling interval")
    if pdm_enabled and schedule.pump_speed_command_spm <= 0.0:
        raise ValueError("PDM operation requires a positive pump operating command")
    if (
        resolved_rig_initialization.initial_block_position_m is not None
        and resolved_rig_initialization.initial_block_position_m
        > resolved_rig_profile.block_travel_m
    ):
        raise ValueError("initial block position exceeds selected rig travel")
    provenance = _reference_provenance(run)
    scenario = Scenario(
        name=_nonempty_string(
            data.get("name", _MISSING), "scenario.name", default="unnamed-scenario"
        ),
        settings=settings,
        run=run,
        pipe_joints=pipe_joints,
        well_plan=well_plan,
        schedule=schedule,
        hydraulic=resolved_hydraulic,
        fluid=FluidConfig(**_dataclass_values(FluidConfig, data.get("fluid", {}))),
        axial=AxialMechanicsConfig(**_dataclass_values(AxialMechanicsConfig, data.get("axial", {}))),
        rotary=RotaryDriveConfig(**_dataclass_values(RotaryDriveConfig, data.get("rotary", {}))),
        bit=resolved_bit,
        formation=resolved_formation,
        directional_enabled=directional_enabled,
        directional_drive=directional_drive,
        pdm_enabled=pdm_enabled,
        steering_config=SteeringConfig(**steering_values),
        directional_controller_config=DirectionalControllerConfig(**controller_values),
        assume_existing_hole_follows_plan=assume_existing_hole_follows_plan,
        equipment_profile=equipment_profile,
        torque_drag_config=TorqueDragConfig(**torque_drag_values),
        trajectory_record_interval_m=trajectory_record_interval_m,
        telemetry_method=method,
        rig_profile=resolved_rig_profile,
        procedure_profile=resolved_procedure_profile,
        rig_initialization=resolved_rig_initialization,
        pipe_tally_source=(
            "generated_synthetic" if pipe_joints_value is None else "user_supplied"
        ),
        canonical_scenario_hash=canonical_scenario_hash,
        calibration_ledger_id=provenance[0],
        calibration_ledger_hash=provenance[1],
        reference_id=provenance[2],
        public_source_url=provenance[3],
        public_source_license=provenance[4],
        schema_version=SCENARIO_SCHEMA_VERSION,
    )
    return scenario


def run_scenario(
    scenario: Scenario,
    *,
    trajectory_calculator: TrajectoryCalculator | None = None,
    torque_drag_model: TorqueAndDragModel | None = None,
    steering_model: SteeringModel | None = None,
    directional_controller: DirectionalController | None = None,
    survey_model: SurveyModel | None = None,
    telemetry_transport: TelemetryTransport | None = None,
    surface_sensor_model: SurfaceSensorModel | None = None,
    record_privileged_dynamics: bool = False,
    allow_prepositioned_fixture: bool = False,
) -> SimulationCoordinator:
    """Compose one scenario with optional programmatic physical-model seams.

    A ``None`` override selects the scenario's named reference model. To
    intentionally disable an optional model, configure the scenario itself
    (for example ``directional.enabled: false`` or ``telemetry.method: none``).
    The returned coordinator is unrun and may be stepped or run to terminal.
    Normal generation is surface-to-surface. A downhole prepositioned
    scenario is accepted only with the explicit developer/calibration opt-in;
    use :func:`run_prepositioned_fixture` when that is the intended purpose.
    """

    if scenario.is_prepositioned_fixture and not allow_prepositioned_fixture:
        raise ValueError(
            "Prepositioned interval is a focused developer/calibration fixture, "
            "not a generated surface-to-surface operation. Use "
            "run_prepositioned_fixture() or explicitly set "
            "allow_prepositioned_fixture=True."
        )
    if scenario.settings.physics_dt_ms != 1_000:
        raise ValueError(
            "Normal scenario execution requires the qualified 1000 ms physics timestep"
        )

    default_transport = {
        "none": None,
        "em": EMTelemetryTransport(),
        "mud_pulse_qpsk": MudPulseQPSKTelemetryTransport(),
    }[scenario.telemetry_method]
    directional_enabled = scenario.directional_enabled
    return SimulationCoordinator(
        build_run_context(
            scenario.run,
            scenario.pipe_joints,
            scenario.settings,
            pipe_tally_source=scenario.pipe_tally_source,
            scenario_name=scenario.name,
            scenario_schema_version=scenario.schema_version,
            canonical_scenario_hash=scenario.canonical_scenario_hash,
            rig_profile_id=scenario.rig_profile.profile_id,
            procedure_profile_id=scenario.procedure_profile.profile_id,
            equipment_profile_id=scenario.equipment_profile,
            formation_source_ids=tuple(
                interval.source_id for interval in scenario.formation.intervals
            ),
            calibration_ledger_id=scenario.calibration_ledger_id,
            calibration_ledger_hash=scenario.calibration_ledger_hash,
            reference_id=scenario.reference_id,
            public_source_url=scenario.public_source_url,
            public_source_license=scenario.public_source_license,
            measured_anchor_bounds_m=(
                (scenario.run.start_md_m, scenario.run.end_md_m)
                if scenario.reference_id is not None
                else None
            ),
            synthetic_region_bounds_m=(
                (
                    (0.0, scenario.run.start_md_m),
                )
                if scenario.reference_id is not None
                and scenario.rig_initialization.mode == "full_operation"
                else ()
            ),
        ),
        scenario.settings,
        scenario.schedule,
        hydraulic_config=scenario.hydraulic,
        fluid_config=scenario.fluid,
        axial_config=scenario.axial,
        rotary_config=scenario.rotary,
        string_assembly={
            "default": sourced_vertical_reference_assembly,
            "forge_16a_effective_axial_v1": forge_16a_effective_axial_assembly,
            "forge_56_effective_axial_v1": forge_56_effective_axial_assembly,
            "forge_78b_effective_motor_v1": forge_78b_effective_motor_assembly,
        }[scenario.equipment_profile](),
        bit_config=scenario.bit,
        formation_profile=scenario.formation,
        pdm_config=(
            {
                "default": sourced_baker_hughes_d075_5095c_pdm,
                "forge_16a_effective_axial_v1": forge_16a_effective_directional_drive,
                "forge_56_effective_axial_v1": sourced_baker_hughes_d075_5095c_pdm,
                "forge_78b_effective_motor_v1": forge_78b_effective_motor_drive,
            }[scenario.equipment_profile]()
            if scenario.pdm_enabled
            else None
        ),
        well_plan=scenario.well_plan,
        assume_existing_hole_follows_plan=(
            scenario.assume_existing_hole_follows_plan
        ),
        trajectory_calculator=trajectory_calculator,
        torque_drag_model=(
            torque_drag_model
            if torque_drag_model is not None
            else SoftStringTorqueAndDrag(scenario.torque_drag_config)
            if directional_enabled
            else None
        ),
        steering_model=(
            steering_model
            if steering_model is not None
            else BentMotorSteering(scenario.steering_config)
            if directional_enabled and scenario.pdm_enabled
            else None
        ),
        directional_controller=(
            directional_controller
            if directional_controller is not None
            else RuleBasedDirectionalController(scenario.directional_controller_config)
            if directional_enabled and scenario.pdm_enabled
            else None
        ),
        survey_model=survey_model,
        trajectory_record_interval_m=scenario.trajectory_record_interval_m,
        telemetry_transport=(
            telemetry_transport
            if telemetry_transport is not None
            else default_transport
        ),
        surface_sensor_model=surface_sensor_model,
        rig_profile_config=scenario.rig_profile,
        procedure_profile_config=scenario.procedure_profile,
        rig_initialization=scenario.rig_initialization,
        record_privileged_dynamics=record_privileged_dynamics,
    )


def run_prepositioned_fixture(
    scenario: Scenario,
    **kwargs: object,
) -> SimulationCoordinator:
    """Run an explicit downhole-focused developer/calibration fixture.

    This helper intentionally cannot be mistaken for the ordinary generated
    operation path. It exists for fitting, isolated physics regression, and
    bounded benchmark work; its unobserved prehistory is not synthetic output.
    """

    if not scenario.is_prepositioned_fixture:
        raise ValueError("run_prepositioned_fixture requires prepositioned_interval")
    return run_scenario(
        scenario,
        allow_prepositioned_fixture=True,
        **kwargs,
    )


def full_operation_from_prepositioned_fixture(scenario: Scenario) -> Scenario:
    """Create a normal surface-start operation from a focused fixture's model.

    This deliberately carries only calibrated rig/BHA/formation/operating
    parameters forward. It discards the fixture's downhole deployment state:
    the existing-hole depth in ``RunPlan`` remains, while the generated BHA
    begins at surface and reaches the target interval through the ordinary
    unified pickup/trip-in procedure.
    """

    if not scenario.is_prepositioned_fixture:
        raise ValueError("full-operation conversion requires a prepositioned fixture")
    return replace(
        scenario,
        rig_initialization=RigInitialization(
            mode="full_operation",
            prehistory_omitted=False,
        ),
        canonical_scenario_hash=hashlib.sha256(
            f"{scenario.canonical_scenario_hash}:full-operation".encode("utf-8")
        ).hexdigest(),
    )


def _reference_provenance(
    run: RunPlan,
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """Resolve bundled public-reference identity without importing target data."""

    artifacts = {
        "FORGE-16A78-32": (
            "forge_16a_build_hold_v1.json",
            "forge_16a_build_hold_targets.json",
        ),
        "FORGE-16B78-32": (
            "forge_16b_directional_v2.json",
            "forge_16b_directional_targets.json",
        ),
        "FORGE-56-32": (
            "forge_56_32_vertical_v1.json",
            "forge_56_32_vertical_targets.json",
        ),
        "FORGE-58-32": (
            "forge_58_32_vertical_v1.json",
            "forge_58_32_vertical_targets.json",
        ),
        "FORGE-78B-32": (
            "forge_78b_32_motor_vertical_v1.json",
            "forge_78b_32_motor_vertical_targets.json",
        ),
    }
    names = artifacts.get(run.well_id)
    if names is None:
        return (None, None, None, None, None)
    data_root = Path(__file__).resolve().parent / "data"
    ledger_path = data_root / "calibration" / names[0]
    target_path = data_root / "reference_data" / names[1]
    target = json.loads(target_path.read_text(encoding="utf-8"))
    return (
        names[0].removesuffix(".json"),
        hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        str(target.get("reference_id") or names[1].removesuffix("_targets.json")),
        str(target["source_url"]),
        str(target["source_license"]),
    )


def _load_rig(
    value: object,
    *,
    schema_version: object,
    run: RunPlan,
    schedule: OperationalScheduleConfig,
) -> tuple[RigProfile, ProcedureProfile, RigInitialization]:
    """Resolve schema-v2 rig capability, procedure, and start state."""

    if schema_version == 1 and value is None:
        # Loader-only migration for external alpha callers. Normal generated
        # runs now retain the same surface-to-surface contract as shipped
        # schema-v2 full-operation scenarios; existing hole depth is not a
        # request to predeploy a BHA.
        profile = rig_profile("generic_conventional_v1", nominal_joint_length_m=run.pipe_length_m)
        procedure = procedure_profile("default_conventional_procedure_v1", schedule)
        return (
            profile,
            procedure,
            RigInitialization(mode="full_operation", prehistory_omitted=False),
        )
    if not isinstance(value, Mapping):
        raise ValueError("scenario.rig must be an object in schema v2")
    _require_only_keys(value, {"profile", "procedure", "initialization"}, "rig")
    profile_id = value.get("profile")
    procedure_id = value.get("procedure")
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("rig.profile must be a non-empty string")
    if not isinstance(procedure_id, str) or not procedure_id:
        raise ValueError("rig.procedure must be a non-empty string")
    registered_procedures = {
        "default_conventional_procedure_v1",
        "generic_top_drive_v1",
        *(
            f"forge_{well}_synthetic_conditioned_procedure_v1"
            for well in ("16a", "16b", "56", "58", "78b")
        ),
    }
    if procedure_id not in registered_procedures:
        raise ValueError(f"Unknown procedure profile ID: {procedure_id}")
    profile = rig_profile(profile_id, nominal_joint_length_m=run.pipe_length_m)
    procedure = procedure_profile(procedure_id, schedule)
    initial = value.get("initialization")
    if not isinstance(initial, Mapping):
        raise ValueError("rig.initialization must be an object")
    _require_only_keys(
        initial,
        {
            "mode",
            "prehistory_omitted",
            "initial_bit_depth_m",
            "initial_connected_length_m",
            "initial_deployed_length_m",
            "initial_support_mode",
            "initial_top_drive_connected",
            "initial_block_position_m",
        },
        "rig.initialization",
    )
    mode = initial.get("mode")
    if mode not in {"full_operation", "prepositioned_interval"}:
        raise ValueError("rig.initialization.mode must be full_operation or prepositioned_interval")
    prehistory_omitted = initial.get("prehistory_omitted", False)
    if not isinstance(prehistory_omitted, bool):
        raise ValueError("rig.initialization.prehistory_omitted must be a bool")
    top_drive_connected = initial.get("initial_top_drive_connected", True)
    if not isinstance(top_drive_connected, bool):
        raise ValueError("rig.initialization.initial_top_drive_connected must be a bool")
    support_mode = initial.get("initial_support_mode", "hook")
    if support_mode not in {"hook", "slips"}:
        raise ValueError("rig.initialization.initial_support_mode must be hook or slips")
    def optional(name: str) -> float | None:
        value = initial.get(name)
        return None if value is None else _finite_float(value, f"rig.initialization.{name}")
    return (
        profile,
        procedure,
        RigInitialization(
            mode=mode,
            prehistory_omitted=prehistory_omitted,
            initial_bit_depth_m=optional("initial_bit_depth_m"),
            initial_connected_length_m=optional("initial_connected_length_m"),
            initial_deployed_length_m=optional("initial_deployed_length_m"),
            initial_support_mode=support_mode,
            initial_top_drive_connected=top_drive_connected,
            initial_block_position_m=optional("initial_block_position_m"),
        ),
    )


def _readable_text_resource(path: object) -> Any:
    """Accept explicit paths and installed-package JSON resources."""

    if hasattr(path, "read_text"):
        return path
    if isinstance(path, (str, Path)):
        return Path(path)
    raise ValueError("Scenario path must be a path or readable package resource")


def _load_well_plan(value: object) -> WellPlan:
    if not isinstance(value, Mapping):
        raise ValueError("well_plan must be an object with source and stations/options")
    _require_only_keys(
        value,
        {"source", "name", "angle_unit", "stations", "options"},
        "well_plan",
    )
    source = value.get("source", "generated")
    if source == "generated":
        options = value.get("options", {})
        if not isinstance(options, Mapping):
            raise ValueError("well_plan.options must be an object")
        return generate_well_plan(GeneratedWellPlanConfig(**_dataclass_values(GeneratedWellPlanConfig, options)))
    if source != "imported":
        raise ValueError("well_plan.source must be generated or imported")
    angle_unit = value.get("angle_unit")
    if angle_unit not in {"deg", "rad"}:
        raise ValueError("Imported well plan requires explicit angle_unit deg or rad")
    stations = value.get("stations")
    if not isinstance(stations, list):
        raise ValueError("Imported well plan requires a stations list")
    resolved: list[DirectionalStation] = []
    for index, row in enumerate(stations):
        if not isinstance(row, Mapping):
            raise ValueError(f"well_plan.stations[{index}] must be an object")
        _require_only_keys(
            row,
            {"md_m", "inclination", "azimuth", "tvd_m", "northing_m", "easting_m"},
            f"well_plan.stations[{index}]",
        )
        try:
            md = _finite_float(row["md_m"], f"well_plan.stations[{index}].md_m")
            inclination = _finite_float(
                row["inclination"], f"well_plan.stations[{index}].inclination"
            )
            azimuth = _finite_float(
                row["azimuth"], f"well_plan.stations[{index}].azimuth"
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"well_plan.stations[{index}] requires md_m, inclination, azimuth") from error
        if angle_unit == "deg":
            station = DirectionalStation.from_degrees(
                md_m=md,
                inclination_deg=inclination,
                azimuth_deg=azimuth,
                tvd_m=_optional_finite_float(row.get("tvd_m"), f"well_plan.stations[{index}].tvd_m"),
                northing_m=_optional_finite_float(row.get("northing_m"), f"well_plan.stations[{index}].northing_m"),
                easting_m=_optional_finite_float(row.get("easting_m"), f"well_plan.stations[{index}].easting_m"),
                source_id="ASSUMED",
            )
        else:
            station = DirectionalStation(
                md,
                inclination,
                azimuth,
                tvd_m=_optional_finite_float(row.get("tvd_m"), f"well_plan.stations[{index}].tvd_m"),
                northing_m=_optional_finite_float(row.get("northing_m"), f"well_plan.stations[{index}].northing_m"),
                easting_m=_optional_finite_float(row.get("easting_m"), f"well_plan.stations[{index}].easting_m"),
                source_id="ASSUMED",
            )
        resolved.append(station)
    return WellPlan(
        _nonempty_string(
            value.get("name", _MISSING), "well_plan.name", default="imported-well-plan"
        ),
        tuple(resolved),
        source_id="ASSUMED",
    )


def _load_run(value: object, well_plan: WellPlan) -> RunPlan:
    if value is None:
        start_md = (
            well_plan.stations[1].md_m
            if well_plan.stations[0].md_m == 0.0 and len(well_plan.stations) > 1
            else well_plan.stations[0].md_m
        )
        end_md = well_plan.stations[-1].md_m
        return RunPlan("SCENARIO", "RUN-001", "SCENARIO", "build", datetime(2026, 1, 1), start_md, end_md, 30.0, 10.0)
    if not isinstance(value, Mapping):
        raise ValueError("run must be an object")
    _require_only_keys(
        value,
        {
            "well_id",
            "run_id",
            "job_number",
            "section",
            "start_time",
            "start_md_m",
            "end_md_m",
            "rop_m_hr",
            "pipe_length_m",
        },
        "run",
    )
    try:
        start_time = datetime.fromisoformat(
            _nonempty_string(
                value.get("start_time", _MISSING),
                "run.start_time",
                default="2026-01-01T00:00:00",
            )
        )
        section = _nonempty_string(value.get("section", _MISSING), "run.section", default="build")
        if section not in {"vertical", "build", "lateral"}:
            raise ValueError("run.section must be vertical, build, or lateral")
        return RunPlan(
            well_id=_nonempty_string(
                value.get("well_id", _MISSING), "run.well_id", default="SCENARIO"
            ),
            run_id=_nonempty_string(
                value.get("run_id", _MISSING), "run.run_id", default="RUN-001"
            ),
            job_number=_nonempty_string(
                value.get("job_number", _MISSING), "run.job_number", default="SCENARIO"
            ),
            section=cast(Section, section),
            start_time=start_time,
            start_md_m=_finite_float(
                value.get("start_md_m", well_plan.stations[0].md_m),
                "run.start_md_m",
            ),
            end_md_m=_finite_float(
                value.get("end_md_m", well_plan.stations[-1].md_m),
                "run.end_md_m",
            ),
            rop_m_hr=_finite_float(value.get("rop_m_hr", 30.0), "run.rop_m_hr"),
            pipe_length_m=_finite_float(
                value.get("pipe_length_m", 10.0), "run.pipe_length_m"
            ),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"run contains invalid typed values: {error}") from error


def _load_pipe_joints(
    value: object,
    run: RunPlan,
    seed: int,
    *,
    stand_joint_count: int,
    bha_length_m: float,
    minimum_connected_length_m: float,
    maximum_stand_length_m: float,
) -> tuple[PipeJoint, ...]:
    # The equipment-owned BHA is causally lowered first. Physical pipe then
    # supplies only the remaining reach to TD plus one surface handling stand.
    required_pipe_length_m = (
        max(max(run.end_md_m, minimum_connected_length_m) - bha_length_m, 0.0)
        + stand_joint_count * run.pipe_length_m
    )
    if value is None:
        return generate_physical_pipe_tally(
            run,
            seed=seed,
            required_pipe_length_m=required_pipe_length_m,
            stand_joint_count=stand_joint_count,
            maximum_stand_length_m=maximum_stand_length_m,
        )
    if not isinstance(value, list):
        raise ValueError("pipe_joints must be a list when provided")
    if not value:
        raise ValueError("pipe_joints physical tally must be nonempty")
    rows: list[PipeJoint] = []
    for index, row in enumerate(value, start=1):
        if not isinstance(row, Mapping):
            raise ValueError("each pipe_joints value must be an object")
        _require_only_keys(
            row,
            {
                "joint_id",
                "joint_number",
                "joint_length_m",
                "top_md_m",
                "bottom_md_m",
                "planned_survey",
            },
            "pipe_joints entry",
        )
        try:
            top = (
                0.0 if not rows else rows[-1].bottom_md_m
            )
            if "top_md_m" in row:
                supplied_top = _finite_float(
                    row["top_md_m"], f"pipe_joints[{index}].top_md_m"
                )
                if not math.isclose(supplied_top, top, abs_tol=1.0e-9):
                    raise ValueError("supplied physical tally must be contiguous from zero")
            if "joint_length_m" in row:
                length = _finite_float(
                    row["joint_length_m"], f"pipe_joints[{index}].joint_length_m"
                )
                bottom = top + length
                if "bottom_md_m" in row and not math.isclose(
                    _finite_float(
                        row["bottom_md_m"], f"pipe_joints[{index}].bottom_md_m"
                    ),
                    bottom,
                    abs_tol=1.0e-9,
                ):
                    raise ValueError("joint length contradicts supplied bottom coordinate")
            else:
                bottom = _finite_float(
                    row["bottom_md_m"], f"pipe_joints[{index}].bottom_md_m"
                )
                length = bottom - top
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(
                "each physical pipe joint requires a consistent length/bottom coordinate"
            ) from error
        number = row.get("joint_number", index)
        if isinstance(number, bool) or not isinstance(number, int):
            raise ValueError("physical pipe joint_number must be an integer")
        if number != index:
            raise ValueError("physical pipe joint numbers must be contiguous from one")
        joint_id = row.get("joint_id", f"J-{index:04d}")
        if not isinstance(joint_id, str) or not joint_id.strip():
            raise ValueError("physical pipe joint_id must be a non-empty string")
        planned_survey = row.get("planned_survey", False)
        if not isinstance(planned_survey, bool):
            raise ValueError("pipe_joints planned_survey must be a bool")
        minimum_m = max(1.0, 0.75 * run.pipe_length_m)
        maximum_m = 1.25 * run.pipe_length_m
        if not minimum_m <= length <= maximum_m:
            raise ValueError(
                f"physical joint length {length:g} m is outside configured "
                f"bounds [{minimum_m:g}, {maximum_m:g}] m"
            )
        rows.append(
            PipeJoint(
                run.well_id,
                run.run_id,
                run.job_number,
                run.section,
                index,
                length,
                top,
                bottom,
                planned_survey,
                joint_id=joint_id,
                source_classification="USER_SUPPLIED",
            )
        )
    if len({joint.joint_id for joint in rows}) != len(rows):
        raise ValueError("physical pipe joint IDs must be unique")
    if rows[-1].bottom_md_m + 1.0e-9 < required_pipe_length_m:
        raise ValueError(
            "user-supplied physical pipe tally is too short for TD and handling margin"
        )
    for start in range(0, len(rows), stand_joint_count):
        group = rows[start : start + stand_joint_count]
        if sum(joint.joint_length_m for joint in group) > maximum_stand_length_m + 1.0e-9:
            raise ValueError("physical stand length exceeds selected rig block travel")
        requested = [joint for joint in group if joint.planned_survey]
        if len(requested) > 1 or (
            requested and requested[0].joint_id != group[-1].joint_id
        ):
            raise ValueError(
                "per-joint survey requests in a multi-joint stand must map to "
                "at most the final joint; unsatisfiable requests are not discarded"
            )
    return tuple(rows)


def _load_formation(value: object) -> FormationProfile:
    if value is None:
        return generic_medium_strength_formation_profile()
    if not isinstance(value, Mapping) or not isinstance(value.get("intervals"), list):
        raise ValueError("formation requires an intervals list")
    _require_only_keys(value, {"name", "intervals"}, "formation")
    intervals: list[FormationInterval] = []
    for index, row in enumerate(value["intervals"]):
        if not isinstance(row, Mapping):
            raise ValueError("formation intervals must be objects")
        _require_only_keys(
            row,
            {
                "name",
                "top_md_m",
                "bottom_md_m",
                "ucs_pa",
                "specific_energy_multiplier",
                "torque_multiplier",
                "source_id",
            },
            f"formation.intervals[{index}]",
        )
        try:
            intervals.append(
                FormationInterval(
                    name=_nonempty_string(
                        row.get("name", _MISSING),
                        f"formation.intervals[{index}].name",
                        default=f"formation-{index}",
                    ),
                    top_md_m=_finite_float(
                        row["top_md_m"], f"formation.intervals[{index}].top_md_m"
                    ),
                    bottom_md_m=_finite_float(
                        row["bottom_md_m"], f"formation.intervals[{index}].bottom_md_m"
                    ),
                    unconfined_compressive_strength_pa=_finite_float(
                        row["ucs_pa"], f"formation.intervals[{index}].ucs_pa"
                    ),
                    specific_energy_multiplier=_finite_float(
                        row.get("specific_energy_multiplier", 1.0),
                        f"formation.intervals[{index}].specific_energy_multiplier",
                    ),
                    torque_multiplier=_finite_float(
                        row.get("torque_multiplier", 1.0),
                        f"formation.intervals[{index}].torque_multiplier",
                    ),
                    source_id=_nonempty_string(
                        row.get("source_id", _MISSING),
                        f"formation.intervals[{index}].source_id",
                        default="ASSUMED",
                    ),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"formation.intervals[{index}] contains invalid values") from error
    return FormationProfile(
        _nonempty_string(
            value.get("name", _MISSING), "formation.name", default="scenario-formation"
        ),
        tuple(intervals),
    )


def _dataclass_values(cls: type, values: object) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{cls.__name__} configuration must be an object")
    allowed = {field.name for field in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} setting(s): {', '.join(sorted(unknown))}")
    return dict(values)


def _finite_float(value: object, location: str) -> float:
    """Convert an explicit JSON number without accepting bool/NaN/infinity."""

    if not is_finite_real(value):
        raise ValueError(f"{location} must be a finite JSON number")
    return float(value)


def _optional_finite_float(value: object, location: str) -> float | None:
    """Accept an omitted optional imported-trajectory coordinate."""

    if value is None:
        return None
    return _finite_float(value, location)


def _nonempty_string(value: object, location: str, *, default: str) -> str:
    """Accept an explicit JSON string without coercing arbitrary values."""

    if value is _MISSING:
        return default
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location} must be a non-empty string")
    return value


def _require_only_keys(
    values: Mapping[object, object],
    allowed: set[str],
    location: str,
) -> None:
    """Reject misspelled public scenario keys before defaults hide them."""

    if any(not isinstance(key, str) for key in values):
        raise ValueError(f"{location} keys must be strings")
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(
            f"Unknown {location} setting(s): {', '.join(sorted(unknown))}"
        )
