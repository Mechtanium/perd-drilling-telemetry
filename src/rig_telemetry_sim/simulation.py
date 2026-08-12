"""Deterministic fixed-step composition of rig procedure, plant, and projection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import math
from typing import Sequence

from .config import (
    AxialMechanicsConfig,
    BitConfig,
    FluidConfig,
    HydraulicConfig,
    OperationalScheduleConfig,
    PDMConfig,
    RotaryDriveConfig,
    SimulationSettings,
    SurfaceRotaryBitCouplingConfig,
)
from ._validation import is_finite_real
from .models import (
    ControlIntent,
    DrillStringAssembly,
    FormationProfile,
    GroundTruthEvent,
    IdealSurfaceValues,
    PhysicalState,
    PipeJoint,
    RunContext,
    RunPlan,
    SurveyEvent,
)
from .mwd import (
    IdealMWDSurvey,
    SurveyMeasurement,
    SurveyModel,
    validate_survey_measurement,
)
from .planning import generate_physical_pipe_tally
from .sensors import ObservedTelemetry, SurfaceSensorModel, validate_observed_telemetry
from .physics.steering import DirectionalController, SteeringModel
from .physics.hoisting import surface_hookload_n
from .physics.torque_drag import TorqueAndDragModel
from .plant import (
    advance_plant,
    initial_physical_state,
    synchronize_support_topology,
    validate_plant_step_inputs,
)
from .telemetry import project_ideal_surface_values
from .reference_configs import (
    generic_8p5in_pdc_bit,
    generic_medium_strength_formation_profile,
    sourced_vertical_reference_assembly,
)
from .rig import (
    ProcedureProfile,
    RigInitialization,
    RigProcedureExecutor,
    RigProfile,
    RigStateSnapshot,
    RigTelemetryState,
    initial_physical_state_for_rig,
    procedure_profile,
    rig_profile,
    snapshot_rig_state,
)
from .trajectory import (
    MinimumCurvatureTrajectory,
    Trajectory,
    TrajectoryCalculator,
    TrajectoryStation,
    WellPlan,
    tangent_from_orientation,
    validate_trajectory_station,
)
from .telemetry_transport import (
    TelemetryCodec,
    TelemetryTransmission,
    TelemetryTransmissionContext,
    TelemetryTransport,
    validate_telemetry_transmission,
)


@dataclass(frozen=True)
class SimulationClock:
    """Integer-millisecond fixed-step clock with cadence derived from indices."""

    start_time: datetime
    physics_dt_ms: int
    telemetry_dt_ms: int
    physics_step_index: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("physics_dt_ms", self.physics_dt_ms),
            ("telemetry_dt_ms", self.telemetry_dt_ms),
            ("physics_step_index", self.physics_step_index),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.physics_dt_ms <= 0 or self.telemetry_dt_ms <= 0:
            raise ValueError("Clock intervals must be positive")
        if self.telemetry_dt_ms % self.physics_dt_ms != 0:
            raise ValueError(
                "telemetry_dt_ms must be an integer multiple of physics_dt_ms"
            )
        if self.physics_step_index < 0:
            raise ValueError("physics_step_index cannot be negative")

    @property
    def elapsed_ms(self) -> int:
        return self.physics_step_index * self.physics_dt_ms

    @property
    def timestamp(self) -> datetime:
        return self.start_time + timedelta(milliseconds=self.elapsed_ms)

    @property
    def telemetry_due(self) -> bool:
        return self.physics_step_index > 0 and (
            self.elapsed_ms % self.telemetry_dt_ms == 0
        )

    @property
    def telemetry_step_index(self) -> int:
        """Count of due telemetry instants through this physics boundary."""

        return self.elapsed_ms // self.telemetry_dt_ms

    def advance(self) -> SimulationClock:
        return SimulationClock(
            start_time=self.start_time,
            physics_dt_ms=self.physics_dt_ms,
            telemetry_dt_ms=self.telemetry_dt_ms,
            physics_step_index=self.physics_step_index + 1,
        )


@dataclass(frozen=True)
class SimulationStep:
    """One completed physics interval and its optional due ideal observation."""

    clock: SimulationClock
    applied_control_intent: ControlIntent
    physical_state: PhysicalState
    procedure_event: GroundTruthEvent | None
    ideal_observation: IdealSurfaceValues | None


@dataclass(frozen=True)
class PrivilegedDynamicsSample:
    """One optional end-of-physics-interval machinery truth sample.

    This is intentionally not an EDR export contract.  It exists for local
    review, numerical-resolution tests, and diagnostic calibration work that
    must distinguish a one-second physical trajectory from the independently
    sampled field-facing observation stream.
    """

    timestamp: datetime
    activity: str
    activity_phase: str
    commanded_pump_spm: float
    effective_pump_target_spm: float
    pump_operating_deviation_spm: float
    commanded_surface_rpm: float
    effective_surface_rpm_target: float
    rotary_operating_deviation_rpm: float
    commanded_hoist_target_depth_m: float | None
    block_position_m: float
    block_velocity_m_per_s: float
    block_acceleration_m_per_s2: float
    slips_set: bool
    slips_actuator_state: str
    support_mode: str
    circulation_path_connected: bool
    bit_depth_m: float
    hole_depth_m: float
    on_bottom: bool
    hookload_n: float
    string_hookload_n: float
    wob_n: float
    bit_rpm: float
    bit_torque_nm: float
    bit_torque_demand_nm: float
    actual_surface_rpm: float
    surface_rpm_rate_per_s: float
    surface_torque_nm: float
    rotary_inertial_torque_nm: float
    rotary_staged_load_adjustment_torque_nm: float
    rotary_applied_reaction_torque_nm: float
    rotational_drag_torque_nm: float
    rotational_drag_reaction_torque_nm: float
    surface_reflected_bit_torque_nm: float
    actual_pump_spm: float
    pump_spm_rate_per_s: float
    flow_rate_m3_per_min: float
    standpipe_pressure_kpa: float
    standpipe_pressure_rate_kpa_per_s: float
    differential_pressure_kpa: float | None
    difp_valid: bool
    difp_baseline_spp_kpa: float | None
    difp_comparable_unloaded_spp_kpa: float | None
    hydraulic_surface_loss_kpa: float
    hydraulic_string_loss_kpa: float
    hydraulic_bha_loss_kpa: float
    hydraulic_motor_loss_kpa: float
    hydraulic_bit_loss_kpa: float
    hydraulic_annulus_loss_kpa: float
    hydraulic_additional_loss_kpa: float
    hydraulic_storage_correction_kpa: float
    hydraulic_pump_power_w: float
    hydraulic_storage_power_w: float
    hydraulic_nonmotor_loss_power_w: float
    hydraulic_energy_residual_w: float
    motor_differential_pressure_kpa: float
    motor_rpm: float
    motor_torque_nm: float
    motor_power_w: float
    motor_hydraulic_power_w: float
    motor_internal_loss_w: float
    motor_stalled: bool
    motor_limit_active: bool
    bit_mechanical_power_w: float
    drivetrain_surface_path_power_w: float
    drivetrain_motor_path_power_w: float
    rop_m_per_hr: float


@dataclass(frozen=True)
class SimulationResult:
    """In-memory Phase 3 result; it intentionally has no export format."""

    context: RunContext
    clock: SimulationClock
    physical_state: PhysicalState
    ground_truth_events: tuple[GroundTruthEvent, ...]
    survey_events: tuple[SurveyEvent, ...]
    ideal_observations: tuple[IdealSurfaceValues, ...]
    planned_trajectory: Trajectory | None = None
    actual_trajectory: Trajectory | None = None
    model_metadata: tuple[tuple[str, str], ...] = ()
    survey_measurements: tuple[SurveyMeasurement, ...] = ()
    telemetry_transmissions: tuple[TelemetryTransmission, ...] = ()
    observed_telemetry: tuple[ObservedTelemetry, ...] = ()
    # Rig-procedure activity at each telemetry source instant. This is intentionally
    # separate from completed ground-truth events, whose end boundary may be
    # coincident with a telemetry sample.
    telemetry_activity: tuple[tuple[str, str], ...] = ()
    # Rig mechanics truth is separate from ordinary EDR records. Only the
    # field-facing block position and slips projection are sampled by export.
    rig_state: RigStateSnapshot | None = None
    rig_telemetry: tuple[RigTelemetryState, ...] = ()
    # Retained only when explicitly requested by a local caller.  Normal
    # simulation/export results stay compact and field-facing telemetry stays
    # cadence-sampled.
    privileged_dynamics: tuple[PrivilegedDynamicsSample, ...] = ()


def build_run_context(
    plan: RunPlan,
    pipe_joints: Sequence[PipeJoint],
    settings: SimulationSettings,
    *,
    pipe_tally_source: str = "user_supplied",
    scenario_name: str = "programmatic",
    scenario_schema_version: int | None = None,
    canonical_scenario_hash: str | None = None,
    rig_profile_id: str | None = None,
    procedure_profile_id: str | None = None,
    equipment_profile_id: str | None = None,
    formation_source_ids: tuple[str, ...] = (),
    calibration_ledger_id: str | None = None,
    calibration_ledger_hash: str | None = None,
    reference_id: str | None = None,
    public_source_url: str | None = None,
    public_source_license: str | None = None,
    measured_anchor_bounds_m: tuple[float, float] | None = None,
    synthetic_region_bounds_m: tuple[tuple[float, float], ...] = (),
) -> RunContext:
    """Snapshot one already-resolved authoritative physical pipe tally.

    This boundary never samples or replaces pipe.  Callers that require a
    synthetic tally must resolve it explicitly with
    :func:`build_generated_run_context` before runtime composition.
    """

    resolved_joints = tuple(pipe_joints)
    resolved_source = pipe_tally_source
    generated = resolved_source == "generated_synthetic"
    mean_m = plan.pipe_length_m if generated else None
    return RunContext(
        plan=plan,
        pipe_joints=resolved_joints,
        simulation_start_time=plan.start_time,
        seed=settings.seed,
        model_version=settings.model_version,
        pipe_tally_source=resolved_source,
        pipe_length_distribution="bounded_normal" if generated else "user_supplied",
        pipe_length_mean_m=mean_m,
        pipe_length_std_m=0.6 if generated else None,
        pipe_length_min_m=max(1.0, 0.75 * plan.pipe_length_m) if generated else None,
        pipe_length_max_m=1.25 * plan.pipe_length_m if generated else None,
        scenario_name=scenario_name,
        scenario_schema_version=scenario_schema_version,
        canonical_scenario_hash=canonical_scenario_hash,
        rig_profile_id=rig_profile_id,
        procedure_profile_id=procedure_profile_id,
        equipment_profile_id=equipment_profile_id,
        formation_source_ids=formation_source_ids,
        calibration_ledger_id=calibration_ledger_id,
        calibration_ledger_hash=calibration_ledger_hash,
        reference_id=reference_id,
        public_source_url=public_source_url,
        public_source_license=public_source_license,
        measured_anchor_bounds_m=measured_anchor_bounds_m,
        synthetic_region_bounds_m=synthetic_region_bounds_m,
        surrounding_operations_are_historical_reconstruction=False,
        reduced_order_limitations=(
            "reduced-order PDM",
            "reduced-order soft-string torque and drag",
            "no torsional wave propagation or full stick-slip model",
            "synthetic operations outside measured public reference anchors",
        ),
    )


def build_generated_run_context(
    plan: RunPlan,
    settings: SimulationSettings,
    *,
    required_pipe_length_m: float | None = None,
    stand_joint_count: int = 1,
    scenario_name: str = "programmatic",
    scenario_schema_version: int | None = None,
    canonical_scenario_hash: str | None = None,
    rig_profile_id: str | None = None,
    procedure_profile_id: str | None = None,
    equipment_profile_id: str | None = None,
    formation_source_ids: tuple[str, ...] = (),
    calibration_ledger_id: str | None = None,
    calibration_ledger_hash: str | None = None,
    reference_id: str | None = None,
    public_source_url: str | None = None,
    public_source_license: str | None = None,
    measured_anchor_bounds_m: tuple[float, float] | None = None,
    synthetic_region_bounds_m: tuple[tuple[float, float], ...] = (),
) -> RunContext:
    """Generate a synthetic physical tally once, then snapshot it as authority."""

    physical_tally = generate_physical_pipe_tally(
        plan,
        seed=settings.seed,
        required_pipe_length_m=(
            plan.end_md_m + plan.pipe_length_m
            if required_pipe_length_m is None
            else required_pipe_length_m
        ),
        stand_joint_count=stand_joint_count,
    )
    return build_run_context(
        plan,
        physical_tally,
        settings,
        pipe_tally_source="generated_synthetic",
        scenario_name=scenario_name,
        scenario_schema_version=scenario_schema_version,
        canonical_scenario_hash=canonical_scenario_hash,
        rig_profile_id=rig_profile_id,
        procedure_profile_id=procedure_profile_id,
        equipment_profile_id=equipment_profile_id,
        formation_source_ids=formation_source_ids,
        calibration_ledger_id=calibration_ledger_id,
        calibration_ledger_hash=calibration_ledger_hash,
        reference_id=reference_id,
        public_source_url=public_source_url,
        public_source_license=public_source_license,
        measured_anchor_bounds_m=measured_anchor_bounds_m,
        synthetic_region_bounds_m=synthetic_region_bounds_m,
    )


class SimulationCoordinator:
    """Run rig procedures, plant, and projections with explicit boundaries.

    At ``t_n`` the current rig action emits a physical command for
    ``[t_n, t_n + dt]``. The plant advances, the executor evaluates physical
    completion, and only then can the next action become active. Telemetry is
    sampled independently at the completed boundary.  With no explicit
    ``rig_initialization`` this is a normal surface-start operation.  The
    ``developer_prepositioned_fixture`` switch is intentionally named and
    limited to focused calibration, regression, and subsystem work; it is not
    a generated synthetic operation.
    """

    def __init__(
        self,
        context: RunContext,
        settings: SimulationSettings,
        schedule_config: OperationalScheduleConfig | None = None,
        *,
        hydraulic_config: HydraulicConfig | None = None,
        fluid_config: FluidConfig | None = None,
        axial_config: AxialMechanicsConfig | None = None,
        rotary_config: RotaryDriveConfig | None = None,
        string_assembly: DrillStringAssembly | None = None,
        bit_config: BitConfig | None = None,
        formation_profile: FormationProfile | None = None,
        surface_rotary_bit_coupling: SurfaceRotaryBitCouplingConfig | None = None,
        pdm_config: PDMConfig | None = None,
        well_plan: WellPlan | None = None,
        initial_actual_trajectory: Trajectory | None = None,
        assume_existing_hole_follows_plan: bool = False,
        trajectory_calculator: TrajectoryCalculator | None = None,
        torque_drag_model: TorqueAndDragModel | None = None,
        steering_model: SteeringModel | None = None,
        directional_controller: DirectionalController | None = None,
        survey_model: SurveyModel | None = None,
        telemetry_transport: TelemetryTransport | None = None,
        surface_sensor_model: SurfaceSensorModel | None = None,
        trajectory_record_interval_m: float = 5.0,
        survey_idle_durations_s: Sequence[int] | None = None,
        initial_state: PhysicalState | None = None,
        rig_profile_config: RigProfile | None = None,
        procedure_profile_config: ProcedureProfile | None = None,
        rig_initialization: RigInitialization | None = None,
        developer_prepositioned_fixture: bool = False,
        record_privileged_dynamics: bool = False,
    ) -> None:
        if context.simulation_start_time != context.plan.start_time:
            raise ValueError("RunContext start time must match the run plan")
        if context.seed != settings.seed or context.model_version != settings.model_version:
            raise ValueError("RunContext seed and model version must match settings")
        if not isinstance(record_privileged_dynamics, bool):
            raise ValueError("record_privileged_dynamics must be a bool")
        if not isinstance(developer_prepositioned_fixture, bool):
            raise ValueError("developer_prepositioned_fixture must be a bool")
        if settings.physics_dt_ms != 1_000 and not developer_prepositioned_fixture:
            raise ValueError(
                "Normal SimulationCoordinator execution requires the qualified "
                "physics_dt_ms=1000; alternate timesteps are limited to the "
                "explicit developer_prepositioned_fixture seam"
            )
        self.context = context
        self.settings = settings
        self.hydraulic_config = hydraulic_config or HydraulicConfig()
        self.fluid_config = fluid_config or FluidConfig()
        self.axial_config = axial_config or AxialMechanicsConfig()
        self.rotary_config = rotary_config or RotaryDriveConfig()
        self.string_assembly = string_assembly or sourced_vertical_reference_assembly()
        self.bit_config = bit_config or generic_8p5in_pdc_bit()
        self.formation_profile = (
            formation_profile or generic_medium_strength_formation_profile()
        )
        self.surface_rotary_bit_coupling = (
            surface_rotary_bit_coupling or SurfaceRotaryBitCouplingConfig()
        )
        self.pdm_config = pdm_config
        if not is_finite_real(trajectory_record_interval_m) or trajectory_record_interval_m <= 0.0:
            raise ValueError("trajectory_record_interval_m must be finite and positive")
        self.trajectory_record_interval_m = trajectory_record_interval_m
        self.trajectory_calculator = trajectory_calculator or MinimumCurvatureTrajectory()
        self.well_plan = well_plan
        self.planned_trajectory = (
            None if well_plan is None else well_plan.trajectory(self.trajectory_calculator)
        )
        if not isinstance(assume_existing_hole_follows_plan, bool):
            raise ValueError("assume_existing_hole_follows_plan must be a bool")
        self.assume_existing_hole_follows_plan = assume_existing_hole_follows_plan
        if self.planned_trajectory is not None and (
            self.planned_trajectory.start_md_m > context.plan.start_md_m
            or self.planned_trajectory.end_md_m < context.plan.end_md_m
        ):
            raise ValueError("Directional well plan must cover the operational run MD range")
        self.torque_drag_model = torque_drag_model
        self.steering_model = steering_model
        self.directional_controller = directional_controller
        self.survey_model = survey_model or IdealMWDSurvey()
        self.telemetry_transport = telemetry_transport
        self.surface_sensor_model = surface_sensor_model
        resolved_schedule = schedule_config or OperationalScheduleConfig()
        # The coordinator is also a public composition seam, so its default
        # carries the same product contract as normal scenario generation:
        # a new operation begins at surface.  Focused physics/calibration
        # callers may request the old downhole setup, but must name that
        # developer-only choice explicitly rather than silently receiving a
        # prepositioned BHA.
        default_profile = rig_profile(
            "generic_conventional_v1",
            nominal_joint_length_m=context.plan.pipe_length_m,
        )
        self.rig_profile = rig_profile_config or default_profile
        self.procedure_profile = procedure_profile_config or procedure_profile(
            "default_conventional_procedure_v1",
            resolved_schedule,
        )
        bare_assembly_load_n = surface_hookload_n(0.0, self.axial_config)
        if bare_assembly_load_n > self.rig_profile.maximum_hookload_n:
            raise ValueError(
                "Configured rig-side suspended assembly alone exceeds the "
                "selected rig profile gross maximum_hookload_n"
            )
        if developer_prepositioned_fixture:
            default_initialization = RigInitialization(
                mode="prepositioned_interval",
                prehistory_omitted=True,
                initial_bit_depth_m=max(
                    0.0,
                    context.plan.start_md_m - self.procedure_profile.off_bottom_clearance_m,
                ),
                initial_connected_length_m=max(
                    context.plan.start_md_m
                    + self.procedure_profile.off_bottom_clearance_m
                    + sum(
                        joint.joint_length_m
                        for joint in context.pipe_joints[
                            : self.rig_profile.stand_joint_count
                        ]
                    ),
                    sum(
                        component.length_m
                        for component in self.string_assembly.components_from_bit
                        if component.is_bha_weight
                    ),
                ),
                initial_deployed_length_m=max(
                    0.0,
                    context.plan.start_md_m - self.procedure_profile.off_bottom_clearance_m,
                ),
                initial_support_mode="hook",
                initial_top_drive_connected=True,
                initial_block_position_m=self.rig_profile.block_travel_m,
            )
        else:
            default_initialization = RigInitialization(
                mode="full_operation",
                prehistory_omitted=False,
            )
        if rig_initialization is not None and developer_prepositioned_fixture:
            raise ValueError(
                "Specify either rig_initialization or developer_prepositioned_fixture, not both"
            )
        self.rig = RigProcedureExecutor(
            context,
            self.rig_profile,
            self.procedure_profile,
            rig_initialization or default_initialization,
            survey_transport_required=telemetry_transport is not None,
            survey_transport_requires_circulation=bool(
                telemetry_transport is not None
                and getattr(
                    telemetry_transport,
                    "requires_positive_standpipe_pressure",
                    False,
                )
            ),
            bha_length_m=sum(
                component.length_m
                for component in self.string_assembly.components_from_bit
                if component.is_bha_weight
            ),
        )
        resolved_bha_length_m = sum(
            component.length_m
            for component in self.string_assembly.components_from_bit
            if component.is_bha_weight
        )
        represented_pipe_length_m = sum(
            component.length_m
            for component in self.string_assembly.components_from_bit
            if component.component_type == "drill_pipe"
        )
        if not math.isclose(
            self.rig.inventory.bha_length_m,
            resolved_bha_length_m,
            abs_tol=1.0e-9,
        ):
            raise ValueError("Rig BHA handling length contradicts physical assembly")
        physical_pipe_length_m = sum(
            joint.joint_length_m for joint in self.context.pipe_joints
        )
        if physical_pipe_length_m > represented_pipe_length_m + 1.0e-9:
            raise ValueError(
                "Physical pipe tally exceeds drill-pipe length represented by assembly"
            )
        self.clock = SimulationClock(
            start_time=context.simulation_start_time,
            physics_dt_ms=settings.physics_dt_ms,
            telemetry_dt_ms=settings.telemetry_dt_ms,
        )
        self.physical_state = initial_state or initial_physical_state_for_rig(
            context,
            self.rig.initialization,
            inventory=self.rig.inventory,
            fluid_config=self.fluid_config,
            axial_config=self.axial_config,
            rotary_config=self.rotary_config,
            string_assembly=self.string_assembly,
        )
        self._actual_trajectory_stations: list[TrajectoryStation] = []
        self.actual_trajectory: Trajectory | None = None
        self._torque_drag_geometry_owner = object()
        self._trajectory_geometry_revision = 0
        self._trajectory_prefix_revision = 0
        self._tubular_topology_revision = 0
        self._tubular_topology_signature = self._current_tubular_topology_signature()
        initial_geometry = initial_actual_trajectory or (
            self.planned_trajectory if assume_existing_hole_follows_plan else None
        )
        if initial_geometry is not None:
            assumed_plan_geometry = (
                initial_actual_trajectory is None
                and assume_existing_hole_follows_plan
            )
            if not (
                initial_geometry.start_md_m <= context.plan.start_md_m
                <= initial_geometry.end_md_m
            ):
                raise ValueError("Initial actual trajectory must cover the operational start MD")
            initial_direction = validate_trajectory_station(
                self.trajectory_calculator.interpolate(
                    initial_geometry,
                    context.plan.start_md_m,
                ),
                boundary="TrajectoryCalculator.interpolate",
                expected_md_m=context.plan.start_md_m,
            )
            if initial_state is None:
                self.physical_state = replace(
                    self.physical_state,
                    actual_inclination_rad=initial_direction.inclination_rad,
                    actual_azimuth_rad=initial_direction.azimuth_rad,
                    actual_tvd_m=initial_direction.tvd_m,
                    actual_northing_m=initial_direction.northing_m,
                    actual_easting_m=initial_direction.easting_m,
                )
            self._actual_trajectory_stations = list(
                replace(station, source_id="ASSUMED_PLAN_DERIVED")
                if assumed_plan_geometry
                else station
                for station in initial_geometry.stations
                if station.md_m < context.plan.start_md_m
            )
            boundary_station = _state_trajectory_station(
                self.physical_state,
                self._actual_trajectory_stations[-1]
                if self._actual_trajectory_stations
                else None,
            )
            self._actual_trajectory_stations.append(
                replace(
                    boundary_station,
                    source_id="ASSUMED_PLAN_DERIVED",
                )
                if assumed_plan_geometry
                else boundary_station
            )
            self.actual_trajectory = Trajectory(
                name=(
                    f"{well_plan.name}-actual"
                    if well_plan is not None
                    else f"{initial_geometry.name}-continued"
                ),
                stations=tuple(self._actual_trajectory_stations),
                model_id=self.trajectory_calculator.model_id,
                source_id=(
                    "ASSUMED_PLAN_DERIVED"
                    if assumed_plan_geometry
                    else "DERIVED_FROM_EXISTING_ACTUAL"
                ),
            )
        if self.physical_state.timestamp != self.clock.timestamp:
            raise ValueError("Initial physical state timestamp must equal simulation start")
        validate_plant_step_inputs(
            self.physical_state,
            self.rig.current_intent_for(self.physical_state),
            self.context,
            self.settings.physics_dt_ms,
            self.axial_config,
            self.rotary_config,
            self.pdm_config,
        )
        self._ideal_observations: list[IdealSurfaceValues] = []
        self._survey_measurements: list[SurveyMeasurement] = []
        self._telemetry_transmissions: list[TelemetryTransmission] = []
        self._pending_telemetry_frames: list[tuple[TelemetryFrame, float]] = []
        self._inflight_telemetry: TelemetryTransmission | None = None
        self._observed_telemetry: list[ObservedTelemetry] = []
        self._telemetry_activity: list[tuple[str, str]] = []
        self._rig_telemetry: list[RigTelemetryState] = []
        self._record_privileged_dynamics = record_privileged_dynamics
        self._privileged_dynamics: list[PrivilegedDynamicsSample] = []

    @property
    def ideal_observations(self) -> tuple[IdealSurfaceValues, ...]:
        """Due ideal projections, intentionally separate from ground truth."""

        return tuple(self._ideal_observations)

    def step(self) -> SimulationStep:
        """Advance one physics interval using the current rig action."""

        if self.rig.state.terminal:
            raise RuntimeError("Cannot step a terminal simulation")
        if self.clock.physics_step_index >= self.settings.max_physics_steps:
            raise RuntimeError(
                "Simulation did not reach terminal rig state within "
                f"{self.settings.max_physics_steps} physics steps"
            )
        activity = self.rig.current_activity
        if activity is None:
            raise RuntimeError("Non-terminal rig has no current action")

        interval_activity_projection = (activity.activity, activity.phase)
        # Rig action -> physical boundary command -> pump/flow -> axial/contact
        # -> rotary/PDM/bit -> plant state -> rig completion/invariants -> EDR.
        applied_intent = self.rig.current_intent_for(self.physical_state)
        self._refresh_tubular_topology_revision()
        if (
            self.directional_controller is not None
            and self.planned_trajectory is not None
            and applied_intent.drilling_enabled
        ):
            decision = self.directional_controller.decide(
                _state_trajectory_station(self.physical_state, None),
                self.planned_trajectory,
                self.trajectory_calculator,
            )
            applied_intent = replace(
                applied_intent,
                drilling_mode=decision.drilling_mode,
                rotary_speed_command_rpm=(
                    0.0
                    if decision.drilling_mode.value == "SLIDE"
                    else applied_intent.rotary_speed_command_rpm
                ),
                toolface_rad=decision.toolface_rad,
                toolface_reference=decision.toolface_reference,
            )
        next_physical_state = advance_plant(
            self.physical_state,
            applied_intent,
            self.context,
            dt_ms=self.settings.physics_dt_ms,
            hydraulic_config=self.hydraulic_config,
            fluid_config=self.fluid_config,
            axial_config=self.axial_config,
            rotary_config=self.rotary_config,
            string_assembly=self.string_assembly,
            bit_config=self.bit_config,
            formation_profile=self.formation_profile,
            surface_rotary_bit_coupling=self.surface_rotary_bit_coupling,
            pdm_config=self.pdm_config,
            actual_trajectory=self.actual_trajectory,
            trajectory_calculator=self.trajectory_calculator,
            torque_drag_model=self.torque_drag_model,
            torque_drag_geometry_owner=self._torque_drag_geometry_owner,
            torque_drag_geometry_revision=self._trajectory_geometry_revision,
            torque_drag_prefix_revision=self._trajectory_prefix_revision,
            torque_drag_topology_revision=self._tubular_topology_revision,
            steering_model=self.steering_model,
        )
        next_clock = self.clock.advance()
        if next_physical_state.timestamp != next_clock.timestamp:
            raise RuntimeError("Plant timestamp does not match the simulation clock")

        self._complete_telemetry_if_due(
            next_clock.timestamp,
            physical_state=next_physical_state,
        )
        event = self.rig.advance(
            self.settings.physics_dt_ms,
            next_physical_state,
            survey_telemetry_complete=self._survey_telemetry_complete(),
        )
        if event is not None and activity.name in {
            "transfer_to_slips",
            "accept_hook_load",
            "connect_remaining_top_drive",
        }:
            # A finite support-transfer action completes at this exact plant
            # boundary.  Re-solve its reduced-order support condition before
            # truth/telemetry projection so the rig topology and hook-load
            # path share one physical timestamp.
            next_physical_state = synchronize_support_topology(
                next_physical_state,
                self.rig.state.support_mode,
                self.axial_config,
            )
            self.rig.assert_valid(next_physical_state)
        if event is not None and event.terminal:
            # The final discrete laydown has removed the tubular topology. The
            # plant keeps no separate inventory state, so normalize its support
            # boundary once at that same causal terminal boundary.
            next_physical_state = replace(
                next_physical_state,
                bit_depth_m=0.0,
                string_feed_position_m=0.0,
                string_feed_velocity_m_per_s=0.0,
                string_feed_acceleration_m_per_s2=0.0,
                string_support_mode="surface",
                bit_bottom_clearance_m=next_physical_state.hole_depth_m,
                on_bottom=False,
                suspended_buoyed_weight_n=0.0,
                available_bha_buoyed_weight_n=0.0,
                axial_stiffness_n_per_m=0.0,
                axial_compression_m=0.0,
                hookload_n=0.0,
                weight_on_bit_n=0.0,
                bit_rpm=0.0,
                bit_torque_nm=0.0,
                bit_torque_demand_nm=0.0,
                surface_reflected_bit_torque_nm=0.0,
                rop_m_per_hr=0.0,
                motor_rpm=0.0,
                motor_torque_nm=0.0,
                motor_differential_pressure_kpa=0.0,
                motor_power_w=0.0,
                motor_hydraulic_power_w=0.0,
                motor_internal_loss_w=0.0,
                external_reaction_torque_nm=0.0,
                torque_drag_normal_force_n=0.0,
                torque_drag_axial_friction_n=0.0,
                torque_drag_rotational_friction_torque_nm=0.0,
                torque_drag_rotational_reaction_torque_nm=0.0,
                torque_drag_applied=False,
                terminal=True,
                completion_status="complete",
            )
        self.physical_state = next_physical_state
        self.clock = next_clock
        if self._record_privileged_dynamics:
            self._privileged_dynamics.append(
                self._privileged_dynamics_sample(
                    interval_activity_projection,
                    applied_intent,
                )
            )
        self._update_actual_trajectory()
        if event is not None and event.planned_survey:
            self._acquire_survey_and_transmit()
        self._flush_pending_telemetry()

        ideal_observation = None
        if self.clock.telemetry_due:
            ideal_observation = project_ideal_surface_values(self.physical_state)
            self._ideal_observations.append(ideal_observation)
            # A row represents the post-integration state of the action that
            # commanded this interval, never the action activated only after
            # that integration completed.
            self._telemetry_activity.append(interval_activity_projection)
            self._rig_telemetry.append(self.rig.telemetry_state(self.physical_state))
            if self.surface_sensor_model is not None:
                self._observed_telemetry.append(
                    validate_observed_telemetry(
                        self.surface_sensor_model.observe(
                            ideal_observation,
                            seed=self.settings.seed,
                            sample_index=len(self._ideal_observations) - 1,
                        ),
                        ideal=ideal_observation,
                    )
                )

        if self.rig.state.terminal and (
            not self._ideal_observations
            or self._ideal_observations[-1].timestamp != self.physical_state.timestamp
        ):
            # Cadence is an observation policy, not permission to omit the
            # completed terminal physical topology. This is a documented
            # instantaneous terminal snapshot rather than another interval.
            ideal_observation = project_ideal_surface_values(self.physical_state)
            self._ideal_observations.append(ideal_observation)
            self._telemetry_activity.append(("terminal", "terminal"))
            self._rig_telemetry.append(self.rig.telemetry_state(self.physical_state))
            if self.surface_sensor_model is not None:
                self._observed_telemetry.append(
                    validate_observed_telemetry(
                        self.surface_sensor_model.observe(
                            ideal_observation,
                            seed=self.settings.seed,
                            sample_index=len(self._ideal_observations) - 1,
                        ),
                        ideal=ideal_observation,
                    )
                )
        elif self.rig.state.terminal:
            # On-cadence and off-cadence completions expose the same explicit
            # categorical terminal meaning.
            self._telemetry_activity[-1] = ("terminal", "terminal")

        return SimulationStep(
            clock=self.clock,
            applied_control_intent=applied_intent,
            physical_state=self.physical_state,
            procedure_event=event,
            ideal_observation=ideal_observation,
        )

    def run_until_terminal(self) -> SimulationResult:
        """Run until the rig procedure is terminal or a safety bound is hit."""

        while not self.rig.state.terminal:
            if self.clock.physics_step_index >= self.settings.max_physics_steps:
                raise RuntimeError(
                    "Simulation did not reach terminal rig state within "
                    f"{self.settings.max_physics_steps} physics steps"
                )
            self.step()
        self.rig.assert_valid(self.physical_state)
        validate_plant_step_inputs(
            self.physical_state,
            ControlIntent(
                circulation_enabled=False,
                pump_speed_command_spm=0.0,
                rotary_speed_command_rpm=0.0,
                hoist_mode="hold",
                hoist_target_depth_m=None,
                set_down_enabled=False,
                connection_state="terminal",
                top_drive_connected=False,
                circulation_path_connected=False,
            ),
            self.context,
            self.settings.physics_dt_ms,
            self.axial_config,
            self.rotary_config,
            self.pdm_config,
        )
        if self._pending_telemetry_frames or self._inflight_telemetry is not None:
            raise RuntimeError(
                "A survey telemetry transmission did not complete before the "
                "run terminated"
            )
        return self.result()

    def result(self) -> SimulationResult:
        """Return the current in-memory state without declaring it successful."""

        return SimulationResult(
            context=self.context,
            clock=self.clock,
            physical_state=self.physical_state,
            ground_truth_events=self.rig.events,
            survey_events=self.rig.survey_events,
            ideal_observations=self.ideal_observations,
            planned_trajectory=self.planned_trajectory,
            actual_trajectory=self.actual_trajectory,
            model_metadata=self._model_metadata(),
            survey_measurements=tuple(self._survey_measurements),
            telemetry_transmissions=tuple(self._telemetry_transmissions),
            observed_telemetry=tuple(self._observed_telemetry),
            telemetry_activity=tuple(self._telemetry_activity),
            rig_state=snapshot_rig_state(self.rig.state),
            rig_telemetry=tuple(self._rig_telemetry),
            privileged_dynamics=tuple(self._privileged_dynamics),
        )

    def _privileged_dynamics_sample(
        self,
        interval_activity: tuple[str, str],
        applied_intent: ControlIntent,
    ) -> PrivilegedDynamicsSample:
        """Capture diagnostic truth without feeding it back into physics."""

        physical = self.physical_state
        rig = self.rig.state
        ideal = project_ideal_surface_values(physical)
        flow_m3_per_s = physical.flow_rate_m3_per_min / 60.0
        nonmotor_loss_kpa = (
            physical.delta_p_surface_kpa
            + physical.delta_p_string_kpa
            + physical.delta_p_bha_kpa
            + physical.delta_p_bit_kpa
            + physical.delta_p_annulus_kpa
            + physical.delta_p_additional_kpa
        )
        pump_hydraulic_power_w = (
            physical.standpipe_pressure_kpa * 1_000.0 * flow_m3_per_s
        )
        nonmotor_loss_power_w = nonmotor_loss_kpa * 1_000.0 * flow_m3_per_s
        # The v0.1 connected hydraulic solve is intentionally quasi-steady.
        # A disconnected/open path may retain a diagnostic standpipe venting
        # pressure, but it carries no through-flow and therefore no storage
        # power into the circulating system.
        storage_power_w = 0.0
        hydraulic_energy_residual_w = (
            pump_hydraulic_power_w
            + storage_power_w
            - nonmotor_loss_power_w
            - physical.motor_hydraulic_power_w
        )
        return PrivilegedDynamicsSample(
            timestamp=physical.timestamp,
            activity=interval_activity[0],
            activity_phase=interval_activity[1],
            commanded_pump_spm=applied_intent.pump_speed_command_spm,
            effective_pump_target_spm=physical.pump_speed_target_spm,
            pump_operating_deviation_spm=physical.pump_operating_deviation_spm,
            commanded_surface_rpm=applied_intent.rotary_speed_command_rpm,
            effective_surface_rpm_target=physical.surface_rpm_target_rpm,
            rotary_operating_deviation_rpm=physical.rotary_operating_deviation_rpm,
            commanded_hoist_target_depth_m=applied_intent.hoist_target_depth_m,
            block_position_m=rig.block_position_m,
            block_velocity_m_per_s=rig.block_velocity_m_per_s,
            block_acceleration_m_per_s2=rig.block_acceleration_m_per_s2,
            slips_set=rig.slips_set,
            slips_actuator_state=rig.slips_actuator_state,
            support_mode=rig.support_mode,
            circulation_path_connected=rig.circulation_path_connected,
            bit_depth_m=physical.bit_depth_m,
            hole_depth_m=physical.hole_depth_m,
            on_bottom=physical.on_bottom,
            hookload_n=physical.surface_hookload_n,
            string_hookload_n=physical.hookload_n,
            wob_n=physical.weight_on_bit_n,
            bit_rpm=physical.bit_rpm,
            bit_torque_nm=physical.bit_torque_nm,
            bit_torque_demand_nm=physical.bit_torque_demand_nm,
            actual_surface_rpm=physical.actual_surface_rpm,
            surface_rpm_rate_per_s=physical.surface_rpm_rate_per_s,
            surface_torque_nm=physical.surface_torque_nm,
            rotary_inertial_torque_nm=physical.rotary_inertial_torque_nm,
            rotary_staged_load_adjustment_torque_nm=(
                physical.rotary_staged_load_adjustment_torque_nm
            ),
            rotary_applied_reaction_torque_nm=(
                physical.rotary_applied_reaction_torque_nm
            ),
            rotational_drag_torque_nm=(
                physical.torque_drag_rotational_friction_torque_nm
            ),
            rotational_drag_reaction_torque_nm=(
                physical.torque_drag_rotational_reaction_torque_nm
            ),
            surface_reflected_bit_torque_nm=physical.surface_reflected_bit_torque_nm,
            actual_pump_spm=physical.actual_pump_spm,
            pump_spm_rate_per_s=physical.pump_spm_rate_per_s,
            flow_rate_m3_per_min=physical.flow_rate_m3_per_min,
            standpipe_pressure_kpa=physical.standpipe_pressure_kpa,
            standpipe_pressure_rate_kpa_per_s=physical.standpipe_pressure_rate_kpa_per_s,
            differential_pressure_kpa=ideal.differential_pressure_kpa,
            difp_valid=physical.differential_pressure_baseline.valid,
            difp_baseline_spp_kpa=(
                physical.differential_pressure_baseline.standpipe_pressure_kpa
            ),
            difp_comparable_unloaded_spp_kpa=(
                physical.differential_pressure_baseline.comparable_standpipe_pressure_kpa
            ),
            hydraulic_surface_loss_kpa=physical.delta_p_surface_kpa,
            hydraulic_string_loss_kpa=physical.delta_p_string_kpa,
            hydraulic_bha_loss_kpa=physical.delta_p_bha_kpa,
            hydraulic_motor_loss_kpa=physical.delta_p_motor_kpa,
            hydraulic_bit_loss_kpa=physical.delta_p_bit_kpa,
            hydraulic_annulus_loss_kpa=physical.delta_p_annulus_kpa,
            hydraulic_additional_loss_kpa=physical.delta_p_additional_kpa,
            # Once a circulation path opens, component losses become zero
            # immediately while the low-order surface gauge remainder vents
            # over time. Expose that non-flowing remainder only in privileged
            # truth so a pressure budget closes in every topology state.
            hydraulic_storage_correction_kpa=(
                physical.standpipe_pressure_kpa
                - physical.delta_p_surface_kpa
                - physical.delta_p_string_kpa
                - physical.delta_p_bha_kpa
                - physical.delta_p_motor_kpa
                - physical.delta_p_bit_kpa
                - physical.delta_p_annulus_kpa
                - physical.delta_p_additional_kpa
            ),
            hydraulic_pump_power_w=pump_hydraulic_power_w,
            hydraulic_storage_power_w=storage_power_w,
            hydraulic_nonmotor_loss_power_w=nonmotor_loss_power_w,
            hydraulic_energy_residual_w=hydraulic_energy_residual_w,
            motor_differential_pressure_kpa=physical.motor_differential_pressure_kpa,
            motor_rpm=physical.motor_rpm,
            motor_torque_nm=physical.motor_torque_nm,
            motor_power_w=physical.motor_power_w,
            motor_hydraulic_power_w=physical.motor_hydraulic_power_w,
            motor_internal_loss_w=physical.motor_internal_loss_w,
            motor_stalled=physical.motor_stalled,
            motor_limit_active=physical.motor_limit_active,
            bit_mechanical_power_w=physical.bit_mechanical_power_w,
            drivetrain_surface_path_power_w=physical.drivetrain_surface_path_power_w,
            drivetrain_motor_path_power_w=physical.drivetrain_motor_path_power_w,
            rop_m_per_hr=physical.rop_m_per_hr,
        )

    def _resolve_initial_boundary(self) -> None:
        """Retained as a no-op name for callers from the pre-rig alpha."""

        return

    def _update_actual_trajectory(self) -> None:
        """Persist only spaced trajectory stations; append an exact live end."""

        if self.actual_trajectory is None:
            return
        current = _state_trajectory_station(
            self.physical_state,
            self._actual_trajectory_stations[-1],
        )
        last = self._actual_trajectory_stations[-1]
        if current.md_m > last.md_m and (
            current.md_m - last.md_m >= self.trajectory_record_interval_m
        ):
            self._actual_trajectory_stations.append(current)
            self._trajectory_prefix_revision += 1
            last = current
        stations = tuple(self._actual_trajectory_stations)
        if current.md_m > last.md_m:
            stations += (current,)
        if stations == self.actual_trajectory.stations:
            return
        self.actual_trajectory = Trajectory(
            name=self.actual_trajectory.name,
            stations=stations,
            model_id=self.trajectory_calculator.model_id,
            # Existing-hole geometry copied from a plan is an explicit
            # assumption for the life of the trajectory. Appending generated
            # stations must not silently promote that aggregate provenance to
            # unqualified DERIVED truth on the first simulation step.
            source_id=self.actual_trajectory.source_id,
        )
        self._trajectory_geometry_revision += 1

    def _current_tubular_topology_signature(self) -> tuple[bool, tuple[str, ...]]:
        """Return only topology facts that can change represented string geometry."""

        inventory = self.rig.inventory
        return inventory.bha_connected, inventory.connected_stand_ids

    def _refresh_tubular_topology_revision(self) -> None:
        signature = self._current_tubular_topology_signature()
        if signature != self._tubular_topology_signature:
            self._tubular_topology_signature = signature
            self._tubular_topology_revision += 1

    def _model_metadata(self) -> tuple[tuple[str, str], ...]:
        """Concise reproducibility metadata, not repeated telemetry columns."""

        values = [
            ("rig_profile", self.rig_profile.profile_id),
            ("procedure_profile", self.procedure_profile.profile_id),
            ("equipment_assembly", self.string_assembly.name),
            (
                "formation_sources",
                ",".join(
                    interval.source_id for interval in self.formation_profile.intervals
                ),
            ),
            ("trajectory", self.trajectory_calculator.model_id),
            ("torque_drag", "vertical-phase5" if self.torque_drag_model is None else self.torque_drag_model.model_id),
            ("steering", "disabled" if self.steering_model is None else self.steering_model.model_id),
            ("directional_controller", "disabled" if self.directional_controller is None else self.directional_controller.model_id),
            ("hydraulics", self.hydraulic_config.model_id),
            ("bit_rock", self.bit_config.name),
            ("pdm", "disabled" if self.pdm_config is None else self.pdm_config.name),
            ("survey", self.survey_model.model_id),
            ("telemetry_transport", "disabled" if self.telemetry_transport is None else self.telemetry_transport.model_id),
            ("surface_sensor", "ideal" if self.surface_sensor_model is None else self.surface_sensor_model.model_id),
        ]
        return tuple(values)

    def _acquire_survey_and_transmit(self) -> None:
        """Acquire MWD at the survey event and reserve its channel window."""

        if self.actual_trajectory is None:
            return
        procedure_survey = self.rig.survey_events[-1]
        station = validate_trajectory_station(
            self.trajectory_calculator.interpolate(
                self.actual_trajectory,
                self.physical_state.bit_depth_m,
            ),
            boundary="TrajectoryCalculator.interpolate",
            expected_md_m=self.physical_state.bit_depth_m,
        )
        measurement = validate_survey_measurement(
            self.survey_model.measure(
                survey_id=procedure_survey.survey_id,
                timestamp=self.physical_state.timestamp,
                actual_station=station,
                toolface_rad=self.physical_state.toolface_rad,
                toolface_reference=self.physical_state.toolface_reference,
                planned_md_m=procedure_survey.planned_survey_depth_m,
            ),
            survey_id=procedure_survey.survey_id,
            timestamp=self.physical_state.timestamp,
            actual_station=station,
        )
        measurement = replace(
            measurement,
            drilling_interval_id=procedure_survey.drilling_interval_id,
            stand_id=procedure_survey.stand_id,
            constituent_joint_ids=procedure_survey.constituent_joint_ids,
            planned_survey_association=procedure_survey.planned_survey,
        )
        self._survey_measurements.append(measurement)
        if self.telemetry_transport is not None:
            frame = TelemetryCodec.survey_frame(measurement, len(self._survey_measurements) - 1)
            if (
                getattr(self.telemetry_transport, "requires_positive_standpipe_pressure", False)
                and not self._telemetry_channel_ready(self.physical_state)
            ):
                # A static directional survey is valid, but a mud-pulse
                # waveform is not. Preserve the framed measurement and send
                # it at the next physical circulation state rather than
                # synthesizing a pressure signal over zero SPP.
                self._pending_telemetry_frames.append((frame, measurement.md_m))
            elif self._inflight_telemetry is None:
                self._transmit_frame(frame, measurement.md_m)
            else:
                # The physical transport is serialized. A later survey never
                # overwrites an in-flight waveform merely because a rig action
                # completed while it was decoding.
                self._pending_telemetry_frames.append((frame, measurement.md_m))

    def _flush_pending_telemetry(self, *, start_time: datetime | None = None) -> None:
        """Start one queued circulation-dependent frame at the next valid SPP."""

        if (
            self.telemetry_transport is None
            or self._inflight_telemetry is not None
        ):
            return
        if self._pending_telemetry_frames:
            if (
                getattr(self.telemetry_transport, "requires_positive_standpipe_pressure", False)
                and not self._telemetry_channel_ready(self.physical_state)
            ):
                return
            frame, depth_m = self._pending_telemetry_frames.pop(0)
            self._transmit_frame(frame, depth_m, start_time=start_time)

    def _transmit_frame(
        self,
        frame: TelemetryFrame,
        depth_m: float,
        *,
        start_time: datetime | None = None,
    ) -> None:
        """Start one serialized physical channel without giving it survey truth."""

        if self.telemetry_transport is None:
            return
        if self._inflight_telemetry is not None:
            raise RuntimeError("Cannot overlap independent survey telemetry transmissions")
        transmission = validate_telemetry_transmission(
            self.telemetry_transport.transmit(
                frame,
                TelemetryTransmissionContext(
                    depth_m=depth_m,
                    seed=self.settings.seed,
                    standpipe_pressure_kpa=self.physical_state.standpipe_pressure_kpa,
                ),
            ),
            frame=frame,
        )
        # Survey acquisition occurs after the plant has completed this tick;
        # use that physical boundary rather than the prior clock state. A
        # queued frame begins exactly at the transport completion boundary.
        transmission_start_time = start_time or self.physical_state.timestamp
        decode_time = transmission_start_time + timedelta(
            seconds=transmission.transmit_duration_s + transmission.propagation_delay_s
        )
        self._inflight_telemetry = replace(
            transmission,
            transmission_start_time=transmission_start_time,
            decode_time=decode_time,
        )

    def _complete_telemetry_if_due(
        self,
        timestamp: datetime,
        *,
        physical_state: PhysicalState,
    ) -> None:
        """Advance one occupied channel boundary under current physical truth."""

        if (
            self._inflight_telemetry is not None
            and not self._telemetry_channel_ready(physical_state)
        ):
            # v0.1 uses a deterministic abort policy on circulation/topology
            # loss.  Never let a waveform survive pump-down, disconnection,
            # trip-out, or laydown and decode against a frozen start state.
            self._telemetry_transmissions.append(
                replace(
                    self._inflight_telemetry,
                    decode_status="aborted_physical_channel_loss",
                    decoded_frame=None,
                    decode_time=timestamp,
                )
            )
            self._inflight_telemetry = None
            return

        if (
            self._inflight_telemetry is not None
            and self._inflight_telemetry.decode_time is not None
            and timestamp >= self._inflight_telemetry.decode_time
        ):
            self._telemetry_transmissions.append(self._inflight_telemetry)
            self._inflight_telemetry = None
            self._flush_pending_telemetry(start_time=timestamp)

    def _telemetry_channel_ready(self, physical_state: PhysicalState) -> bool:
        """Return whether the selected transport has a valid physical path."""

        if self.telemetry_transport is None:
            return False
        if not getattr(
            self.telemetry_transport,
            "requires_positive_standpipe_pressure",
            False,
        ):
            return True
        minimum_pressure_kpa = getattr(
            self.telemetry_transport,
            "minimum_standpipe_pressure_kpa",
            0.0,
        )
        return (
            self.rig.inventory.bha_connected
            and physical_state.bit_depth_m > 0.0
            and self.rig.state.circulation_path_connected
            and physical_state.flow_rate_m3_per_min > 1.0e-9
            and physical_state.standpipe_pressure_kpa > minimum_pressure_kpa
        )

    def _survey_telemetry_complete(self) -> bool:
        """Return the semantic milestone consumed by the generic scheduler."""

        return not self._pending_telemetry_frames and self._inflight_telemetry is None


def _state_trajectory_station(
    state: PhysicalState,
    prior: TrajectoryStation | None,
) -> TrajectoryStation:
    """Create one geometry station without giving the scheduler position math."""

    dogleg = state.actual_dogleg_angle_rad
    dls = state.actual_dogleg_severity_rad_per_m
    if prior is not None and state.hole_depth_m > prior.md_m:
        current_tangent = tangent_from_orientation(
            state.actual_inclination_rad,
            state.actual_azimuth_rad,
        )
        prior_tangent = tangent_from_orientation(prior.inclination_rad, prior.azimuth_rad)
        dogleg = math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(current_tangent, prior_tangent)))))
        dls = dogleg / (state.hole_depth_m - prior.md_m)
    return TrajectoryStation(
        md_m=state.hole_depth_m,
        inclination_rad=state.actual_inclination_rad,
        azimuth_rad=state.actual_azimuth_rad,
        tvd_m=state.actual_tvd_m,
        northing_m=state.actual_northing_m,
        easting_m=state.actual_easting_m,
        dogleg_angle_rad=dogleg,
        dogleg_severity_rad_per_m=dls,
        source_id="DERIVED",
    )
