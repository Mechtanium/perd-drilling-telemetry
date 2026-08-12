"""Deterministic coupled plant boundary and subsystem composition.

Pump/flow, vertical axial contact, surface rotary, PDM, and bit-rock/depth
updates retain separate ownership behind this plant ordering. Rig procedure
code supplies only physical control intent.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import math

from ._validation import is_finite_real
from .dynamics import advance_ou_disturbance
from .config import (
    AxialMechanicsConfig,
    BitConfig,
    DrillingMode,
    FluidConfig,
    HydraulicConfig,
    PDMConfig,
    RotaryDriveConfig,
    SurfaceRotaryBitCouplingConfig,
)
from .models import (
    ControlIntent,
    DifferentialPressureBaseline,
    DrillStringAssembly,
    FormationProfile,
    PhysicalState,
    RunContext,
)
from .physics.drilling import (
    BitRotationInput,
    DrillingUpdate,
    advance_drilling,
    bit_torque_demand_nm,
    formation_at_depth,
)
from .physics.drivetrain import DrivetrainPowerBudget, drivetrain_power_budget, resolve_bit_rotation
from .physics.hydraulics import (
    HydraulicPressureBudget,
    advance_pressure_toward_target,
    advance_pump_dynamics,
    commanded_pump_spm,
    flow_rate_m3_per_min,
    pressure_budget_kpa,
)
from .physics.hoisting import (
    advance_feed_motion,
    advance_hoisting,
    equilibrate_hoisting_at_position,
    surface_hookload_n,
    validate_axial_state,
)
from .physics.rotary import advance_rotary, commanded_surface_rpm, validate_rotary_state
from .physics.pdm import PDMUpdate, advance_pdm, validate_pdm_state
from .physics.steering import (
    SteeringInput,
    SteeringModel,
    advance_actual_trajectory,
)
from .physics.torque_drag import (
    TorqueAndDragModel,
    TorqueDragInput,
    TorqueDragMode,
    TorqueDragResult,
    validate_torque_drag_result,
)
from .reference_configs import (
    generic_8p5in_pdc_bit,
    generic_medium_strength_formation_profile,
    sourced_vertical_reference_assembly,
)
from .trajectory import (
    DirectionalStation,
    MinimumCurvatureTrajectory,
    Trajectory,
    TrajectoryCalculator,
    TrajectoryStation,
)


def initial_physical_state(
    context: RunContext,
    rotary_config: RotaryDriveConfig | None = None,
    axial_config: AxialMechanicsConfig | None = None,
) -> PhysicalState:
    """Create an unloaded, uncirculated physical state at the start boundary."""

    rotary = rotary_config or RotaryDriveConfig()
    axial = axial_config or AxialMechanicsConfig()

    return PhysicalState(
        timestamp=context.simulation_start_time,
        bit_depth_m=0.0,
        hole_depth_m=context.plan.start_md_m,
        string_feed_position_m=0.0,
        bit_bottom_clearance_m=context.plan.start_md_m,
        # A zero-MD synthetic plan has coincident surface and bottom. Marking
        # that degenerate initial geometry as contact keeps the Phase 5 axial
        # state internally consistent until the scheduler issues movement.
        on_bottom=context.plan.start_md_m == 0.0,
        surface_hookload_n=surface_hookload_n(0.0, axial),
        available_drive_torque_nm=rotary.maximum_continuous_torque_nm,
    )


def synchronize_support_topology(
    state: PhysicalState,
    support_mode: str,
    axial_config: AxialMechanicsConfig,
) -> PhysicalState:
    """Apply a completed zero-time support transfer to plant truth.

    Slips actuation and the elapsed transfer action are finite.  Once the
    transfer completes, however, the load path changes at that physical event
    boundary.  This helper performs that boundary condition update in plant
    state before any privileged sample is projected, so ``support_mode`` and
    the solved hook load never describe different physical instants.

    The current rig procedures only transfer an off-bottom, stationary string.
    A later model with on-bottom slips or distributed transfer compliance must
    own a different boundary solve rather than silently extending this
    reduced-order operation.
    """

    if support_mode not in {"hook", "slips"}:
        raise ValueError("support_mode must be hook or slips")
    if state.on_bottom:
        raise ValueError("Support transfer requires an off-bottom string")
    if support_mode == "slips":
        return replace(
            state,
            string_support_mode="slips",
            hookload_n=0.0,
            surface_hookload_n=surface_hookload_n(0.0, axial_config),
            weight_on_bit_n=0.0,
            axial_compression_m=0.0,
        )
    supported_load_n = max(state.suspended_buoyed_weight_n, 0.0)
    return replace(
        state,
        string_support_mode="hook",
        hookload_n=supported_load_n,
        surface_hookload_n=surface_hookload_n(supported_load_n, axial_config),
        weight_on_bit_n=0.0,
        axial_compression_m=0.0,
    )


def advance_plant(
    current_state: PhysicalState,
    control_intent: ControlIntent,
    context: RunContext,
    *,
    dt_ms: int,
    hydraulic_config: HydraulicConfig | None = None,
    fluid_config: FluidConfig | None = None,
    axial_config: AxialMechanicsConfig | None = None,
    rotary_config: RotaryDriveConfig | None = None,
    string_assembly: DrillStringAssembly | None = None,
    bit_config: BitConfig | None = None,
    formation_profile: FormationProfile | None = None,
    surface_rotary_bit_coupling: SurfaceRotaryBitCouplingConfig | None = None,
    pdm_config: PDMConfig | None = None,
    bit_rotation_override: BitRotationInput | None = None,
    additional_loaded_pressure_loss_kpa: float | None = None,
    external_reaction_torque_nm: float | None = None,
    actual_trajectory: Trajectory | None = None,
    trajectory_calculator: TrajectoryCalculator | None = None,
    torque_drag_model: TorqueAndDragModel | None = None,
    torque_drag_geometry_owner: object | None = None,
    torque_drag_geometry_revision: int | None = None,
    torque_drag_prefix_revision: int | None = None,
    torque_drag_topology_revision: int | None = None,
    steering_model: SteeringModel | None = None,
) -> PhysicalState:
    """Advance one fixed physical interval from rig boundary commands.

    The order is deliberately compact and explicit: limited-rate pump actuator
    update, pump-to-flow calculation, vertical quasi-static hoisting/axial
    contact, surface rotary-drive update, selected downhole-drive update,
    bit-side drilling/penetration, then quasi-steady SPP including PDM load. A
    baseline is captured only from the post-step physical state when
    a rig-designated off-bottom action is stable, circulating, unloaded, and
    physically off bottom.  Only the explicit physical control intent may
    request capture; an activity label has no hydraulic authority.

    ``additional_loaded_pressure_loss_kpa`` is a non-motor test/model-side
    input seam; Phase 8 owns the PDM pressure contribution separately. The
    scheduler never commands either value. ``external_reaction_torque_nm`` is the analogous Phase 6
    downstream rotational-load seam reflected to the surface drive. It is not
    a scheduler command or direct bit torque; later bit, motor, drillstring,
    and borehole-contact mechanics may contribute to it.
    """

    config = hydraulic_config or HydraulicConfig()
    fluid = fluid_config or FluidConfig()
    axial = axial_config or AxialMechanicsConfig()
    rotary = rotary_config or RotaryDriveConfig()
    assembly = string_assembly or sourced_vertical_reference_assembly()
    bit = bit_config or generic_8p5in_pdc_bit()
    formations = formation_profile or generic_medium_strength_formation_profile()
    surface_bit_coupling = (
        surface_rotary_bit_coupling or SurfaceRotaryBitCouplingConfig()
    )
    trajectory_model = trajectory_calculator or MinimumCurvatureTrajectory()
    validate_plant_step_inputs(
        current_state,
        control_intent,
        context,
        dt_ms,
        axial,
        rotary,
        pdm_config,
    )
    # ControlIntent is the sole penetration authorization.  Resolve it before
    # hoisting because active drilling uses a kinematically bounded moving
    # feed target rather than treating each one-second boundary as a stop.
    drilling_requested = control_intent.drilling_enabled
    slide_rotation_stopped = (
        control_intent.drilling_mode != DrillingMode.SLIDE
        or abs(current_state.actual_surface_rpm)
        <= control_intent.slide_stopped_rotation_tolerance_rpm
    )
    drilling_active = drilling_requested and slide_rotation_stopped
    active_drilling_target_m = control_intent.drilling_target_depth_m
    loaded_loss_kpa = (
        current_state.additional_loaded_pressure_loss_kpa
        if additional_loaded_pressure_loss_kpa is None
        else additional_loaded_pressure_loss_kpa
    )
    if not is_finite_real(loaded_loss_kpa) or loaded_loss_kpa < 0.0:
        raise ValueError("additional_loaded_pressure_loss_kpa must be non-negative")
    reaction_torque_nm = (
        current_state.external_reaction_torque_nm
        if external_reaction_torque_nm is None
        else external_reaction_torque_nm
    )
    if not is_finite_real(reaction_torque_nm) or reaction_torque_nm < 0.0:
        raise ValueError("external_reaction_torque_nm must be non-negative")

    step_index = int(
        (current_state.timestamp - context.simulation_start_time).total_seconds()
        * 1_000.0
        / dt_ms
    )
    dt_s = dt_ms / 1_000.0
    nominal_pump_speed_target_spm = commanded_pump_spm(control_intent, config)
    baseline = _invalidate_difp_baseline_for_hydraulic_lifecycle(
        current_state,
        control_intent,
        nominal_pump_speed_target_spm,
        config,
    )
    pump_operating_point_continues = _operating_point_continues(
        previous_effective_target=current_state.pump_speed_target_spm,
        nominal_target=nominal_pump_speed_target_spm,
        maximum_deviation=control_intent.pump_operating_target_max_deviation_spm,
    )
    pump_operating_variation_active = (
        control_intent.circulation_path_connected
        and nominal_pump_speed_target_spm > 0.0
        and (
            baseline.valid
            or (
                current_state.pump_operating_variation_active
                and pump_operating_point_continues
            )
        )
    )
    pump_operating_deviation_spm = _advance_operating_deviation(
        previous=current_state.pump_operating_deviation_spm,
        enabled=pump_operating_variation_active,
        sigma=control_intent.pump_operating_target_sigma_spm,
        correlation_time_s=control_intent.pump_operating_target_tau_s,
        maximum_deviation=control_intent.pump_operating_target_max_deviation_spm,
        seed=context.seed,
        subsystem="pumps_operating_target",
        operating_point_id=f"spm:{nominal_pump_speed_target_spm:.9g}",
        step_index=step_index,
        dt_s=dt_s,
    )
    next_pump_speed_target_spm = commanded_pump_spm(
        control_intent,
        config,
        operating_deviation_spm=pump_operating_deviation_spm,
    )
    pump_disturbance = advance_ou_disturbance(
        previous=current_state.pump_disturbance_spm_per_s2,
        sigma=control_intent.pump_disturbance_sigma_spm_per_s2,
        correlation_time_s=control_intent.pump_disturbance_tau_s,
        dt_s=dt_s,
        seed=context.seed,
        subsystem="pumps",
        maneuver_id=control_intent.maneuver_id,
        step_index=step_index,
    )
    pump_update = advance_pump_dynamics(
        current_state.actual_pump_spm,
        current_state.pump_spm_rate_per_s,
        control_intent,
        config,
        disturbance_spm_per_s2=pump_disturbance,
        target_spm=next_pump_speed_target_spm,
        dt_ms=dt_ms,
    )
    next_actual_pump_spm = pump_update.actual_spm
    next_flow_rate_m3_per_min = flow_rate_m3_per_min(next_actual_pump_spm, config)

    string_feed_disturbance = advance_ou_disturbance(
        previous=current_state.string_feed_disturbance_m_per_s2,
        sigma=control_intent.string_feed_disturbance_sigma_m_per_s2,
        correlation_time_s=control_intent.string_feed_disturbance_tau_s,
        dt_s=dt_s,
        seed=context.seed,
        subsystem="block",
        maneuver_id=control_intent.maneuver_id,
        step_index=step_index,
    )
    hoist_intent = control_intent
    if control_intent.maximum_string_feed_acceleration_m_per_s2 is not None:
        acceleration = control_intent.maximum_string_feed_acceleration_m_per_s2
        hoist_intent = replace(
            control_intent,
            maximum_string_feed_acceleration_m_per_s2=min(
                max(acceleration + string_feed_disturbance, 0.05 * acceleration),
                1.5 * acceleration,
            ),
        )
    if control_intent.hoist_mode == "maintain_on_bottom" and drilling_active:
        # During drill-ahead the commanded feed target moves with penetration.
        # Preserve the current boundary here; the bit-rock solve below advances
        # feed and hole together under a separately resolved machinery limit.
        hoisting = equilibrate_hoisting_at_position(
            hole_depth_m=current_state.hole_depth_m,
            string_feed_position_m=current_state.string_feed_position_m,
            string_feed_velocity_m_per_s=current_state.string_feed_velocity_m_per_s,
            assembly=assembly,
            fluid_config=fluid,
            axial_config=axial,
            requested_limit=current_state.hoist_limit_active,
            enforce_payload_limit=False,
        )
    else:
        hoisting = advance_hoisting(
            current_state,
            hoist_intent,
            assembly,
            fluid,
            axial,
            dt_ms=dt_ms,
            enforce_payload_limit=False,
        )
    # Retain the vertical/frictionless equilibrium separately.  Torque-and-
    # drag transforms this available set-down into actual bit WOB for the
    # current interval, but must never receive its own already-reduced output
    # as a new nominal boundary condition on a stalled/no-advance interval.
    nominal_hoisting = hoisting
    drilling_mode = control_intent.drilling_mode
    if drilling_mode == DrillingMode.RSS:
        raise ValueError("RSS steering/drivetrain mechanics are not implemented")
    torque_drag_result = None
    # The physical hoisting/contact solve, not a procedure label, owns whether
    # a prior bit/PDM reaction remains applicable to this boundary.  An
    # unloaded connected string begins the rotary update against its current
    # off-bottom reaction (zero until T&D contributes drag below).
    mechanical_bit_load_active = (
        hoisting.on_bottom and hoisting.weight_on_bit_n > 1.0e-9
    )
    if (
        not drilling_active
        and external_reaction_torque_nm is None
        and (not mechanical_bit_load_active or not control_intent.top_drive_connected)
    ):
        reaction_torque_nm = 0.0
    if (
        not mechanical_bit_load_active
        and torque_drag_model is not None
        and actual_trajectory is not None
        and control_intent.top_drive_connected
        and abs(current_state.actual_surface_rpm) > 1.0e-9
    ):
        # Resolve the current off-bottom rotating contact reaction before the
        # top-drive integration.  A stop-feed boundary must not publish a
        # state whose current T&D drag is nonzero while the rotary actuator
        # has integrated against the preceding (or cleared) bit reaction.
        torque_drag_result = validate_torque_drag_result(
            torque_drag_model.calculate(
                TorqueDragInput(
                    trajectory=actual_trajectory,
                    trajectory_calculator=trajectory_model,
                    bit_md_m=hoisting.bit_depth_m,
                    string_assembly=assembly,
                    fluid_config=fluid,
                    steel_density_kg_per_m3=axial.steel_density_kg_per_m3,
                    nominal_bit_wob_n=0.0,
                    bit_torque_nm=0.0,
                    mode=TorqueDragMode.ROTATING,
                    surface_rpm=current_state.actual_surface_rpm,
                    geometry_owner_token=torque_drag_geometry_owner,
                    trajectory_geometry_revision=torque_drag_geometry_revision,
                    trajectory_prefix_revision=torque_drag_prefix_revision,
                    tubular_topology_revision=torque_drag_topology_revision,
                )
            )
        )
        _require_valid_torque_drag_result(torque_drag_result)
        reaction_torque_nm = torque_drag_result.surface_reflected_torque_nm
        # This calculation supplies the interval-applied rotary reaction only.
        # Recalculate below from the end-state motion before committing truth.
        torque_drag_result = None
    if drilling_active and not control_intent.top_drive_connected:
        raise ValueError("Drilling requires a rotationally connected top drive")
    rotary_intent = (
        control_intent
        if control_intent.top_drive_connected
        else replace(control_intent, rotary_speed_command_rpm=0.0)
    )
    nominal_surface_rpm_target = commanded_surface_rpm(rotary_intent, rotary)
    rotary_operating_point_continues = _operating_point_continues(
        previous_effective_target=current_state.surface_rpm_target_rpm,
        nominal_target=nominal_surface_rpm_target,
        maximum_deviation=control_intent.rotary_operating_target_max_deviation_rpm,
    )
    rotary_operating_variation_active = (
        control_intent.top_drive_connected
        and nominal_surface_rpm_target > 0.0
        and (
            baseline.valid
            or (
                current_state.rotary_operating_variation_active
                and rotary_operating_point_continues
            )
        )
    )
    rotary_operating_deviation_rpm = _advance_operating_deviation(
        previous=current_state.rotary_operating_deviation_rpm,
        enabled=rotary_operating_variation_active,
        sigma=control_intent.rotary_operating_target_sigma_rpm,
        correlation_time_s=control_intent.rotary_operating_target_tau_s,
        maximum_deviation=control_intent.rotary_operating_target_max_deviation_rpm,
        seed=context.seed,
        subsystem="top_drive_operating_target",
        operating_point_id=f"rpm:{nominal_surface_rpm_target:.9g}",
        step_index=step_index,
        dt_s=dt_s,
    )
    next_surface_rpm_target = min(
        max(nominal_surface_rpm_target + rotary_operating_deviation_rpm, 0.0),
        rotary.maximum_surface_rpm,
    )
    rotary_disturbance = advance_ou_disturbance(
        previous=current_state.rotary_disturbance_rpm_per_s2,
        sigma=control_intent.rotary_disturbance_sigma_rpm_per_s2,
        correlation_time_s=control_intent.rotary_disturbance_tau_s,
        dt_s=dt_s,
        seed=context.seed,
        subsystem="top_drive",
        maneuver_id=control_intent.maneuver_id,
        step_index=step_index,
    )
    rotary_update = advance_rotary(
        current_state.actual_surface_rpm,
        rotary_intent,
        rotary,
        external_reaction_torque_nm=reaction_torque_nm,
        dt_ms=dt_ms,
        maximum_acceleration_rpm_per_s2=control_intent.rotary_acceleration_rpm_per_s2,
        maximum_braking_rpm_per_s2=control_intent.rotary_braking_rpm_per_s2,
        acceleration_disturbance_rpm_per_s2=rotary_disturbance,
        target_surface_rpm=next_surface_rpm_target,
    )
    interval_rotary_inertial_torque_nm = (
        rotary_update.surface_torque_nm - reaction_torque_nm
    )
    if (
        control_intent.circulation_enabled
        and drilling_mode != DrillingMode.ROTARY
        and pdm_config is None
    ):
        raise ValueError("SLIDE and MOTOR_ROTATE drilling require a PDMConfig")
    # Feed authorization controls penetration only.  The physical plant owns
    # bit/BHA loading: a stopped-feed or establish-WOB action can still leave
    # a real compressed, rotating bit on bottom.  That load must be available
    # to the PDM and hydraulic pressure budget without waiting for an activity
    # label to become ``drill_ahead``.
    final_mechanical_bit_load_active = mechanical_bit_load_active
    drilling_step_target_m = active_drilling_target_m
    drilling_feed_end_velocity_m_per_s = current_state.string_feed_velocity_m_per_s
    kinematic_feed_position_m = current_state.string_feed_position_m
    kinematic_drilling_distance_m: float | None = None
    if drilling_active:
        if active_drilling_target_m is None:
            raise ValueError("Enabled drilling requires drilling_target_depth_m")
        target_feed_position_m = _resolved_drilling_feed_position(
            hole_depth_m=active_drilling_target_m,
            kinematic_feed_position_m=(
                active_drilling_target_m
                + (
                    control_intent.set_down_distance_command_m
                    if control_intent.set_down_enabled
                    else 0.0
                )
            ),
            control_intent=control_intent,
            assembly=assembly,
            fluid_config=fluid,
            axial_config=axial,
        )
        kinematic_feed_position_m, drilling_feed_end_velocity_m_per_s = (
            advance_feed_motion(
                current_position_m=current_state.string_feed_position_m,
                current_velocity_m_per_s=current_state.string_feed_velocity_m_per_s,
                target_position_m=target_feed_position_m,
                axial_config=axial,
                control_intent=control_intent,
                dt_ms=dt_ms,
            )
        )
        kinematic_drilling_distance_m = max(
            kinematic_feed_position_m - current_state.string_feed_position_m,
            0.0,
        )
        drilling_step_target_m = min(
            active_drilling_target_m,
            current_state.hole_depth_m + kinematic_drilling_distance_m,
        )
    initial_formation = formation_at_depth(formations, current_state.hole_depth_m)
    requested_bit_torque_nm = bit_torque_demand_nm(
        bit=bit,
        formation=initial_formation,
        weight_on_bit_n=hoisting.weight_on_bit_n,
        flow_rate_m3_per_min=next_flow_rate_m3_per_min,
        drilling_active=drilling_active,
        on_bottom=hoisting.on_bottom,
        mechanical_load_active=mechanical_bit_load_active,
    )
    pdm_update = _zero_pdm_update()
    if (
        pdm_config is not None
        and control_intent.circulation_path_connected
        and drilling_mode in {
        DrillingMode.SLIDE,
        DrillingMode.MOTOR_ROTATE,
        }
    ):
        pdm_update = advance_pdm(
            flow_rate_m3_per_min=next_flow_rate_m3_per_min,
            torque_requirement_nm=(
                requested_bit_torque_nm / pdm_config.motor_to_bit_torque_efficiency
            ),
            config=pdm_config,
            enabled=True,
        )
    rotary_drag_reservation_nm = 0.0
    if (
        bit_rotation_override is None
        and torque_drag_model is not None
        and actual_trajectory is not None
        and control_intent.top_drive_connected
        and abs(rotary_update.actual_surface_rpm) > 1.0e-9
    ):
        # Resolve the end-state contact drag before assigning bit capability.
        # Drag and bit work are consumers of the same surface drive envelope;
        # neither is allowed to claim the full source independently.
        drag_reservation = validate_torque_drag_result(
            torque_drag_model.calculate(
                TorqueDragInput(
                    trajectory=actual_trajectory,
                    trajectory_calculator=trajectory_model,
                    bit_md_m=hoisting.bit_depth_m,
                    string_assembly=assembly,
                    fluid_config=fluid,
                    steel_density_kg_per_m3=axial.steel_density_kg_per_m3,
                    nominal_bit_wob_n=(
                        hoisting.weight_on_bit_n
                        if mechanical_bit_load_active
                        else 0.0
                    ),
                    bit_torque_nm=0.0,
                    mode=(
                        _torque_drag_mode(
                            drilling_mode,
                            rotary_update.actual_surface_rpm,
                        )
                        if mechanical_bit_load_active
                        else _off_bottom_torque_drag_mode(
                            hoisting.string_feed_velocity_m_per_s,
                            rotary_update.actual_surface_rpm,
                        )
                    ),
                    surface_rpm=rotary_update.actual_surface_rpm,
                    geometry_owner_token=torque_drag_geometry_owner,
                    trajectory_geometry_revision=torque_drag_geometry_revision,
                    trajectory_prefix_revision=torque_drag_prefix_revision,
                    tubular_topology_revision=torque_drag_topology_revision,
                )
            )
        )
        _require_valid_torque_drag_result(drag_reservation)
        rotary_drag_reservation_nm = (
            drag_reservation.rotational_friction_torque_nm
        )
    rotary_bit_torque_budget_nm = max(
        rotary_update.available_drive_torque_nm
        - rotary_drag_reservation_nm
        - max(interval_rotary_inertial_torque_nm, 0.0),
        0.0,
    )
    rotation = bit_rotation_override or _resolve_bit_rotation(
        drilling_mode=drilling_mode,
        rotary_actual_rpm=rotary_update.actual_surface_rpm,
        rotary_available_torque_nm=rotary_bit_torque_budget_nm,
        surface_coupling=surface_bit_coupling,
        pdm_update=pdm_update,
        pdm_config=pdm_config,
    )
    drilling = advance_drilling(
        bit=bit,
        formation_profile=formations,
        current_hole_depth_m=current_state.hole_depth_m,
        joint_target_depth_m=drilling_step_target_m if drilling_active else None,
        weight_on_bit_n=hoisting.weight_on_bit_n,
        flow_rate_m3_per_min=next_flow_rate_m3_per_min,
        rotation=rotation,
        drilling_active=drilling_active,
        on_bottom=hoisting.on_bottom,
        dt_ms=dt_ms,
        mechanical_load_active=mechanical_bit_load_active,
    )
    if (
        pdm_config is not None
        and mechanical_bit_load_active
        and drilling_mode in {DrillingMode.SLIDE, DrillingMode.MOTOR_ROTATE}
        and bit_rotation_override is None
        and not pdm_update.motor_stalled
    ):
        pdm_update, rotation, drilling = _resolve_pdm_bit_operating_point(
            initial_drilling=drilling,
            bit=bit,
            formation_profile=formations,
            current_hole_depth_m=current_state.hole_depth_m,
            joint_target_depth_m=drilling_step_target_m,
            weight_on_bit_n=hoisting.weight_on_bit_n,
            flow_rate_m3_per_min=next_flow_rate_m3_per_min,
            drilling_mode=drilling_mode,
            rotary_actual_rpm=rotary_update.actual_surface_rpm,
            rotary_available_torque_nm=rotary_bit_torque_budget_nm,
            surface_coupling=surface_bit_coupling,
            pdm_config=pdm_config,
            dt_ms=dt_ms,
            penetration_enabled=drilling_active,
            mechanical_load_active=mechanical_bit_load_active,
        )
    post_bit_nominal_hoisting = nominal_hoisting
    if drilling.drilled_distance_m > 0.0:
        # In this vertical set-down model, a bottom-held feed command follows
        # bit penetration by the same increment.  Axial equilibrium is then
        # recomputed at the new hole depth; Phase 7 does not own WOB/hookload.
        drilled_string_feed_position_m = _resolved_drilling_feed_position(
            hole_depth_m=drilling.hole_depth_m,
            kinematic_feed_position_m=kinematic_feed_position_m,
            control_intent=control_intent,
            assembly=assembly,
            fluid_config=fluid,
            axial_config=axial,
        )
        drilled_velocity_m_per_s = _drilling_end_velocity(
            current_state=current_state,
            control_intent=control_intent,
            axial_config=axial,
            feed_distance_m=(
                drilled_string_feed_position_m
                - current_state.string_feed_position_m
            ),
            hole_depth_m=drilling.hole_depth_m,
            active_target_m=active_drilling_target_m,
            kinematic_end_velocity_m_per_s=drilling_feed_end_velocity_m_per_s,
            dt_ms=dt_ms,
        )
        post_bit_nominal_hoisting = equilibrate_hoisting_at_position(
            hole_depth_m=drilling.hole_depth_m,
            string_feed_position_m=drilled_string_feed_position_m,
            string_feed_velocity_m_per_s=drilled_velocity_m_per_s,
            assembly=assembly,
            fluid_config=fluid,
            axial_config=axial,
            requested_limit=hoisting.hoist_limit_active,
            enforce_payload_limit=False,
        )
        hoisting = post_bit_nominal_hoisting
    if (
        torque_drag_model is not None
        and actual_trajectory is not None
        and mechanical_bit_load_active
        and post_bit_nominal_hoisting.on_bottom
    ):
        # Use a provisional nominal-axial/bit candidate only to establish the
        # current fixed-boundary T&D transfer.  Its resolved WOB is then fed
        # back through bit-rock before state is committed, so a telemetry row
        # cannot contain ROP from one T&D candidate and WOB from another.
        torque_drag_result = validate_torque_drag_result(
            torque_drag_model.calculate(
                TorqueDragInput(
                    trajectory=actual_trajectory,
                    trajectory_calculator=trajectory_model,
                    bit_md_m=current_state.hole_depth_m,
                    string_assembly=assembly,
                    fluid_config=fluid,
                    steel_density_kg_per_m3=axial.steel_density_kg_per_m3,
                    nominal_bit_wob_n=post_bit_nominal_hoisting.weight_on_bit_n,
                    bit_torque_nm=drilling.bit_torque_nm,
                    mode=_torque_drag_mode(
                        drilling_mode,
                        rotary_update.actual_surface_rpm,
                    ),
                    surface_rpm=rotary_update.actual_surface_rpm,
                    geometry_owner_token=torque_drag_geometry_owner,
                    trajectory_geometry_revision=torque_drag_geometry_revision,
                    trajectory_prefix_revision=torque_drag_prefix_revision,
                    tubular_topology_revision=torque_drag_topology_revision,
                )
            )
        )
        _require_valid_torque_drag_result(torque_drag_result)
        drilling = advance_drilling(
            bit=bit,
            formation_profile=formations,
            current_hole_depth_m=current_state.hole_depth_m,
            joint_target_depth_m=drilling_step_target_m,
            weight_on_bit_n=torque_drag_result.actual_bit_wob_n,
            flow_rate_m3_per_min=next_flow_rate_m3_per_min,
            rotation=rotation,
            drilling_active=drilling_active,
            on_bottom=True,
            dt_ms=dt_ms,
            mechanical_load_active=True,
        )
        if drilling.drilled_distance_m > 0.0:
            final_string_feed_position_m = _resolved_drilling_feed_position(
                hole_depth_m=drilling.hole_depth_m,
                kinematic_feed_position_m=kinematic_feed_position_m,
                control_intent=control_intent,
                assembly=assembly,
                fluid_config=fluid,
                axial_config=axial,
            )
            final_velocity_m_per_s = _drilling_end_velocity(
                current_state=current_state,
                control_intent=control_intent,
                axial_config=axial,
                feed_distance_m=(
                    final_string_feed_position_m
                    - current_state.string_feed_position_m
                ),
                hole_depth_m=drilling.hole_depth_m,
                active_target_m=active_drilling_target_m,
                kinematic_end_velocity_m_per_s=drilling_feed_end_velocity_m_per_s,
                dt_ms=dt_ms,
            )
            post_bit_nominal_hoisting = equilibrate_hoisting_at_position(
                hole_depth_m=drilling.hole_depth_m,
                string_feed_position_m=final_string_feed_position_m,
                string_feed_velocity_m_per_s=final_velocity_m_per_s,
                assembly=assembly,
                fluid_config=fluid,
                axial_config=axial,
                requested_limit=hoisting.hoist_limit_active,
                enforce_payload_limit=False,
            )
        final_wob_n = min(
            torque_drag_result.actual_bit_wob_n,
            post_bit_nominal_hoisting.weight_on_bit_n,
        )
        if final_wob_n < torque_drag_result.actual_bit_wob_n:
            # Preserve the axial availability invariant on a strongly
            # nonlinear custom T&D seam, and recompute the interval ROP from
            # the WOB that will be committed.
            drilling = advance_drilling(
                bit=bit,
                formation_profile=formations,
                current_hole_depth_m=current_state.hole_depth_m,
                joint_target_depth_m=drilling_step_target_m,
                weight_on_bit_n=final_wob_n,
                flow_rate_m3_per_min=next_flow_rate_m3_per_min,
                rotation=rotation,
                drilling_active=drilling_active,
                on_bottom=True,
                dt_ms=dt_ms,
                mechanical_load_active=True,
            )
        final_mechanical_bit_load_active = final_wob_n > 1.0e-9
        if (
            pdm_config is not None
            and drilling_mode in {DrillingMode.SLIDE, DrillingMode.MOTOR_ROTATE}
            and bit_rotation_override is None
        ):
            # Torque-and-drag has selected the WOB that will be committed.
            # Re-resolve the motor and bit from this *final* bit boundary so
            # motor pressure/power, ROP, and the subsequent SPP budget all
            # describe one operating point rather than a pre-T&D candidate.
            pdm_update, rotation, drilling = _resolve_pdm_bit_operating_point(
                initial_drilling=drilling,
                bit=bit,
                formation_profile=formations,
                current_hole_depth_m=current_state.hole_depth_m,
                joint_target_depth_m=drilling_step_target_m,
                weight_on_bit_n=final_wob_n,
                flow_rate_m3_per_min=next_flow_rate_m3_per_min,
                drilling_mode=drilling_mode,
                rotary_actual_rpm=rotary_update.actual_surface_rpm,
                rotary_available_torque_nm=rotary_bit_torque_budget_nm,
                surface_coupling=surface_bit_coupling,
                pdm_config=pdm_config,
                dt_ms=dt_ms,
                penetration_enabled=drilling_active,
                mechanical_load_active=final_mechanical_bit_load_active,
            )
            if drilling.drilled_distance_m > 0.0:
                final_string_feed_position_m = _resolved_drilling_feed_position(
                    hole_depth_m=drilling.hole_depth_m,
                    kinematic_feed_position_m=kinematic_feed_position_m,
                    control_intent=control_intent,
                    assembly=assembly,
                    fluid_config=fluid,
                    axial_config=axial,
                )
                final_velocity_m_per_s = _drilling_end_velocity(
                    current_state=current_state,
                    control_intent=control_intent,
                    axial_config=axial,
                    feed_distance_m=(
                        final_string_feed_position_m
                        - current_state.string_feed_position_m
                    ),
                    hole_depth_m=drilling.hole_depth_m,
                    active_target_m=active_drilling_target_m,
                    kinematic_end_velocity_m_per_s=drilling_feed_end_velocity_m_per_s,
                    dt_ms=dt_ms,
                )
                post_bit_nominal_hoisting = equilibrate_hoisting_at_position(
                    hole_depth_m=drilling.hole_depth_m,
                    string_feed_position_m=final_string_feed_position_m,
                    string_feed_velocity_m_per_s=final_velocity_m_per_s,
                    assembly=assembly,
                    fluid_config=fluid,
                    axial_config=axial,
                    requested_limit=hoisting.hoist_limit_active,
                    enforce_payload_limit=False,
                )
                final_wob_n = min(
                    final_wob_n,
                    post_bit_nominal_hoisting.weight_on_bit_n,
                )
        hoisting = replace(
            post_bit_nominal_hoisting,
            hookload_n=torque_drag_result.surface_hookload_n,
            weight_on_bit_n=final_wob_n,
        )
    if (
        torque_drag_result is None
        and torque_drag_model is not None
        and actual_trajectory is not None
        and control_intent.top_drive_connected
        and not hoisting.on_bottom
    ):
        # The same soft-string contact model that resolves on-bottom rotary
        # demand also applies while the connected string is rotating off
        # bottom.  No activity-specific torque is invented here: the bit
        # boundary is unloaded and the model receives the current physical
        # string position, wellbore geometry, friction, and pipe dimensions.
        torque_drag_result = validate_torque_drag_result(
            torque_drag_model.calculate(
                TorqueDragInput(
                    trajectory=actual_trajectory,
                    trajectory_calculator=trajectory_model,
                    bit_md_m=hoisting.bit_depth_m,
                    string_assembly=assembly,
                    fluid_config=fluid,
                    steel_density_kg_per_m3=axial.steel_density_kg_per_m3,
                    nominal_bit_wob_n=0.0,
                    bit_torque_nm=0.0,
                    mode=_off_bottom_torque_drag_mode(
                        hoisting.string_feed_velocity_m_per_s,
                        rotary_update.actual_surface_rpm,
                    ),
                    surface_rpm=rotary_update.actual_surface_rpm,
                    geometry_owner_token=torque_drag_geometry_owner,
                    trajectory_geometry_revision=torque_drag_geometry_revision,
                    trajectory_prefix_revision=torque_drag_prefix_revision,
                    tubular_topology_revision=torque_drag_topology_revision,
                )
            )
        )
        _require_valid_torque_drag_result(torque_drag_result)
        if control_intent.string_support_mode == "hook":
            hoisting = replace(
                hoisting,
                hookload_n=torque_drag_result.surface_hookload_n,
            )
    actual_trajectory_station = _trajectory_station_from_physical_state(current_state)
    if drilling.drilled_distance_m > 0.0:
        if steering_model is not None:
            actual_trajectory_station = advance_actual_trajectory(
                trajectory_model,
                actual_trajectory_station,
                steering_model,
                SteeringInput(
                    inclination_rad=current_state.actual_inclination_rad,
                    azimuth_rad=current_state.actual_azimuth_rad,
                    toolface_rad=control_intent.toolface_rad,
                    toolface_reference=control_intent.toolface_reference,
                    drilled_distance_m=drilling.drilled_distance_m,
                    drilling_mode=drilling_mode,
                ),
            )
        else:
            # An absent steering model means the borehole holds its current
            # orientation; it does not mean spatial trajectory integration
            # stops. This is essential for vertical and externally supplied
            # trajectory replay cases.
            actual_trajectory_station = _advance_unsteered_trajectory(
                trajectory_model,
                actual_trajectory_station,
                drilling.drilled_distance_m,
            )
    surface_reflected_bit_torque_nm = _surface_reflected_bit_torque(
        drilling_mode=drilling_mode,
        rotary_actual_rpm=rotary_update.actual_surface_rpm,
        mechanical_bit_load_active=(
            mechanical_bit_load_active
            if torque_drag_result is None
            else final_mechanical_bit_load_active
        ),
        bit_rotation_override=bit_rotation_override,
        bit_torque_nm=drilling.bit_torque_nm,
        surface_coupling=surface_bit_coupling,
    )
    if bit_rotation_override is None:
        drivetrain_budget = drivetrain_power_budget(
            drilling_mode=drilling_mode,
            bit_torque_nm=drilling.bit_torque_nm,
            rotary_actual_rpm=rotary_update.actual_surface_rpm,
            rotary_available_torque_nm=rotary_update.available_drive_torque_nm,
            surface_coupling=surface_bit_coupling,
            pdm_update=pdm_update,
            pdm_config=pdm_config,
        )
    else:
        # A test/external bit-side seam intentionally has no claimed source
        # path. Keep its actual bit work, but do not invent motor/surface work.
        drivetrain_budget = DrivetrainPowerBudget(
            bit_power_w=(
                drilling.bit_torque_nm * drilling.bit_rpm * 2.0 * math.pi / 60.0
            ),
            surface_path_power_w=0.0,
            motor_path_power_w=0.0,
            surface_available_power_w=0.0,
            motor_available_power_w=0.0,
        )
    next_external_reaction_torque_nm = (
        # Resolve the next boundary from the final physical consumers, not
        # from the T&D result's mode-specific convenience total.  PICKUP and
        # SLACKOFF legitimately carry rotational contact drag during combined
        # axial/rotary motion even though their ``surface_reflected_torque``
        # field excludes that drag.  Conversely, the final delivered bit load
        # can differ slightly from the provisional T&D input after the shared
        # drive-budget solve.  Recompose both terms from current end-state
        # truth so no stale/provisional reaction escapes this step.
        torque_drag_result.rotational_friction_torque_nm
        + surface_reflected_bit_torque_nm
        if torque_drag_result is not None
        else (
            surface_reflected_bit_torque_nm
            if mechanical_bit_load_active and bit_rotation_override is None
            # A normal unified run has no independent external-reaction
            # command.  Once the current physical bit/PDM load is gone, its
            # prior-step reaction must not be retained.  An explicit
            # low-level seam remains authoritative for isolated subsystem
            # tests that deliberately provide one.
            else 0.0
            if external_reaction_torque_nm is None
            else reaction_torque_nm
        )
    )
    # The rotary integrator advances against the preceding boundary's demand;
    # the staged bit/T&D solve then resolves the following boundary's demand.
    # Off bottom, retain the bounded actuator output for that completed
    # interval. Whenever the bit is physically loaded, retain the established
    # end-of-step source-power convention: report the just-resolved transmitted
    # bit/T&D demand so sampled surface-path power closes with sampled bit work.
    # This is intentionally independent of penetration authorization: an
    # establish-WOB boundary can load a rotating bit before drill-ahead begins.
    # ``rotary_applied_reaction_torque_nm`` exposes the preceding dynamic load
    # in both cases.
    rotary_inertial_torque_nm = interval_rotary_inertial_torque_nm
    rotary_staged_load_adjustment_torque_nm = 0.0
    if (
        bit_rotation_override is None
        and (drilling_active or drivetrain_budget.surface_path_power_w > 0.0)
        and (
            mechanical_bit_load_active
            if torque_drag_result is None
            else final_mechanical_bit_load_active
        )
    ):
        combined_surface_torque_nm = (
            next_external_reaction_torque_nm + rotary_inertial_torque_nm
        )
        envelope_excess_nm = (
            abs(combined_surface_torque_nm)
            - rotary_update.available_drive_torque_nm
        )
        envelope_tolerance_nm = max(
            1.0e-8,
            1.0e-6 * rotary_update.available_drive_torque_nm,
        )
        if envelope_excess_nm > envelope_tolerance_nm:
            raise RuntimeError(
                "Resolved bit and torque-and-drag demand exceeds the shared "
                "surface-drive envelope: "
                f"reaction={next_external_reaction_torque_nm:.9g} N m, "
                f"inertia={rotary_inertial_torque_nm:.9g} N m, "
                f"available={rotary_update.available_drive_torque_nm:.9g} N m, "
                f"reserved_drag={rotary_drag_reservation_nm:.9g} N m"
            )
        if envelope_excess_nm > 0.0:
            combined_surface_torque_nm = math.copysign(
                rotary_update.available_drive_torque_nm,
                combined_surface_torque_nm,
            )
        rotary_omega_rad_per_s = rotary_update.actual_surface_rpm * 2.0 * math.pi / 60.0
        rotary_update = replace(
            rotary_update,
            surface_torque_nm=combined_surface_torque_nm,
            rotary_power_w=combined_surface_torque_nm * rotary_omega_rad_per_s,
        )
        rotary_staged_load_adjustment_torque_nm = (
            rotary_update.surface_torque_nm
            - reaction_torque_nm
            - rotary_inertial_torque_nm
        )
    hydraulic_budget = (
        pressure_budget_kpa(
            flow_rate_m3_per_min=next_flow_rate_m3_per_min,
            active_length_m=drilling.hole_depth_m,
            fluid_config=fluid,
            hydraulic_config=config,
            motor_differential_pressure_kpa=pdm_update.motor_differential_pressure_kpa,
            additional_loaded_pressure_loss_kpa=loaded_loss_kpa,
        )
        if control_intent.circulation_path_connected
        else HydraulicPressureBudget()
    )
    if control_intent.circulation_path_connected:
        # v0.1 uses one transparent quasi-steady connected hydraulic state.
        # Pump dynamics still provide the finite flow ramp, but SPP, every
        # physical loss component, and the PDM hydraulic input all describe
        # that same end-of-step flow.  The previous relaxed gauge state used
        # raw motor DP for power while proportionally scaling its exported
        # component, creating two simultaneous motor-pressure truths.
        next_standpipe_pressure_kpa = hydraulic_budget.total_kpa
    else:
        # Once the path is opened there is no through-flow budget.  Retain
        # only the explicitly reduced-order surface gauge/manifold venting
        # transient; it is reported as storage correction, not disguised as
        # flowing pipe/motor/annular losses.
        next_standpipe_pressure_kpa = advance_pressure_toward_target(
            current_state.standpipe_pressure_kpa,
            0.0,
            response_tau_s=control_intent.open_path_vent_tau_s,
            dt_ms=dt_ms,
        )
    baseline = _advance_comparable_difp_baseline(
        baseline=baseline,
        flow_rate_m3_per_min=next_flow_rate_m3_per_min,
        active_length_m=drilling.hole_depth_m,
        fluid_config=fluid,
        hydraulic_config=config,
        circulation_path_connected=control_intent.circulation_path_connected,
        response_tau_s=(
            control_intent.hydraulic_settle_tau_s
            if control_intent.circulation_path_connected
            else control_intent.open_path_vent_tau_s
        ),
        dt_ms=dt_ms,
    )
    baseline_hydraulics_settled = _difp_baseline_hydraulics_settled(
        actual_pump_spm=next_actual_pump_spm,
        flow_rate_m3_per_min=next_flow_rate_m3_per_min,
        standpipe_pressure_rate_kpa_per_s=(
            (next_standpipe_pressure_kpa - current_state.standpipe_pressure_kpa)
            / dt_s
        ),
        intent=control_intent,
        config=config,
        pump_target_spm=nominal_pump_speed_target_spm,
    )
    target_changed = not math.isclose(
        current_state.pump_speed_target_spm,
        next_pump_speed_target_spm,
        abs_tol=1.0e-12,
    )
    stable_elapsed_ms = (
        current_state.hydraulic_stable_elapsed_ms + dt_ms
        if baseline_hydraulics_settled and not target_changed
        else 0
    )

    if control_intent.string_support_mode == "slips":
        if drilling_active:
            raise ValueError("Drilling cannot be authorized while slips support the string")
        if hoisting.on_bottom:
            raise ValueError("Slips support requires the bit to be off bottom")
        # The lower string remains represented for buoyancy and geometry, but
        # its load path is slips rather than hook/top drive. The load-cell
        # response consequently retains only any configured rig-side assembly.
        hoisting = replace(
            hoisting,
            hookload_n=0.0,
            weight_on_bit_n=0.0,
            axial_compression_m=0.0,
        )

    # The axial string limit belongs to the load path that will actually be
    # committed. A provisional vertical result must not reject a valid
    # high-angle state whose selected soft-string T&D result is lower.
    if hoisting.hookload_n > axial.max_hookload_n:
        raise ValueError(
            "Resolved string hookload exceeds "
            "AxialMechanicsConfig.max_hookload_n"
        )

    next_state = PhysicalState(
        timestamp=current_state.timestamp + timedelta(milliseconds=dt_ms),
        bit_depth_m=hoisting.bit_depth_m,
        hole_depth_m=drilling.hole_depth_m,
        string_feed_position_m=hoisting.string_feed_position_m,
        string_feed_velocity_m_per_s=hoisting.string_feed_velocity_m_per_s,
        string_feed_acceleration_m_per_s2=(
            (hoisting.string_feed_velocity_m_per_s - current_state.string_feed_velocity_m_per_s)
            / dt_s
        ),
        string_feed_disturbance_m_per_s2=string_feed_disturbance,
        string_support_mode=control_intent.string_support_mode,
        bit_bottom_clearance_m=hoisting.bit_bottom_clearance_m,
        on_bottom=hoisting.on_bottom,
        suspended_buoyed_weight_n=hoisting.suspended_buoyed_weight_n,
        available_bha_buoyed_weight_n=hoisting.available_bha_buoyed_weight_n,
        axial_stiffness_n_per_m=hoisting.axial_stiffness_n_per_m,
        axial_compression_m=hoisting.axial_compression_m,
        hookload_n=hoisting.hookload_n,
        surface_hookload_n=surface_hookload_n(hoisting.hookload_n, axial),
        weight_on_bit_n=hoisting.weight_on_bit_n,
        hoist_limit_active=hoisting.hoist_limit_active,
        actual_pump_spm=next_actual_pump_spm,
        pump_operating_deviation_spm=pump_operating_deviation_spm,
        pump_operating_variation_active=pump_operating_variation_active,
        pump_speed_target_spm=next_pump_speed_target_spm,
        pump_spm_rate_per_s=pump_update.spm_rate_per_s,
        pump_disturbance_spm_per_s2=pump_disturbance,
        flow_rate_m3_per_min=next_flow_rate_m3_per_min,
        standpipe_pressure_kpa=next_standpipe_pressure_kpa,
        standpipe_pressure_rate_kpa_per_s=(
            (next_standpipe_pressure_kpa - current_state.standpipe_pressure_kpa)
            / dt_s
        ),
        additional_loaded_pressure_loss_kpa=loaded_loss_kpa,
        delta_p_surface_kpa=hydraulic_budget.surface_kpa,
        delta_p_string_kpa=hydraulic_budget.string_kpa,
        delta_p_bha_kpa=hydraulic_budget.bha_kpa,
        delta_p_motor_kpa=hydraulic_budget.motor_kpa,
        delta_p_bit_kpa=hydraulic_budget.bit_kpa,
        delta_p_annulus_kpa=hydraulic_budget.annulus_kpa,
        delta_p_additional_kpa=hydraulic_budget.additional_kpa,
        hydraulic_stable_elapsed_ms=stable_elapsed_ms,
        differential_pressure_baseline=baseline,
        actual_surface_rpm=rotary_update.actual_surface_rpm,
        rotary_operating_deviation_rpm=rotary_operating_deviation_rpm,
        rotary_operating_variation_active=rotary_operating_variation_active,
        surface_rpm_target_rpm=next_surface_rpm_target,
        surface_rpm_rate_per_s=rotary_update.surface_rpm_rate_per_s,
        rotary_disturbance_rpm_per_s2=rotary_disturbance,
        surface_torque_nm=rotary_update.surface_torque_nm,
        rotary_inertial_torque_nm=rotary_inertial_torque_nm,
        rotary_staged_load_adjustment_torque_nm=(
            rotary_staged_load_adjustment_torque_nm
        ),
        available_drive_torque_nm=rotary_update.available_drive_torque_nm,
        rotary_power_w=rotary_update.rotary_power_w,
        rotary_applied_reaction_torque_nm=reaction_torque_nm,
        external_reaction_torque_nm=next_external_reaction_torque_nm,
        rotary_limit_active=rotary_update.rotary_limit_active,
        bit_rpm=drilling.bit_rpm,
        bit_torque_nm=drilling.bit_torque_nm,
        bit_torque_demand_nm=drilling.bit_torque_demand_nm,
        surface_reflected_bit_torque_nm=surface_reflected_bit_torque_nm,
        rop_m_per_hr=drilling.rop_m_per_hr,
        mechanical_specific_energy_pa=drilling.mechanical_specific_energy_pa,
        active_formation_name=drilling.active_formation_name,
        drilling_torque_limited=drilling.torque_limited,
        drilling_model_validity_warning=drilling.model_validity_warning,
        drilling_limit_active=(
            drilling.torque_limited or drilling.model_validity_warning
        ),
        motor_rpm=pdm_update.motor_rpm,
        motor_torque_nm=pdm_update.motor_torque_nm,
        motor_differential_pressure_kpa=pdm_update.motor_differential_pressure_kpa,
        motor_power_w=pdm_update.motor_power_w,
        motor_hydraulic_power_w=pdm_update.hydraulic_power_w,
        motor_internal_loss_w=pdm_update.motor_internal_loss_w,
        motor_stalled=pdm_update.motor_stalled,
        motor_limit_active=pdm_update.motor_limit_active,
        bit_mechanical_power_w=drivetrain_budget.bit_power_w,
        drivetrain_surface_path_power_w=drivetrain_budget.surface_path_power_w,
        drivetrain_motor_path_power_w=drivetrain_budget.motor_path_power_w,
        actual_inclination_rad=actual_trajectory_station.inclination_rad,
        actual_azimuth_rad=actual_trajectory_station.azimuth_rad,
        actual_tvd_m=actual_trajectory_station.tvd_m,
        actual_northing_m=actual_trajectory_station.northing_m,
        actual_easting_m=actual_trajectory_station.easting_m,
        actual_dogleg_angle_rad=actual_trajectory_station.dogleg_angle_rad,
        actual_dogleg_severity_rad_per_m=(
            actual_trajectory_station.dogleg_severity_rad_per_m
        ),
        toolface_rad=control_intent.toolface_rad,
        toolface_reference=control_intent.toolface_reference,
        torque_drag_normal_force_n=(
            0.0 if torque_drag_result is None else torque_drag_result.total_normal_force_n
        ),
        torque_drag_axial_friction_n=(
            0.0 if torque_drag_result is None else torque_drag_result.axial_friction_force_n
        ),
        torque_drag_rotational_friction_torque_nm=(
            0.0
            if torque_drag_result is None
            else torque_drag_result.rotational_friction_torque_nm
        ),
        torque_drag_rotational_reaction_torque_nm=(
            0.0
            if torque_drag_result is None
            else torque_drag_result.rotational_reaction_torque_nm
        ),
        torque_drag_applied=torque_drag_result is not None,
        torque_drag_model_valid=(
            True if torque_drag_result is None else torque_drag_result.valid
        ),
        torque_drag_limit_reason=(
            None if torque_drag_result is None else torque_drag_result.limit_reason
        ),
    )
    next_state = _capture_baseline_if_ready(
        next_state,
        control_intent,
        config,
    )
    # Validate the constructed boundary before it can escape the plant.  The
    # former staging model detected an over-envelope surface torque only when
    # the invalid snapshot returned as the following step's input.
    validate_plant_step_inputs(
        next_state,
        control_intent,
        context,
        dt_ms,
        axial,
        rotary,
        pdm_config,
    )
    return next_state


def _resolved_drilling_feed_position(
    *,
    hole_depth_m: float,
    kinematic_feed_position_m: float,
    control_intent: ControlIntent,
    assembly: DrillStringAssembly,
    fluid_config: FluidConfig,
    axial_config: AxialMechanicsConfig,
) -> float:
    """Follow drilled hole while retaining the active physical set-down command.

    The command is bounded at the current BHA neutral point and by the feed
    position already reached by the finite-speed/acceleration integrator.  It
    therefore cannot create penetration or elastic displacement outside the
    current machinery interval.
    """

    unloaded = equilibrate_hoisting_at_position(
        hole_depth_m=hole_depth_m,
        string_feed_position_m=hole_depth_m,
        string_feed_velocity_m_per_s=0.0,
        assembly=assembly,
        fluid_config=fluid_config,
        axial_config=axial_config,
        requested_limit=False,
        enforce_payload_limit=False,
    )
    neutral_set_down_m = (
        0.0
        if unloaded.axial_stiffness_n_per_m <= 0.0
        else unloaded.available_bha_buoyed_weight_n
        / unloaded.axial_stiffness_n_per_m
    )
    commanded_set_down_m = (
        control_intent.set_down_distance_command_m
        if control_intent.set_down_enabled
        else 0.0
    )
    desired_feed_position_m = hole_depth_m + min(
        commanded_set_down_m,
        neutral_set_down_m,
    )
    return min(desired_feed_position_m, kinematic_feed_position_m)


def _drilling_end_velocity(
    *,
    current_state: PhysicalState,
    control_intent: ControlIntent,
    axial_config: AxialMechanicsConfig,
    feed_distance_m: float,
    hole_depth_m: float,
    active_target_m: float | None,
    kinematic_end_velocity_m_per_s: float,
    dt_ms: int,
) -> float:
    """Resolve a feed velocity that can stop at the physical interval end.

    Bit-rock response may consume less than the machinery's proposed feed in
    an interval, and a final drilling step may be clipped at TD.  Neither case
    may copy a penetration-distance quotient into the next actuator state if
    that velocity would require travel beyond the hard physical target.
    """

    observed_feed_velocity_m_per_s = feed_distance_m * 1_000.0 / dt_ms
    velocity_m_per_s = min(
        max(kinematic_end_velocity_m_per_s, 0.0),
        observed_feed_velocity_m_per_s,
    )
    if active_target_m is not None:
        braking_m_per_s2 = (
            control_intent.maximum_string_feed_braking_m_per_s2
            if control_intent.maximum_string_feed_braking_m_per_s2 is not None
            else axial_config.max_hoist_acceleration_m_per_s2
        )
        remaining_m = max(active_target_m - hole_depth_m, 0.0)
        velocity_m_per_s = min(
            velocity_m_per_s,
            math.sqrt(2.0 * braking_m_per_s2 * remaining_m),
        )
        permitted_delta_m_per_s = braking_m_per_s2 * dt_ms / 1_000.0
        # The rock/feed coupling can make the continuous stopping-speed cap a
        # few tenths of a millimetre per second lower than the exact bounded
        # actuator integration.  Preserve the configured deceleration limit;
        # instantaneous end velocity need not equal the interval-average feed
        # displacement.  At the exact interval endpoint the prior speed is
        # already within one braking increment, so this still resolves to
        # zero before the drill action can complete.
        velocity_m_per_s = max(
            velocity_m_per_s,
            max(
                current_state.string_feed_velocity_m_per_s
                - permitted_delta_m_per_s,
                0.0,
            ),
        )
    return velocity_m_per_s


def _resolve_pdm_bit_operating_point(
    *,
    initial_drilling: DrillingUpdate,
    bit: BitConfig,
    formation_profile: FormationProfile,
    current_hole_depth_m: float,
    joint_target_depth_m: float | None,
    weight_on_bit_n: float,
    flow_rate_m3_per_min: float,
    drilling_mode: DrillingMode,
    rotary_actual_rpm: float,
    rotary_available_torque_nm: float,
    surface_coupling: SurfaceRotaryBitCouplingConfig,
    pdm_config: PDMConfig,
    dt_ms: int,
    penetration_enabled: bool,
    mechanical_load_active: bool,
) -> tuple[PDMUpdate, BitRotationInput, DrillingUpdate]:
    """Close the bounded PDM/bit point at one already-selected bit WOB.

    The generic bit torque demand is a function of WOB, flow, and formation,
    not RPM.  Two deterministic corrections therefore close the normal
    motor-to-bit limit: the first transports the supplied bit state through
    the PDM and the second transports the resulting bit torque back through
    it. ``penetration_enabled`` authorizes rock removal only: establish-WOB
    and stop-feed can retain a real physical bit load that must still appear
    in motor torque and differential pressure. A stalled motor remains an
    explicit static-load state instead of being spuriously re-started from
    its zero-RPM cutting result.
    """

    drilling = initial_drilling
    for _ in range(2):
        pdm_update = advance_pdm(
            flow_rate_m3_per_min=flow_rate_m3_per_min,
            torque_requirement_nm=(
                drilling.bit_torque_nm / pdm_config.motor_to_bit_torque_efficiency
            ),
            config=pdm_config,
            enabled=True,
        )
        rotation = _resolve_bit_rotation(
            drilling_mode=drilling_mode,
            rotary_actual_rpm=rotary_actual_rpm,
            rotary_available_torque_nm=rotary_available_torque_nm,
            surface_coupling=surface_coupling,
            pdm_update=pdm_update,
            pdm_config=pdm_config,
        )
        drilling = advance_drilling(
            bit=bit,
            formation_profile=formation_profile,
            current_hole_depth_m=current_hole_depth_m,
            joint_target_depth_m=(
                joint_target_depth_m if penetration_enabled else None
            ),
            weight_on_bit_n=weight_on_bit_n,
            flow_rate_m3_per_min=flow_rate_m3_per_min,
            rotation=rotation,
            drilling_active=penetration_enabled,
            on_bottom=True,
            dt_ms=dt_ms,
            mechanical_load_active=mechanical_load_active,
        )
        if pdm_update.motor_stalled:
            break
    return pdm_update, rotation, drilling


def _zero_pdm_update() -> PDMUpdate:
    """Return the inactive PDM state without creating a hidden motor model."""

    return PDMUpdate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False)


def _torque_drag_mode(
    drilling_mode: DrillingMode,
    surface_rpm: float,
) -> TorqueDragMode:
    """Map drivetrain state to the soft-string model's physical motion state."""

    if abs(surface_rpm) > 1.0e-9:
        return TorqueDragMode.ROTATING
    if drilling_mode == DrillingMode.SLIDE:
        return TorqueDragMode.SLIDING
    if drilling_mode in {DrillingMode.ROTARY, DrillingMode.MOTOR_ROTATE}:
        return TorqueDragMode.ROTATING
    raise ValueError(f"Torque-and-drag mode is unsupported for {drilling_mode}")


def _off_bottom_torque_drag_mode(
    string_feed_velocity_m_per_s: float,
    surface_rpm: float,
) -> TorqueDragMode:
    """Select the reduced-order axial T&D state from physical motion.

    Axial translation owns the Coulomb-friction direction when it is present,
    including combined translation and rotation.  Rotation still contributes
    rotational contact torque through ``surface_rpm``.  A stationary or
    rotation-only off-bottom string uses the neutral axial ``ROTATING`` mode,
    which intentionally applies no pickup/slack-off friction.
    """

    if string_feed_velocity_m_per_s < -1.0e-9:
        return TorqueDragMode.PICKUP
    if string_feed_velocity_m_per_s > 1.0e-9:
        return TorqueDragMode.SLACKOFF
    return TorqueDragMode.ROTATING


def _require_valid_torque_drag_result(result: TorqueDragResult) -> None:
    """Stop before an unsupported load-transfer result can enter plant truth.

    A model may construct a finite ``TorqueDragResult(valid=False)`` to expose
    its own applicability limit to a direct caller.  The coupled simulator
    cannot advance/export a normal-looking physical state from that result:
    it has no defensible replacement load model.  The model's explicit reason
    therefore becomes the run failure rather than a transient flag that could
    disappear from the final ground-truth snapshot.
    """

    if not result.valid:
        raise RuntimeError(
            "Torque-and-drag model reported an unsupported condition: "
            f"{result.limit_reason}"
        )


def _trajectory_station_from_physical_state(state: PhysicalState) -> TrajectoryStation:
    """Expose the single actual-trajectory truth carried by plant state."""

    return TrajectoryStation(
        md_m=state.hole_depth_m,
        inclination_rad=state.actual_inclination_rad,
        azimuth_rad=state.actual_azimuth_rad,
        tvd_m=state.actual_tvd_m,
        northing_m=state.actual_northing_m,
        easting_m=state.actual_easting_m,
        dogleg_angle_rad=state.actual_dogleg_angle_rad,
        dogleg_severity_rad_per_m=state.actual_dogleg_severity_rad_per_m,
        source_id="DERIVED",
    )


def _advance_unsteered_trajectory(
    calculator: TrajectoryCalculator,
    current: TrajectoryStation,
    drilled_distance_m: float,
) -> TrajectoryStation:
    """Advance a held-orientation path through the selected geometry model."""

    next_md_m = current.md_m + drilled_distance_m
    if isinstance(calculator, MinimumCurvatureTrajectory):
        return calculator.advance(
            current,
            next_md_m=next_md_m,
            inclination_rad=current.inclination_rad,
            azimuth_rad=current.azimuth_rad,
            source_id="DERIVED",
        )
    segment = calculator.calculate(
        (
            DirectionalStation(
                current.md_m,
                current.inclination_rad,
                current.azimuth_rad,
                current.tvd_m,
                current.northing_m,
                current.easting_m,
                source_id=current.source_id,
            ),
            DirectionalStation(
                next_md_m,
                current.inclination_rad,
                current.azimuth_rad,
                source_id="DERIVED",
            ),
        ),
        name="actual-trajectory-unsteered-step",
        source_id="DERIVED",
    )
    return segment.stations[-1]


def _resolve_bit_rotation(
    *,
    drilling_mode: DrillingMode,
    rotary_actual_rpm: float,
    rotary_available_torque_nm: float,
    surface_coupling: SurfaceRotaryBitCouplingConfig,
    pdm_update: PDMUpdate,
    pdm_config: PDMConfig | None,
) -> BitRotationInput:
    """Compatibility wrapper around the reusable drivetrain boundary."""

    return resolve_bit_rotation(
        drilling_mode=drilling_mode,
        rotary_actual_rpm=rotary_actual_rpm,
        rotary_available_torque_nm=rotary_available_torque_nm,
        surface_coupling=surface_coupling,
        pdm_update=pdm_update,
        pdm_config=pdm_config,
    )


def _surface_reflected_bit_torque(
    *,
    drilling_mode: DrillingMode,
    rotary_actual_rpm: float,
    mechanical_bit_load_active: bool,
    bit_rotation_override: BitRotationInput | None,
    bit_torque_nm: float,
    surface_coupling: SurfaceRotaryBitCouplingConfig,
) -> float:
    """Return the idealized surface generalized torque for the selected path.

    In ``MOTOR_ROTATE`` the PDM relative rotation and surface/stator rotation
    are serial generalized motions, not two parallel torque sources. The full
    transmitted bit torque therefore reacts at the surface and also across the
    PDM; their separate angular velocities partition bit mechanical power
    exactly. A physically stopped ``SLIDE`` has no surface rotational work;
    during rotate-to-slide braking, residual actual stator rotation continues
    to reflect the common bit torque until the surface drive reaches zero.
    """

    if not mechanical_bit_load_active or bit_rotation_override is not None:
        return 0.0
    if drilling_mode == DrillingMode.SLIDE and rotary_actual_rpm == 0.0:
        return 0.0
    return (
        bit_torque_nm
        / surface_coupling.surface_to_bit_torque_efficiency
    )


def _capture_baseline_if_ready(
    state: PhysicalState,
    control_intent: ControlIntent,
    config: HydraulicConfig,
) -> PhysicalState:
    """Capture one comparable off-bottom baseline from the post-step state."""

    if (
        state.differential_pressure_baseline.valid
        or control_intent.baseline_interval_id is None
        or not _is_off_bottom(state, config)
        or state.additional_loaded_pressure_loss_kpa != 0.0
        or state.motor_differential_pressure_kpa != 0.0
        or state.hydraulic_stable_elapsed_ms
        < config.effective_difp_baseline_settle_duration_ms
        or not _difp_baseline_hydraulics_settled(
            actual_pump_spm=state.actual_pump_spm,
            flow_rate_m3_per_min=state.flow_rate_m3_per_min,
            standpipe_pressure_rate_kpa_per_s=state.standpipe_pressure_rate_kpa_per_s,
            intent=control_intent,
            config=config,
            pump_target_spm=state.pump_speed_target_spm,
        )
    ):
        return state

    return replace(
        state,
        differential_pressure_baseline=DifferentialPressureBaseline(
            valid=True,
            standpipe_pressure_kpa=state.standpipe_pressure_kpa,
            comparable_standpipe_pressure_kpa=state.standpipe_pressure_kpa,
            pump_spm=state.actual_pump_spm,
            nominal_pump_target_spm=control_intent.pump_speed_command_spm,
            flow_rate_m3_per_min=state.flow_rate_m3_per_min,
            bit_depth_m=state.bit_depth_m,
            captured_at=state.timestamp,
            drilling_interval_joint_number=(
                control_intent.baseline_interval_id
            ),
        ),
    )


def _invalidate_difp_baseline_for_hydraulic_lifecycle(
    state: PhysicalState,
    control_intent: ControlIntent,
    nominal_pump_speed_target_spm: float,
    config: HydraulicConfig,
) -> DifferentialPressureBaseline:
    """Invalidate a captured zero only for a hydraulic lifecycle change.

    The public observation remains ``SPP - captured_zero`` while the
    circulation configuration and nominal operating point persist.  Activity
    labels, WOB changes, drilling authorization, and off-bottom work are not
    lifecycle facts for this purpose.  A mechanical opening or a material pump
    operating-point change is, because the original operator zero is no
    longer a reference for the same circulation configuration.
    """

    baseline = state.differential_pressure_baseline
    if not baseline.valid:
        return baseline
    if not control_intent.circulation_path_connected:
        return replace(
            baseline,
            valid=False,
            invalidated_at=state.timestamp,
            invalidation_reason="circulation_path_open",
        )
    baseline_nominal_target_spm = baseline.nominal_pump_target_spm
    nominal_target_changed = (
        baseline_nominal_target_spm is not None
        and abs(
            nominal_pump_speed_target_spm - baseline_nominal_target_spm
        )
        > config.baseline_operating_point_spm_tolerance
    )
    legacy_actual_target_changed = (
        baseline_nominal_target_spm is None
        and (
            baseline.pump_spm is None
            or abs(state.actual_pump_spm - baseline.pump_spm)
            > config.baseline_operating_point_spm_tolerance
        )
    )
    if nominal_target_changed or legacy_actual_target_changed:
        return replace(
            baseline,
            valid=False,
            invalidated_at=state.timestamp,
            invalidation_reason="pump_speed_operating_point_changed",
        )
    return baseline


def _advance_comparable_difp_baseline(
    *,
    baseline: DifferentialPressureBaseline,
    flow_rate_m3_per_min: float,
    active_length_m: float,
    fluid_config: FluidConfig,
    hydraulic_config: HydraulicConfig,
    circulation_path_connected: bool,
    response_tau_s: float,
    dt_ms: int,
) -> DifferentialPressureBaseline:
    """Evolve a valid baseline as unloaded SPP at the current actual flow.

    The recorded capture pressure is intentionally immutable provenance.  The
    comparison pressure follows the same low-order surface storage model as
    SPP, but its hydraulic target excludes PDM and other explicitly loaded
    losses. This is a privileged model-based same-flow diagnostic, not a
    public telemetry correction or an empirical pressure multiplier.
    """

    if not baseline.valid or not circulation_path_connected:
        return baseline
    previous_kpa = (
        baseline.standpipe_pressure_kpa
        if baseline.comparable_standpipe_pressure_kpa is None
        else baseline.comparable_standpipe_pressure_kpa
    )
    unloaded_budget = pressure_budget_kpa(
        flow_rate_m3_per_min=flow_rate_m3_per_min,
        active_length_m=active_length_m,
        fluid_config=fluid_config,
        hydraulic_config=hydraulic_config,
    )
    return replace(
        baseline,
        comparable_standpipe_pressure_kpa=advance_pressure_toward_target(
            previous_kpa,
            unloaded_budget.total_kpa,
            response_tau_s=response_tau_s,
            dt_ms=dt_ms,
        ),
    )


def _advance_operating_deviation(
    *,
    previous: float,
    enabled: bool,
    sigma: float,
    correlation_time_s: float,
    maximum_deviation: float,
    seed: int,
    subsystem: str,
    operating_point_id: str,
    step_index: int,
    dt_s: float,
) -> float:
    """Advance a bounded steady-demand OU process, or reset it when inactive.

    Startup/braking variability belongs to the maneuver actuator forcing.  A
    comparable DIFP baseline is intentionally captured with this demand term
    disabled; after that physical zero exists, the operating target may drift
    slightly without turning derived flow, pressure, torque, or ROP into
    independently noised telemetry channels.
    """

    if not enabled or sigma == 0.0 or maximum_deviation == 0.0:
        return 0.0
    value = advance_ou_disturbance(
        previous=previous,
        sigma=sigma,
        correlation_time_s=correlation_time_s,
        dt_s=dt_s,
        seed=seed,
        subsystem=subsystem,
        maneuver_id=operating_point_id,
        step_index=step_index,
    )
    return min(max(value, -maximum_deviation), maximum_deviation)


def _operating_point_continues(
    *,
    previous_effective_target: float,
    nominal_target: float,
    maximum_deviation: float,
) -> bool:
    """Return whether an operating-target process may survive a phase change.

    The effective target from the prior state is allowed to differ from the
    nominal command by its configured operating band.  A new nominal command
    outside that band is a new machinery maneuver, so the prior OU state must
    not leak into it.  This keeps a running pump/top drive continuous through
    ``drill_ahead -> work_pipe`` while still resetting on a real stop or
    operating-point change.
    """

    return math.isclose(
        previous_effective_target,
        nominal_target,
        abs_tol=max(maximum_deviation, 1.0e-12) + 1.0e-12,
    )


def _difp_baseline_hydraulics_settled(
    *,
    actual_pump_spm: float,
    flow_rate_m3_per_min: float,
    standpipe_pressure_rate_kpa_per_s: float,
    intent: ControlIntent,
    config: HydraulicConfig,
    pump_target_spm: float,
) -> bool:
    """Return whether unloaded circulation is comparable enough for DIFP zero.

    A pressure model with no storage state (zero response time constant) is
    algebraic at the completed boundary, so a numerical finite difference
    across that discontinuity is not treated as an unresolved physical ramp.
    """

    expected_flow = flow_rate_m3_per_min_for_target(pump_target_spm, config)
    pressure_settled = (
        intent.hydraulic_settle_tau_s <= 0.0
        or abs(standpipe_pressure_rate_kpa_per_s)
        <= config.difp_baseline_spp_rate_tolerance_kpa_per_s
    )
    return (
        intent.circulation_path_connected
        and pump_target_spm > config.difp_baseline_spm_tolerance
        and abs(actual_pump_spm - pump_target_spm)
        <= config.difp_baseline_spm_tolerance
        and abs(flow_rate_m3_per_min - expected_flow)
        <= config.difp_baseline_flow_tolerance_m3_per_min
        and pressure_settled
    )


def flow_rate_m3_per_min_for_target(
    pump_target_spm: float,
    config: HydraulicConfig,
) -> float:
    """Local name that makes the baseline's expected flow relationship clear."""

    return flow_rate_m3_per_min(pump_target_spm, config)


def _is_off_bottom(state: PhysicalState, config: HydraulicConfig) -> bool:
    """Consume the Phase 5 axial solver's single contact source of truth."""

    return (
        not state.on_bottom
        and state.bit_bottom_clearance_m >= config.off_bottom_clearance_m
    )


def validate_plant_step_inputs(
    current_state: PhysicalState,
    control_intent: ControlIntent,
    context: RunContext,
    dt_ms: int,
    axial_config: AxialMechanicsConfig,
    rotary_config: RotaryDriveConfig,
    pdm_config: PDMConfig | None,
) -> None:
    """Validate a supplied physical snapshot before coupled use or export.

    The coordinator invokes this once for a caller-provided initial state;
    ``advance_plant`` invokes it at each normal physical boundary.  Keeping
    the validation here prevents independently constructed ``PhysicalState``
    values from bypassing the plant's single ownership of physical truth.
    """
    if isinstance(dt_ms, bool) or not isinstance(dt_ms, int) or dt_ms <= 0:
        raise ValueError("dt_ms must be a positive integer")
    for name, value in (
        ("bit_depth_m", current_state.bit_depth_m),
        ("hole_depth_m", current_state.hole_depth_m),
        ("string_feed_position_m", current_state.string_feed_position_m),
        ("bit_bottom_clearance_m", current_state.bit_bottom_clearance_m),
        ("suspended_buoyed_weight_n", current_state.suspended_buoyed_weight_n),
        ("available_bha_buoyed_weight_n", current_state.available_bha_buoyed_weight_n),
        ("axial_stiffness_n_per_m", current_state.axial_stiffness_n_per_m),
        ("axial_compression_m", current_state.axial_compression_m),
        ("hookload_n", current_state.hookload_n),
        ("surface_hookload_n", current_state.surface_hookload_n),
        ("weight_on_bit_n", current_state.weight_on_bit_n),
        ("actual_pump_spm", current_state.actual_pump_spm),
        ("pump_speed_target_spm", current_state.pump_speed_target_spm),
        ("flow_rate_m3_per_min", current_state.flow_rate_m3_per_min),
        ("standpipe_pressure_kpa", current_state.standpipe_pressure_kpa),
        ("surface_rpm_target_rpm", current_state.surface_rpm_target_rpm),
        (
            "additional_loaded_pressure_loss_kpa",
            current_state.additional_loaded_pressure_loss_kpa,
        ),
        ("delta_p_surface_kpa", current_state.delta_p_surface_kpa),
        ("delta_p_string_kpa", current_state.delta_p_string_kpa),
        ("delta_p_bha_kpa", current_state.delta_p_bha_kpa),
        ("delta_p_motor_kpa", current_state.delta_p_motor_kpa),
        ("delta_p_bit_kpa", current_state.delta_p_bit_kpa),
        ("delta_p_annulus_kpa", current_state.delta_p_annulus_kpa),
        ("delta_p_additional_kpa", current_state.delta_p_additional_kpa),
        ("bit_rpm", current_state.bit_rpm),
        ("bit_torque_nm", current_state.bit_torque_nm),
        ("bit_torque_demand_nm", current_state.bit_torque_demand_nm),
        (
            "surface_reflected_bit_torque_nm",
            current_state.surface_reflected_bit_torque_nm,
        ),
        ("rop_m_per_hr", current_state.rop_m_per_hr),
        ("motor_hydraulic_power_w", current_state.motor_hydraulic_power_w),
        ("motor_internal_loss_w", current_state.motor_internal_loss_w),
        ("bit_mechanical_power_w", current_state.bit_mechanical_power_w),
        (
            "drivetrain_surface_path_power_w",
            current_state.drivetrain_surface_path_power_w,
        ),
        (
            "drivetrain_motor_path_power_w",
            current_state.drivetrain_motor_path_power_w,
        ),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"Physical state {name} must be finite and non-negative")
    component_pressure_kpa = (
        current_state.delta_p_surface_kpa
        + current_state.delta_p_string_kpa
        + current_state.delta_p_bha_kpa
        + current_state.delta_p_motor_kpa
        + current_state.delta_p_bit_kpa
        + current_state.delta_p_annulus_kpa
        + current_state.delta_p_additional_kpa
    )
    if component_pressure_kpa > 0.0 and not math.isclose(
        current_state.standpipe_pressure_kpa,
        component_pressure_kpa,
        rel_tol=1.0e-10,
        abs_tol=1.0e-8,
    ):
        raise ValueError("Physical state standpipe pressure contradicts pressure budget")
    expected_surface_hookload_n = surface_hookload_n(
        current_state.hookload_n,
        axial_config,
    )
    if not math.isclose(
        current_state.surface_hookload_n,
        expected_surface_hookload_n,
        rel_tol=1.0e-10,
        abs_tol=1.0e-7,
    ):
        raise ValueError(
            "Physical state gross hookload contradicts string plus rig-side load path"
        )
    if not math.isclose(
        current_state.motor_hydraulic_power_w,
        current_state.motor_power_w + current_state.motor_internal_loss_w,
        rel_tol=1.0e-10,
        abs_tol=1.0e-7,
    ):
        raise ValueError("Physical state motor power contradicts hydraulic loss")
    if (
        current_state.drivetrain_surface_path_power_w
        + current_state.drivetrain_motor_path_power_w
        > 0.0
        and not math.isclose(
            current_state.bit_mechanical_power_w,
            current_state.drivetrain_surface_path_power_w
            + current_state.drivetrain_motor_path_power_w,
            rel_tol=1.0e-10,
            abs_tol=1.0e-7,
        )
    ):
        raise ValueError("Physical state bit power contradicts drivetrain partition")
    if current_state.drivetrain_surface_path_power_w > 0.0:
        surface_omega_rad_per_s = (
            current_state.actual_surface_rpm * 2.0 * math.pi / 60.0
        )
        committed_surface_path_power_w = (
            current_state.surface_torque_nm
            - current_state.rotary_inertial_torque_nm
            - current_state.torque_drag_rotational_friction_torque_nm
        ) * surface_omega_rad_per_s
        if not math.isclose(
            current_state.drivetrain_surface_path_power_w,
            committed_surface_path_power_w,
            rel_tol=1.0e-10,
            abs_tol=1.0e-7,
        ):
            raise ValueError(
                "Physical state surface drivetrain power lacks a current "
                "surface reaction source"
            )
    if not is_finite_real(current_state.string_feed_velocity_m_per_s):
        raise ValueError("Physical state string_feed_velocity_m_per_s must be finite")
    for name, value in (
        ("pump_operating_deviation_spm", current_state.pump_operating_deviation_spm),
        ("standpipe_pressure_rate_kpa_per_s", current_state.standpipe_pressure_rate_kpa_per_s),
        ("rotary_operating_deviation_rpm", current_state.rotary_operating_deviation_rpm),
        ("rotary_inertial_torque_nm", current_state.rotary_inertial_torque_nm),
        (
            "rotary_staged_load_adjustment_torque_nm",
            current_state.rotary_staged_load_adjustment_torque_nm,
        ),
        (
            "torque_drag_rotational_reaction_torque_nm",
            current_state.torque_drag_rotational_reaction_torque_nm,
        ),
    ):
        if not is_finite_real(value):
            raise ValueError(f"Physical state {name} must be finite")
    if (
        not is_finite_real(current_state.rotary_applied_reaction_torque_nm)
        or current_state.rotary_applied_reaction_torque_nm < 0.0
    ):
        raise ValueError("Physical state rotary_applied_reaction_torque_nm must be finite and non-negative")
    for name, value in (
        ("pump_operating_variation_active", current_state.pump_operating_variation_active),
        ("rotary_operating_variation_active", current_state.rotary_operating_variation_active),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"Physical state {name} must be a bool")
    for name, value in (
        ("actual_inclination_rad", current_state.actual_inclination_rad),
        ("actual_azimuth_rad", current_state.actual_azimuth_rad),
        ("actual_tvd_m", current_state.actual_tvd_m),
        ("actual_northing_m", current_state.actual_northing_m),
        ("actual_easting_m", current_state.actual_easting_m),
        ("actual_dogleg_angle_rad", current_state.actual_dogleg_angle_rad),
        ("actual_dogleg_severity_rad_per_m", current_state.actual_dogleg_severity_rad_per_m),
        ("toolface_rad", current_state.toolface_rad),
        ("control_intent.toolface_rad", control_intent.toolface_rad),
    ):
        if not is_finite_real(value):
            raise ValueError(f"{name} must be finite")
    if not 0.0 <= current_state.actual_inclination_rad <= math.pi:
        raise ValueError("Physical state actual_inclination_rad must be in [0, pi]")
    if current_state.actual_dogleg_angle_rad < 0.0 or current_state.actual_dogleg_severity_rad_per_m < 0.0:
        raise ValueError("Physical state directional dogleg values must be non-negative")
    if current_state.toolface_reference not in {"gravity", "magnetic"}:
        raise ValueError("Physical state toolface_reference must be gravity or magnetic")
    if control_intent.toolface_reference not in {"gravity", "magnetic"}:
        raise ValueError("Control intent toolface_reference must be gravity or magnetic")
    for name, value in (
        ("drilling_torque_limited", current_state.drilling_torque_limited),
        (
            "drilling_model_validity_warning",
            current_state.drilling_model_validity_warning,
        ),
        ("drilling_limit_active", current_state.drilling_limit_active),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"Physical state {name} must be a bool")
    if (
        current_state.mechanical_specific_energy_pa is not None
        and (
            not is_finite_real(current_state.mechanical_specific_energy_pa)
            or current_state.mechanical_specific_energy_pa <= 0.0
        )
    ):
        raise ValueError("Physical state mechanical_specific_energy_pa must be positive")
    validate_axial_state(current_state, axial_config)
    validate_rotary_state(current_state, rotary_config)
    validate_pdm_state(current_state, pdm_config)
    if current_state.timestamp != context.simulation_start_time and (
        current_state.timestamp < context.simulation_start_time
    ):
        raise ValueError("Physical state timestamp precedes the simulation start")
