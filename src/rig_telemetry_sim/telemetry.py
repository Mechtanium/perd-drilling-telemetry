"""Pure ideal-value projection seam; no observed telemetry or I/O."""

from __future__ import annotations

from .models import IdealSurfaceValues, PhysicalState


def project_ideal_surface_values(state: PhysicalState) -> IdealSurfaceValues:
    """Project implemented ideal physical values without state mutation.

    DIFP validity remains explicit internally. Before an operator-style
    off-bottom SPP zero exists, the diagnostic value is unavailable here; the
    field-facing export contract deliberately projects that invalid state as
    numeric ``0.0`` rather than a blank EDR cell. A valid public DIFP is the
    current gauge SPP less the *captured* off-bottom SPP zero. Consequently,
    small real pump/flow variation remains visible in the public channel. The
    separately retained same-flow unloaded equivalent is privileged diagnostic
    state only; it must not rewrite the operator-zeroed EDR signal.
    """

    baseline = state.differential_pressure_baseline
    differential_pressure_kpa = (
        None
        if not baseline.valid or baseline.standpipe_pressure_kpa is None
        else state.standpipe_pressure_kpa - baseline.standpipe_pressure_kpa
    )

    # Direct unit tests and externally reconstructed legacy states may carry
    # only the string-force field.  Normal plant states always populate the
    # explicit surface quantity; this compatibility fallback is intentionally
    # one-way and never subtracts a rig-side load.
    reported_hookload_n = (
        state.surface_hookload_n
        if state.surface_hookload_n > 0.0 or state.hookload_n == 0.0
        else state.hookload_n
    )

    return IdealSurfaceValues(
        timestamp=state.timestamp,
        bit_depth_m=state.bit_depth_m,
        hole_depth_m=state.hole_depth_m,
        string_feed_position_m=state.string_feed_position_m,
        string_feed_velocity_m_per_s=state.string_feed_velocity_m_per_s,
        on_bottom=state.on_bottom,
        hookload_n=reported_hookload_n,
        string_hookload_n=state.hookload_n,
        weight_on_bit_n=state.weight_on_bit_n,
        actual_pump_spm=state.actual_pump_spm,
        flow_rate_m3_per_min=state.flow_rate_m3_per_min,
        standpipe_pressure_kpa=state.standpipe_pressure_kpa,
        differential_pressure_kpa=differential_pressure_kpa,
        differential_pressure_baseline_valid=baseline.valid,
        actual_surface_rpm=state.actual_surface_rpm,
        surface_torque_nm=state.surface_torque_nm,
        rotary_power_w=state.rotary_power_w,
        rotary_limit_active=state.rotary_limit_active,
        bit_rpm=state.bit_rpm,
        bit_torque_nm=state.bit_torque_nm,
        rop_m_per_hr=state.rop_m_per_hr,
        mechanical_specific_energy_pa=state.mechanical_specific_energy_pa,
        drilling_torque_limited=state.drilling_torque_limited,
        drilling_model_validity_warning=state.drilling_model_validity_warning,
        drilling_limit_active=state.drilling_limit_active,
        motor_rpm=state.motor_rpm,
        motor_torque_nm=state.motor_torque_nm,
        motor_differential_pressure_kpa=state.motor_differential_pressure_kpa,
        motor_power_w=state.motor_power_w,
        motor_hydraulic_power_w=state.motor_hydraulic_power_w,
        motor_internal_loss_w=state.motor_internal_loss_w,
        bit_mechanical_power_w=state.bit_mechanical_power_w,
        drivetrain_surface_path_power_w=state.drivetrain_surface_path_power_w,
        drivetrain_motor_path_power_w=state.drivetrain_motor_path_power_w,
        terminal=state.terminal,
        completion_status=state.completion_status,
    )
