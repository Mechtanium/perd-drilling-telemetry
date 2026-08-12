"""Phase 6 lumped surface rotary-drive and torque-reaction mechanics.

This model represents only the surface top-drive output and surface drillstring
rotation. Positive rotation is the configured forward drilling direction. A
non-negative external reaction torque resists that direction; it is a temporary
physical seam for a downstream demand reflected to the surface drive, never a
scheduler command or direct bit-torque value. Reverse rotation, downhole-motor
and bit RPM, torsional compliance, stick-slip, and no-load drivetrain losses
are intentionally outside this phase.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .._validation import is_finite_real
from ..config import RotaryDriveConfig
from ..models import ControlIntent, PhysicalState
from ..units import radians_per_second_to_rpm, rpm_to_radians_per_second


_NUMERICAL_TOLERANCE = 1.0e-10
_MAX_INTEGRATION_SUBSTEP_S = 0.01
"""Numerical partition only; not a physical actuator parameter or telemetry rate."""


@dataclass(frozen=True)
class RotaryUpdate:
    """One post-step surface-rotary state update.

    ``surface_torque_nm`` is signed drive output torque.  At a steady forward
    speed it equals the modeled external reaction torque.  The deliberate
    positive-only stalled state is the exception: it reports the transferable
    drive torque while a unilateral constraint carries unmet reaction demand.
    During spin-up it also supplies inertial acceleration; during commanded
    spin-down it is negative because this phase assumes bounded active braking
    rather than an unspecified no-load drag loss.
    """

    actual_surface_rpm: float
    surface_torque_nm: float
    available_drive_torque_nm: float
    rotary_power_w: float
    rotary_limit_active: bool
    surface_rpm_rate_per_s: float = 0.0


def commanded_surface_rpm(intent: ControlIntent, config: RotaryDriveConfig) -> float:
    """Return the supported forward command, capped by the drive RPM rating."""

    command_rpm = intent.rotary_speed_command_rpm
    if not is_finite_real(command_rpm) or command_rpm < 0.0:
        raise ValueError(
            "rotary_speed_command_rpm must be finite and non-negative; "
            "Phase 6 does not support reverse rotation"
        )
    return min(command_rpm, config.maximum_surface_rpm)


def available_drive_torque_nm(
    angular_velocity_rad_s: float,
    config: RotaryDriveConfig,
) -> float:
    """Return the continuous torque envelope at a non-negative speed.

    The envelope is a transparent simulator approximation based on the
    documented continuous-torque point, not a reproduced OEM torque-speed
    curve. ``min(T_cap, P_envelope / omega)`` applies away from zero speed. At
    zero speed, ``T_cap`` is an explicit finite low-speed regularization; it
    is not claimed as an OEM continuous-stall capability. No power-derived
    division is performed.
    """

    if not is_finite_real(angular_velocity_rad_s) or angular_velocity_rad_s < 0.0:
        raise ValueError("angular_velocity_rad_s must be finite and non-negative")
    if angular_velocity_rad_s <= _NUMERICAL_TOLERANCE:
        return config.maximum_continuous_torque_nm
    return min(
        config.maximum_continuous_torque_nm,
        config.maximum_continuous_power_w / angular_velocity_rad_s,
    )


def advance_rotary(
    current_surface_rpm: float,
    control_intent: ControlIntent,
    config: RotaryDriveConfig,
    *,
    external_reaction_torque_nm: float,
    dt_ms: int,
    maximum_acceleration_rpm_per_s2: float | None = None,
    maximum_braking_rpm_per_s2: float | None = None,
    acceleration_disturbance_rpm_per_s2: float = 0.0,
    target_surface_rpm: float | None = None,
) -> RotaryUpdate:
    """Advance the deterministic lumped rotary actuator one physical step.

    A finite, explicitly assumed equivalent inertia provides the response
    model. The idealized speed controller requests the largest forward or
    reverse angular acceleration that the configured torque cap could create;
    drive torque is then bounded by the continuous torque/power envelope. For
    a nonzero forward target, the requested drive torque offsets the external
    reaction before applying that acceleration. A zero command instead applies
    bounded active braking and never asks the drive to hold positive torque at
    rest. While rotating, the governing balance is:

    ``I * alpha = tau_drive - tau_reaction_demand``

    A finite load below the torque cap limits the sustainable target speed to
    ``P_envelope / tau_reaction_demand``. A demand above the torque cap slows
    the drive toward a positive-only stall. At exactly zero RPM under a
    positive command, the model applies the available forward torque and a
    unilateral non-reversing stall constraint supplies the remaining opposing
    reaction; the reported torque is the actual transmitted drive torque, not
    the unmet demand.

    Each fixed physics interval uses deterministic internal partitions no
    larger than 10 ms so the bounded-torque integration is stable and does not
    depend materially on the caller's physics timestep. The partition is a
    numerical guard only. This is a lumped actuator, not a motor controller,
    distributed torsional model, or bit-rock model.
    """

    if not is_finite_real(current_surface_rpm) or current_surface_rpm < 0.0:
        raise ValueError("current_surface_rpm must be finite and non-negative")
    if current_surface_rpm > config.maximum_surface_rpm + _NUMERICAL_TOLERANCE:
        raise ValueError("current_surface_rpm exceeds the configured RPM limit")
    if (
        not is_finite_real(external_reaction_torque_nm)
        or external_reaction_torque_nm < 0.0
    ):
        raise ValueError("external_reaction_torque_nm must be finite and non-negative")
    if isinstance(dt_ms, bool) or not isinstance(dt_ms, int) or dt_ms <= 0:
        raise ValueError("dt_ms must be a positive integer")
    for name, value in (
        ("maximum_acceleration_rpm_per_s2", maximum_acceleration_rpm_per_s2),
        ("maximum_braking_rpm_per_s2", maximum_braking_rpm_per_s2),
    ):
        if value is not None and (not is_finite_real(value) or value <= 0.0):
            raise ValueError(f"{name} must be finite and positive when provided")
    if not is_finite_real(acceleration_disturbance_rpm_per_s2):
        raise ValueError("acceleration_disturbance_rpm_per_s2 must be finite")

    requested_rpm = control_intent.rotary_speed_command_rpm
    if target_surface_rpm is not None and (
        not is_finite_real(target_surface_rpm)
        or target_surface_rpm < 0.0
        or target_surface_rpm > config.maximum_surface_rpm
    ):
        raise ValueError("target_surface_rpm must be inside the rotary speed envelope")
    target_rpm = (
        commanded_surface_rpm(control_intent, config)
        if target_surface_rpm is None
        else target_surface_rpm
    )
    current_omega = rpm_to_radians_per_second(current_surface_rpm)
    requested_target_omega = rpm_to_radians_per_second(target_rpm)

    # A torque demand above the continuous rating cannot sustain forward
    # rotation in this deliberately continuous-duty model.  Otherwise the
    # maximum sustainable speed follows P = tau * omega.
    if external_reaction_torque_nm > config.maximum_continuous_torque_nm:
        sustainable_target_omega = 0.0
    elif external_reaction_torque_nm <= _NUMERICAL_TOLERANCE:
        sustainable_target_omega = requested_target_omega
    else:
        sustainable_target_omega = min(
            requested_target_omega,
            config.maximum_continuous_power_w / external_reaction_torque_nm,
        )

    maximum_omega = rpm_to_radians_per_second(config.maximum_surface_rpm)

    def requested_drive_torque_at(omega_rad_s: float) -> float:
        """Return the uncapped control-torque request at a state boundary."""

        speed_error = sustainable_target_omega - omega_rad_s
        if abs(speed_error) <= _NUMERICAL_TOLERANCE:
            if sustainable_target_omega <= _NUMERICAL_TOLERANCE:
                if (
                    requested_target_omega > _NUMERICAL_TOLERANCE
                    and external_reaction_torque_nm
                    > config.maximum_continuous_torque_nm
                ):
                    return config.maximum_continuous_torque_nm
                return 0.0
            return external_reaction_torque_nm
        acceleration_cap_rad_s2 = (
            config.maximum_continuous_torque_nm
            / config.effective_rotary_inertia_kg_m2
        )
        requested_limit_rpm_per_s2 = (
            maximum_acceleration_rpm_per_s2
            if speed_error > 0.0
            else maximum_braking_rpm_per_s2
        )
        if requested_limit_rpm_per_s2 is not None:
            requested_limit_rad_s2 = requested_limit_rpm_per_s2 * 2.0 * math.pi / 60.0
            # Bound a correlated command disturbance inside the configured
            # machinery envelope; legacy callers leave this path untouched.
            disturbed_limit = max(
                0.05 * requested_limit_rad_s2,
                requested_limit_rad_s2 + acceleration_disturbance_rpm_per_s2 * 2.0 * math.pi / 60.0,
            )
            acceleration_cap_rad_s2 = min(acceleration_cap_rad_s2, disturbed_limit)
        if speed_error > 0.0:
            return external_reaction_torque_nm + (
                config.effective_rotary_inertia_kg_m2
                * acceleration_cap_rad_s2
            )
        if requested_target_omega <= _NUMERICAL_TOLERANCE:
            # Do not command positive holding torque when stopped.
            # This must retain the profile-selected braking envelope.  The
            # previous direct torque-cap command bypassed both maneuver-level
            # braking variation and the configured RPM/s limit, making every
            # shutdown look mechanically identical.
            return -(
                config.effective_rotary_inertia_kg_m2
                * acceleration_cap_rad_s2
            )
        if external_reaction_torque_nm > config.maximum_continuous_torque_nm:
            # The motor remains commanded forward but has insufficient torque;
            # it therefore decelerates under the excess reaction demand.
            return config.maximum_continuous_torque_nm
        return external_reaction_torque_nm - config.maximum_continuous_torque_nm

    def bounded_drive_torque_at(omega_rad_s: float) -> tuple[float, bool]:
        available_nm = available_drive_torque_nm(omega_rad_s, config)
        requested_nm = requested_drive_torque_at(omega_rad_s)
        drive_nm = min(max(requested_nm, -available_nm), available_nm)
        return drive_nm, abs(requested_nm) > available_nm + 1.0e-9

    next_omega = current_omega
    torque_limited = False
    substep_count = max(1, math.ceil((dt_ms / 1_000.0) / _MAX_INTEGRATION_SUBSTEP_S))
    substep_s = (dt_ms / 1_000.0) / substep_count
    for _ in range(substep_count):
        drive_nm, limited = bounded_drive_torque_at(next_omega)
        torque_limited = torque_limited or limited
        if next_omega <= _NUMERICAL_TOLERANCE and drive_nm >= 0.0:
            # The positive-only rotational coordinate cannot move negative.
            # At stall, only the transferable portion of the downstream torque
            # demand reacts at the drive; the unilateral constraint carries any
            # remaining demand. This is not a torsional-string model.
            transmitted_reaction_nm = min(external_reaction_torque_nm, drive_nm)
        else:
            transmitted_reaction_nm = external_reaction_torque_nm
        acceleration_rad_s2 = (
            drive_nm - transmitted_reaction_nm
        ) / config.effective_rotary_inertia_kg_m2
        candidate_omega = next_omega + acceleration_rad_s2 * substep_s

        crossing_target = (
            (sustainable_target_omega > next_omega and candidate_omega >= sustainable_target_omega)
            or (
                sustainable_target_omega < next_omega
                and candidate_omega <= sustainable_target_omega
            )
        )
        if crossing_target:
            next_omega = sustainable_target_omega
        else:
            next_omega = min(max(candidate_omega, 0.0), maximum_omega)

    # State is sampled at the end of the interval. Re-evaluate the controller
    # there so a target reached during the final numerical substep reports its
    # physically steady torque (reaction torque, or zero at unloaded rest),
    # not the preceding interval's accelerating/braking torque.
    next_drive_torque_nm, final_torque_limited = bounded_drive_torque_at(next_omega)
    torque_limited = torque_limited or final_torque_limited
    next_available_nm = available_drive_torque_nm(next_omega, config)
    next_power_w = next_drive_torque_nm * next_omega
    if abs(next_power_w) > config.maximum_continuous_power_w + 1.0e-6:
        raise RuntimeError("Rotary actuator exceeded its rated power")

    command_limited = requested_rpm > config.maximum_surface_rpm + 1.0e-9
    load_power_limited = sustainable_target_omega < requested_target_omega - 1.0e-9
    return RotaryUpdate(
        actual_surface_rpm=radians_per_second_to_rpm(next_omega),
        surface_torque_nm=next_drive_torque_nm,
        available_drive_torque_nm=next_available_nm,
        rotary_power_w=next_power_w,
        rotary_limit_active=(
            command_limited or torque_limited or load_power_limited
        ),
        surface_rpm_rate_per_s=(
            radians_per_second_to_rpm(next_omega) - current_surface_rpm
        )
        * 1_000.0
        / dt_ms,
    )


def validate_rotary_state(state: PhysicalState, config: RotaryDriveConfig) -> None:
    """Reject contradictory non-initialized Phase 6 rotary state at plant boundaries."""

    for name, value, nonnegative in (
        ("actual_surface_rpm", state.actual_surface_rpm, True),
        ("surface_torque_nm", state.surface_torque_nm, False),
        ("available_drive_torque_nm", state.available_drive_torque_nm, True),
        ("rotary_power_w", state.rotary_power_w, False),
        ("external_reaction_torque_nm", state.external_reaction_torque_nm, True),
    ):
        if not is_finite_real(value) or (nonnegative and value < 0.0):
            qualifier = "finite and non-negative" if nonnegative else "finite"
            raise ValueError(f"Physical state {name} must be {qualifier}")
    if not isinstance(state.rotary_limit_active, bool):
        raise ValueError("Physical state rotary_limit_active must be a bool")
    if state.actual_surface_rpm > config.maximum_surface_rpm + 1.0e-9:
        raise ValueError("Physical state actual_surface_rpm exceeds the RPM limit")

    # Existing Phase 1-5 test fixtures create an all-zero legacy state before
    # the first Phase 6 plant update.  It is a valid uninitialized rest state;
    # every plant-produced post-step state is checked strictly below.
    if (
        state.actual_surface_rpm == 0.0
        and state.surface_torque_nm == 0.0
        and state.available_drive_torque_nm == 0.0
        and state.rotary_power_w == 0.0
    ):
        return

    omega = rpm_to_radians_per_second(state.actual_surface_rpm)
    expected_available_nm = available_drive_torque_nm(omega, config)
    if not math.isclose(
        state.available_drive_torque_nm,
        expected_available_nm,
        rel_tol=1.0e-10,
        abs_tol=1.0e-8,
    ):
        raise ValueError("Physical state available drive torque contradicts RPM")
    if abs(state.surface_torque_nm) > state.available_drive_torque_nm + 1.0e-8:
        raise ValueError("Physical state surface torque exceeds the drive envelope")
    expected_power_w = state.surface_torque_nm * omega
    if not math.isclose(
        state.rotary_power_w,
        expected_power_w,
        rel_tol=1.0e-10,
        abs_tol=1.0e-7,
    ):
        raise ValueError("Physical state rotary power contradicts torque and RPM")
    if abs(state.rotary_power_w) > config.maximum_continuous_power_w + 1.0e-6:
        raise ValueError("Physical state rotary power exceeds the configured limit")
