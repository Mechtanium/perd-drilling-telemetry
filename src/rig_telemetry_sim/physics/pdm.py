"""Phase 8 bounded positive-displacement-motor hydraulic/mechanical model.

The model is a compact output-side representation, not a proprietary motor
curve.  Published flow-to-speed, differential-pressure, torque, and power
points define the named reference configuration.  The model treats the
published maximum operating differential as a bounded overload/stall threshold
and combines independent torque and power figures through a transparent output
envelope rather than claiming they are simultaneous OEM conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .._validation import is_finite_real
from ..config import PDMConfig
from ..models import PhysicalState
from ..units import rpm_to_radians_per_second


_NUMERICAL_TOLERANCE = 1.0e-12


@dataclass(frozen=True)
class PDMUpdate:
    """One resolved PDM state at a flow/bit-torque operating point."""

    motor_rpm: float
    motor_torque_nm: float
    motor_differential_pressure_kpa: float
    motor_power_w: float
    hydraulic_power_w: float
    motor_internal_loss_w: float
    motor_stalled: bool
    motor_limit_active: bool


def torque_per_differential_pressure_nm_per_kpa(config: PDMConfig) -> float:
    """Return the transparent torque/pressure slope from the reference point."""

    return (
        config.maximum_output_torque_nm
        / config.maximum_operating_differential_pressure_kpa
    )


def advance_pdm(
    *,
    flow_rate_m3_per_min: float,
    torque_requirement_nm: float,
    config: PDMConfig,
    enabled: bool,
) -> PDMUpdate:
    """Resolve PDM speed, torque, pressure, and power without iteration.

    The positive-displacement speed relation uses the published output speed
    per litre: ``free_rpm = flow[L/min] * speed_per_litre``.  Required motor
    differential follows the published output torque/pressure point.  At a
    finite torque the output speed is additionally limited by the published
    output-power figure.  An overload past the bounded torque/differential
    envelope is modelled as a zero-speed stall with finite capped torque and
    pressure.  This deliberately does not invent an unverified leakage or
    elastomer-dynamics curve.
    """

    for name, value in (
        ("flow_rate_m3_per_min", flow_rate_m3_per_min),
        ("torque_requirement_nm", torque_requirement_nm),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not enabled or flow_rate_m3_per_min <= _NUMERICAL_TOLERANCE:
        return PDMUpdate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False)

    # The named OEM curve begins at the configured minimum flow.  Below that
    # threshold the reference model deliberately reports no usable output
    # instead of extending a published speed/torque relation into an
    # unsupported low-flow regime.
    if flow_rate_m3_per_min < config.minimum_flow_m3_per_min:
        return PDMUpdate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, True)
    bounded_flow_m3_per_min = min(flow_rate_m3_per_min, config.maximum_flow_m3_per_min)
    free_rpm = (
        bounded_flow_m3_per_min
        * 1_000.0
        * config.output_speed_per_litre
    )
    torque_slope = torque_per_differential_pressure_nm_per_kpa(config)
    requested_pressure_kpa = torque_requirement_nm / torque_slope
    flow_limit_active = flow_rate_m3_per_min > config.maximum_flow_m3_per_min
    if torque_requirement_nm <= _NUMERICAL_TOLERANCE:
        return PDMUpdate(
            motor_rpm=free_rpm,
            motor_torque_nm=0.0,
            motor_differential_pressure_kpa=0.0,
            motor_power_w=0.0,
            hydraulic_power_w=0.0,
            motor_internal_loss_w=0.0,
            motor_stalled=False,
            motor_limit_active=flow_limit_active,
        )
    if requested_pressure_kpa >= config.maximum_operating_differential_pressure_kpa:
        hydraulic_power_w = (
            config.maximum_operating_differential_pressure_kpa
            * 1_000.0
            * flow_rate_m3_per_min
            / 60.0
        )
        return PDMUpdate(
            motor_rpm=0.0,
            motor_torque_nm=config.maximum_output_torque_nm,
            motor_differential_pressure_kpa=(
                config.maximum_operating_differential_pressure_kpa
            ),
            motor_power_w=0.0,
            hydraulic_power_w=hydraulic_power_w,
            motor_internal_loss_w=hydraulic_power_w,
            motor_stalled=True,
            motor_limit_active=True,
        )

    motor_torque_nm = torque_requirement_nm
    unconstrained_omega = rpm_to_radians_per_second(free_rpm)
    maximum_omega_from_power = config.maximum_output_power_w / motor_torque_nm
    motor_omega = min(unconstrained_omega, maximum_omega_from_power)
    motor_rpm = motor_omega * 60.0 / (2.0 * math.pi)
    pressure_kpa = motor_torque_nm / torque_slope
    motor_power_w = motor_torque_nm * motor_omega
    hydraulic_power_w = pressure_kpa * 1_000.0 * flow_rate_m3_per_min / 60.0
    if motor_power_w > hydraulic_power_w + 1.0e-6:
        raise RuntimeError("PDM output power exceeds hydraulic input power")
    return PDMUpdate(
        motor_rpm=motor_rpm,
        motor_torque_nm=motor_torque_nm,
        motor_differential_pressure_kpa=pressure_kpa,
        motor_power_w=motor_power_w,
        hydraulic_power_w=hydraulic_power_w,
        motor_internal_loss_w=hydraulic_power_w - motor_power_w,
        motor_stalled=False,
        motor_limit_active=(
            flow_limit_active
            or motor_omega < unconstrained_omega - _NUMERICAL_TOLERANCE
        ),
    )


def validate_pdm_state(state: PhysicalState, config: PDMConfig | None) -> None:
    """Validate PDM state where a PDM configuration has been selected."""

    for name, value in (
        ("motor_rpm", state.motor_rpm),
        ("motor_torque_nm", state.motor_torque_nm),
        ("motor_differential_pressure_kpa", state.motor_differential_pressure_kpa),
        ("motor_power_w", state.motor_power_w),
        ("motor_hydraulic_power_w", state.motor_hydraulic_power_w),
        ("motor_internal_loss_w", state.motor_internal_loss_w),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"Physical state {name} must be finite and non-negative")
    if not isinstance(state.motor_stalled, bool) or not isinstance(state.motor_limit_active, bool):
        raise ValueError("Physical state PDM flags must be bool")
    if config is None:
        return
    if state.motor_torque_nm > config.maximum_output_torque_nm + 1.0e-8:
        raise ValueError("Physical state motor torque exceeds the PDM limit")
    if (
        state.motor_differential_pressure_kpa
        > config.maximum_operating_differential_pressure_kpa + 1.0e-8
    ):
        raise ValueError("Physical state motor differential exceeds the PDM limit")
    omega = rpm_to_radians_per_second(state.motor_rpm)
    if not math.isclose(
        state.motor_power_w,
        state.motor_torque_nm * omega,
        rel_tol=1.0e-10,
        abs_tol=1.0e-7,
    ):
        raise ValueError("Physical state motor power contradicts torque and RPM")
    if state.motor_power_w > config.maximum_output_power_w + 1.0e-6:
        raise ValueError("Physical state motor power exceeds the PDM envelope")
    if not math.isclose(
        state.motor_hydraulic_power_w,
        state.motor_power_w + state.motor_internal_loss_w,
        rel_tol=1.0e-10,
        abs_tol=1.0e-7,
    ):
        raise ValueError("Physical state PDM hydraulic power contradicts losses")
    if state.motor_stalled and state.motor_rpm > 1.0e-9:
        raise ValueError("Stalled PDM state cannot have positive RPM")
