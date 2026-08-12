"""Reduced-order surface/PDM-to-bit drivetrain closure.

The drilling plant has one bit rotational coordinate.  A surface top drive can
move the PDM stator and a positive-displacement motor can move its rotor
relative to that stator.  In ``MOTOR_ROTATE`` those angular velocities add at
the bit, but the torque paths do *not* create independent additive torque at
the rock.  The common transmitted torque is bounded by both paths.  Virtual
work then partitions bit power between the surface and motor angular motions.

This is an algebraic, quasi-steady drivetrain boundary.  It deliberately does
not claim torsional-wave, stick-slip, gearbox, or detailed PDM leakage
fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import PDMConfig, SurfaceRotaryBitCouplingConfig
from ..models import DrillingMode
from ..units import rpm_to_radians_per_second
from .drilling import BitRotationInput
from .pdm import PDMUpdate


@dataclass(frozen=True)
class DrivetrainPowerBudget:
    """Mechanical power partition for one resolved bit operating point.

    ``surface_path_power_w`` and ``motor_path_power_w`` are mechanical powers
    delivered at the bit coordinate.  Their sum equals ``bit_power_w`` by
    construction.  The two ``*_available`` values remain source-side powers
    before coupling losses, which makes the no-free-energy invariant explicit.
    """

    bit_power_w: float
    surface_path_power_w: float
    motor_path_power_w: float
    surface_available_power_w: float
    motor_available_power_w: float


def resolve_bit_rotation(
    *,
    drilling_mode: DrillingMode,
    rotary_actual_rpm: float,
    rotary_available_torque_nm: float,
    surface_coupling: SurfaceRotaryBitCouplingConfig,
    pdm_update: PDMUpdate,
    pdm_config: PDMConfig | None,
) -> BitRotationInput:
    """Resolve bit speed and common-torque capability for one drive mode."""

    surface_bit_rpm = (
        rotary_actual_rpm * surface_coupling.surface_to_bit_speed_ratio
    )
    surface_bit_torque_nm = (
        rotary_available_torque_nm
        * surface_coupling.surface_to_bit_torque_efficiency
    )
    if drilling_mode == "ROTARY":
        return BitRotationInput(surface_bit_rpm, surface_bit_torque_nm)
    if pdm_config is None:
        raise ValueError("Selected downhole-drive mode requires PDMConfig")
    motor_bit_rpm = pdm_update.motor_rpm * pdm_config.motor_to_bit_speed_ratio
    motor_bit_torque_nm = (
        pdm_update.motor_torque_nm * pdm_config.motor_to_bit_torque_efficiency
    )
    if drilling_mode == "SLIDE" and rotary_actual_rpm == 0.0:
        return BitRotationInput(motor_bit_rpm, motor_bit_torque_nm)
    if drilling_mode in {"SLIDE", "MOTOR_ROTATE"}:
        # A SLIDE request commands the top drive toward zero; it does not
        # instantaneously remove the stator's current physical rotation.  The
        # residual surface motion remains part of bit speed and power until
        # the rotary plant has actually stopped.
        return BitRotationInput(
            surface_bit_rpm + motor_bit_rpm,
            min(surface_bit_torque_nm, motor_bit_torque_nm),
        )
    raise ValueError(f"Unsupported drilling mode: {drilling_mode}")


def drivetrain_power_budget(
    *,
    drilling_mode: DrillingMode,
    bit_torque_nm: float,
    rotary_actual_rpm: float,
    rotary_available_torque_nm: float,
    surface_coupling: SurfaceRotaryBitCouplingConfig,
    pdm_update: PDMUpdate,
    pdm_config: PDMConfig | None,
) -> DrivetrainPowerBudget:
    """Return the source-to-bit mechanical-power closure for one state.

    The input torque is the torque actually transmitted by the bit-rock model,
    never an arbitrary torque target.  For MOTOR_ROTATE the same bit torque
    multiplies each generalized angular velocity; therefore the bit power is
    the sum of the motor and surface path powers, not torque from two parallel
    sources added together.
    """

    if bit_torque_nm < 0.0:
        raise ValueError("bit_torque_nm must be non-negative")
    surface_omega = rpm_to_radians_per_second(
        rotary_actual_rpm * surface_coupling.surface_to_bit_speed_ratio
    )
    surface_available_power = (
        rotary_available_torque_nm
        * rpm_to_radians_per_second(rotary_actual_rpm)
    )
    if drilling_mode == "ROTARY":
        surface_path_power = bit_torque_nm * surface_omega
        budget = DrivetrainPowerBudget(
            bit_power_w=surface_path_power,
            surface_path_power_w=surface_path_power,
            motor_path_power_w=0.0,
            surface_available_power_w=surface_available_power,
            motor_available_power_w=0.0,
        )
    else:
        if pdm_config is None:
            raise ValueError("Selected downhole-drive mode requires PDMConfig")
        motor_omega = rpm_to_radians_per_second(
            pdm_update.motor_rpm * pdm_config.motor_to_bit_speed_ratio
        )
        motor_path_power = bit_torque_nm * motor_omega
        if drilling_mode == "SLIDE" and rotary_actual_rpm == 0.0:
            budget = DrivetrainPowerBudget(
                bit_power_w=motor_path_power,
                surface_path_power_w=0.0,
                motor_path_power_w=motor_path_power,
                surface_available_power_w=0.0,
                motor_available_power_w=pdm_update.motor_power_w,
            )
        elif drilling_mode in {"SLIDE", "MOTOR_ROTATE"}:
            # Preserve residual physical stator rotation during the
            # rotate-to-slide braking interval. Once it reaches zero, the
            # motor-only branch above owns the slide bit coordinate.
            surface_path_power = bit_torque_nm * surface_omega
            budget = DrivetrainPowerBudget(
                bit_power_w=surface_path_power + motor_path_power,
                surface_path_power_w=surface_path_power,
                motor_path_power_w=motor_path_power,
                surface_available_power_w=surface_available_power,
                motor_available_power_w=pdm_update.motor_power_w,
            )
        else:
            raise ValueError(f"Unsupported drilling mode: {drilling_mode}")
    if abs(
        budget.bit_power_w
        - (budget.surface_path_power_w + budget.motor_path_power_w)
    ) > 1.0e-7:
        raise RuntimeError("Drivetrain bit power does not partition by path")
    if budget.bit_power_w > (
        budget.surface_available_power_w + budget.motor_available_power_w + 1.0e-6
    ):
        raise RuntimeError("Bit mechanical power exceeds available drivetrain power")
    return budget
