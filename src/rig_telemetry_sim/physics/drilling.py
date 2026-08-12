"""Phase 7 UCS/MSE-consistent bit-rock drilling mechanics.

The model is intentionally a bounded, generic PDC reference model rather
than a reproduced OEM bit curve or a cutter-scale rock-fracture solver.  It
uses Teale's SI mechanical-specific-energy identity as an energy-closure and
diagnostic. Formation UCS supplies an explicitly reduced-order *rotary*
specific-energy requirement; bit-specific efficiency and torque factors are
explicit calibration parameters. See ``REFERENCES.md`` for source IDs, the
calibration point, and limitations.

This module consumes a *bit-side* rotational input.  It neither reads surface
drive state nor knows whether bit RPM/torque came from a torsionally coupled
surface string, a PDM, or a later RSS/drivetrain model.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math

from .._validation import is_finite_real, is_positive_int
from ..config import BitConfig
from ..models import FormationInterval, FormationProfile
from ..units import rpm_to_radians_per_second


_NUMERICAL_TOLERANCE_M = 1.0e-12


@dataclass(frozen=True)
class BitRotationInput:
    """Resolved bit-side rotational state for one drilling plant step.

    ``available_bit_torque_nm`` is a capability supplied by a selected
    drivetrain.  It is intentionally not an observed surface torque and not a
    claim that the bit necessarily receives all of it after later torsional or
    torque-and-drag mechanics are introduced.
    """

    bit_rpm: float
    available_bit_torque_nm: float

    def __post_init__(self) -> None:
        for name, value in (
            ("bit_rpm", self.bit_rpm),
            ("available_bit_torque_nm", self.available_bit_torque_nm),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class BitRockEvaluation:
    """Instantaneous bit-rock response at one formation/operating point."""

    formation: FormationInterval | None
    bit_rpm: float
    bit_torque_demand_nm: float
    bit_torque_nm: float
    rop_m_per_hr: float
    mechanical_specific_energy_pa: float | None
    hydraulic_factor: float
    torque_limited: bool
    model_validity_warning: bool


@dataclass(frozen=True)
class DrillingUpdate:
    """Finite-time Phase 7 drilling integration result.

    ``rop_m_per_hr`` is the instantaneous causal bit-rock response at the
    final resolved formation segment.  It is deliberately distinct from
    ``drilled_distance_m / dt`` when an operational target clips only the
    final fraction of a fixed physics step: the target must cap hole growth,
    but must not fabricate a low-ROP EDR sample.
    """

    hole_depth_m: float
    drilled_distance_m: float
    rop_m_per_hr: float
    bit_rpm: float
    bit_torque_demand_nm: float
    bit_torque_nm: float
    mechanical_specific_energy_pa: float | None
    active_formation_name: str | None
    torque_limited: bool
    model_validity_warning: bool


def formation_at_depth(profile: FormationProfile, depth_m: float) -> FormationInterval:
    """Return the interval containing a depth, with exact boundaries moving down.

    The profile is ordered and contiguous by construction.  Exact internal
    boundaries belong to the deeper interval; the final bottom is accepted as
    its last interval to support a completed joint endpoint.
    """

    if not is_finite_real(depth_m):
        raise ValueError("depth_m must be finite")
    intervals = profile.intervals
    if depth_m < intervals[0].top_md_m - _NUMERICAL_TOLERANCE_M or depth_m > (
        intervals[-1].bottom_md_m + _NUMERICAL_TOLERANCE_M
    ):
        raise ValueError("Depth is outside the FormationProfile")
    index = bisect_right(profile.interval_tops_md_m, depth_m) - 1
    index = min(max(index, 0), len(intervals) - 1)
    interval = intervals[index]
    if depth_m > interval.bottom_md_m + _NUMERICAL_TOLERANCE_M:
        raise ValueError("Depth does not resolve to a FormationProfile interval")
    return interval


def bit_torque_demand_nm(
    *,
    bit: BitConfig,
    formation: FormationInterval,
    weight_on_bit_n: float,
    flow_rate_m3_per_min: float,
    drilling_active: bool,
    on_bottom: bool,
    mechanical_load_active: bool | None = None,
) -> float:
    """Return the model's requested bit-rock torque before drivetrain limits.

    This deliberately has no surface/PDM import and no RPM argument: the
    selected Phase 7 generic-PDC torque relation is a WOB/bit-radius/formation
    resistance relation.  RPM changes cutting power and therefore ROP through
    the MSE balance, while a drivetrain later decides how much of this demand
    can actually be transmitted.
    """

    # Penetration authorization and a real mechanical bit load are distinct
    # plant facts.  A procedure may stop feed while the bit is still bearing
    # WOB, and establish-WOB intentionally develops contact before it permits
    # hole growth.  Keep the legacy ``drilling_active`` default for direct
    # callers, but let the coupled plant supply its actual contact/load state.
    load_active = drilling_active if mechanical_load_active is None else mechanical_load_active
    if (
        not load_active
        or not on_bottom
        or weight_on_bit_n <= 0.0
        or flow_rate_m3_per_min < bit.minimum_modeled_hydraulic_flow_m3_per_min
    ):
        return 0.0
    return (
        bit.torque_wob_radius_factor
        * weight_on_bit_n
        * (bit.diameter_m / 2.0)
        * formation.torque_multiplier
    )


def bit_area_m2(bit: BitConfig) -> float:
    """Return the nominal full-bit area used by the Teale relation in m²."""

    return math.pi * (bit.diameter_m / 2.0) ** 2


def required_rotary_specific_energy_pa(
    *,
    bit: BitConfig,
    formation: FormationInterval,
    hydraulic_factor: float,
) -> float:
    """Return the generic model's UCS-derived rotary energy requirement.

    The quantity is the *rotary* term of the Teale balance, rather than an
    asserted total MSE correlation. This explicit distinction avoids the
    prior low-strength singularity caused by subtracting axial WOB energy from
    a total-MSE target. The UCS/efficiency form remains a generic calibrated
    closure, not a published universal UCS-to-MSE relation.
    """

    if not is_finite_real(hydraulic_factor) or not (0.0 < hydraulic_factor <= 1.0):
        raise ValueError("hydraulic_factor must be finite and in (0, 1]")
    if formation.unconfined_compressive_strength_pa < bit.minimum_valid_formation_ucs_pa:
        raise ValueError(
            "Formation UCS is below the generic bit model's declared validity range"
        )
    return (
        formation.unconfined_compressive_strength_pa
        * formation.specific_energy_multiplier
        / (bit.cutting_efficiency * hydraulic_factor)
    )


def teale_mse_pa(
    *,
    bit_area_m2: float,
    weight_on_bit_n: float,
    bit_torque_nm: float,
    angular_velocity_rad_s: float,
    rop_m_per_s: float,
) -> float:
    """Return Teale MSE in Pa from independently supplied coherent SI terms.

    ``WOB/A`` has units N/m² and ``T omega / (A v)`` has units
    (N m / s) / (m² m / s) = N/m². The identity is undefined at zero or
    negative penetration rate, so callers retain ``None`` for no-cutting
    states rather than manufacturing an infinite telemetry value.
    """

    for name, value in (
        ("bit_area_m2", bit_area_m2),
        ("weight_on_bit_n", weight_on_bit_n),
        ("bit_torque_nm", bit_torque_nm),
        ("angular_velocity_rad_s", angular_velocity_rad_s),
        ("rop_m_per_s", rop_m_per_s),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if bit_area_m2 <= 0.0 or rop_m_per_s <= 0.0:
        raise ValueError("bit_area_m2 and rop_m_per_s must be positive")
    return weight_on_bit_n / bit_area_m2 + (
        bit_torque_nm * angular_velocity_rad_s / (bit_area_m2 * rop_m_per_s)
    )


def evaluate_bit_rock(
    *,
    bit: BitConfig,
    formation: FormationInterval,
    weight_on_bit_n: float,
    flow_rate_m3_per_min: float,
    rotation: BitRotationInput,
    drilling_active: bool,
    on_bottom: bool,
    mechanical_load_active: bool | None = None,
) -> BitRockEvaluation:
    """Evaluate one energy-consistent rotary-cutting operating point.

    The governing SI relation is Teale's mechanical-specific-energy identity:

    ``MSE = WOB / A + torque * omega / (A * ROP)``.

    For the reference model the *rotary* specific-energy requirement is
    ``UCS * specific_energy_multiplier / (cutting_efficiency * hydraulic_factor)``.
    The torque demand is a calibrated generic-PDC relation
    ``factor * WOB * bit_radius * torque_multiplier``. Solving the rotary
    Teale term for ROP produces a causal rate without an independently sampled
    ROP trace. There is deliberately no universal ROP ceiling: upstream torque
    and power, bit/formation inputs, and the declared validity conditions
    determine the result.
    """

    for name, value in (
        ("weight_on_bit_n", weight_on_bit_n),
        ("flow_rate_m3_per_min", flow_rate_m3_per_min),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    load_active = drilling_active if mechanical_load_active is None else mechanical_load_active
    if not load_active or not on_bottom or weight_on_bit_n <= 0.0:
        return BitRockEvaluation(
            formation=None,
            bit_rpm=rotation.bit_rpm,
            bit_torque_demand_nm=0.0,
            bit_torque_nm=0.0,
            rop_m_per_hr=0.0,
            mechanical_specific_energy_pa=None,
            hydraulic_factor=0.0,
            torque_limited=False,
            model_validity_warning=False,
        )

    if flow_rate_m3_per_min < bit.minimum_modeled_hydraulic_flow_m3_per_min:
        return BitRockEvaluation(
            formation=formation,
            bit_rpm=rotation.bit_rpm,
            bit_torque_demand_nm=0.0,
            bit_torque_nm=0.0,
            rop_m_per_hr=0.0,
            mechanical_specific_energy_pa=None,
            hydraulic_factor=0.0,
            torque_limited=False,
            # The reduced model deliberately does not represent cutting below
            # its circulation/cleaning applicability threshold. This is not a
            # statement that every physical bit is incapable of turning there.
            model_validity_warning=True,
        )

    hydraulic_factor = min(
        flow_rate_m3_per_min / bit.reference_hydraulic_flow_m3_per_min,
        1.0,
    )
    model_validity_warning = (
        weight_on_bit_n < bit.minimum_calibrated_wob_n
        or weight_on_bit_n > bit.maximum_calibrated_wob_n
        or rotation.bit_rpm < bit.minimum_calibrated_bit_rpm
        or rotation.bit_rpm > bit.maximum_calibrated_bit_rpm
        or hydraulic_factor < 1.0
    )
    if rotation.bit_rpm <= _NUMERICAL_TOLERANCE_M:
        return BitRockEvaluation(
            formation=formation,
            bit_rpm=rotation.bit_rpm,
            bit_torque_demand_nm=0.0,
            bit_torque_nm=0.0,
            rop_m_per_hr=0.0,
            mechanical_specific_energy_pa=None,
            hydraulic_factor=hydraulic_factor,
            torque_limited=False,
            model_validity_warning=model_validity_warning,
        )

    area_m2 = bit_area_m2(bit)
    rotary_specific_energy_pa = required_rotary_specific_energy_pa(
        bit=bit,
        formation=formation,
        hydraulic_factor=hydraulic_factor,
    )
    required_rotary_energy_per_m_n = rotary_specific_energy_pa * area_m2

    torque_demand_nm = bit_torque_demand_nm(
        bit=bit,
        formation=formation,
        weight_on_bit_n=weight_on_bit_n,
        flow_rate_m3_per_min=flow_rate_m3_per_min,
        drilling_active=drilling_active,
        on_bottom=on_bottom,
        mechanical_load_active=load_active,
    )
    omega_rad_s = rpm_to_radians_per_second(rotation.bit_rpm)
    transmitted_torque_nm = min(
        torque_demand_nm,
        rotation.available_bit_torque_nm,
    )
    torque_limited = transmitted_torque_nm < torque_demand_nm - 1.0e-12
    rop_m_per_s = (
        transmitted_torque_nm * omega_rad_s / required_rotary_energy_per_m_n
    )
    if rop_m_per_s <= 0.0:
        return BitRockEvaluation(
            formation=formation,
            bit_rpm=rotation.bit_rpm,
            bit_torque_demand_nm=torque_demand_nm,
            bit_torque_nm=0.0,
            rop_m_per_hr=0.0,
            mechanical_specific_energy_pa=None,
            hydraulic_factor=hydraulic_factor,
            torque_limited=torque_limited,
            model_validity_warning=model_validity_warning,
        )
    # A stopped feed may retain a physically loaded bit and therefore a real
    # torque demand/PDM pressure, but it does not remove rock in this model.
    # MSE is undefined at zero penetration, so retain the reaction state while
    # reporting no drilling-rate/MSE observation until feed is authorized.
    actual_mse_pa = (
        teale_mse_pa(
            bit_area_m2=area_m2,
            weight_on_bit_n=weight_on_bit_n,
            bit_torque_nm=transmitted_torque_nm,
            angular_velocity_rad_s=omega_rad_s,
            rop_m_per_s=rop_m_per_s,
        )
        if drilling_active
        else None
    )
    return BitRockEvaluation(
        formation=formation,
        bit_rpm=rotation.bit_rpm,
        bit_torque_demand_nm=torque_demand_nm,
        bit_torque_nm=transmitted_torque_nm,
        rop_m_per_hr=rop_m_per_s * 3_600.0 if drilling_active else 0.0,
        mechanical_specific_energy_pa=actual_mse_pa,
        hydraulic_factor=hydraulic_factor,
        torque_limited=torque_limited,
        model_validity_warning=model_validity_warning,
    )


def advance_drilling(
    *,
    bit: BitConfig,
    formation_profile: FormationProfile,
    current_hole_depth_m: float,
    joint_target_depth_m: float | None,
    weight_on_bit_n: float,
    flow_rate_m3_per_min: float,
    rotation: BitRotationInput,
    drilling_active: bool,
    on_bottom: bool,
    dt_ms: int,
    mechanical_load_active: bool | None = None,
) -> DrillingUpdate:
    """Integrate Phase 7 penetration without endpoint or formation overshoot.

    A single plant interval is segmented at formation boundaries and at the
    active joint endpoint.  This avoids silently applying one interval's UCS
    over a material portion of the next interval while retaining O(crossed
    intervals) work for a step.
    """

    if not is_positive_int(dt_ms):
        raise ValueError("dt_ms must be a positive integer")
    if not is_finite_real(current_hole_depth_m) or current_hole_depth_m < 0.0:
        raise ValueError("current_hole_depth_m must be finite and non-negative")
    if joint_target_depth_m is not None and (
        not is_finite_real(joint_target_depth_m)
        or joint_target_depth_m < current_hole_depth_m - _NUMERICAL_TOLERANCE_M
    ):
        raise ValueError("joint_target_depth_m cannot precede current hole depth")

    remaining_s = dt_ms / 1_000.0
    depth_m = current_hole_depth_m
    final_evaluation: BitRockEvaluation | None = None
    any_torque_limited = False
    any_model_validity_warning = False
    while remaining_s > 0.0:
        formation = formation_at_depth(formation_profile, depth_m)
        evaluation = evaluate_bit_rock(
            bit=bit,
            formation=formation,
            weight_on_bit_n=weight_on_bit_n,
            flow_rate_m3_per_min=flow_rate_m3_per_min,
            rotation=rotation,
            drilling_active=drilling_active,
            on_bottom=on_bottom,
            mechanical_load_active=mechanical_load_active,
        )
        final_evaluation = evaluation
        any_torque_limited = any_torque_limited or evaluation.torque_limited
        any_model_validity_warning = (
            any_model_validity_warning or evaluation.model_validity_warning
        )
        rop_m_per_s = evaluation.rop_m_per_hr / 3_600.0
        if rop_m_per_s <= 0.0:
            break

        endpoint_m = (
            formation.bottom_md_m
            if joint_target_depth_m is None
            else min(formation.bottom_md_m, joint_target_depth_m)
        )
        distance_to_endpoint_m = endpoint_m - depth_m
        if distance_to_endpoint_m <= _NUMERICAL_TOLERANCE_M:
            if joint_target_depth_m is not None and depth_m >= joint_target_depth_m - _NUMERICAL_TOLERANCE_M:
                break
            if formation is formation_profile.intervals[-1]:
                raise RuntimeError(
                    "Drilling reached the terminal FormationProfile boundary before "
                    "the physics interval ended"
                )
            # Move exactly onto the next formation's ownership boundary before
            # evaluating it, without consuming time or creating penetration.
            depth_m = formation.bottom_md_m
            continue
        time_to_endpoint_s = distance_to_endpoint_m / rop_m_per_s
        duration_s = min(remaining_s, time_to_endpoint_s)
        depth_m += rop_m_per_s * duration_s
        remaining_s -= duration_s
        if joint_target_depth_m is not None and depth_m >= joint_target_depth_m - _NUMERICAL_TOLERANCE_M:
            depth_m = joint_target_depth_m
            break

    drilled_distance_m = max(depth_m - current_hole_depth_m, 0.0)
    if final_evaluation is None:
        final_evaluation = BitRockEvaluation(
            formation=None,
            bit_rpm=rotation.bit_rpm,
            bit_torque_demand_nm=0.0,
            bit_torque_nm=0.0,
            rop_m_per_hr=0.0,
            mechanical_specific_energy_pa=None,
            hydraulic_factor=0.0,
            torque_limited=False,
            model_validity_warning=False,
        )
    return DrillingUpdate(
        hole_depth_m=depth_m,
        drilled_distance_m=drilled_distance_m,
        rop_m_per_hr=(
            final_evaluation.rop_m_per_hr if drilled_distance_m > 0.0 else 0.0
        ),
        bit_rpm=final_evaluation.bit_rpm,
        bit_torque_demand_nm=final_evaluation.bit_torque_demand_nm,
        bit_torque_nm=final_evaluation.bit_torque_nm,
        mechanical_specific_energy_pa=final_evaluation.mechanical_specific_energy_pa,
        active_formation_name=(
            None if final_evaluation.formation is None else final_evaluation.formation.name
        ),
        torque_limited=any_torque_limited,
        model_validity_warning=any_model_validity_warning,
    )
