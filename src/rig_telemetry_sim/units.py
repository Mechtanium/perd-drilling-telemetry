"""Explicit unit conversions and physical constants used by model code.

The conversions below are exact SI definitions where applicable.  Keeping them
here avoids silently scattering field-unit constants through physical models.
Source/provenance detail is recorded in ``REFERENCES.md``.
"""

from __future__ import annotations

import math


INCH_TO_M = 0.0254
"""International inch in metres (exact)."""

FOOT_TO_M = 0.3048
"""International foot in metres (exact)."""

LBF_TO_N = 4.448_221_615_260_5
"""Pound-force in newtons: 0.45359237 kg × standard gravity (exact)."""

LB_PER_FT_TO_N_PER_M = LBF_TO_N / FOOT_TO_M
"""A field weight gradient of lbf/ft expressed as N/m."""

FOOT_POUND_FORCE_TO_N_M = FOOT_TO_M * LBF_TO_N
"""Foot-pound force (torque) in N·m."""

MECHANICAL_HORSEPOWER_TO_W = 550.0 * FOOT_POUND_FORCE_TO_N_M
"""Mechanical horsepower (550 ft·lbf/s) in W."""

PSI_TO_KPA = 6.894_757_293_168
"""Pounds per square inch in kilopascals."""

US_GALLON_TO_M3 = 0.003_785_411_784
"""US liquid gallon in cubic metres (exact from the US gallon definition)."""

GPM_TO_M3_PER_MIN = US_GALLON_TO_M3
"""US gallons/minute in cubic metres/minute."""

KILO = 1_000.0
"""SI decimal kilo prefix, retained as a named conversion boundary."""

STANDARD_GRAVITY_M_PER_S2 = 9.806_65
"""Standard gravity in m/s² (exact conventional value)."""


def inches_to_metres(value_in: float) -> float:
    """Convert inches to metres."""

    return value_in * INCH_TO_M


def feet_to_metres(value_ft: float) -> float:
    """Convert feet to metres."""

    return value_ft * FOOT_TO_M


def metres_to_feet(value_m: float) -> float:
    """Convert metres to international feet."""

    return value_m / FOOT_TO_M


def pounds_force_per_foot_to_newtons_per_metre(value_lbf_per_ft: float) -> float:
    """Convert lbf/ft to the internal linear-force unit N/m."""

    return value_lbf_per_ft * LB_PER_FT_TO_N_PER_M


def foot_pounds_force_to_newton_metres(value_ft_lbf: float) -> float:
    """Convert torque in ft·lbf to N·m."""

    return value_ft_lbf * FOOT_POUND_FORCE_TO_N_M


def kilofeet_pounds_force_to_newton_metres(value_kft_lbf: float) -> float:
    """Convert kft·lbf to the internal torque unit N·m exactly once."""

    return value_kft_lbf * KILO * FOOT_POUND_FORCE_TO_N_M


def pounds_force_to_newtons(value_lbf: float) -> float:
    """Convert lbf to newtons."""

    return value_lbf * LBF_TO_N


def kilopounds_force_to_newtons(value_klbf: float) -> float:
    """Convert klbf to the internal force unit N."""

    return value_klbf * KILO * LBF_TO_N


def psi_to_kilopascals(value_psi: float) -> float:
    """Convert psi to the internal hydraulic pressure unit kPa."""

    return value_psi * PSI_TO_KPA


def kilopascals_to_psi(value_kpa: float) -> float:
    """Convert kPa to psi for source-facing reports only."""

    return value_kpa / PSI_TO_KPA


def gallons_per_minute_to_cubic_metres_per_minute(value_gpm: float) -> float:
    """Convert US gpm to the model's hydraulic flow unit m³/min."""

    return value_gpm * GPM_TO_M3_PER_MIN


def cubic_metres_per_minute_to_gallons_per_minute(value_m3_per_min: float) -> float:
    """Convert the model's hydraulic flow unit m³/min to US gpm."""

    return value_m3_per_min / GPM_TO_M3_PER_MIN


def cubic_metres_per_minute_to_cubic_metres_per_second(value_m3_per_min: float) -> float:
    """Convert m³/min to SI volumetric flow m³/s."""

    return value_m3_per_min / 60.0


def metres_per_hour_to_metres(value_m_per_hr: float, duration_s: float) -> float:
    """Integrate a rate in m/h over a duration in seconds."""

    return value_m_per_hr * duration_s / 3_600.0


def mechanical_horsepower_to_watts(value_hp: float) -> float:
    """Convert mechanical horsepower (550 ft·lbf/s) to W."""

    return value_hp * MECHANICAL_HORSEPOWER_TO_W


def rpm_to_radians_per_second(value_rpm: float) -> float:
    """Convert rotational speed from revolutions/minute to rad/s."""

    return value_rpm * (2.0 * math.pi / 60.0)


def radians_per_second_to_rpm(value_rad_per_s: float) -> float:
    """Convert rotational speed from rad/s to revolutions/minute."""

    return value_rad_per_s * (60.0 / (2.0 * math.pi))


def degrees_per_100ft_to_radians_per_metre(value_deg_per_100ft: float) -> float:
    """Convert source DLS in degrees/100 ft to internal rad/m."""

    return math.radians(value_deg_per_100ft) / (100.0 * FOOT_TO_M)
