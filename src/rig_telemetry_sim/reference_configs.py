"""Named, documented simulator reference assemblies.

These are not universal or API-mandated drillstrings.  They are explicit
reference configurations constructed from published supplier data and the
documented assumptions in ``REFERENCES.md``.
"""

from __future__ import annotations

from .config import BitConfig, PDMConfig, RotaryDriveConfig
from .models import DrillStringAssembly, FormationInterval, FormationProfile, StringComponent
from .units import (
    feet_to_metres,
    foot_pounds_force_to_newton_metres,
    inches_to_metres,
    pounds_force_per_foot_to_newtons_per_metre,
    rpm_to_radians_per_second,
)


def sourced_nov_tds_10sh_rotary_drive() -> RotaryDriveConfig:
    """Return the Phase 6 source-backed NOV TDS-10SH reference drive.

    This is a documented simulator reference configuration, not an industry
    standard top drive and not a claim that its listed independent maxima can
    be reached simultaneously. The continuous power envelope is derived from
    NOV's published 85 RPM maximum-continuous-torque point; it is not a
    reproduced OEM torque-speed curve. Its lumped effective inertia remains
    an explicit simulator assumption.
    """

    return RotaryDriveConfig(
        maximum_surface_rpm=182.0,
        maximum_continuous_torque_nm=foot_pounds_force_to_newton_metres(22_288.0),
        maximum_continuous_power_w=(
            foot_pounds_force_to_newton_metres(22_288.0)
            * rpm_to_radians_per_second(85.0)
        ),
    )


def sourced_vertical_reference_assembly() -> DrillStringAssembly:
    """Return the Phase 5 documented vertical string/BHA reference assembly.

    The assembly is ordered from the bit upward.  The eight drill collars are
    a simple BHA weight section; the drill-pipe section is a continuous
    reference inventory rather than a claim about a particular rig's tally.
    Source IDs and all non-published construction choices are documented in
    ``REFERENCES.md``.
    """

    return DrillStringAssembly(
        name="sourced-5in-s135-dp-plus-6p75in-spiral-dc-v1",
        components_from_bit=(
            StringComponent(
                name="eight 6.750 in × 2.813 in spiral drill collars",
                component_type="drill_collar",
                length_m=8.0 * feet_to_metres(31.5),
                air_linear_weight_n_per_m=(
                    pounds_force_per_foot_to_newtons_per_metre(100.53)
                ),
                outer_diameter_m=inches_to_metres(6.750),
                inner_diameter_m=inches_to_metres(2.813),
                is_bha_weight=True,
                source_id="OEM-QRT-DC-675-2813",
            ),
            StringComponent(
                name="5.000 in 19.50 S-135 drill pipe with PTECH51+",
                component_type="drill_pipe",
                # This is a documented simulator inventory bound, not an OEM
                # product length or a universal drillstring design.
                length_m=6_000.0,
                air_linear_weight_n_per_m=(
                    pounds_force_per_foot_to_newtons_per_metre(23.57)
                ),
                outer_diameter_m=inches_to_metres(5.000),
                inner_diameter_m=inches_to_metres(4.276),
                is_bha_weight=False,
                source_id="OEM-TSC-DP-5IN-S135-PTECH51",
            ),
        ),
    )


def forge_16a_effective_axial_assembly() -> DrillStringAssembly:
    """Return the FORGE 16A reduced-order axial reconstruction profile.

    Public 16A material identifies the hole size and drilling regime, but the
    inspected package does not provide a complete BHA/drillstring tally for
    the selected interval.  This is therefore *not* a reconstructed BHA.  It
    is a deliberately labelled effective assembly used at the existing axial
    and soft-string boundary: generic 5 in drill pipe plus a calibrated heavy
    bottom assembly sized to make the observed WOB/hookload regime physically
    representable.  It must not be reused as a generic or OEM profile.
    """

    return DrillStringAssembly(
        name="forge-16a-effective-axial-assembly-v1",
        components_from_bit=(
            StringComponent(
                name="FORGE 16A effective heavy BHA",
                component_type="drill_collar",
                length_m=120.0,
                air_linear_weight_n_per_m=2_000.0,
                outer_diameter_m=inches_to_metres(8.0),
                inner_diameter_m=inches_to_metres(2.75),
                is_bha_weight=True,
                source_id="CALIBRATED-FORGE-16A-AXIAL-v1",
            ),
            StringComponent(
                name="assumed 5.000 in drill pipe representation",
                component_type="drill_pipe",
                length_m=4_000.0,
                air_linear_weight_n_per_m=(
                    pounds_force_per_foot_to_newtons_per_metre(23.57)
                ),
                outer_diameter_m=inches_to_metres(5.000),
                inner_diameter_m=inches_to_metres(4.276),
                is_bha_weight=False,
                source_id="ASSUMED-FORGE-16A-STRING-v1",
            ),
        ),
    )


def forge_56_effective_axial_assembly() -> DrillStringAssembly:
    """Return the FORGE 56 vertical effective axial reconstruction profile.

    The public 56 archive contains BHA and bit documents, but this first
    compact reference has not yet reconstructed the exact deep-interval tally.
    This assembly is therefore an explicitly calibrated axial proxy at the
    existing string-assembly seam, not a claim about the deployed BHA.  It is
    intentionally separate from the 16A proxy: a configuration may differ by
    well without changing the shared hoisting equations.
    """

    return DrillStringAssembly(
        name="forge-56-effective-axial-assembly-v1",
        components_from_bit=(
            StringComponent(
                name="FORGE 56 effective heavy BHA",
                component_type="drill_collar",
                length_m=120.0,
                air_linear_weight_n_per_m=2_000.0,
                outer_diameter_m=inches_to_metres(8.0),
                inner_diameter_m=inches_to_metres(2.75),
                is_bha_weight=True,
                source_id="CALIBRATED-FORGE-56-AXIAL-v1",
            ),
            StringComponent(
                name="assumed 5.000 in drill pipe representation",
                component_type="drill_pipe",
                length_m=4_000.0,
                air_linear_weight_n_per_m=(
                    pounds_force_per_foot_to_newtons_per_metre(23.57)
                ),
                outer_diameter_m=inches_to_metres(5.000),
                inner_diameter_m=inches_to_metres(4.276),
                is_bha_weight=False,
                source_id="ASSUMED-FORGE-56-STRING-v1",
            ),
        ),
    )


def forge_78b_effective_motor_assembly() -> DrillStringAssembly:
    """Return a shallow-interval axial proxy for the FORGE 78B motor case.

    The compact source subset identifies WOB but not a full BHA tally. Five
    reference collars provide the source WOB order of magnitude at the
    existing axial boundary; this is a clearly labelled calibrated equipment
    proxy, not a reconstructed 78B BHA or a change to hoisting physics.
    """

    return DrillStringAssembly(
        name="forge-78b-effective-shallow-motor-assembly-v1",
        components_from_bit=(
            StringComponent(
                name="FORGE 78B effective shallow motor BHA",
                component_type="drill_collar",
                length_m=5.0 * feet_to_metres(31.5),
                air_linear_weight_n_per_m=(
                    pounds_force_per_foot_to_newtons_per_metre(100.53)
                ),
                outer_diameter_m=inches_to_metres(6.750),
                inner_diameter_m=inches_to_metres(2.813),
                is_bha_weight=True,
                source_id="CALIBRATED-FORGE-78B-AXIAL-v1",
            ),
            StringComponent(
                name="assumed 5.000 in drill pipe representation",
                component_type="drill_pipe",
                length_m=1_000.0,
                air_linear_weight_n_per_m=(
                    pounds_force_per_foot_to_newtons_per_metre(23.57)
                ),
                outer_diameter_m=inches_to_metres(5.000),
                inner_diameter_m=inches_to_metres(4.276),
                is_bha_weight=False,
                source_id="ASSUMED-FORGE-78B-STRING-v1",
            ),
        ),
    )


def forge_16a_effective_directional_drive() -> PDMConfig:
    """Return the FORGE 16A reduced-order directional-drive proxy.

    The inspected public 16A package exposes bit RPM, downhole torque and
    differential pressure, but not a complete, unambiguous motor/RSS make,
    bend, and output curve for the selected interval.  The reference scenario
    therefore uses this explicitly *calibrated effective drive* at the PDM
    model seam.  It is neither an OEM configuration nor a claim that the
    assembly was a PDM rather than an RSS.  Its purpose is to retain a causal
    hydraulic/torque/bit-RPM path while the published directional mechanism
    remains unresolved.
    """

    return PDMConfig(
        name="forge-16a-effective-directional-drive-v1",
        outer_diameter_m=inches_to_metres(8.0),
        minimum_flow_m3_per_min=0.50,
        maximum_flow_m3_per_min=3.20,
        output_speed_per_litre=0.064,
        maximum_operating_differential_pressure_kpa=5_800.0,
        maximum_output_torque_nm=10_000.0,
        maximum_output_power_w=193_000.0,
    )


def forge_78b_effective_motor_drive() -> PDMConfig:
    """Return the source-conditioned reduced PDM profile for FORGE 78B-32.

    The standard 10-second Pason export exposes a continuous shallow interval
    with Mud Motor Used, motor RPM, flow, and configured maximum motor
    differential/torque fields. It does not expose a manufacturer, bend, or
    full OEM curve. This profile is therefore a named CALIBRATED_PROXY at the
    existing PDM seam: its speed-per-litre value is derived from concurrent
    source motor-RPM/flow observations and its envelope uses the exported
    maximum fields after their documented kft-lbf scale interpretation. It is
    not an OEM motor and must not be reused as a generic PDM.
    """

    return PDMConfig(
        name="forge-78b-effective-motor-drive-v1",
        outer_diameter_m=inches_to_metres(5.13),
        minimum_flow_m3_per_min=0.50,
        maximum_flow_m3_per_min=3.50,
        output_speed_per_litre=0.354,
        maximum_operating_differential_pressure_kpa=6_895.0,
        maximum_output_torque_nm=2_576.0,
        maximum_output_power_w=305_000.0,
    )


def generic_8p5in_pdc_bit() -> BitConfig:
    """Return the documented generic Phase 7 PDC reference bit configuration.

    The 8.5 in diameter is a deliberately selected reference size, while the
    operating envelope and generic cutting coefficients are explicitly
    calibrated/assumed simulator inputs rather than OEM bit specifications.
    ``REFERENCES.md`` records the energy-balance relation and calibration
    point.  A future OEM-specific bit preset can replace this without altering
    the bit-rock interface.
    """

    return BitConfig()


def generic_medium_strength_formation_profile() -> FormationProfile:
    """Return a homogeneous UCS-based Phase 7 reference formation profile.

    This is a named simulator baseline for mechanism tests and examples, not a
    claimed field lithology.  UCS has a physical unit; its 50 MPa value and the
    interval multipliers are transparently classified in ``REFERENCES.md``.
    """

    return FormationProfile(
        name="generic-medium-strength-ucs-50mpa-v1",
        intervals=(
            FormationInterval(
                name="generic medium-strength rock",
                top_md_m=0.0,
                bottom_md_m=6_000.0,
                unconfined_compressive_strength_pa=50.0e6,
                source_id="ASSUMED",
            ),
        ),
    )


def sourced_baker_hughes_d075_5095c_pdm() -> PDMConfig:
    """Return the Phase 8 documented Baker Hughes conventional PDM reference.

    The 2022 Baker Hughes guide lists a 5.13 in D075-5095C conventional motor
    with 400--1,360 L/min flow, 0.20 rev/L output-speed ratio, 193 kW power,
    180 bar differential, and 9,100 N m torque.  The simulator uses these as
    independent envelope/reference points; it does not reproduce an OEM motor
    curve or assert a particular BHA/bit application.
    """

    return PDMConfig(
        name="sourced-baker-hughes-5p13in-d075-5095c-v1",
        outer_diameter_m=inches_to_metres(5.13),
        minimum_flow_m3_per_min=0.400,
        maximum_flow_m3_per_min=1.360,
        output_speed_per_litre=0.20,
        maximum_operating_differential_pressure_kpa=18_000.0,
        maximum_output_torque_nm=9_100.0,
        maximum_output_power_w=193_000.0,
    )
