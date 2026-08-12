"""Independent numerical-oracle checks for public reference equations.

Each expected value below is calculated directly in the test.  These checks
intentionally do not call production geometry, unit-conversion, or model
helper functions to reconstruct their expected values.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import FluidConfig, HydraulicConfig
from rig_telemetry_sim.models import DrillStringAssembly, StringComponent
from rig_telemetry_sim.physics.drilling import teale_mse_pa
from rig_telemetry_sim.physics.hydraulics import flow_rate_m3_per_min, standpipe_pressure_kpa
from rig_telemetry_sim.physics.pdm import advance_pdm
from rig_telemetry_sim.physics.rotary import available_drive_torque_nm
from rig_telemetry_sim.physics.torque_drag import (
    SoftStringTorqueAndDrag,
    TorqueDragConfig,
    TorqueDragInput,
    TorqueDragMode,
)
from rig_telemetry_sim.reference_configs import (
    sourced_baker_hughes_d075_5095c_pdm,
    sourced_nov_tds_10sh_rotary_drive,
)
from rig_telemetry_sim.telemetry_transport import TelemetryCodec, TelemetryFrame
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


def _independent_crc32(value: bytes) -> int:
    """Straight bitwise IEEE CRC-32 oracle; deliberately not ``zlib.crc32``."""

    crc = 0xFFFF_FFFF
    for byte in value:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB8_8320 if crc & 1 else 0)
    return crc ^ 0xFFFF_FFFF


def _minimum_curvature_increment(
    *,
    start_md_m: float,
    end_md_m: float,
    start_inc_rad: float,
    start_azi_rad: float,
    end_inc_rad: float,
    end_azi_rad: float,
) -> tuple[float, float, float, float]:
    """Direct North/East/TVD-down minimum-curvature reference calculation."""

    length = end_md_m - start_md_m
    dogleg = math.acos(
        max(
            -1.0,
            min(
                1.0,
                math.cos(start_inc_rad) * math.cos(end_inc_rad)
                + math.sin(start_inc_rad)
                * math.sin(end_inc_rad)
                * math.cos(end_azi_rad - start_azi_rad),
            ),
        )
    )
    ratio = 1.0 if abs(dogleg) < 1.0e-12 else 2.0 * math.tan(dogleg / 2.0) / dogleg
    north = length / 2.0 * (
        math.sin(start_inc_rad) * math.cos(start_azi_rad)
        + math.sin(end_inc_rad) * math.cos(end_azi_rad)
    ) * ratio
    east = length / 2.0 * (
        math.sin(start_inc_rad) * math.sin(start_azi_rad)
        + math.sin(end_inc_rad) * math.sin(end_azi_rad)
    ) * ratio
    tvd = length / 2.0 * (math.cos(start_inc_rad) + math.cos(end_inc_rad)) * ratio
    return north, east, tvd, dogleg


class DifferentialReferenceTests(unittest.TestCase):
    def test_minimum_curvature_matches_direct_equations_for_build_turn_and_wrap(self) -> None:
        calculator = MinimumCurvatureTrajectory()
        cases = (
            (10.0, 20.0, 16.0, 35.0),
            (45.0, 120.0, 52.0, 80.0),
            (60.0, 359.0, 60.0, 1.0),
        )
        for start_inc, start_azi, end_inc, end_azi in cases:
            with self.subTest(case=(start_inc, start_azi, end_inc, end_azi)):
                start = DirectionalStation.from_degrees(
                    md_m=1_000.0,
                    inclination_deg=start_inc,
                    azimuth_deg=start_azi,
                )
                end = DirectionalStation.from_degrees(
                    md_m=1_030.0,
                    inclination_deg=end_inc,
                    azimuth_deg=end_azi,
                )
                actual = calculator.calculate((start, end)).stations[-1]
                expected_n, expected_e, expected_tvd, expected_dogleg = _minimum_curvature_increment(
                    start_md_m=start.md_m,
                    end_md_m=end.md_m,
                    start_inc_rad=start.inclination_rad,
                    start_azi_rad=start.azimuth_rad,
                    end_inc_rad=end.inclination_rad,
                    end_azi_rad=end.azimuth_rad,
                )
                self.assertAlmostEqual(actual.northing_m, expected_n, places=11)
                self.assertAlmostEqual(actual.easting_m, expected_e, places=11)
                self.assertAlmostEqual(actual.tvd_m, expected_tvd, places=11)
                self.assertAlmostEqual(actual.dogleg_angle_rad, expected_dogleg, places=13)

    def test_constant_inclination_soft_string_result_matches_direct_force_balance(self) -> None:
        # A straight 60-degree path isolates gravity-normal contact from the
        # curvature term.  BF = 1 - 1570 / 7850 = 0.8 exactly.
        length_m = 100.0
        air_weight_n_per_m = 1_000.0
        inclination_rad = math.radians(60.0)
        bit_wob_n = 20_000.0
        bit_torque_nm = 1_000.0
        mu = 0.1
        od_m = 0.2
        trajectory_model = MinimumCurvatureTrajectory()
        trajectory = trajectory_model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=60.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=length_m, inclination_deg=60.0, azimuth_deg=0.0),
            )
        )
        assembly = DrillStringAssembly(
            name="differential-uniform-string",
            components_from_bit=(
                StringComponent(
                    name="differential-tubular",
                    component_type="drill_collar",
                    length_m=length_m,
                    air_linear_weight_n_per_m=air_weight_n_per_m,
                    outer_diameter_m=od_m,
                    inner_diameter_m=0.1,
                    is_bha_weight=True,
                    source_id="TEST-DERIVED",
                ),
            ),
        )
        result = SoftStringTorqueAndDrag(
            TorqueDragConfig(axial_friction_factor=mu, maximum_segment_length_m=length_m)
        ).calculate(
            TorqueDragInput(
                trajectory=trajectory,
                trajectory_calculator=trajectory_model,
                bit_md_m=length_m,
                string_assembly=assembly,
                fluid_config=FluidConfig(density_kg_per_m3=1_570.0),
                nominal_bit_wob_n=bit_wob_n,
                bit_torque_nm=bit_torque_nm,
                mode=TorqueDragMode.ROTATING,
            )
        )
        buoyed_weight_n = 0.8 * air_weight_n_per_m * length_m
        expected_normal_n = buoyed_weight_n * math.sin(inclination_rad)
        expected_hookload_n = buoyed_weight_n * math.cos(inclination_rad) - bit_wob_n
        # End-state Coulomb drag is zero at zero surface RPM.  The contact
        # normal force remains present and the bit torque remains reflected.
        expected_rotary_friction_nm = 0.0
        self.assertAlmostEqual(result.total_normal_force_n, expected_normal_n, places=8)
        self.assertAlmostEqual(result.surface_hookload_n, expected_hookload_n, places=8)
        self.assertAlmostEqual(result.rotational_friction_torque_nm, expected_rotary_friction_nm, places=8)
        self.assertAlmostEqual(
            result.surface_reflected_torque_nm,
            bit_torque_nm + expected_rotary_friction_nm,
            places=8,
        )

    def test_rotary_and_pdm_reference_envelopes_match_raw_si_arithmetic(self) -> None:
        rotary = sourced_nov_tds_10sh_rotary_drive()
        torque_cap_nm = 22_288.0 * 1.355_817_948_331_400_4
        power_cap_w = torque_cap_nm * (2.0 * math.pi * 85.0 / 60.0)
        for rpm in (0.0, 85.0, 182.0):
            omega = 2.0 * math.pi * rpm / 60.0
            expected = torque_cap_nm if rpm == 0.0 else min(torque_cap_nm, power_cap_w / omega)
            self.assertAlmostEqual(available_drive_torque_nm(omega, rotary), expected, places=8)

        pdm = sourced_baker_hughes_d075_5095c_pdm()
        torque_nm = 7_000.0
        update = advance_pdm(
            flow_rate_m3_per_min=1.36,
            torque_requirement_nm=torque_nm,
            config=pdm,
            enabled=True,
        )
        expected_pressure_kpa = torque_nm / (9_100.0 / 18_000.0)
        expected_rpm = (193_000.0 / torque_nm) * 60.0 / (2.0 * math.pi)
        self.assertAlmostEqual(update.motor_differential_pressure_kpa, expected_pressure_kpa, places=10)
        self.assertAlmostEqual(update.motor_rpm, expected_rpm, places=10)
        self.assertAlmostEqual(update.motor_power_w, 193_000.0, places=8)

    def test_hydraulics_mse_and_crc_match_independent_definitions(self) -> None:
        hydraulic = HydraulicConfig(
            pump_displacement_m3_per_stroke=0.012,
            volumetric_efficiency=0.90,
            max_pump_spm=200.0,
            lumped_resistance_kpa_per_m3_min_squared=1_500.0,
        )
        flow = flow_rate_m3_per_min(100.0, hydraulic)
        self.assertAlmostEqual(flow, 100.0 * 0.012 * 0.90, places=13)
        self.assertAlmostEqual(
            standpipe_pressure_kpa(flow, 250.0, hydraulic),
            1_500.0 * flow * flow + 250.0,
            places=12,
        )
        area = math.pi * 0.108**2
        wob = 50_000.0
        torque = 5_000.0
        omega = 2.0 * math.pi * 120.0 / 60.0
        rop = 20.0 / 3_600.0
        expected_mse = wob / area + torque * omega / (area * rop)
        self.assertAlmostEqual(
            teale_mse_pa(
                bit_area_m2=area,
                weight_on_bit_n=wob,
                bit_torque_nm=torque,
                angular_velocity_rad_s=omega,
                rop_m_per_s=rop,
            ),
            expected_mse,
            places=6,
        )

        frame = TelemetryFrame(sequence=7, message_type=1, payload=b"differential-crc")
        encoded = TelemetryCodec.encode_frame(frame)
        expected_crc = _independent_crc32(encoded[:-4])
        self.assertEqual(expected_crc, struct.unpack("!I", encoded[-4:])[0])
        self.assertEqual(_independent_crc32(b"123456789"), 0xCBF4_3926)


if __name__ == "__main__":
    unittest.main()
