"""Adversarial minimum-curvature trajectory validation cases.

The formula checks use an independently written analytical expression so the
tests do not reconstruct the calculator through its helpers.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.trajectory import (
    DirectionalStation,
    GeneratedWellPlanConfig,
    MinimumCurvatureTrajectory,
    WellPlan,
    generate_well_plan,
)


class MinimumCurvatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MinimumCurvatureTrajectory()

    def test_vertical_limit_is_exact_and_azimuth_is_immaterial(self) -> None:
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=12.0),
                DirectionalStation.from_degrees(md_m=1_000.0, inclination_deg=0.0, azimuth_deg=250.0),
            )
        )
        endpoint = trajectory.stations[-1]
        self.assertAlmostEqual(endpoint.tvd_m, 1_000.0, places=12)
        self.assertAlmostEqual(endpoint.northing_m, 0.0, places=12)
        self.assertAlmostEqual(endpoint.easting_m, 0.0, places=12)
        self.assertAlmostEqual(endpoint.dogleg_angle_rad, 0.0, places=12)

    def test_cardinal_horizontal_holds_follow_the_documented_coordinate_system(self) -> None:
        east = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=90.0, azimuth_deg=90.0),
                DirectionalStation.from_degrees(md_m=1_000.0, inclination_deg=90.0, azimuth_deg=90.0),
            )
        ).stations[-1]
        north = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=90.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=1_000.0, inclination_deg=90.0, azimuth_deg=0.0),
            )
        ).stations[-1]
        self.assertAlmostEqual(east.easting_m, 1_000.0, places=10)
        self.assertAlmostEqual(east.northing_m, 0.0, places=10)
        self.assertAlmostEqual(east.tvd_m, 0.0, places=10)
        self.assertAlmostEqual(north.northing_m, 1_000.0, places=10)
        self.assertAlmostEqual(north.easting_m, 0.0, places=10)
        self.assertAlmostEqual(north.tvd_m, 0.0, places=10)

    def test_independent_minimum_curvature_increment_matches(self) -> None:
        start = DirectionalStation.from_degrees(md_m=0.0, inclination_deg=10.0, azimuth_deg=20.0)
        end = DirectionalStation.from_degrees(md_m=30.0, inclination_deg=16.0, azimuth_deg=35.0)
        result = self.model.calculate((start, end)).stations[-1]
        dogleg = math.acos(
            math.cos(start.inclination_rad) * math.cos(end.inclination_rad)
            + math.sin(start.inclination_rad)
            * math.sin(end.inclination_rad)
            * math.cos(end.azimuth_rad - start.azimuth_rad)
        )
        ratio = 2.0 / dogleg * math.tan(dogleg / 2.0)
        expected_north = 15.0 * (
            math.sin(start.inclination_rad) * math.cos(start.azimuth_rad)
            + math.sin(end.inclination_rad) * math.cos(end.azimuth_rad)
        ) * ratio
        expected_east = 15.0 * (
            math.sin(start.inclination_rad) * math.sin(start.azimuth_rad)
            + math.sin(end.inclination_rad) * math.sin(end.azimuth_rad)
        ) * ratio
        expected_tvd = 15.0 * (
            math.cos(start.inclination_rad) + math.cos(end.inclination_rad)
        ) * ratio
        self.assertAlmostEqual(result.northing_m, expected_north, places=12)
        self.assertAlmostEqual(result.easting_m, expected_east, places=12)
        self.assertAlmostEqual(result.tvd_m, expected_tvd, places=12)
        self.assertAlmostEqual(result.dogleg_angle_rad, dogleg, places=12)

    def test_azimuth_wraparound_is_a_small_dogleg_not_a_full_turn(self) -> None:
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=60.0, azimuth_deg=359.0),
                DirectionalStation.from_degrees(md_m=30.0, inclination_deg=60.0, azimuth_deg=1.0),
            )
        )
        endpoint = trajectory.stations[-1]
        expected = math.acos(
            math.cos(math.radians(60.0)) ** 2
            + math.sin(math.radians(60.0)) ** 2 * math.cos(math.radians(2.0))
        )
        self.assertAlmostEqual(endpoint.dogleg_angle_rad, expected, places=12)
        self.assertGreater(endpoint.northing_m, 0.0)
        self.assertAlmostEqual(endpoint.easting_m, 0.0, places=10)

    def test_near_zero_dogleg_uses_stable_ratio_factor_limit(self) -> None:
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=20.0, azimuth_deg=90.0),
                DirectionalStation(
                    md_m=3_000.0,
                    inclination_rad=math.radians(20.0) + 1.0e-11,
                    azimuth_rad=math.radians(90.0) + 1.0e-11,
                ),
            )
        )
        endpoint = trajectory.stations[-1]
        self.assertTrue(math.isfinite(endpoint.tvd_m))
        self.assertTrue(math.isfinite(endpoint.northing_m))
        self.assertTrue(math.isfinite(endpoint.easting_m))
        self.assertGreater(endpoint.tvd_m, 0.0)

    def test_interpolation_honors_boundaries_and_follows_circular_arc(self) -> None:
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=100.0, inclination_deg=30.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=200.0, inclination_deg=30.0, azimuth_deg=90.0),
            )
        )
        self.assertEqual(self.model.interpolate(trajectory, 100.0), trajectory.stations[1])
        mid = self.model.interpolate(trajectory, 50.0)
        self.assertAlmostEqual(mid.inclination_deg, 15.0, places=10)
        self.assertAlmostEqual(mid.azimuth_deg, 0.0, places=10)
        self.assertGreater(mid.northing_m, 0.0)
        with self.assertRaisesRegex(ValueError, "outside trajectory coverage"):
            self.model.interpolate(trajectory, 200.001)

    def test_rejects_non_monotonic_or_conflicting_plan_stations(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            WellPlan(
                "invalid",
                (
                    DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                    DirectionalStation.from_degrees(md_m=0.0, inclination_deg=10.0, azimuth_deg=0.0),
                ),
            )
        with self.assertRaisesRegex(ValueError, "inclination_rad"):
            DirectionalStation(md_m=1.0, inclination_rad=math.pi + 0.01, azimuth_rad=0.0)


class GeneratedPlanTests(unittest.TestCase):
    def test_generated_plan_is_deterministic_and_is_not_an_optimizer(self) -> None:
        config = GeneratedWellPlanConfig(
            shape="build_horizontal",
            kickoff_md_m=300.0,
            build_rate_deg_per_30m=3.0,
            lateral_length_m=1_000.0,
            seed=99,
        )
        self.assertEqual(generate_well_plan(config), generate_well_plan(config))
        trajectory = generate_well_plan(config).trajectory()
        self.assertAlmostEqual(trajectory.stations[-1].inclination_deg, 90.0)
        self.assertGreater(trajectory.stations[-1].easting_m, 900.0)


if __name__ == "__main__":
    unittest.main()
