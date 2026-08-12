"""Directional toolface, steering, and plan-following mechanism tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import DrillingMode
from rig_telemetry_sim.physics.steering import (
    BentMotorSteering,
    DirectionalControllerConfig,
    RuleBasedDirectionalController,
    SteeringConfig,
    SteeringInput,
)
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


class BentMotorSteeringTests(unittest.TestCase):
    def test_gravity_toolface_zero_builds_and_right_toolface_turns_right(self) -> None:
        model = BentMotorSteering(
            SteeringConfig(slide_dogleg_deg_per_30m=3.0, steering_efficiency=1.0)
        )
        build = model.advance(
            SteeringInput(
                inclination_rad=math.radians(30.0),
                azimuth_rad=0.0,
                toolface_rad=0.0,
                toolface_reference="gravity",
                drilled_distance_m=30.0,
                drilling_mode=DrillingMode.SLIDE,
            )
        )
        right = model.advance(
            SteeringInput(
                inclination_rad=math.radians(30.0),
                azimuth_rad=0.0,
                toolface_rad=math.pi / 2.0,
                toolface_reference="gravity",
                drilled_distance_m=30.0,
                drilling_mode=DrillingMode.SLIDE,
            )
        )
        self.assertAlmostEqual(math.degrees(build.inclination_rad), 33.0, places=9)
        self.assertGreater(math.degrees(right.azimuth_rad), 0.0)
        self.assertAlmostEqual(right.dogleg_angle_rad, math.radians(3.0), places=12)

    def test_gravity_toolface_low_side_and_left_have_opposite_tendencies(self) -> None:
        model = BentMotorSteering(
            SteeringConfig(slide_dogleg_deg_per_30m=3.0, steering_efficiency=1.0)
        )
        common = dict(
            inclination_rad=math.radians(30.0),
            azimuth_rad=0.0,
            toolface_reference="gravity",
            drilled_distance_m=30.0,
            drilling_mode=DrillingMode.SLIDE,
        )
        low_side = model.advance(SteeringInput(toolface_rad=math.pi, **common))
        left = model.advance(SteeringInput(toolface_rad=1.5 * math.pi, **common))
        self.assertAlmostEqual(math.degrees(low_side.inclination_rad), 27.0, places=9)
        self.assertGreater(math.degrees(left.azimuth_rad), 180.0)

    def test_no_drilled_increment_means_no_steering(self) -> None:
        update = BentMotorSteering().advance(
            SteeringInput(
                inclination_rad=math.radians(45.0),
                azimuth_rad=math.radians(25.0),
                toolface_rad=math.pi / 2.0,
                toolface_reference="gravity",
                drilled_distance_m=0.0,
                drilling_mode=DrillingMode.SLIDE,
            )
        )
        self.assertAlmostEqual(update.inclination_rad, math.radians(45.0), places=12)
        self.assertAlmostEqual(update.azimuth_rad, math.radians(25.0), places=12)
        self.assertEqual(update.dogleg_angle_rad, 0.0)

    def test_near_vertical_gravity_request_switches_to_magnetic_reference(self) -> None:
        update = BentMotorSteering().advance(
            SteeringInput(
                inclination_rad=0.0,
                azimuth_rad=0.0,
                toolface_rad=0.0,
                toolface_reference="gravity",
                drilled_distance_m=30.0,
                drilling_mode=DrillingMode.SLIDE,
            )
        )
        self.assertEqual(update.toolface_reference_used, "magnetic")
        self.assertGreater(update.inclination_rad, 0.0)

    def test_rotary_is_neutral_in_default_reference_model(self) -> None:
        update = BentMotorSteering().advance(
            SteeringInput(
                inclination_rad=math.radians(45.0),
                azimuth_rad=math.radians(10.0),
                toolface_rad=0.0,
                toolface_reference="gravity",
                drilled_distance_m=30.0,
                drilling_mode=DrillingMode.MOTOR_ROTATE,
            )
        )
        self.assertAlmostEqual(update.dogleg_angle_rad, 0.0, places=12)
        self.assertAlmostEqual(update.inclination_rad, math.radians(45.0), places=12)


class PlanFollowingTests(unittest.TestCase):
    def test_controller_selects_slide_and_highside_for_an_underbuilt_actual_path(self) -> None:
        calculator = MinimumCurvatureTrajectory()
        planned = calculator.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=300.0, inclination_deg=30.0, azimuth_deg=0.0),
            )
        )
        actual = calculator.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=30.0, inclination_deg=0.0, azimuth_deg=0.0),
            )
        ).stations[-1]
        decision = RuleBasedDirectionalController().decide(actual, planned, calculator)
        self.assertEqual(decision.drilling_mode, DrillingMode.SLIDE)
        self.assertEqual(decision.toolface_reference, "magnetic")
        self.assertAlmostEqual(decision.toolface_rad, 0.0, places=10)

    def test_controller_hysteresis_holds_slide_until_exit_threshold(self) -> None:
        calculator = MinimumCurvatureTrajectory()
        planned = calculator.calculate(
            (
                DirectionalStation.from_degrees(
                    md_m=0.0,
                    inclination_deg=0.0,
                    azimuth_deg=0.0,
                ),
                DirectionalStation.from_degrees(
                    md_m=300.0,
                    inclination_deg=30.0,
                    azimuth_deg=0.0,
                ),
            )
        )
        controller = RuleBasedDirectionalController(
            DirectionalControllerConfig(
                lookahead_m=30.0,
                slide_threshold_deg=2.0,
                slide_exit_threshold_deg=0.5,
            )
        )

        def actual(inclination_deg: float):
            return calculator.calculate(
                (
                    DirectionalStation.from_degrees(
                        md_m=0.0,
                        inclination_deg=0.0,
                        azimuth_deg=0.0,
                    ),
                    DirectionalStation.from_degrees(
                        md_m=30.0,
                        inclination_deg=inclination_deg,
                        azimuth_deg=0.0,
                    ),
                )
            ).stations[-1]

        self.assertEqual(
            controller.decide(actual(0.0), planned, calculator).drilling_mode,
            DrillingMode.SLIDE,
        )
        self.assertEqual(
            controller.decide(actual(4.5), planned, calculator).drilling_mode,
            DrillingMode.SLIDE,
        )
        self.assertEqual(
            controller.decide(actual(5.8), planned, calculator).drilling_mode,
            DrillingMode.MOTOR_ROTATE,
        )
        self.assertEqual(
            controller.decide(actual(3.5), planned, calculator).drilling_mode,
            DrillingMode.SLIDE,
        )

    def test_controller_rejects_exit_threshold_above_entry_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "slide_exit_threshold_deg"):
            DirectionalControllerConfig(
                slide_threshold_deg=0.5,
                slide_exit_threshold_deg=0.6,
            )


if __name__ == "__main__":
    unittest.main()
