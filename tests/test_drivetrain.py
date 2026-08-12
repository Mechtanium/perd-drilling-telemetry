"""Direct reduced-order motor/surface-to-bit energy-closure tests."""

from __future__ import annotations

import math
import unittest

from rig_telemetry_sim.config import SurfaceRotaryBitCouplingConfig
from rig_telemetry_sim.physics.drivetrain import (
    drivetrain_power_budget,
    resolve_bit_rotation,
)
from rig_telemetry_sim.physics.pdm import advance_pdm
from rig_telemetry_sim.reference_configs import sourced_baker_hughes_d075_5095c_pdm
from rig_telemetry_sim.units import rpm_to_radians_per_second


class DrivetrainClosureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pdm = sourced_baker_hughes_d075_5095c_pdm()
        self.coupling = SurfaceRotaryBitCouplingConfig()

    def test_motor_rotate_partitions_common_torque_without_additive_torque(self) -> None:
        motor = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=500.0,
            config=self.pdm,
            enabled=True,
        )
        rotation = resolve_bit_rotation(
            drilling_mode="MOTOR_ROTATE",
            rotary_actual_rpm=50.0,
            rotary_available_torque_nm=1_000.0,
            surface_coupling=self.coupling,
            pdm_update=motor,
            pdm_config=self.pdm,
        )
        self.assertAlmostEqual(rotation.bit_rpm, 250.0)
        self.assertAlmostEqual(rotation.available_bit_torque_nm, 500.0)
        budget = drivetrain_power_budget(
            drilling_mode="MOTOR_ROTATE",
            bit_torque_nm=500.0,
            rotary_actual_rpm=50.0,
            rotary_available_torque_nm=1_000.0,
            surface_coupling=self.coupling,
            pdm_update=motor,
            pdm_config=self.pdm,
        )
        self.assertAlmostEqual(
            budget.bit_power_w,
            500.0 * rpm_to_radians_per_second(250.0),
        )
        self.assertAlmostEqual(
            budget.bit_power_w,
            budget.surface_path_power_w + budget.motor_path_power_w,
        )
        self.assertLessEqual(
            budget.bit_power_w,
            budget.surface_available_power_w + budget.motor_available_power_w,
        )

    def test_physically_stopped_slide_uses_only_motor_power(self) -> None:
        stopped = advance_pdm(
            flow_rate_m3_per_min=0.0,
            torque_requirement_nm=500.0,
            config=self.pdm,
            enabled=True,
        )
        self.assertEqual(stopped.motor_rpm, 0.0)
        self.assertEqual(stopped.motor_torque_nm, 0.0)
        self.assertEqual(stopped.hydraulic_power_w, 0.0)
        self.assertEqual(stopped.motor_internal_loss_w, 0.0)

        motor = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=500.0,
            config=self.pdm,
            enabled=True,
        )
        budget = drivetrain_power_budget(
            drilling_mode="SLIDE",
            bit_torque_nm=500.0,
            rotary_actual_rpm=0.0,
            rotary_available_torque_nm=1_000.0,
            surface_coupling=self.coupling,
            pdm_update=motor,
            pdm_config=self.pdm,
        )
        self.assertEqual(budget.surface_path_power_w, 0.0)
        self.assertEqual(budget.surface_available_power_w, 0.0)
        self.assertAlmostEqual(budget.bit_power_w, budget.motor_path_power_w)
        self.assertLessEqual(budget.bit_power_w, budget.motor_available_power_w)

    def test_slide_request_retains_residual_physical_stator_rotation(self) -> None:
        motor = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=500.0,
            config=self.pdm,
            enabled=True,
        )
        rotation = resolve_bit_rotation(
            drilling_mode="SLIDE",
            rotary_actual_rpm=50.0,
            rotary_available_torque_nm=1_000.0,
            surface_coupling=self.coupling,
            pdm_update=motor,
            pdm_config=self.pdm,
        )
        self.assertAlmostEqual(rotation.bit_rpm, 250.0)
        budget = drivetrain_power_budget(
            drilling_mode="SLIDE",
            bit_torque_nm=500.0,
            rotary_actual_rpm=50.0,
            rotary_available_torque_nm=1_000.0,
            surface_coupling=self.coupling,
            pdm_update=motor,
            pdm_config=self.pdm,
        )
        self.assertGreater(budget.surface_path_power_w, 0.0)
        self.assertGreater(budget.surface_available_power_w, 0.0)
        self.assertAlmostEqual(
            budget.bit_power_w,
            budget.surface_path_power_w + budget.motor_path_power_w,
        )

    def test_pdm_hydraulic_power_is_partitioned_once_and_stall_is_dissipative(self) -> None:
        running = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=500.0,
            config=self.pdm,
            enabled=True,
        )
        self.assertAlmostEqual(
            running.hydraulic_power_w,
            running.motor_power_w + running.motor_internal_loss_w,
        )
        self.assertGreater(running.motor_internal_loss_w, 0.0)
        stalled = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=self.pdm.maximum_output_torque_nm,
            config=self.pdm,
            enabled=True,
        )
        self.assertTrue(stalled.motor_stalled)
        self.assertEqual(stalled.motor_power_w, 0.0)
        self.assertAlmostEqual(stalled.motor_internal_loss_w, stalled.hydraulic_power_w)

    def test_budget_rejects_power_from_a_nonexistent_path(self) -> None:
        motor = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=500.0,
            config=self.pdm,
            enabled=True,
        )
        with self.assertRaisesRegex(RuntimeError, "exceeds available drivetrain power"):
            drivetrain_power_budget(
                drilling_mode="MOTOR_ROTATE",
                bit_torque_nm=1_500.0,
                rotary_actual_rpm=50.0,
                rotary_available_torque_nm=1_000.0,
                surface_coupling=self.coupling,
                pdm_update=motor,
                pdm_config=self.pdm,
            )

    def test_rotary_only_path_has_no_motor_contribution(self) -> None:
        zero_motor = advance_pdm(
            flow_rate_m3_per_min=0.0,
            torque_requirement_nm=0.0,
            config=self.pdm,
            enabled=False,
        )
        budget = drivetrain_power_budget(
            drilling_mode="ROTARY",
            bit_torque_nm=600.0,
            rotary_actual_rpm=100.0,
            rotary_available_torque_nm=1_000.0,
            surface_coupling=self.coupling,
            pdm_update=zero_motor,
            pdm_config=None,
        )
        self.assertEqual(budget.motor_path_power_w, 0.0)
        self.assertEqual(budget.motor_available_power_w, 0.0)
        self.assertTrue(math.isclose(
            budget.bit_power_w,
            600.0 * rpm_to_radians_per_second(100.0),
        ))


if __name__ == "__main__":
    unittest.main()
