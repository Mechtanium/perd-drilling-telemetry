"""Focused dynamic-machinery and physical-completion regression tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    HydraulicConfig,
    OperationalScheduleConfig,
    RotaryDriveConfig,
    SimulationSettings,
)
from rig_telemetry_sim.dynamics import advance_ou_disturbance
from rig_telemetry_sim.models import ControlIntent, PipeJoint, RunPlan
from rig_telemetry_sim.physics.hydraulics import advance_pump_dynamics
from rig_telemetry_sim.physics.rotary import advance_rotary
from rig_telemetry_sim.rig import RigAction, RigInitialization, procedure_profile, rig_profile
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context


def _intent(*, pump: float = 0.0, rpm: float = 0.0) -> ControlIntent:
    return ControlIntent(
        circulation_enabled=pump > 0.0,
        pump_speed_command_spm=pump,
        rotary_speed_command_rpm=rpm,
        hoist_mode="hold",
        hoist_target_depth_m=None,
        set_down_enabled=False,
        connection_state="connection",
        pump_acceleration_spm_per_s2=12.0,
        pump_braking_spm_per_s2=15.0,
        rotary_acceleration_rpm_per_s2=18.0,
        rotary_braking_rpm_per_s2=24.0,
    )


def _coordinator() -> SimulationCoordinator:
    plan = RunPlan(
        well_id="DYNAMIC-TEST",
        run_id="DYNAMIC-TEST-001",
        job_number="TEST",
        section="vertical",
        start_time=datetime(2026, 1, 1),
        start_md_m=10.0,
        end_md_m=11.0,
        rop_m_hr=60.0,
        pipe_length_m=10.0,
    )
    settings = SimulationSettings(physics_dt_ms=1_000, telemetry_dt_ms=5_000, seed=919)
    joint = PipeJoint(
        plan.well_id,
        plan.run_id,
        plan.job_number,
        plan.section,
        1,
        1.0,
        10.0,
        11.0,
        False,
    )
    context = build_generated_run_context(plan, settings)
    schedule = OperationalScheduleConfig(pickup_bha_duration_s=0)
    return SimulationCoordinator(
        context,
        settings,
        schedule,
        hydraulic_config=HydraulicConfig(pump_ramp_rate_spm_per_s=180.0),
        rig_profile_config=rig_profile("precision_st1200_v1", nominal_joint_length_m=10.0),
        procedure_profile_config=procedure_profile("dynamic-test", schedule),
        rig_initialization=RigInitialization(
            mode="prepositioned_interval",
            prehistory_omitted=True,
            initial_bit_depth_m=9.0,
            initial_connected_length_m=40.0,
            initial_deployed_length_m=9.0,
            initial_block_position_m=20.0,
        ),
    )


class MachineryDynamicsTests(unittest.TestCase):
    def test_pump_spool_is_finite_and_bounded(self) -> None:
        config = HydraulicConfig(max_pump_spm=120.0)
        first = advance_pump_dynamics(
            0.0, 0.0, _intent(pump=120.0), config, dt_ms=1_000
        )
        self.assertGreater(first.actual_spm, 0.0)
        self.assertLess(first.actual_spm, 120.0)
        stopped = advance_pump_dynamics(
            first.actual_spm, first.spm_rate_per_s, _intent(), config, dt_ms=1_000
        )
        self.assertGreaterEqual(stopped.actual_spm, 0.0)
        self.assertLessEqual(stopped.actual_spm, 120.0)

    def test_rotary_speed_does_not_jump_to_command(self) -> None:
        update = advance_rotary(
            0.0,
            _intent(rpm=70.0),
            RotaryDriveConfig(),
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
            maximum_acceleration_rpm_per_s2=18.0,
            maximum_braking_rpm_per_s2=24.0,
        )
        self.assertGreater(update.actual_surface_rpm, 0.0)
        self.assertLess(update.actual_surface_rpm, 70.0)
        self.assertLessEqual(update.surface_rpm_rate_per_s, 18.0 + 1.0e-6)

    def test_rotary_braking_uses_profile_rate_not_the_torque_cap(self) -> None:
        """A shutdown retains its selected braking envelope and variation."""

        slow = advance_rotary(
            70.0,
            _intent(rpm=0.0),
            RotaryDriveConfig(),
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
            maximum_braking_rpm_per_s2=6.0,
        )
        fast = advance_rotary(
            70.0,
            _intent(rpm=0.0),
            RotaryDriveConfig(),
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
            maximum_braking_rpm_per_s2=18.0,
        )
        self.assertLess(slow.actual_surface_rpm, 70.0)
        self.assertGreater(slow.actual_surface_rpm, fast.actual_surface_rpm)
        self.assertAlmostEqual(slow.surface_rpm_rate_per_s, -6.0, places=6)
        self.assertAlmostEqual(fast.surface_rpm_rate_per_s, -18.0, places=6)

    def test_ou_disturbance_is_seeded_correlated_and_isolated(self) -> None:
        values = []
        previous = 0.0
        for step in range(20):
            previous = advance_ou_disturbance(
                previous=previous,
                sigma=0.5,
                correlation_time_s=8.0,
                dt_s=1.0,
                seed=9,
                subsystem="pumps",
                maneuver_id="startup-1",
                step_index=step,
            )
            values.append(previous)
        replay = []
        previous = 0.0
        for step in range(20):
            previous = advance_ou_disturbance(
                previous=previous,
                sigma=0.5,
                correlation_time_s=8.0,
                dt_s=1.0,
                seed=9,
                subsystem="pumps",
                maneuver_id="startup-1",
                step_index=step,
            )
            replay.append(previous)
        self.assertEqual(values, replay)
        self.assertNotEqual(values[1], values[0])
        self.assertNotEqual(
            advance_ou_disturbance(
                previous=0.0,
                sigma=0.5,
                correlation_time_s=8.0,
                dt_s=1.0,
                seed=9,
                subsystem="block",
                maneuver_id="startup-1",
                step_index=1,
            ),
            values[1],
        )

    def test_timer_alone_cannot_complete_dynamic_pump_action(self) -> None:
        coordinator = _coordinator()
        action = coordinator.rig.current_activity
        self.assertIsNotNone(action)
        self.assertEqual(action.name, "ramp_pumps_up")
        step = coordinator.step()
        self.assertIsNone(step.procedure_event)
        self.assertEqual(coordinator.rig.current_activity.name, "ramp_pumps_up")
        self.assertLess(
            step.physical_state.actual_pump_spm,
            coordinator.procedure_profile.pump_speed_command_spm,
        )

    def test_breakout_requires_pressure_safe_terminal_state(self) -> None:
        coordinator = _coordinator()
        rig = coordinator.rig
        action = RigAction("break_out_top_drive", "connection", "break_out", duration_s=0)
        rig.state.current_action = action
        rig.state.support_mode = "slips"
        rig.state.slips_set = True
        rig.state.slips_actuator_state = "set"
        rig.state.action_elapsed_ms = 1
        unsafe = replace(
            coordinator.physical_state,
            string_support_mode="slips",
            actual_pump_spm=0.0,
            actual_surface_rpm=0.0,
            standpipe_pressure_kpa=100.0,
        )
        self.assertFalse(rig._complete_when_ready(action, unsafe))
        safe = replace(unsafe, standpipe_pressure_kpa=0.0)
        self.assertTrue(rig._complete_when_ready(action, safe))

    def test_slips_latch_before_load_transfer(self) -> None:
        coordinator = _coordinator()
        rig = coordinator.rig
        action = RigAction("set_slips", "connection", "set_slips", duration_s=0)
        rig._activate(action, coordinator.physical_state.timestamp)
        rig.state.action_elapsed_ms = (
            coordinator.procedure_profile.slips_actuation_duration_s * 1_000 - 1
        )
        rig._advance_slips_actuator(action)
        self.assertFalse(rig.state.slips_set)
        self.assertEqual(rig.state.slips_actuator_state, "setting")
        rig.state.action_elapsed_ms += 1
        rig._advance_slips_actuator(action)
        self.assertTrue(rig.state.slips_set)
        self.assertEqual(rig.state.support_mode, "hook")


if __name__ == "__main__":
    unittest.main()
