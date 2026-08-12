from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import unittest
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    BitConfig,
    DrillingMode,
    HydraulicConfig,
    OperationalScheduleConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import PipeJoint, RunPlan
from rig_telemetry_sim.physics.drilling import BitRotationInput, evaluate_bit_rock
from rig_telemetry_sim.physics.pdm import advance_pdm, torque_per_differential_pressure_nm_per_kpa
from rig_telemetry_sim.reference_configs import sourced_baker_hughes_d075_5095c_pdm
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context
from rig_telemetry_sim.telemetry import project_ideal_surface_values
from rig_telemetry_sim.units import rpm_to_radians_per_second


class PDMReferenceAndMechanismTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = sourced_baker_hughes_d075_5095c_pdm()

    def test_named_reference_preserves_published_output_points(self) -> None:
        self.assertEqual(self.config.minimum_flow_m3_per_min, 0.400)
        self.assertEqual(self.config.maximum_flow_m3_per_min, 1.360)
        self.assertEqual(self.config.output_speed_per_litre, 0.20)
        self.assertEqual(self.config.maximum_operating_differential_pressure_kpa, 18_000.0)
        self.assertEqual(self.config.maximum_output_torque_nm, 9_100.0)
        self.assertEqual(self.config.maximum_output_power_w, 193_000.0)
        self.assertAlmostEqual(
            torque_per_differential_pressure_nm_per_kpa(self.config),
            9_100.0 / 18_000.0,
        )

    def test_flow_controls_speed_and_pressure_controls_torque(self) -> None:
        low_flow = advance_pdm(
            flow_rate_m3_per_min=0.6,
            torque_requirement_nm=1_000.0,
            config=self.config,
            enabled=True,
        )
        high_flow = advance_pdm(
            flow_rate_m3_per_min=1.2,
            torque_requirement_nm=1_000.0,
            config=self.config,
            enabled=True,
        )
        high_torque = advance_pdm(
            flow_rate_m3_per_min=1.2,
            torque_requirement_nm=2_000.0,
            config=self.config,
            enabled=True,
        )
        self.assertGreater(high_flow.motor_rpm, low_flow.motor_rpm)
        self.assertEqual(high_flow.motor_torque_nm, low_flow.motor_torque_nm)
        self.assertGreater(high_torque.motor_differential_pressure_kpa, low_flow.motor_differential_pressure_kpa)
        self.assertEqual(high_torque.motor_torque_nm, 2_000.0)

    def test_zero_flow_has_zero_motor_speed_power_and_pressure(self) -> None:
        update = advance_pdm(
            flow_rate_m3_per_min=0.0,
            torque_requirement_nm=3_000.0,
            config=self.config,
            enabled=True,
        )
        self.assertEqual(update.motor_rpm, 0.0)
        self.assertEqual(update.motor_power_w, 0.0)
        self.assertEqual(update.motor_differential_pressure_kpa, 0.0)

    def test_below_published_minimum_flow_has_no_reference_motor_output(self) -> None:
        update = advance_pdm(
            flow_rate_m3_per_min=0.399,
            torque_requirement_nm=1_000.0,
            config=self.config,
            enabled=True,
        )
        self.assertEqual(update.motor_rpm, 0.0)
        self.assertEqual(update.motor_torque_nm, 0.0)
        self.assertEqual(update.motor_differential_pressure_kpa, 0.0)
        self.assertTrue(update.motor_limit_active)

    def test_unloaded_operating_flow_free_spins_without_pressure_or_power(self) -> None:
        update = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=0.0,
            config=self.config,
            enabled=True,
        )
        self.assertGreater(update.motor_rpm, 0.0)
        self.assertEqual(update.motor_differential_pressure_kpa, 0.0)
        self.assertEqual(update.motor_power_w, 0.0)

    def test_power_is_bounded_by_hydraulic_input_and_output_envelope(self) -> None:
        update = advance_pdm(
            flow_rate_m3_per_min=1.36,
            torque_requirement_nm=7_000.0,
            config=self.config,
            enabled=True,
        )
        self.assertLessEqual(update.motor_power_w, self.config.maximum_output_power_w)
        self.assertLessEqual(update.motor_power_w, update.hydraulic_power_w)
        self.assertTrue(update.motor_limit_active)

    def test_rated_torque_speed_and_power_maxima_are_not_combined(self) -> None:
        free_speed_rpm = 0.20 * 1_360.0
        free_omega = rpm_to_radians_per_second(free_speed_rpm)
        crossover_torque_nm = self.config.maximum_output_power_w / free_omega
        below = advance_pdm(
            flow_rate_m3_per_min=1.36,
            torque_requirement_nm=crossover_torque_nm * 0.99,
            config=self.config,
            enabled=True,
        )
        above = advance_pdm(
            flow_rate_m3_per_min=1.36,
            torque_requirement_nm=crossover_torque_nm * 1.01,
            config=self.config,
            enabled=True,
        )
        near_torque_max = advance_pdm(
            flow_rate_m3_per_min=1.36,
            torque_requirement_nm=self.config.maximum_output_torque_nm - 1.0,
            config=self.config,
            enabled=True,
        )
        self.assertAlmostEqual(below.motor_rpm, free_speed_rpm, places=8)
        self.assertLess(above.motor_rpm, free_speed_rpm)
        self.assertAlmostEqual(above.motor_power_w, self.config.maximum_output_power_w)
        self.assertLess(near_torque_max.motor_rpm, free_speed_rpm)
        self.assertLessEqual(near_torque_max.motor_power_w, self.config.maximum_output_power_w)
        self.assertFalse(near_torque_max.motor_stalled)

    def test_overload_stalls_with_finite_pressure_and_torque(self) -> None:
        update = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=20_000.0,
            config=self.config,
            enabled=True,
        )
        self.assertTrue(update.motor_stalled)
        self.assertEqual(update.motor_rpm, 0.0)
        self.assertEqual(update.motor_torque_nm, self.config.maximum_output_torque_nm)
        self.assertEqual(
            update.motor_differential_pressure_kpa,
            self.config.maximum_operating_differential_pressure_kpa,
        )

    def test_stalled_motor_cannot_create_rotary_bit_rop(self) -> None:
        stalled = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=20_000.0,
            config=self.config,
            enabled=True,
        )
        from rig_telemetry_sim.config import BitConfig
        from rig_telemetry_sim.models import FormationInterval

        drilling = evaluate_bit_rock(
            bit=BitConfig(),
            formation=FormationInterval("test", 0.0, 100.0, 50.0e6),
            weight_on_bit_n=50_000.0,
            flow_rate_m3_per_min=1.0,
            rotation=BitRotationInput(stalled.motor_rpm, stalled.motor_torque_nm),
            drilling_active=True,
            on_bottom=True,
        )
        self.assertEqual(drilling.rop_m_per_hr, 0.0)


def _plan() -> RunPlan:
    return RunPlan(
        well_id="PDM-01H",
        run_id="RUN-801",
        job_number="J-00801",
        section="build",
        start_time=datetime(2026, 8, 7, 6, 0, 0),
        start_md_m=100.0,
        end_md_m=100.25,
        rop_m_hr=20.0,
        pipe_length_m=0.25,
    )


def _joint(plan: RunPlan) -> PipeJoint:
    return PipeJoint(
        well_id=plan.well_id,
        run_id=plan.run_id,
        job_number=plan.job_number,
        section=plan.section,
        joint_number=1,
        joint_length_m=0.25,
        top_md_m=100.0,
        bottom_md_m=100.25,
        planned_survey=True,
    )


def _coordinator(
    mode: DrillingMode,
    *,
    bit_config: BitConfig | None = None,
) -> SimulationCoordinator:
    plan = _plan()
    settings = SimulationSettings(
        physics_dt_ms=1_000,
        telemetry_dt_ms=5_000,
        max_physics_steps=500,
    )
    return SimulationCoordinator(
        build_generated_run_context(plan, settings),
        settings,
        OperationalScheduleConfig(
            pickup_bha_duration_s=0,
            drilling_set_down_distance_command_m=0.01,
            drilling_mode=mode,
        ),
        hydraulic_config=HydraulicConfig(
            pump_ramp_rate_spm_per_s=180.0,
            hydraulic_stability_duration_ms=0,
        ),
        pdm_config=sourced_baker_hughes_d075_5095c_pdm(),
        bit_config=bit_config,
        developer_prepositioned_fixture=True,
    )


class PDMPlantIntegrationTests(unittest.TestCase):

    def _reach_first_motor_drilling_state(self, mode: DrillingMode):
        coordinator = _coordinator(mode)
        for _ in range(500):
            step = coordinator.step()
            state = step.physical_state
            if state.rop_m_per_hr > 0.0 and state.motor_torque_nm > 0.0:
                return coordinator, state
        self.fail("Did not reach a positive-ROP motor-drilling state")

    def test_motor_overload_recovers_when_required_torque_is_reduced(self) -> None:
        stalled = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=20_000.0,
            config=sourced_baker_hughes_d075_5095c_pdm(),
            enabled=True,
        )
        recovered = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=1_000.0,
            config=sourced_baker_hughes_d075_5095c_pdm(),
            enabled=True,
        )
        self.assertTrue(stalled.motor_stalled)
        self.assertFalse(recovered.motor_stalled)
        self.assertGreater(recovered.motor_rpm, 0.0)

    def test_slide_stall_removes_unsupported_bit_rotation_and_rop(self) -> None:
        coordinator = _coordinator(
            DrillingMode.SLIDE,
            bit_config=BitConfig(torque_wob_radius_factor=2.0),
        )
        for _ in range(500):
            state = coordinator.step().physical_state
            if state.motor_stalled:
                self.assertEqual(state.actual_surface_rpm, 0.0)
                self.assertEqual(state.bit_rpm, 0.0)
                self.assertEqual(state.rop_m_per_hr, 0.0)
                self.assertEqual(state.motor_power_w, 0.0)
                return
        self.fail("Expected selected high-demand SLIDE case to reach PDM stall")

    def test_motor_rotate_reflects_only_torque_not_supplied_by_stalled_motor(self) -> None:
        coordinator = _coordinator(
            DrillingMode.MOTOR_ROTATE,
            bit_config=BitConfig(torque_wob_radius_factor=2.0),
        )
        for _ in range(500):
            state = coordinator.step().physical_state
            if state.motor_stalled:
                self.assertGreater(state.actual_surface_rpm, 0.0)
                self.assertGreater(state.bit_rpm, 0.0)
                self.assertGreater(state.surface_reflected_bit_torque_nm, 0.0)
                self.assertGreater(state.external_reaction_torque_nm, 0.0)
                self.assertLess(state.bit_torque_nm, state.bit_torque_demand_nm)
                self.assertEqual(
                    state.bit_torque_nm,
                    state.motor_torque_nm,
                )
                return
        self.fail("Expected selected high-demand MOTOR_ROTATE case to reach PDM stall")

    def test_motor_rotate_uses_serial_torque_not_additive_torque_credit(self) -> None:
        _, state = self._reach_first_motor_drilling_state(DrillingMode.MOTOR_ROTATE)
        self.assertLessEqual(state.bit_torque_nm, state.bit_torque_demand_nm)
        self.assertLessEqual(state.bit_torque_nm, state.motor_torque_nm)
        self.assertLessEqual(state.bit_torque_nm, state.available_drive_torque_nm)
        self.assertAlmostEqual(
            state.surface_reflected_bit_torque_nm,
            state.bit_torque_nm,
            places=8,
        )

    def test_motor_load_follows_physical_bit_load_not_procedure_phase(self) -> None:
        """Establish/stop feed retain load; physical pickup removes it."""

        coordinator = _coordinator(DrillingMode.MOTOR_ROTATE)
        contact_without_wob = None
        establish_wob = None
        stop_feed = None
        unloaded_after_pickup = None
        for _ in range(200):
            action = coordinator.rig.current_activity
            assert action is not None
            step = coordinator.step()
            state = step.physical_state
            intent = step.applied_control_intent
            if state.on_bottom and state.weight_on_bit_n <= 1.0e-9:
                contact_without_wob = state
            if (
                not intent.drilling_enabled
                and intent.set_down_enabled
                and state.weight_on_bit_n > 1_000.0
                and state.motor_torque_nm > 0.0
            ):
                establish_wob = state
            if (
                action.name in {"stop_feed", "work_pipe_stop_feed"}
                and not intent.drilling_enabled
                and state.weight_on_bit_n > 1_000.0
                and state.motor_torque_nm > 0.0
            ):
                stop_feed = state
            if (
                stop_feed is not None
                and not state.on_bottom
                and state.weight_on_bit_n <= 1.0e-9
                and state.motor_torque_nm == 0.0
                and state.motor_differential_pressure_kpa == 0.0
            ):
                unloaded_after_pickup = state
                break

        self.assertIsNotNone(contact_without_wob)
        self.assertEqual(contact_without_wob.motor_torque_nm, 0.0)
        self.assertEqual(contact_without_wob.motor_differential_pressure_kpa, 0.0)
        self.assertIsNotNone(establish_wob)
        self.assertEqual(establish_wob.rop_m_per_hr, 0.0)
        self.assertGreater(establish_wob.motor_torque_nm, 0.0)
        self.assertGreater(establish_wob.motor_differential_pressure_kpa, 0.0)
        self.assertIsNotNone(stop_feed)
        self.assertEqual(stop_feed.rop_m_per_hr, 0.0)
        self.assertGreater(stop_feed.motor_torque_nm, 0.0)
        self.assertGreater(stop_feed.motor_differential_pressure_kpa, 0.0)
        self.assertTrue(stop_feed.differential_pressure_baseline.valid)
        self.assertGreater(
            project_ideal_surface_values(stop_feed).differential_pressure_kpa or 0.0,
            0.0,
        )
        self.assertIsNotNone(unloaded_after_pickup)

    def test_slide_drills_with_stopped_surface_and_motor_bit_rotation(self) -> None:
        coordinator, state = self._reach_first_motor_drilling_state(DrillingMode.SLIDE)
        self.assertEqual(state.actual_surface_rpm, 0.0)
        self.assertGreater(state.motor_rpm, 0.0)
        self.assertGreater(state.motor_torque_nm, 0.0)
        self.assertGreater(state.bit_rpm, 0.0)
        self.assertGreater(state.rop_m_per_hr, 0.0)
        self.assertEqual(state.surface_reflected_bit_torque_nm, 0.0)
        self.assertEqual(state.external_reaction_torque_nm, 0.0)
        self.assertGreater(state.motor_differential_pressure_kpa, 0.0)
        self.assertGreater(state.standpipe_pressure_kpa, 0.0)
        self.assertNotEqual(state.motor_torque_nm, state.surface_torque_nm)
        self.assertAlmostEqual(state.motor_torque_nm, state.bit_torque_nm, places=8)
        self.assertIsNotNone(coordinator.rig.current_activity)

    def test_motor_rotate_explicitly_composes_surface_and_motor_speed(self) -> None:
        _, state = self._reach_first_motor_drilling_state(DrillingMode.MOTOR_ROTATE)
        self.assertGreater(state.actual_surface_rpm, 0.0)
        self.assertGreater(state.motor_rpm, 0.0)
        self.assertGreater(state.bit_rpm, state.actual_surface_rpm)
        # The declared generic-bit RPM range warns but does not clip selected
        # PDM-over-rotary kinematics.
        self.assertAlmostEqual(
            state.bit_rpm,
            state.actual_surface_rpm + state.motor_rpm,
            places=8,
        )
        self.assertTrue(state.drilling_model_validity_warning)
        self.assertAlmostEqual(
            state.surface_reflected_bit_torque_nm,
            state.bit_torque_nm,
            places=8,
        )

    def test_slide_and_motor_rotate_power_accounting_has_no_free_energy(self) -> None:
        _, slide = self._reach_first_motor_drilling_state(DrillingMode.SLIDE)
        slide_bit_power = slide.bit_torque_nm * rpm_to_radians_per_second(slide.bit_rpm)
        self.assertLessEqual(slide_bit_power, slide.motor_power_w + 1.0e-6)

        _, motor_rotate = self._reach_first_motor_drilling_state(DrillingMode.MOTOR_ROTATE)
        bit_power = motor_rotate.bit_torque_nm * rpm_to_radians_per_second(
            motor_rotate.bit_rpm
        )
        available_source_power = max(motor_rotate.rotary_power_w, 0.0) + motor_rotate.motor_power_w
        self.assertLessEqual(bit_power, available_source_power + 1.0e-6)

    def test_slide_replay_is_deterministic_and_motor_load_raises_difp(self) -> None:
        first, first_state = self._reach_first_motor_drilling_state(DrillingMode.SLIDE)
        replay, replay_state = self._reach_first_motor_drilling_state(DrillingMode.SLIDE)
        self.assertEqual(first_state, replay_state)
        self.assertEqual(first.result(), replay.result())
        baseline = first_state.differential_pressure_baseline
        self.assertTrue(baseline.valid)
        comparable_unloaded_kpa = (
            baseline.standpipe_pressure_kpa
            if baseline.comparable_standpipe_pressure_kpa is None
            else baseline.comparable_standpipe_pressure_kpa
        )
        assert comparable_unloaded_kpa is not None
        self.assertAlmostEqual(
            first_state.standpipe_pressure_kpa - comparable_unloaded_kpa,
            first_state.motor_differential_pressure_kpa,
            places=7,
        )
        # Public DIFP retains its actual off-bottom SPP zero. At this selected
        # deterministic operating point its pressure rise includes the PDM
        # load term; any small difference from motor DP is ordinary flow/
        # storage movement relative to that frozen surface reference.
        public_difp = project_ideal_surface_values(first_state).differential_pressure_kpa
        self.assertIsNotNone(public_difp)
        assert public_difp is not None
        self.assertAlmostEqual(
            public_difp,
            first_state.standpipe_pressure_kpa - baseline.standpipe_pressure_kpa,
            places=7,
        )
        self.assertGreater(public_difp, 0.0)
        self.assertAlmostEqual(
            first_state.motor_hydraulic_power_w,
            first_state.motor_differential_pressure_kpa
            * 1_000.0
            * first_state.flow_rate_m3_per_min
            / 60.0,
            places=7,
        )

    def test_mode_without_pdm_is_rejected_at_physics_boundary(self) -> None:
        plan = _plan()
        settings = SimulationSettings(max_physics_steps=500)
        coordinator = SimulationCoordinator(
            build_generated_run_context(plan, settings),
            settings,
            OperationalScheduleConfig(
                pickup_bha_duration_s=0,
                drilling_set_down_distance_command_m=0.01,
                drilling_mode=DrillingMode.SLIDE,
            ),
            hydraulic_config=HydraulicConfig(
                pump_ramp_rate_spm_per_s=180.0,
                hydraulic_stability_duration_ms=0,
            ),
            developer_prepositioned_fixture=True,
        )
        with self.assertRaisesRegex(ValueError, "require a PDMConfig"):
            for _ in range(105):
                coordinator.step()

    @pytest.mark.release
    def test_two_joint_slide_preserves_connection_rezero_before_motor_resumes(self) -> None:
        plan = RunPlan(
            well_id="PDM-02H",
            run_id="RUN-802",
            job_number="J-00802",
            section="build",
            start_time=datetime(2026, 8, 7, 6, 0, 0),
            start_md_m=100.0,
            end_md_m=100.2,
            rop_m_hr=20.0,
            pipe_length_m=0.1,
        )
        joints = (
            PipeJoint(plan.well_id, plan.run_id, plan.job_number, plan.section, 1, 0.1, 100.0, 100.1, True),
            PipeJoint(plan.well_id, plan.run_id, plan.job_number, plan.section, 2, 0.1, 100.1, 100.2, True),
        )
        settings = SimulationSettings(
            physics_dt_ms=1_000,
            telemetry_dt_ms=5_000,
            max_physics_steps=1_000,
        )
        coordinator = SimulationCoordinator(
            build_generated_run_context(plan, settings),
            settings,
            OperationalScheduleConfig(
                pickup_bha_duration_s=0,
                laydown_bha_duration_s=0,
                settle_duration_s=0,
                tool_window_duration_s=0,
                default_survey_procedure_duration_s=0,
                drilling_set_down_distance_command_m=0.01,
                drilling_mode=DrillingMode.SLIDE,
            ),
            hydraulic_config=HydraulicConfig(
                pump_ramp_rate_spm_per_s=180.0,
                hydraulic_stability_duration_ms=0,
            ),
            pdm_config=sourced_baker_hughes_d075_5095c_pdm(),
            developer_prepositioned_fixture=True,
        )
        states = []
        drilling_events = []
        for _ in range(settings.max_physics_steps):
            states.append(coordinator.step().physical_state)
            drilling_events = [
                event
                for event in coordinator.rig.events
                if event.activity == "drilling" and event.activity_phase == "drill_ahead"
            ]
            if len(drilling_events) == 2:
                break
        else:
            self.fail("second slide interval did not complete within the configured bound")
        self.assertEqual(
            [event.drilling_interval_id for event in drilling_events],
            [1, 2],
        )
        self.assertEqual(len({event.joint_number for event in drilling_events}), 2)
        self.assertAlmostEqual(coordinator.physical_state.hole_depth_m, 100.2, places=8)
        self.assertTrue(any(state.motor_differential_pressure_kpa > 0.0 for state in states))
        self.assertTrue(any(state.differential_pressure_baseline.valid for state in states))
        self.assertTrue(
            any(
                state.motor_differential_pressure_kpa == 0.0
                and state.differential_pressure_baseline.valid
                and not state.on_bottom
                and state.motor_rpm > 0.0
                for state in states
            )
        )

        loaded = next(
            state
            for state in states
            if (
                state.differential_pressure_baseline.valid
                and state.on_bottom
                and state.motor_differential_pressure_kpa > 0.0
            )
        )
        unloaded_after_load = next(
            state
            for state in states
            if (
                state.timestamp > loaded.timestamp
                and state.differential_pressure_baseline.valid
                and not state.on_bottom
                and state.motor_differential_pressure_kpa == 0.0
            )
        )
        self.assertGreater(loaded.standpipe_pressure_kpa, unloaded_after_load.standpipe_pressure_kpa)
        self.assertAlmostEqual(
            project_ideal_surface_values(unloaded_after_load).differential_pressure_kpa,
            0.0,
            places=8,
        )


if __name__ == "__main__":
    unittest.main()
