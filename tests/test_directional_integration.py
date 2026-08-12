"""End-to-end directional gate: plan -> steering -> actual path -> loads."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import sys
import unittest
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import DrillingMode, OperationalScheduleConfig, SimulationSettings
from rig_telemetry_sim.resources import bundled_data_path
from rig_telemetry_sim.scenario import load_scenario, run_scenario
from rig_telemetry_sim.mwd import IdealMWDSurvey
from rig_telemetry_sim.models import FormationInterval, FormationProfile, PipeJoint, RunPlan
from rig_telemetry_sim.physics.steering import BentMotorSteering, RuleBasedDirectionalController
from rig_telemetry_sim.physics.torque_drag import SoftStringTorqueAndDrag, TorqueDragResult
from rig_telemetry_sim.reference_configs import sourced_baker_hughes_d075_5095c_pdm
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context
from rig_telemetry_sim.telemetry_transport import EMTelemetryTransport
from rig_telemetry_sim.trajectory import GeneratedWellPlanConfig, MinimumCurvatureTrajectory, generate_well_plan


class DirectionalSimulationIntegrationTests(unittest.TestCase):
    def _coordinator(
        self,
        *,
        telemetry_transport=None,
        trajectory_calculator=None,
        survey_model=None,
        physics_dt_ms: int = 1_000,
    ) -> SimulationCoordinator:
        start = datetime(2026, 1, 1, 0, 0, 0)
        run = RunPlan(
            well_id="TEST-ASSUMED",
            run_id="TEST-DIRECTIONAL",
            job_number="TEST",
            section="build",
            start_time=start,
            start_md_m=100.0,
            end_md_m=112.0,
            rop_m_hr=100.0,
            pipe_length_m=12.0,
        )
        joint = PipeJoint(
            well_id=run.well_id,
            run_id=run.run_id,
            job_number=run.job_number,
            section=run.section,
            joint_number=1,
            joint_length_m=12.0,
            top_md_m=100.0,
            bottom_md_m=112.0,
            planned_survey=True,
        )
        settings = SimulationSettings(
            physics_dt_ms=physics_dt_ms,
            telemetry_dt_ms=5_000 if physics_dt_ms == 1_000 else 1_000,
            max_physics_steps=4_000,
            model_version="test-directional-v1",
        )
        schedule = OperationalScheduleConfig(
            pickup_bha_duration_s=0,
            laydown_bha_duration_s=0,
            settle_duration_s=0,
            tool_window_duration_s=0,
            default_survey_procedure_duration_s=0,
            survey_off_bottom_m=1.0,
            drilling_set_down_distance_command_m=0.02,
            drilling_mode=DrillingMode.MOTOR_ROTATE,
            movement_timeout_s=1_000,
            drilling_timeout_s=3_000,
        )
        plan = generate_well_plan(
            GeneratedWellPlanConfig(
                shape="build_and_hold",
                kickoff_md_m=100.0,
                build_rate_deg_per_30m=10.0,
                target_inclination_deg=10.0,
                lateral_length_m=100.0,
            )
        )
        formation = FormationProfile(
            name="TEST-ASSUMED soft formation",
            intervals=(
                FormationInterval(
                    name="TEST-ASSUMED soft",
                    top_md_m=0.0,
                    bottom_md_m=1_000.0,
                    unconfined_compressive_strength_pa=3.0e6,
                    source_id="TEST-ASSUMED",
                ),
            ),
        )
        return SimulationCoordinator(
            build_generated_run_context(run, settings),
            settings,
            schedule,
            formation_profile=formation,
            pdm_config=sourced_baker_hughes_d075_5095c_pdm(),
            well_plan=plan,
            assume_existing_hole_follows_plan=True,
            torque_drag_model=SoftStringTorqueAndDrag(),
            steering_model=BentMotorSteering(),
            directional_controller=RuleBasedDirectionalController(),
            telemetry_transport=telemetry_transport,
            trajectory_calculator=trajectory_calculator,
            survey_model=survey_model,
            trajectory_record_interval_m=1.0,
            developer_prepositioned_fixture=True,
        )

    def test_plan_drives_nontrivial_actual_trajectory_and_deviated_loads(self) -> None:
        coordinator = self._coordinator()
        maximum_normal_force_n = 0.0
        saw_torque_drag = False
        while not coordinator.rig.state.terminal:
            step = coordinator.step()
            maximum_normal_force_n = max(
                maximum_normal_force_n,
                step.physical_state.torque_drag_normal_force_n,
            )
            saw_torque_drag = saw_torque_drag or step.physical_state.torque_drag_applied
        result = coordinator.result()
        self.assertIsNotNone(result.planned_trajectory)
        self.assertIsNotNone(result.actual_trajectory)
        self.assertGreater(result.physical_state.actual_inclination_rad, 0.0)
        planned_end = result.planned_trajectory.station_at(112.0, coordinator.trajectory_calculator)
        # Steering is causal and rate-limited; it follows rather than copies.
        self.assertNotAlmostEqual(
            result.physical_state.actual_inclination_rad,
            planned_end.inclination_rad,
            places=7,
        )
        self.assertGreater(maximum_normal_force_n, 0.0)
        self.assertTrue(saw_torque_drag)
        self.assertIn(("trajectory", "minimum-curvature-v1"), result.model_metadata)

    def test_directional_replay_is_exact(self) -> None:
        first = self._coordinator().run_until_terminal()
        second = self._coordinator().run_until_terminal()
        self.assertEqual(first.physical_state, second.physical_state)
        self.assertEqual(first.actual_trajectory, second.actual_trajectory)
        self.assertEqual(first.ideal_observations, second.ideal_observations)

    @pytest.mark.release
    def test_public_build_and_hold_motor_operation_is_causal_and_terminal(self) -> None:
        scenario = load_scenario(
            bundled_data_path(
                "examples/build_and_hold_motor_full_operation.json"
            )
        )
        self.assertFalse(scenario.is_prepositioned_fixture)
        self.assertEqual(scenario.rig_initialization.mode, "full_operation")
        self.assertEqual(scenario.directional_drive, "pdm")
        self.assertTrue(scenario.pdm_enabled)

        coordinator = run_scenario(scenario)
        self.assertIsNotNone(coordinator.pdm_config)
        pdm_config = coordinator.pdm_config
        self.assertEqual(coordinator.physical_state.bit_depth_m, 0.0)
        self.assertEqual(
            coordinator.physical_state.hole_depth_m,
            scenario.run.start_md_m,
        )
        stopped_tolerance_rpm = coordinator.rig.procedure.stopped_rpm_tolerance
        saw_trip_in = False
        saw_first_rotary_penetration = False
        saw_slide_request_while_braking = False
        saw_slide_penetration = False
        saw_rotary_penetration_after_slide = False
        maximum_normal_force_n = 0.0
        loaded_nonpenetrating_surface_path_states = 0
        drilling_mode_transitions = 0
        prior_drilling_mode = None
        prior_hole_depth_m = coordinator.physical_state.hole_depth_m

        while not coordinator.rig.state.terminal:
            prior = coordinator.physical_state
            action = coordinator.rig.current_activity
            step = coordinator.step()
            state = step.physical_state
            penetration_m = state.hole_depth_m - prior.hole_depth_m

            self.assertGreaterEqual(penetration_m, -1.0e-12)
            if penetration_m > 1.0e-12:
                self.assertTrue(step.applied_control_intent.drilling_enabled)
                self.assertTrue(state.on_bottom)
                self.assertGreater(state.rop_m_per_hr, 0.0)
                self.assertAlmostEqual(prior.bit_depth_m, prior.hole_depth_m)
            else:
                self.assertLessEqual(state.rop_m_per_hr, 1.0e-9)
            self.assertLessEqual(state.bit_depth_m, state.hole_depth_m + 1.0e-9)
            self.assertGreaterEqual(state.hole_depth_m, prior_hole_depth_m - 1.0e-12)
            prior_hole_depth_m = state.hole_depth_m
            self.assertLessEqual(
                state.flow_rate_m3_per_min,
                pdm_config.maximum_flow_m3_per_min + 1.0e-12,
            )
            if state.motor_rpm > 0.0:
                self.assertFalse(state.motor_limit_active)
            if state.drivetrain_surface_path_power_w > 0.0:
                surface_omega_rad_per_s = (
                    state.actual_surface_rpm * 2.0 * math.pi / 60.0
                )
                committed_surface_path_power_w = (
                    state.surface_torque_nm
                    - state.rotary_inertial_torque_nm
                    - state.torque_drag_rotational_friction_torque_nm
                ) * surface_omega_rad_per_s
                self.assertAlmostEqual(
                    state.drivetrain_surface_path_power_w,
                    committed_surface_path_power_w,
                    places=7,
                )
                if penetration_m <= 1.0e-12 and state.weight_on_bit_n > 0.0:
                    loaded_nonpenetrating_surface_path_states += 1

            if (
                state.bit_depth_m > 0.0
                and state.hole_depth_m == scenario.run.start_md_m
                and not step.applied_control_intent.drilling_enabled
            ):
                saw_trip_in = True

            mode = step.applied_control_intent.drilling_mode
            if action.activity == "drilling" and action.phase == "drill_ahead":
                if prior_drilling_mode is not None and mode is not prior_drilling_mode:
                    drilling_mode_transitions += 1
                prior_drilling_mode = mode
            if mode is DrillingMode.MOTOR_ROTATE and penetration_m > 1.0e-12:
                if saw_slide_penetration:
                    saw_rotary_penetration_after_slide = True
                else:
                    saw_first_rotary_penetration = True
            if mode is DrillingMode.SLIDE:
                if abs(prior.actual_surface_rpm) > stopped_tolerance_rpm:
                    self.assertLessEqual(penetration_m, 1.0e-12)
                    self.assertAlmostEqual(
                        state.bit_rpm,
                        state.motor_rpm
                        * pdm_config.motor_to_bit_speed_ratio
                        + state.actual_surface_rpm
                        * coordinator.surface_rotary_bit_coupling.surface_to_bit_speed_ratio,
                        places=9,
                    )
                    saw_slide_request_while_braking = saw_slide_request_while_braking or (
                        abs(state.actual_surface_rpm)
                        < abs(prior.actual_surface_rpm)
                    )
                if penetration_m > 1.0e-12:
                    saw_slide_penetration = True
                    self.assertLessEqual(
                        abs(prior.actual_surface_rpm),
                        stopped_tolerance_rpm,
                    )
                    self.assertLessEqual(
                        abs(state.actual_surface_rpm),
                        stopped_tolerance_rpm,
                    )
                    self.assertGreater(state.flow_rate_m3_per_min, 0.0)
                    self.assertGreater(state.motor_rpm, 0.0)
                    self.assertGreater(state.motor_torque_nm, 0.0)
                    self.assertGreater(state.motor_differential_pressure_kpa, 0.0)

            maximum_normal_force_n = max(
                maximum_normal_force_n,
                state.torque_drag_normal_force_n,
            )

        result = coordinator.result()
        self.assertTrue(saw_trip_in)
        self.assertTrue(saw_first_rotary_penetration)
        self.assertTrue(saw_slide_request_while_braking)
        self.assertTrue(saw_slide_penetration)
        self.assertTrue(saw_rotary_penetration_after_slide)
        self.assertGreater(maximum_normal_force_n, 0.0)
        self.assertGreaterEqual(loaded_nonpenetrating_surface_path_states, 6)
        self.assertGreater(drilling_mode_transitions, 2)
        self.assertLessEqual(drilling_mode_transitions, 40)
        self.assertAlmostEqual(result.physical_state.hole_depth_m, 250.0)
        self.assertEqual(result.physical_state.bit_depth_m, 0.0)
        self.assertTrue(result.physical_state.terminal)
        self.assertTrue(result.rig_state.terminal)
        self.assertEqual(result.rig_state.deployed_length_m, 0.0)
        self.assertFalse(result.rig_state.inventory.bha_connected)
        self.assertFalse(result.rig_state.inventory.connected_stand_ids)
        self.assertIsNone(result.rig_state.inventory.handled_stand_id)

        assert result.actual_trajectory is not None
        self.assertLess(result.actual_trajectory.stations[0].inclination_deg, 0.1)
        self.assertGreater(
            max(station.inclination_deg for station in result.actual_trajectory.stations),
            19.0,
        )
        final_inclination_deg = result.actual_trajectory.stations[-1].inclination_deg
        self.assertAlmostEqual(final_inclination_deg, 20.0, delta=0.5)
        hold = [
            station
            for station in result.actual_trajectory.stations
            if station.md_m >= 230.0
        ]
        self.assertGreaterEqual(len(hold), 5)
        self.assertLess(
            max(station.inclination_deg for station in hold)
            - min(station.inclination_deg for station in hold),
            0.05,
        )
        self.assertLess(
            max(station.azimuth_deg for station in result.actual_trajectory.stations)
            - min(station.azimuth_deg for station in result.actual_trajectory.stations),
            1.0e-9,
        )
        self.assertTrue(
            all(
                later.md_m > earlier.md_m
                for earlier, later in zip(
                    result.actual_trajectory.stations,
                    result.actual_trajectory.stations[1:],
                )
            )
        )

        self.assertGreaterEqual(len(result.survey_measurements), 4)
        survey_ids = [survey.survey_id for survey in result.survey_measurements]
        self.assertEqual(len(survey_ids), len(set(survey_ids)))
        self.assertTrue(
            all(
                survey.survey_id != str(survey.drilling_interval_id)
                for survey in result.survey_measurements
            )
        )
        self.assertGreater(
            max(math.degrees(survey.inclination_rad) for survey in result.survey_measurements),
            15.0,
        )
        self.assertLess(
            math.degrees(result.survey_measurements[0].inclination_rad),
            0.1,
        )
        self.assertLess(
            abs(
                math.degrees(result.survey_measurements[-1].inclination_rad)
                - math.degrees(result.survey_measurements[-2].inclination_rad)
            ),
            0.05,
        )
        phases = {
            (event.activity, event.activity_phase)
            for event in result.ground_truth_events
        }
        self.assertIn(("connection", "make_up_top"), phases)
        self.assertIn(("work_pipe", "work_up"), phases)
        self.assertIn(("survey", "acquire"), phases)
        self.assertIn(("trip_out", "pull_bha"), phases)
        self.assertIn(("laydown_bha", "surface"), phases)

    def test_loaded_establish_wob_has_a_current_surface_power_source(self) -> None:
        scenario = load_scenario(
            bundled_data_path(
                "examples/build_and_hold_motor_full_operation.json"
            )
        )
        coordinator = run_scenario(scenario)

        for _ in range(1_000):
            action = coordinator.rig.current_activity
            prior = coordinator.physical_state
            step = coordinator.step()
            state = step.physical_state
            if (
                action.activity == "drilling"
                and action.phase == "establish_wob"
                and state.weight_on_bit_n > 0.0
            ):
                self.assertAlmostEqual(state.hole_depth_m, prior.hole_depth_m)
                self.assertGreater(state.drivetrain_surface_path_power_w, 0.0)
                self.assertGreater(state.rotary_power_w, 0.0)
                self.assertLessEqual(
                    state.bit_mechanical_power_w,
                    state.rotary_power_w + state.motor_power_w + 1.0e-7,
                )
                return
        self.fail("The compact full operation never reached loaded establish-WOB")

    def test_refined_timestep_keeps_off_bottom_axial_state_out_of_torque_drag(self) -> None:
        """Off-bottom rotation may add drag but never a bit-boundary load.

        At 500 ms the bounded return-to-bottom motion can expose one more
        off-bottom drilling-activity step than at 1 s. The physical contact,
        rather than the activity label alone, must control application of the
        bit-boundary torque-and-drag result.  The unified plant now reuses the
        rotary component of the same T&D calculation off bottom, so assert
        that it remains an unloaded contact calculation rather than forbidding
        all T&D diagnostics.
        """

        coarse = self._coordinator().run_until_terminal()
        refined = self._coordinator(physics_dt_ms=500)
        saw_off_bottom_rotary_drag = False
        while not refined.rig.state.terminal:
            state = refined.step().physical_state
            if not state.on_bottom and state.torque_drag_applied:
                self.assertAlmostEqual(state.weight_on_bit_n, 0.0, places=10)
                self.assertAlmostEqual(state.bit_torque_nm, 0.0, places=10)
                self.assertGreaterEqual(
                    state.torque_drag_rotational_friction_torque_nm,
                    0.0,
                )
                saw_off_bottom_rotary_drag = saw_off_bottom_rotary_drag or (
                    state.torque_drag_rotational_friction_torque_nm > 0.0
                )
        fine = refined.result()
        self.assertTrue(saw_off_bottom_rotary_drag)
        self.assertAlmostEqual(
            fine.physical_state.hole_depth_m,
            coarse.physical_state.hole_depth_m,
            places=10,
        )
        self.assertAlmostEqual(
            fine.physical_state.actual_tvd_m,
            coarse.physical_state.actual_tvd_m,
            places=10,
        )
        self.assertAlmostEqual(
            fine.physical_state.actual_easting_m,
            coarse.physical_state.actual_easting_m,
            places=10,
        )

    def test_scheduler_acquires_actual_mwd_survey_then_em_transmits_it(self) -> None:
        result = self._coordinator(telemetry_transport=EMTelemetryTransport()).run_until_terminal()
        self.assertEqual(len(result.survey_measurements), 1)
        survey = result.survey_measurements[0]
        self.assertEqual(survey.md_m, 111.0)
        self.assertEqual(len(result.telemetry_transmissions), 1)
        transmission = result.telemetry_transmissions[0]
        self.assertEqual(transmission.decode_status, "decoded")
        self.assertAlmostEqual(transmission.decoded_survey.md_m, survey.md_m)

    def test_custom_torque_drag_contract_replaces_default_equations(self) -> None:
        class TestDoubleTorqueDrag:
            model_id = "TEST-ASSUMED-custom-torque-drag"

            def __init__(self) -> None:
                self.calls = 0

            def calculate(self, inputs):
                self.calls += 1
                return TorqueDragResult(
                    surface_hookload_n=12_345.0,
                    actual_bit_wob_n=inputs.nominal_bit_wob_n,
                    surface_reflected_torque_nm=4_321.0,
                    total_normal_force_n=77.0,
                    axial_friction_force_n=0.0,
                    # A custom model must publish the same contact demand in
                    # its component and total fields. The plant recomposes
                    # current reaction truth from the components so a stale
                    # provisional total cannot override final bit delivery.
                    rotational_friction_torque_nm=4_321.0,
                    segment_count=1,
                )

        coordinator = self._coordinator()
        custom = TestDoubleTorqueDrag()
        coordinator.torque_drag_model = custom
        saw_custom_result = False
        while not coordinator.rig.state.terminal:
            state = coordinator.step().physical_state
            if state.torque_drag_applied:
                saw_custom_result = saw_custom_result or (
                    state.hookload_n == 12_345.0
                    and state.external_reaction_torque_nm == 4_321.0
                    and state.torque_drag_normal_force_n == 77.0
                )
        self.assertGreater(custom.calls, 0)
        self.assertTrue(saw_custom_result)

    def test_invalid_custom_torque_drag_result_aborts_before_normal_output(self) -> None:
        class UnsupportedTorqueDrag:
            model_id = "TEST-ASSUMED-unsupported-torque-drag"

            def calculate(self, inputs):
                return TorqueDragResult(
                    surface_hookload_n=1.0,
                    actual_bit_wob_n=0.0,
                    surface_reflected_torque_nm=0.0,
                    total_normal_force_n=0.0,
                    axial_friction_force_n=0.0,
                    rotational_friction_torque_nm=0.0,
                    segment_count=0,
                    valid=False,
                    limit_reason="test unsupported domain",
                )

        coordinator = self._coordinator()
        coordinator.torque_drag_model = UnsupportedTorqueDrag()
        with self.assertRaisesRegex(RuntimeError, "test unsupported domain"):
            coordinator.run_until_terminal()

    def test_custom_trajectory_and_survey_models_are_consumed_by_the_coordinator(self) -> None:
        class RecordingTrajectoryCalculator:
            model_id = "TEST-ASSUMED-recording-trajectory"

            def __init__(self) -> None:
                self.default = MinimumCurvatureTrajectory()
                self.calculate_calls = 0
                self.interpolate_calls = 0

            def calculate(self, stations, *, name="trajectory", source_id="DERIVED"):
                self.calculate_calls += 1
                return self.default.calculate(stations, name=name, source_id=source_id)

            def interpolate(self, trajectory, md_m):
                self.interpolate_calls += 1
                return self.default.interpolate(trajectory, md_m)

        class RecordingSurveyModel:
            model_id = "TEST-ASSUMED-recording-survey"

            def __init__(self) -> None:
                self.actual_stations = []
                self.default = IdealMWDSurvey()

            def measure(self, **kwargs):
                self.actual_stations.append(kwargs["actual_station"])
                return self.default.measure(**kwargs)

        trajectory = RecordingTrajectoryCalculator()
        survey = RecordingSurveyModel()
        result = self._coordinator(
            trajectory_calculator=trajectory,
            survey_model=survey,
        ).run_until_terminal()
        self.assertGreater(trajectory.calculate_calls, 1)
        self.assertGreater(trajectory.interpolate_calls, 1)
        self.assertEqual(len(survey.actual_stations), 1)
        self.assertEqual(result.survey_measurements[0].md_m, survey.actual_stations[0].md_m)
        self.assertIn(("trajectory", trajectory.model_id), result.model_metadata)
        self.assertIn(("survey", survey.model_id), result.model_metadata)


if __name__ == "__main__":
    unittest.main()
