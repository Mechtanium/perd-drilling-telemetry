"""Rig-first causality and machinery-procedure integration tests."""

from __future__ import annotations

from datetime import datetime
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import HydraulicConfig, OperationalScheduleConfig, SimulationSettings
from rig_telemetry_sim.models import PipeJoint, RunPlan
from rig_telemetry_sim.resources import bundled_data_path
from rig_telemetry_sim.rig import RigInitialization, procedure_profile, rig_profile
from rig_telemetry_sim.scenario import (
    full_operation_from_prepositioned_fixture,
    load_scenario,
    run_prepositioned_fixture,
    run_scenario,
)
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context
from rig_telemetry_sim.export import surface_records


def _run_context(*, start_md_m: float, end_md_m: float, pipe_length_m: float):
    plan = RunPlan(
        well_id="TEST-RIG-FIRST",
        run_id="RIG-FIRST-001",
        job_number="TEST",
        section="vertical",
        start_time=datetime(2026, 1, 1),
        start_md_m=start_md_m,
        end_md_m=end_md_m,
        rop_m_hr=900.0,
        pipe_length_m=pipe_length_m,
    )
    joint = PipeJoint(
        plan.well_id,
        plan.run_id,
        plan.job_number,
        plan.section,
        1,
        end_md_m - start_md_m,
        start_md_m,
        end_md_m,
        True,
    )
    settings = SimulationSettings(
        physics_dt_ms=1_000,
        telemetry_dt_ms=5_000,
        max_physics_steps=12_000,
    )
    return build_generated_run_context(plan, settings), settings


class RigFirstIntegrationTests(unittest.TestCase):
    def _surface_start(self, profile_id: str, *, start_md_m: float = 90.0) -> SimulationCoordinator:
        context, settings = _run_context(
            start_md_m=start_md_m,
            end_md_m=start_md_m + 1.0,
            pipe_length_m=10.0,
        )
        profile = rig_profile(profile_id, nominal_joint_length_m=10.0)
        initialization = RigInitialization(mode="full_operation", prehistory_omitted=False)
        schedule = OperationalScheduleConfig(
            pickup_bha_duration_s=1,
            laydown_bha_duration_s=1,
            drilling_set_down_distance_command_m=0.02,
            survey_off_bottom_m=1.0,
        )
        return SimulationCoordinator(
            context,
            settings,
            schedule,
            hydraulic_config=HydraulicConfig(
                pump_ramp_rate_spm_per_s=180.0,
                hydraulic_stability_duration_ms=0,
            ),
            rig_profile_config=profile,
            procedure_profile_config=procedure_profile("test_conventional", schedule),
            rig_initialization=initialization,
        )

    @pytest.mark.release
    def test_surface_start_300m_requires_repeated_triple_handling_and_conserves_inventory(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/precision_st1200_rig_first_example.json"))
        coordinator = run_scenario(scenario)
        trip_target_m = (
            scenario.run.start_md_m
            - coordinator.procedure_profile.off_bottom_clearance_m
        )
        required_pipe_m = max(
            trip_target_m - coordinator.rig.inventory.bha_length_m,
            0.0,
        )
        cumulative_pipe_m = 0.0
        expected_trip_stands = 0
        for stand in coordinator.rig.inventory.stands.values():
            if cumulative_pipe_m >= required_pipe_m - 1.0e-9:
                break
            cumulative_pipe_m += stand.length_m
            expected_trip_stands += 1
        connection_hole_depths: list[float] = []
        while not coordinator.rig.state.terminal:
            action = coordinator.rig.current_activity
            step = coordinator.step()
            if action is not None and action.activity == "trip_in":
                self.assertAlmostEqual(step.physical_state.hole_depth_m, 300.0, places=8)
            if action is not None and action.activity == "trip_out":
                self.assertAlmostEqual(step.physical_state.hole_depth_m, 360.0, places=8)
            if (
                action is not None
                and action.activity == "connection"
                and action.name == "acquire_stand"
            ):
                connection_hole_depths.append(step.physical_state.hole_depth_m)
            if action is not None and action.name == "set_slips":
                self.assertLessEqual(
                    abs(step.physical_state.string_feed_velocity_m_per_s),
                    coordinator.procedure_profile.stationary_velocity_tolerance_m_per_s,
                )
        result = coordinator.result()
        lower_stand_events = [
            event
            for event in result.ground_truth_events
            if event.activity == "trip_in" and event.activity_phase == "lower_stand"
        ]
        self.assertEqual(len(lower_stand_events), expected_trip_stands)
        bha_lower_events = [
            event
            for event in result.ground_truth_events
            if event.activity == "trip_in" and event.activity_phase == "lower_bha"
        ]
        self.assertGreaterEqual(len(bha_lower_events), 2)
        self.assertEqual(result.rig_state.connected_length_m, 0.0)
        self.assertFalse(result.rig_state.inventory.bha_connected)
        self.assertEqual(result.rig_state.connection_topology, "surface_no_string")
        self.assertTrue(all(location == "setback" for location in result.rig_state.inventory.locations.values()))
        self.assertAlmostEqual(result.physical_state.hole_depth_m, 360.0, places=8)
        # The first partial stand arrives near bottom with only its remaining
        # block travel available. Connections are therefore geometry-driven at
        # the lower block limit, then full stand travel resumes after reset.
        self.assertEqual(len({round(depth, 2) for depth in connection_hole_depths}), 2)
        drilling_ends: set[float] = set()
        cumulative_md_m = scenario.run.start_md_m
        for event in result.ground_truth_events:
            if event.activity != "drilling" or event.activity_phase != "drill_ahead":
                continue
            assert event.drilled_footage_m is not None
            cumulative_md_m += event.drilled_footage_m
            if cumulative_md_m < scenario.run.end_md_m - 1.0e-7:
                drilling_ends.add(round(cumulative_md_m, 8))
        self.assertEqual(
            {round(depth, 8) for depth in connection_hole_depths},
            drilling_ends,
        )
        phases = [
            event.activity_phase
            for event in result.ground_truth_events
            if event.activity == "connection"
        ]
        expected_order = [
            "set_slips", "transfer_to_slips", "break_out",
            "raise_top_drive_clear", "acquire_stand", "align_stand", "spin_in_top",
            "make_up_top", "spin_in_bottom", "make_up_bottom", "transfer_to_hook",
            "release_slips", "pumps_up", "rotary_up", "re_zero_stabilize", "return_to_bottom", "establish_wob",
        ]
        # The final static survey also prepares and transfers the string into
        # slips, but does not make up another stand at TD.
        self.assertEqual(
            phases,
            expected_order * 2 + ["set_slips", "transfer_to_slips"],
        )
        work_pipe_phases = [
            event.activity_phase
            for event in result.ground_truth_events
            if event.activity == "work_pipe"
            and event.activity_phase in {"stop_feed", "work_up", "work_down"}
        ]
        self.assertEqual(work_pipe_phases, ["stop_feed", "work_up", "work_down"] * 3)
        self.assertTrue(any(sample.slips_set for sample in result.rig_telemetry))

    def test_single_and_triple_profiles_have_different_trip_cycle_counts(self) -> None:
        single = self._surface_start("generic_conventional_v1")
        triple = self._surface_start("precision_st1200_v1")
        single_result = single.run_until_terminal()
        triple_result = triple.run_until_terminal()
        single_cycles = sum(
            event.activity_phase == "lower_stand"
            for event in single_result.ground_truth_events
            if event.activity == "trip_in"
        )
        triple_cycles = sum(
            event.activity_phase == "lower_stand"
            for event in triple_result.ground_truth_events
            if event.activity == "trip_in"
        )
        self.assertGreater(single_cycles, 0)
        self.assertGreater(triple_cycles, 0)
        self.assertGreater(single_cycles, triple_cycles)

    def test_prepositioned_geometry_and_support_interlocks_are_explicit(self) -> None:
        with self.assertRaisesRegex(ValueError, "deployed length"):
            RigInitialization(
                mode="prepositioned_interval",
                prehistory_omitted=True,
                initial_bit_depth_m=101.0,
                initial_connected_length_m=102.0,
                initial_deployed_length_m=100.0,
                initial_block_position_m=10.0,
            )
        coordinator = self._surface_start("generic_conventional_v1")
        coordinator.rig.state.support_mode = "slips"
        coordinator.rig.state.slips_set = False
        with self.assertRaisesRegex(RuntimeError, "Slips support requires slips to be set"):
            coordinator.rig.assert_valid(coordinator.physical_state)

    def test_connection_makeup_torque_is_a_rig_limit_not_drilling_torque(self) -> None:
        coordinator = self._surface_start("generic_conventional_v1")
        coordinator.rig.procedure = replace(
            coordinator.rig.procedure,
            connection_makeup_torque_nm=(
                coordinator.rig.profile.maximum_connection_makeup_torque_nm + 1.0
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "make-up torque"):
            coordinator.rig._require_connection_torque_within_limit()

    @pytest.mark.release
    def test_block_limits_prevent_drilling_and_trip_pull_until_causal_reposition(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/substantial_trip_rig_first_example.json"))
        coordinator = run_scenario(scenario)
        saw_drill = saw_trip_pickup = saw_reposition = False
        while not coordinator.rig.state.terminal:
            action = coordinator.rig.current_activity
            assert action is not None
            before = coordinator.physical_state
            before_block = coordinator.rig.state.block_position_m
            step = coordinator.step()
            after_block = coordinator.rig.state.block_position_m
            if action.name == "drill_available_travel":
                saw_drill = True
                if step.physical_state.hole_depth_m > before.hole_depth_m + 1.0e-9:
                    self.assertLess(after_block, before_block + 1.0e-9)
                if before_block <= 1.0e-9:
                    self.assertAlmostEqual(step.physical_state.hole_depth_m, before.hole_depth_m, places=9)
            if action.name == "pick_up_trip_stand":
                saw_trip_pickup = True
                if before_block >= coordinator.rig_profile.block_travel_m - 1.0e-9:
                    self.assertAlmostEqual(step.physical_state.bit_depth_m, before.bit_depth_m, places=9)
            if action.name == "lower_top_drive_for_pickup":
                saw_reposition = True
                self.assertAlmostEqual(step.physical_state.bit_depth_m, before.bit_depth_m, places=9)
        result = coordinator.result()
        self.assertTrue(saw_drill)
        self.assertTrue(saw_trip_pickup)
        self.assertTrue(saw_reposition)
        rows = surface_records(result)
        self.assertIn(rows[-1]["activity"], {"terminal", "laydown_bha"})
        self.assertEqual(rows[-1]["bit_depth_m"], 0.0)
        self.assertEqual(result.physical_state.external_reaction_torque_nm, 0.0)

    @pytest.mark.release
    def test_static_survey_work_pipe_keeps_circulation_and_settles_off_bottom(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/substantial_trip_rig_first_example.json"))
        result = run_scenario(
            scenario,
            record_privileged_dynamics=True,
        ).run_until_terminal()
        work_up_events = [
            event
            for event in result.ground_truth_events
            if event.activity == "work_pipe" and event.activity_phase == "work_up"
        ]
        work_down_events = [
            event
            for event in result.ground_truth_events
            if event.activity == "work_pipe" and event.activity_phase == "work_down"
        ]
        self.assertEqual(len(work_up_events), len(work_down_events))
        self.assertGreaterEqual(len(work_up_events), 1)
        work_rows = [
            row
            for row in result.privileged_dynamics
            if row.activity == "work_pipe"
            and row.activity_phase in {"stop_feed", "work_up", "work_down"}
        ]
        self.assertTrue(work_rows)
        self.assertTrue(all(row.circulation_path_connected for row in work_rows))
        dynamics = scenario.rig_profile.machinery_dynamics
        assert dynamics is not None
        self.assertTrue(
            all(
                abs(row.actual_pump_spm - scenario.procedure_profile.pump_speed_command_spm)
                <= dynamics.pump_operating_target_max_deviation_spm + 0.1
                for row in work_rows
            )
        )
        # Operating variation is machinery state. It is not reset merely
        # because drilling renamed its axial operation to work-pipe.
        self.assertGreater(len({row.pump_operating_deviation_spm for row in work_rows}), 5)
        self.assertGreater(len({row.rotary_operating_deviation_rpm for row in work_rows}), 5)
        # Work pipe does not clear a valid operator zero.  DIFP remains the
        # current SPP less that frozen reference while circulation remains
        # connected; pressure evolution is not hidden by a phase label.
        self.assertTrue(all(row.difp_valid for row in work_rows))
        self.assertTrue(all(row.differential_pressure_kpa is not None for row in work_rows))
        # Returning to bottom and tagging bottom are contiguous drilling
        # approach phases, not hidden pump-down/pump-up cycles caused by a
        # renamed procedure action.
        approach_rows = [
            row
            for row in result.privileged_dynamics
            if row.activity_phase in {"tag_bottom", "return_to_bottom"}
        ]
        self.assertTrue(approach_rows)
        self.assertTrue(
            all(
                abs(row.commanded_pump_spm - scenario.procedure_profile.pump_speed_command_spm)
                <= 1.0e-9
                for row in approach_rows
            )
        )
        by_timestamp = {row.timestamp: row for row in result.privileged_dynamics}
        for event in work_up_events:
            endpoint = by_timestamp[event.end_time]
            self.assertAlmostEqual(
                endpoint.block_position_m,
                scenario.rig_profile.block_travel_m,
                places=6,
            )
            self.assertLessEqual(
                abs(endpoint.block_velocity_m_per_s),
                scenario.procedure_profile.stationary_velocity_tolerance_m_per_s,
            )
        for event in work_down_events:
            endpoint = by_timestamp[event.end_time]
            self.assertAlmostEqual(
                endpoint.hole_depth_m - endpoint.bit_depth_m,
                scenario.procedure_profile.off_bottom_clearance_m,
                places=6,
            )
            self.assertLessEqual(
                endpoint.wob_n,
                scenario.procedure_profile.off_bottom_wob_tolerance_n,
            )
            self.assertLessEqual(
                abs(endpoint.block_velocity_m_per_s),
                scenario.procedure_profile.stationary_velocity_tolerance_m_per_s,
            )
        event_names = [
            (event.activity, event.activity_phase)
            for event in result.ground_truth_events
        ]
        work_down_indices = [
            index
            for index, value in enumerate(event_names)
            if value == ("work_pipe", "work_down")
        ]
        for down_index in work_down_indices:
            first_survey_index = next(
                index
                for index in range(down_index + 1, len(event_names))
                if event_names[index][0] == "survey"
            )
            self.assertEqual(event_names[first_survey_index], ("survey", "settle"))
            self.assertIn(
                ("work_pipe", "stop_block"),
                event_names[down_index + 1 : first_survey_index],
            )
            self.assertEqual(
                event_names[first_survey_index - 2 : first_survey_index],
                [
                    ("connection", "set_slips"),
                    ("connection", "transfer_to_slips"),
                ],
            )

    @pytest.mark.release
    def test_100m_continuity_example_repeats_connections_and_work_pipe_cycles(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/substantial_trip_100m_drilling_example.json")
        )
        result = run_scenario(
            scenario,
            record_privileged_dynamics=True,
        ).run_until_terminal()
        self.assertAlmostEqual(result.physical_state.hole_depth_m, 700.0, places=8)
        self.assertAlmostEqual(
            result.physical_state.hole_depth_m - scenario.run.start_md_m,
            100.0,
            places=8,
        )
        connections = [
            event
            for event in result.ground_truth_events
            if event.activity == "connection" and event.activity_phase == "break_out"
        ]
        surveys = [
            event
            for event in result.ground_truth_events
            if event.activity == "survey" and event.activity_phase == "acquire"
        ]
        work_up = [
            event
            for event in result.ground_truth_events
            if event.activity == "work_pipe" and event.activity_phase == "work_up"
        ]
        work_down = [
            event
            for event in result.ground_truth_events
            if event.activity == "work_pipe" and event.activity_phase == "work_down"
        ]
        self.assertGreaterEqual(len(connections), 3)
        self.assertGreaterEqual(len(surveys), 2)
        self.assertEqual(len(work_up), len(surveys))
        self.assertEqual(len(work_down), len(surveys))
        states = result.privileged_dynamics
        self.assertTrue(
            all(next_state.hole_depth_m + 1.0e-9 >= state.hole_depth_m for state, next_state in zip(states, states[1:]))
        )
        self.assertTrue(
            all(state.bit_depth_m <= state.hole_depth_m + 1.0e-6 for state in states)
        )
        self.assertTrue(
            all(
                -1.0e-9 <= row.block_position_m <= scenario.rig_profile.block_travel_m + 1.0e-9
                for row in result.privileged_dynamics
            )
        )
        self.assertEqual(result.rig_state.connected_length_m, 0.0)
        self.assertFalse(result.rig_state.inventory.bha_connected)
        self.assertTrue(all(location == "setback" for location in result.rig_state.inventory.locations.values()))
        self.assertEqual(result.physical_state.bit_depth_m, 0.0)
        self.assertEqual(result.physical_state.external_reaction_torque_nm, 0.0)

        # Every exported support state is the same boundary condition that
        # produced its hook-load solution: no one-second topology lead/lag.
        for row in states:
            if row.support_mode == "slips":
                self.assertAlmostEqual(row.string_hookload_n, 0.0, places=8)

            # Privileged pressure terms include the low-order storage/venting
            # remainder. Together they describe the same state as SPP even
            # while a mechanically open circulation path is bleeding down.
            self.assertAlmostEqual(
                row.standpipe_pressure_kpa,
                row.hydraulic_surface_loss_kpa
                + row.hydraulic_string_loss_kpa
                + row.hydraulic_bha_loss_kpa
                + row.hydraulic_motor_loss_kpa
                + row.hydraulic_bit_loss_kpa
                + row.hydraulic_annulus_loss_kpa
                + row.hydraulic_additional_loss_kpa
                + row.hydraulic_storage_correction_kpa,
                places=8,
            )

        # Trip handling exposes stand identity; drilling facts expose drilling
        # interval identity. Neither reuses a stale generic joint number.
        trip_in_lowered = [
            event
            for event in result.ground_truth_events
            if event.activity == "trip_in" and event.activity_phase == "lower_stand"
        ]
        self.assertTrue(trip_in_lowered)
        self.assertTrue(all(event.stand_id is not None for event in trip_in_lowered))
        self.assertTrue(all(event.joint_number is None for event in trip_in_lowered))
        self.assertEqual(
            len({event.stand_id for event in trip_in_lowered}),
            len(trip_in_lowered),
        )
        drill_events = [
            event
            for event in result.ground_truth_events
            if event.activity == "drilling" and event.activity_phase == "drill_ahead"
        ]
        self.assertTrue(drill_events)
        self.assertTrue(
            all(
                event.drilling_interval_id is not None
                and event.joint_number is not None
                and event.joint_length_m == event.drilled_footage_m
                and event.stand_id is not None
                for event in drill_events
            )
        )
        trip_out_removed = [
            event
            for event in result.ground_truth_events
            if event.activity == "trip_out" and event.activity_phase == "rack_stand"
        ]
        self.assertTrue(trip_out_removed)
        self.assertTrue(all(event.stand_id is not None for event in trip_out_removed))
        self.assertTrue(all(event.joint_number is None for event in trip_out_removed))

        work_rotary = [
            row
            for row in states
            if row.activity == "work_pipe"
            and row.activity_phase in {"work_up", "work_down"}
            and row.actual_surface_rpm > 50.0
        ]
        self.assertTrue(work_rotary)
        self.assertTrue(all(row.rotational_drag_torque_nm > 0.0 for row in work_rotary))
        self.assertTrue(all(row.surface_torque_nm != 0.0 for row in work_rotary))
        stop_feed_rotary = [
            row
            for row in states
            if row.activity == "work_pipe"
            and row.activity_phase == "stop_feed"
            and row.actual_surface_rpm > 50.0
            and row.rotational_drag_torque_nm > 1.0
        ]
        self.assertTrue(stop_feed_rotary)
        # The on-bottom bit reaction may disappear at this boundary, but the
        # already-rotating connected string has a current T&D drag reaction in
        # the same physical state. There is no one-tick zero-torque hole.
        self.assertTrue(
            all(abs(row.surface_torque_nm) > 1.0 for row in stop_feed_rotary)
        )
        # The rotary actuator's one-pass staged solve is explicit: sampled
        # drive torque equals applied reaction plus inertia, not a direct
        # activity-specific torque curve.
        self.assertTrue(
            all(
                abs(
                    row.surface_torque_nm
                    - row.rotary_applied_reaction_torque_nm
                    - row.rotary_inertial_torque_nm
                    - row.rotary_staged_load_adjustment_torque_nm
                )
                <= 1.0e-6
                for row in states
            )
        )

    @pytest.mark.release
    def test_long_run_difp_settles_then_operating_targets_vary_causally(self) -> None:
        """DIFP zeroing and steady variability remain physical, not export noise."""

        scenario = load_scenario(
            bundled_data_path("examples/substantial_trip_100m_drilling_example.json")
        )
        result = run_scenario(scenario, record_privileged_dynamics=True).run_until_terminal()
        rows = result.privileged_dynamics

        captures = [
            row
            for previous, row in zip(rows, rows[1:])
            if not previous.difp_valid and row.difp_valid
        ]
        self.assertGreaterEqual(len(captures), 1)
        for capture in captures:
            self.assertFalse(capture.on_bottom)
            self.assertLessEqual(capture.wob_n, scenario.procedure_profile.off_bottom_wob_tolerance_n)
            self.assertLessEqual(
                abs(capture.standpipe_pressure_rate_kpa_per_s),
                scenario.hydraulic.difp_baseline_spp_rate_tolerance_kpa_per_s,
            )
            self.assertEqual(capture.differential_pressure_kpa, 0.0)

        # Tagging bottom keeps the same comparable hydraulic zero; a label
        # transition alone is not an invalidation event.
        tagged = [
            row
            for row in rows
            if row.activity == "drilling" and row.activity_phase == "tag_bottom"
        ]
        self.assertTrue(tagged)
        self.assertTrue(any(row.difp_valid for row in tagged))

        steady = [
            row
            for row in rows
            if (
                row.activity == "drilling"
                and row.activity_phase == "drill_ahead"
                and row.actual_pump_spm > 100.0
                and row.actual_surface_rpm > 50.0
            )
        ]
        self.assertGreater(len(steady), 100)
        dynamics = scenario.rig_profile.machinery_dynamics
        assert dynamics is not None

        pump_deviation = [row.pump_operating_deviation_spm for row in steady]
        rotary_deviation = [row.rotary_operating_deviation_rpm for row in steady]
        self.assertGreater(len(set(pump_deviation)), 10)
        self.assertGreater(len(set(rotary_deviation)), 10)
        self.assertLessEqual(
            max(abs(value) for value in pump_deviation),
            dynamics.pump_operating_target_max_deviation_spm + 1.0e-9,
        )
        self.assertLessEqual(
            max(abs(value) for value in rotary_deviation),
            dynamics.rotary_operating_target_max_deviation_rpm + 1.0e-9,
        )

        def lag_one_autocorrelation(values: list[float]) -> float:
            average = sum(values) / len(values)
            denominator = sum((value - average) ** 2 for value in values)
            return sum(
                (values[index] - average) * (values[index + 1] - average)
                for index in range(len(values) - 1)
            ) / denominator

        self.assertGreater(lag_one_autocorrelation(pump_deviation), 0.5)
        self.assertGreater(lag_one_autocorrelation(rotary_deviation), 0.5)
        self.assertGreater(len({row.flow_rate_m3_per_min for row in steady}), 10)
        self.assertGreater(len({row.standpipe_pressure_kpa for row in steady}), 10)

        final_drilling_row = steady[-1]
        self.assertAlmostEqual(final_drilling_row.hole_depth_m, 700.0, places=8)
        # The final target clipping must not turn normal bit-rock penetration
        # into an artificial near-zero EDR ROP sample.
        self.assertGreater(final_drilling_row.rop_m_per_hr, 100.0)

    @pytest.mark.release
    def test_work_pipe_cycle_count_is_profile_controlled(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/substantial_trip_rig_first_example.json"))
        no_work_profile = replace(scenario.procedure_profile, work_pipe_cycles_before_survey=0)
        no_work_result = run_scenario(
            replace(scenario, procedure_profile=no_work_profile)
        ).run_until_terminal()
        self.assertFalse(
            any(
                event.activity == "work_pipe"
                and event.activity_phase in {"work_up", "work_down"}
                for event in no_work_result.ground_truth_events
            )
        )

        two_cycle_profile = replace(scenario.procedure_profile, work_pipe_cycles_before_survey=2)
        two_cycle_result = run_scenario(
            replace(scenario, procedure_profile=two_cycle_profile)
        ).run_until_terminal()
        survey_count = sum(
            event.activity == "survey" and event.activity_phase == "acquire"
            for event in two_cycle_result.ground_truth_events
        )
        work_up_count = sum(
            event.activity == "work_pipe" and event.activity_phase == "work_up"
            for event in two_cycle_result.ground_truth_events
        )
        work_down_count = sum(
            event.activity == "work_pipe" and event.activity_phase == "work_down"
            for event in two_cycle_result.ground_truth_events
        )
        self.assertGreaterEqual(survey_count, 1)
        self.assertEqual(work_up_count, survey_count * 2)
        self.assertEqual(work_down_count, survey_count * 2)

    def test_circulation_dependent_survey_keeps_flow_until_acquisition(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/mud_pulse_qpsk_reference.json"))
        result = run_prepositioned_fixture(
            scenario,
            record_privileged_dynamics=True,
        ).run_until_terminal()
        survey_rows = [
            row
            for row in result.privileged_dynamics
            if row.activity == "survey"
            and row.activity_phase in {"rotary_down", "settle", "acquire"}
        ]
        self.assertTrue(survey_rows)
        self.assertFalse(
            any(
                event.activity == "survey" and event.activity_phase == "pumps_down"
                for event in result.ground_truth_events
            )
        )
        self.assertTrue(
            all(row.circulation_path_connected for row in survey_rows)
        )
        self.assertTrue(
            all(
                row.actual_pump_spm > 0.0
                and row.flow_rate_m3_per_min > 0.0
                and row.standpipe_pressure_kpa > 0.0
                for row in survey_rows
            )
        )

    @pytest.mark.release
    def test_normal_generation_rejects_downhole_fixture_and_full_conversion_closes(self) -> None:
        fixture = load_scenario(
            bundled_data_path("examples/forge_78b_32_motor_vertical_reference.json")
        )
        with self.assertRaisesRegex(ValueError, "focused developer/calibration fixture"):
            run_scenario(fixture)

        full = full_operation_from_prepositioned_fixture(fixture)
        coordinator = run_scenario(full)
        self.assertEqual(coordinator.physical_state.bit_depth_m, 0.0)
        self.assertEqual(coordinator.rig.state.deployed_length_m, 0.0)
        self.assertFalse(coordinator.rig.inventory.bha_connected)
        self.assertEqual(coordinator.rig.current_activity.name, "pickup_bha")

        result = coordinator.run_until_terminal()
        self.assertEqual(result.ground_truth_events[0].activity, "pickup_bha")
        self.assertTrue(any(event.activity == "trip_in" for event in result.ground_truth_events))
        self.assertTrue(any(event.activity == "trip_out" for event in result.ground_truth_events))
        self.assertEqual(result.ground_truth_events[-1].activity, "laydown_bha")
        self.assertEqual(result.physical_state.bit_depth_m, 0.0)
        self.assertEqual(result.rig_state.deployed_length_m, 0.0)
        self.assertFalse(result.rig_state.inventory.bha_connected)
        self.assertEqual(result.physical_state.motor_torque_nm, 0.0)
        self.assertEqual(result.physical_state.motor_differential_pressure_kpa, 0.0)


if __name__ == "__main__":
    unittest.main()
