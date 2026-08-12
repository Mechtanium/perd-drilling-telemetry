"""Tests for compact field targets and the FORGE reference composition."""

from __future__ import annotations

import math
import json
from pathlib import Path
import sys
import unittest
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.field_reference import (
    FieldChannelTarget,
    SurveyTargetStation,
    compare_ideal_surface_to_field_target,
    compare_trajectory_to_survey,
    load_field_comparison_selection,
    load_field_channel_targets,
    load_reference_manifest,
    load_survey_comparison_targets,
    load_survey_targets,
)
from rig_telemetry_sim.reference_runner import run_reference_suite
from rig_telemetry_sim.resources import bundled_data_path
from rig_telemetry_sim.scenario import (
    full_operation_from_prepositioned_fixture,
    load_scenario,
    run_prepositioned_fixture,
    run_scenario,
)
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


class FieldReferenceTests(unittest.TestCase):
    def test_fast_reference_fixtures_convert_to_surface_start_before_generation(self) -> None:
        # Every compact downhole reference remains useful for fitting and fast
        # regression, but its full-operation counterpart must discard the
        # deployment state rather than treating the measured depth as a start.
        for name in (
            "forge_16a_build_hold_reference.json",
            "forge_16b_directional_reference.json",
            "forge_56_32_vertical_reference.json",
            "forge_58_32_vertical_reference.json",
            "forge_78b_32_motor_vertical_reference.json",
        ):
            fixture = load_scenario(bundled_data_path(f"examples/{name}"))
            full = full_operation_from_prepositioned_fixture(fixture)
            coordinator = run_scenario(full)
            self.assertEqual(coordinator.rig.initialization.mode, "full_operation")
            self.assertEqual(coordinator.physical_state.bit_depth_m, 0.0)
            self.assertEqual(coordinator.rig.state.deployed_length_m, 0.0)
            self.assertFalse(coordinator.rig.inventory.bha_connected)
            self.assertEqual(coordinator.rig.current_activity.name, "pickup_bha")

    @pytest.mark.release
    def test_forge_56_full_operation_reference_reaches_the_strip_through_rig_cycles(self) -> None:
        report = run_reference_suite(
            reference_ids=("forge_56_32_vertical",),
            execution_mode="full_operation",
        )
        item = report["references"][0]
        self.assertEqual(item["status"], "COMPLETE")
        self.assertEqual(item["reference_execution_mode"], "full_operation")
        self.assertGreater(item["physics_steps"], 2_000)
        self.assertEqual(item["telemetry"]["status"], "AVAILABLE")
        self.assertTrue(item["calibration_evaluation"]["in_sample"])

        # This is a release gate for documented in-sample calibration closure,
        # not a claim of independent field validation.  Only the three source
        # channels with resolved units/semantics are bundled for FORGE 56;
        # SPP, flow, RPM, and torque are deliberately not fabricated here.
        channels = {
            row["channel"]: row for row in item["telemetry"]["channels"]
        }
        self.assertEqual(channels.keys(), {"hookload_n", "wob_n", "rop_m_per_hr"})
        closure_bands = {
            "hookload_n": 10_000.0,
            "wob_n": 5_000.0,
            "rop_m_per_hr": 0.25,
        }
        for channel, tolerance in closure_bands.items():
            with self.subTest(channel=channel):
                row = channels[channel]
                self.assertGreater(row["simulated_count"], 2_000)
                self.assertAlmostEqual(
                    row["simulated_median"],
                    row["field"]["median"],
                    delta=tolerance,
                )

    def test_forge_target_is_compact_attributed_and_has_expected_station_count(self) -> None:
        targets = load_survey_targets(
            bundled_data_path("reference_data/forge_16a_build_hold_targets.json")
        )
        self.assertEqual(len(targets), 285)
        self.assertAlmostEqual(targets[0].md_m, 1779.1176)
        self.assertAlmostEqual(targets[-1].md_m, 3339.084)
        self.assertAlmostEqual(targets[0].inclination_rad, math.radians(1.99))
        # This is the known ft-to-m converted TVD of the first target station;
        # target rows are SI, not a hidden field-unit replay table.
        self.assertAlmostEqual(targets[0].tvd_m, 1778.770128)
        self.assertTrue(all(target.md_support_m > 0.0 for target in targets))
        comparison_targets = load_survey_comparison_targets(
            bundled_data_path("reference_data/forge_16a_build_hold_targets.json")
        )
        self.assertEqual(len(comparison_targets), 284)
        self.assertEqual(comparison_targets[0], targets[1])

    def test_calibration_profile_declares_effective_terms_as_calibrated(self) -> None:
        profile = json.loads(
            bundled_data_path("calibration/forge_16a_build_hold_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(profile["source_licence"], "CC BY 4.0")
        self.assertIn("CALIBRATED PROXY", profile["configuration_status"]["directional_drive"])
        self.assertEqual(
            profile["selected_interval"]["target_artifact"],
            "reference_data/forge_16a_build_hold_targets.json",
        )

    def test_comparison_uses_circular_azimuth_residual(self) -> None:
        calculator = MinimumCurvatureTrajectory()
        simulated = calculator.calculate(
            (
                DirectionalStation.from_degrees(
                    md_m=0.0, inclination_deg=10.0, azimuth_deg=1.0
                ),
                DirectionalStation.from_degrees(
                    md_m=30.0, inclination_deg=10.0, azimuth_deg=1.0
                ),
            )
        )
        station = simulated.stations[-1]
        target = SurveyTargetStation(
            md_m=30.0,
            inclination_rad=station.inclination_rad,
            azimuth_rad=math.radians(359.0),
            tvd_m=station.tvd_m,
            northing_m=station.northing_m,
            easting_m=station.easting_m,
            dogleg_severity_rad_per_m=station.dogleg_severity_rad_per_m,
            md_support_m=30.0,
        )
        comparison = compare_trajectory_to_survey(simulated, (target,))
        self.assertAlmostEqual(comparison.rows[0].azimuth_residual_deg, 2.0)
        self.assertAlmostEqual(comparison.azimuth_deg.maximum_absolute_error, 2.0)

    def test_forge_scenario_uses_effective_profiles_without_target_ingestion(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/forge_16a_build_hold_reference.json")
        )
        coordinator = run_prepositioned_fixture(scenario)
        self.assertEqual(
            coordinator.string_assembly.name,
            "forge-16a-effective-axial-assembly-v1",
        )
        self.assertEqual(
            coordinator.pdm_config.name,
            "forge-16a-effective-directional-drive-v1",
        )
        self.assertAlmostEqual(
            coordinator.actual_trajectory.stations[-1].md_m,
            scenario.run.start_md_m,
        )
        # The first actual point is an initial condition.  It is not a loaded
        # survey target table: subsequent trajectory truth is generated only
        # as the plant drills.
        self.assertEqual(len(coordinator.actual_trajectory.stations), 2)
        self.assertEqual(scenario.trajectory_record_interval_m, 30.0)
        self.assertAlmostEqual(
            scenario.torque_drag_config.rotational_friction_factor,
            0.35,
        )

    def test_forge_reference_prefix_is_deterministic(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/forge_16a_build_hold_reference.json")
        )
        snapshots = []
        for _ in range(2):
            coordinator = run_prepositioned_fixture(scenario)
            for _ in range(100):
                coordinator.step()
            state = coordinator.physical_state
            snapshots.append(
                (
                    state.hole_depth_m,
                    state.flow_rate_m3_per_min,
                    state.standpipe_pressure_kpa,
                    state.actual_inclination_rad,
                    state.actual_azimuth_rad,
                )
            )
        self.assertEqual(snapshots[0], snapshots[1])

    def test_manifest_registers_five_active_reference_cases(self) -> None:
        entries = load_reference_manifest(
            bundled_data_path("reference_data/reference_manifest.json")
        )
        self.assertEqual(len(entries), 5)
        self.assertEqual(
            {entry.role for entry in entries}, {"active_development", "active_reference"}
        )
        self.assertEqual(
            {entry.reference_id for entry in entries},
            {
                "forge_16a_build_hold",
                "forge_16b_directional",
                "forge_56_32_vertical",
                "forge_58_32_vertical",
                "forge_78b_32_motor_vertical",
            },
        )
        self.assertTrue(
            all("/tmp" not in entry.target_path for entry in entries)
        )

    def test_new_vertical_targets_preserve_missing_channels_instead_of_fabricating(self) -> None:
        forge_56 = load_field_channel_targets(
            bundled_data_path("reference_data/forge_56_32_vertical_targets.json")
        )
        forge_58 = load_field_channel_targets(
            bundled_data_path("reference_data/forge_58_32_vertical_targets.json")
        )
        self.assertEqual({target.channel for target in forge_56}, {"hookload_n", "wob_n", "rop_m_per_hr"})
        self.assertNotIn("wob_n", {target.channel for target in forge_58})
        with self.assertRaisesRegex(ValueError, "no machine-readable survey"):
            load_survey_targets(
                bundled_data_path("reference_data/forge_58_32_vertical_targets.json")
            )

    def test_16a_generated_selector_excludes_build_rows_from_hold_summary(self) -> None:
        selection = load_field_comparison_selection(
            bundled_data_path("reference_data/forge_16a_build_hold_targets.json")
        )
        self.assertTrue(selection.on_bottom)
        self.assertAlmostEqual(selection.minimum_hole_depth_m, 2486.2536)
        target = FieldChannelTarget(
            channel="rop_m_per_hr",
            unit="m/h",
            count=1,
            minimum=2.0,
            p05=2.0,
            median=2.0,
            p95=2.0,
            maximum=2.0,
        )

        class Observation:
            def __init__(self, depth: float, rop: float) -> None:
                self.hole_depth_m = depth
                self.rop_m_per_hr = rop
                self.on_bottom = True

        comparison = compare_ideal_surface_to_field_target(
            (Observation(2400.0, 99.0), Observation(2600.0, 2.0)),
            (target,),
            selection=selection,
        )[0]
        self.assertEqual(comparison.simulated_count, 1)
        self.assertEqual(comparison.simulated_median, 2.0)

    def test_16b_target_has_exact_selected_survey_stations_and_active_scenario_has_profile(self) -> None:
        targets = load_survey_targets(
            bundled_data_path("reference_data/forge_16b_directional_targets.json")
        )
        self.assertEqual(len(targets), 13)
        self.assertAlmostEqual(targets[0].md_m, 2636.52)
        self.assertAlmostEqual(targets[-1].md_m, 2727.96)
        scenario = load_scenario(
            bundled_data_path("examples/forge_16b_directional_reference.json")
        )
        self.assertEqual(scenario.equipment_profile, "default")
        self.assertNotEqual(
            scenario.well_plan.stations[-1].inclination_rad,
            targets[-1].inclination_rad,
        )

    def test_56_profile_is_explicit_effective_equipment_not_a_new_physics_engine(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/forge_56_32_vertical_reference.json")
        )
        coordinator = run_prepositioned_fixture(scenario)
        self.assertEqual(
            coordinator.string_assembly.name,
            "forge-56-effective-axial-assembly-v1",
        )
        self.assertIsNone(coordinator.torque_drag_model)

    def test_vertical_motor_reference_uses_pdm_without_directional_steering(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/forge_78b_32_motor_vertical_reference.json")
        )
        targets = {
            target.channel: target
            for target in load_field_channel_targets(
                bundled_data_path("reference_data/forge_78b_32_motor_vertical_targets.json")
            )
        }
        coordinator = run_prepositioned_fixture(scenario)
        self.assertFalse(scenario.directional_enabled)
        self.assertTrue(scenario.pdm_enabled)
        self.assertEqual(scenario.run.section, "vertical")
        self.assertIsNone(coordinator.torque_drag_model)
        self.assertEqual(targets["rop_m_per_hr"].count, 84)
        self.assertLess(targets["rop_m_per_hr"].minimum, 0.1)
        self.assertGreater(targets["rop_m_per_hr"].maximum, 80.0)
        self.assertAlmostEqual(
            targets["differential_pressure_kpa"].median,
            1_184.588250539256,
        )
        self.assertAlmostEqual(
            targets["motor_torque_nm"].median,
            442.5909700534139,
        )
        self.assertEqual(
            coordinator.pdm_config.name,
            "forge-78b-effective-motor-drive-v1",
        )

    @pytest.mark.release
    def test_forge_78b_motor_load_enters_spp_and_returns_to_an_operator_zero(self) -> None:
        """The motor path is a pressure-budget mechanism, not DIFP scaling."""

        scenario = load_scenario(
            bundled_data_path("examples/forge_78b_32_motor_vertical_reference.json")
        )
        result = run_prepositioned_fixture(
            scenario,
            record_privileged_dynamics=True,
        ).run_until_terminal()
        states = result.privileged_dynamics
        loaded = [
            state
            for state in states
            if (
                state.difp_valid
                and state.on_bottom
                and state.motor_differential_pressure_kpa > 0.0
            )
        ]
        self.assertGreater(len(loaded), 100)
        simulated_difp_median = sorted(
            state.differential_pressure_kpa for state in loaded
        )[len(loaded) // 2]
        simulated_motor_dp_median = sorted(
            state.motor_differential_pressure_kpa for state in loaded
        )[len(loaded) // 2]
        self.assertGreater(simulated_difp_median, 1_000.0)
        self.assertGreater(simulated_motor_dp_median, 1_000.0)
        self.assertAlmostEqual(
            simulated_difp_median,
            1_184.588250539256,
            delta=100.0,
        )

        # Use the immediately preceding loaded state rather than the first
        # startup sample: SPP storage can still be approaching its target when
        # mechanical load first appears.
        unloaded_index = next(
            index
            for index, state in enumerate(states)
            if (
                state.difp_valid
                and not state.on_bottom
                and state.motor_differential_pressure_kpa == 0.0
                and any(
                    prior.difp_valid
                    and prior.on_bottom
                    and prior.motor_differential_pressure_kpa > 0.0
                    for prior in states[:index]
                )
            )
        )
        first_loaded = next(
            state
            for state in reversed(states[:unloaded_index])
            if (
                state.difp_valid
                and state.on_bottom
                and state.motor_differential_pressure_kpa > 0.0
            )
        )
        unloaded_after_load = states[unloaded_index]
        self.assertLess(
            unloaded_after_load.standpipe_pressure_kpa,
            first_loaded.standpipe_pressure_kpa,
        )
        # Pump/flow ramp-down makes the first unloaded state a physical
        # transition, not a procedural DIFP erasure. Once flow settles, the
        # frozen operator zero leaves only ordinary pump/flow variation.
        settled_unloaded = next(
            state
            for state in states[unloaded_index:]
            if (
                state.difp_valid
                and not state.on_bottom
                and state.motor_differential_pressure_kpa == 0.0
                and abs(state.standpipe_pressure_rate_kpa_per_s)
                <= scenario.hydraulic.difp_baseline_spp_rate_tolerance_kpa_per_s
            )
        )
        self.assertLess(abs(settled_unloaded.differential_pressure_kpa or 0.0), 100.0)

    @pytest.mark.release
    def test_forge_78b_full_operation_reaches_motor_strip_from_surface(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/forge_78b_32_full_operation_reference.json")
        )
        coordinator = run_scenario(scenario, record_privileged_dynamics=True)
        self.assertEqual(coordinator.physical_state.bit_depth_m, 0.0)
        self.assertEqual(coordinator.rig.state.deployed_length_m, 0.0)
        self.assertEqual(coordinator.rig.current_activity.name, "pickup_bha")

        result = coordinator.run_until_terminal()
        self.assertEqual(result.ground_truth_events[0].activity, "pickup_bha")
        self.assertTrue(any(event.activity == "trip_in" for event in result.ground_truth_events))
        loaded = [
            state
            for state in result.privileged_dynamics
            if state.on_bottom and state.rop_m_per_hr > 0.0
        ]
        self.assertGreater(len(loaded), 100)
        motor_dp_median = sorted(
            state.motor_differential_pressure_kpa for state in loaded
        )[len(loaded) // 2]
        motor_torque_median = sorted(
            state.motor_torque_nm for state in loaded
        )[len(loaded) // 2]
        # The quasi-steady pressure solve preserves the calibrated loaded
        # plateau while allowing causal WOB/flow variation below it instead
        # of forcing every loaded row to the peak target.
        self.assertAlmostEqual(
            max(state.motor_differential_pressure_kpa for state in loaded),
            1_178.37,
            delta=20.0,
        )
        self.assertAlmostEqual(
            max(state.motor_torque_nm for state in loaded),
            440.25,
            delta=5.0,
        )
        self.assertLessEqual(motor_dp_median, 1_178.37 + 20.0)
        self.assertLessEqual(motor_torque_median, 440.25 + 5.0)

        # `stop_feed` stops penetration authorization, not the measured
        # hydraulic or rotary load. The frozen operator zero remains valid
        # while the bit/PDM still carries WOB, then the next physical pickup
        # resolves the current unloaded rotary reaction in that same sample.
        stop_feed = next(
            state
            for state in result.privileged_dynamics
            if (
                state.activity == "work_pipe"
                and state.activity_phase == "stop_feed"
                and state.wob_n > 1_000.0
                and state.motor_differential_pressure_kpa > 1_000.0
            )
        )
        self.assertTrue(stop_feed.difp_valid)
        self.assertGreater(stop_feed.differential_pressure_kpa or 0.0, 1_000.0)

        first_unloaded = next(
            state
            for state in result.privileged_dynamics
            if (
                state.timestamp > stop_feed.timestamp
                and state.activity == "work_pipe"
                and state.activity_phase == "work_up"
                and state.wob_n <= 1.0e-9
                and state.motor_torque_nm == 0.0
                and state.motor_differential_pressure_kpa == 0.0
            )
        )
        self.assertTrue(first_unloaded.difp_valid)
        self.assertLess(
            first_unloaded.standpipe_pressure_kpa,
            stop_feed.standpipe_pressure_kpa,
        )
        self.assertLess(
            first_unloaded.differential_pressure_kpa or 0.0,
            stop_feed.differential_pressure_kpa or 0.0,
        )
        self.assertAlmostEqual(
            first_unloaded.surface_torque_nm,
            (
                first_unloaded.rotary_applied_reaction_torque_nm
                + first_unloaded.rotary_inertial_torque_nm
                + first_unloaded.rotary_staged_load_adjustment_torque_nm
            ),
            places=8,
        )
        self.assertLess(
            abs(first_unloaded.surface_torque_nm),
            abs(stop_feed.surface_torque_nm) * 0.1,
        )
        self.assertEqual(result.ground_truth_events[-1].activity, "laydown_bha")
        self.assertEqual(result.physical_state.bit_depth_m, 0.0)
        self.assertEqual(result.rig_state.deployed_length_m, 0.0)
