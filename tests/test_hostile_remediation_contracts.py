from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace
from datetime import timedelta
from hashlib import sha256
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
import pytest
from unittest.mock import patch
import xml.etree.ElementTree as ElementTree

from rig_telemetry_sim import (
    export_run_result,
    load_scenario,
    run_scenario,
)
from rig_telemetry_sim.calibration import validate_calibration_ledger
from rig_telemetry_sim.models import IdealSurfaceValues, PipeJoint
from rig_telemetry_sim.planning import generate_physical_pipe_tally
from rig_telemetry_sim.reference_runner import run_reference_suite
from rig_telemetry_sim.resources import bundled_data_path
from rig_telemetry_sim.scenario import (
    full_operation_from_prepositioned_fixture,
    scenario_from_mapping,
)
from rig_telemetry_sim.sensors import ReferenceSurfaceSensor, SurfaceSensorConfig
from rig_telemetry_sim.simulation import (
    SimulationCoordinator,
    build_generated_run_context,
    build_run_context,
)
from rig_telemetry_sim.physics.torque_drag import TorqueDragInput, TorqueDragMode
from rig_telemetry_sim.trajectory import DirectionalStation, WellPlan


def _example(name: str):
    return load_scenario(bundled_data_path(f"examples/{name}"))


def _compact_directional_full_operation():
    fixture = _example("build_and_hold_reference.json")
    shortened = replace(fixture, run=replace(fixture.run, end_md_m=105.0))
    return full_operation_from_prepositioned_fixture(shortened)


def _compact_high_angle_full_operation():
    fixture = _example("build_and_hold_reference.json")
    inclination = math.radians(65.0)
    azimuth = math.radians(90.0)
    plan = WellPlan(
        name="synthetic-65deg-contract-plan",
        stations=(
            DirectionalStation(0.0, inclination, azimuth, source_id="ASSUMED"),
            DirectionalStation(605.0, inclination, azimuth, source_id="ASSUMED"),
        ),
        source_id="ASSUMED",
    )
    compact = replace(
        fixture,
        name="synthetic-65deg-contract-full-operation",
        run=replace(fixture.run, start_md_m=600.0, end_md_m=605.0),
        well_plan=plan,
        schedule=replace(
            fixture.schedule,
            drilling_set_down_distance_command_m=0.02,
        ),
        torque_drag_config=replace(
            fixture.torque_drag_config,
            axial_friction_factor=0.001,
        ),
        axial=replace(fixture.axial, max_hookload_n=260_000.0),
        rig_profile=replace(fixture.rig_profile, maximum_hookload_n=500_000.0),
        assume_existing_hole_follows_plan=True,
    )
    return full_operation_from_prepositioned_fixture(compact)


class AuthoritativeTallyAndIdentityTests(unittest.TestCase):
    def test_run_context_never_replaces_an_authoritative_physical_tally(self) -> None:
        scenario = _example("substantial_trip_100m_drilling_example.json")
        supplied = (
            PipeJoint(
                scenario.run.well_id,
                scenario.run.run_id,
                scenario.run.job_number,
                scenario.run.section,
                1,
                11.125,
                0.0,
                11.125,
                False,
                joint_id="ODD-JOINT-A",
            ),
            PipeJoint(
                scenario.run.well_id,
                scenario.run.run_id,
                scenario.run.job_number,
                scenario.run.section,
                2,
                8.875,
                11.125,
                20.0,
                True,
                joint_id="ODD-JOINT-B",
            ),
        )
        with patch(
            "rig_telemetry_sim.simulation.generate_physical_pipe_tally"
        ) as sampler:
            context = build_run_context(scenario.run, supplied, scenario.settings)
        sampler.assert_not_called()
        self.assertEqual(context.pipe_joints, supplied)
        self.assertEqual(context.pipe_tally_source, "user_supplied")
        self.assertEqual(context.pipe_length_distribution, "user_supplied")
        self.assertIsNone(context.pipe_length_mean_m)
        self.assertEqual(
            sha256(repr(context.pipe_joints).encode("utf-8")).hexdigest(),
            sha256(repr(supplied).encode("utf-8")).hexdigest(),
        )

    def test_generated_context_samples_once_then_preserves_exact_values(self) -> None:
        scenario = _example("substantial_trip_100m_drilling_example.json")
        with patch(
            "rig_telemetry_sim.simulation.generate_physical_pipe_tally",
            wraps=generate_physical_pipe_tally,
        ) as sampler:
            generated = build_generated_run_context(
                scenario.run,
                scenario.settings,
                stand_joint_count=scenario.rig_profile.stand_joint_count,
            )
        self.assertEqual(sampler.call_count, 1)
        with patch(
            "rig_telemetry_sim.simulation.generate_physical_pipe_tally"
        ) as forbidden_resample:
            snapshot = build_run_context(
                scenario.run,
                generated.pipe_joints,
                scenario.settings,
                pipe_tally_source="generated_synthetic",
            )
        forbidden_resample.assert_not_called()
        self.assertEqual(snapshot.pipe_joints, generated.pipe_joints)
        self.assertEqual(snapshot.pipe_tally_source, "generated_synthetic")

    def test_generated_physical_tally_is_seeded_bounded_and_grouped_exactly(self) -> None:
        scenario = _example("substantial_trip_100m_drilling_example.json")
        first = generate_physical_pipe_tally(
            scenario.run,
            seed=1201,
            required_pipe_length_m=750.0,
            stand_joint_count=3,
            maximum_stand_length_m=scenario.rig_profile.block_travel_m,
        )
        replay = generate_physical_pipe_tally(
            scenario.run,
            seed=1201,
            required_pipe_length_m=750.0,
            stand_joint_count=3,
            maximum_stand_length_m=scenario.rig_profile.block_travel_m,
        )
        changed = generate_physical_pipe_tally(
            scenario.run,
            seed=1202,
            required_pipe_length_m=750.0,
            stand_joint_count=3,
            maximum_stand_length_m=scenario.rig_profile.block_travel_m,
        )
        self.assertEqual(first, replay)
        self.assertNotEqual(
            [joint.joint_length_m for joint in first],
            [joint.joint_length_m for joint in changed],
        )
        self.assertTrue(
            all(
                0.75 * scenario.run.pipe_length_m
                <= joint.joint_length_m
                <= 1.25 * scenario.run.pipe_length_m
                for joint in first
            )
        )
        for start in range(0, len(first), 3):
            group = first[start : start + 3]
            self.assertLessEqual(
                sum(joint.joint_length_m for joint in group),
                scenario.rig_profile.block_travel_m + 1.0e-9,
            )
            self.assertLessEqual(sum(joint.planned_survey for joint in group), 1)

    @pytest.mark.release
    def test_one_tally_owns_inventory_stands_intervals_and_final_partial_footage(self) -> None:
        scenario = _example("substantial_trip_100m_drilling_example.json")
        coordinator = run_scenario(scenario)
        inventory = coordinator.rig.inventory
        tally_by_id = {joint.joint_id: joint for joint in scenario.pipe_joints}
        inventory_joint_ids: list[str] = []
        for stand in inventory.stands.values():
            inventory_joint_ids.extend(joint.joint_id for joint in stand.joints)
            self.assertAlmostEqual(
                stand.length_m,
                sum(tally_by_id[joint.joint_id].joint_length_m for joint in stand.joints),
                places=12,
            )
        self.assertEqual(inventory_joint_ids, list(tally_by_id))
        expected_bha_m = sum(
            component.length_m
            for component in coordinator.string_assembly.components_from_bit
            if component.is_bha_weight
        )
        self.assertAlmostEqual(inventory.bha_length_m, expected_bha_m, places=12)

        saw_picked_up_bha = False
        saw_causal_bha_lowering = False
        prior_bit_depth_m = coordinator.physical_state.bit_depth_m
        while not coordinator.rig.state.terminal:
            action = coordinator.rig.state.current_action
            coordinator.step()
            if action is not None and action.name == "lower_bha_into_hole":
                saw_causal_bha_lowering = True
                self.assertFalse(coordinator.rig.inventory.connected_stand_ids)
                self.assertGreaterEqual(
                    coordinator.physical_state.bit_depth_m,
                    prior_bit_depth_m,
                )
            if coordinator.rig.inventory.bha_connected:
                saw_picked_up_bha = True
                self.assertAlmostEqual(
                    coordinator.rig.state.deployed_length_m,
                    coordinator.physical_state.bit_depth_m,
                    places=6,
                )
                deployed_pipe_m = max(
                    coordinator.physical_state.bit_depth_m
                    - coordinator.rig.inventory.bha_length_m,
                    0.0,
                )
                connected_pipe_m = sum(
                    coordinator.rig.inventory.stands[stand_id].length_m
                    for stand_id in coordinator.rig.inventory.connected_stand_ids
                )
                surface_pipe_m = connected_pipe_m - deployed_pipe_m
                self.assertGreaterEqual(surface_pipe_m, -1.0e-6)
                active_stand_m = (
                    coordinator.rig.inventory.top_connected_stand().length_m
                    if coordinator.rig.inventory.connected_stand_ids
                    else 0.0
                )
                self.assertLessEqual(
                    surface_pipe_m,
                    coordinator.rig.profile.block_travel_m
                    + active_stand_m
                    + 1.0e-6,
                )
            prior_bit_depth_m = coordinator.physical_state.bit_depth_m
        self.assertTrue(saw_picked_up_bha)
        self.assertTrue(saw_causal_bha_lowering)
        result = coordinator.result()
        drill_events = [
            event
            for event in result.ground_truth_events
            if event.activity == "drilling" and event.activity_phase == "drill_ahead"
        ]
        self.assertEqual(
            [event.drilling_interval_id for event in drill_events],
            list(range(1, len(drill_events) + 1)),
        )
        self.assertAlmostEqual(
            sum(event.drilled_footage_m or 0.0 for event in drill_events),
            100.0,
            places=8,
        )
        final = drill_events[-1]
        self.assertIsNotNone(final.stand_length_m)
        self.assertLess(final.drilled_footage_m or 0.0, final.stand_length_m or 0.0)
        self.assertEqual(result.rig_state.connected_length_m, 0.0)
        self.assertEqual(result.rig_state.deployed_length_m, 0.0)
        self.assertFalse(result.rig_state.inventory.bha_connected)

        survey_ids = [event.survey_id for event in result.survey_events]
        self.assertEqual(len(survey_ids), len(set(survey_ids)))
        self.assertTrue(all(event.drilling_interval_id is not None for event in result.survey_events))
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "export",
                include_parquet=False,
                include_witsml1411=True,
            )
            with outputs["surveys_csv"].open(newline="", encoding="utf-8") as handle:
                survey_rows = list(csv.DictReader(handle))
                csv_ids = [row["survey_id"] for row in survey_rows]
            with outputs["pipe_tally_csv"].open(newline="", encoding="utf-8") as handle:
                tally_rows = list(csv.DictReader(handle))
            metadata = json.loads(outputs["run_metadata_json"].read_text())
            second_outputs = export_run_result(
                result,
                Path(temporary) / "export-replay",
                include_parquet=False,
            )
            tally_bytes = outputs["pipe_tally_csv"].read_bytes()
            replay_tally_bytes = second_outputs["pipe_tally_csv"].read_bytes()
            namespace = {"w": "http://www.witsml.org/schemas/1series"}
            trajectory = ElementTree.parse(
                outputs["witsml1411_received_surveys"]
            ).getroot()
            witsml_ids = [
                station.attrib["uid"]
                for station in trajectory.findall(
                    ".//w:trajectoryStation",
                    namespace,
                )
            ]
        self.assertEqual(len(csv_ids), len(set(csv_ids)))
        self.assertTrue(all(row["drilling_interval_id"] for row in survey_rows))
        self.assertTrue(all(row["stand_id"] for row in survey_rows))
        self.assertTrue(all(row["constituent_joint_ids"] for row in survey_rows))
        self.assertEqual(witsml_ids, csv_ids)
        self.assertEqual(len(witsml_ids), len(set(witsml_ids)))
        self.assertEqual(
            tuple(tally_rows[0]),
            (
                "joint_id",
                "joint_number",
                "joint_length_m",
                "stand_id",
                "stand_number",
                "position_in_stand",
                "stand_length_m",
                "cumulative_pipe_length_m",
            ),
        )
        self.assertEqual(
            [row["joint_id"] for row in tally_rows],
            [joint.joint_id for joint in result.context.pipe_joints],
        )
        self.assertEqual(len(tally_rows), len({row["joint_id"] for row in tally_rows}))
        stand_rows: dict[str, list[dict[str, str]]] = {}
        for row in tally_rows:
            stand_rows.setdefault(row["stand_id"], []).append(row)
        self.assertEqual(
            len(stand_rows),
            len({rows[0]["stand_number"] for rows in stand_rows.values()}),
        )
        for stand_id, rows in stand_rows.items():
            expected_stand = result.rig_state.inventory.stands[stand_id]
            exported_lengths = [float(row["joint_length_m"]) for row in rows]
            self.assertEqual(
                exported_lengths,
                [joint.length_m for joint in expected_stand.joints],
            )
            self.assertAlmostEqual(
                sum(exported_lengths),
                float(rows[0]["stand_length_m"]),
                places=12,
            )
            self.assertTrue(
                all(
                    math.isclose(
                        float(row["stand_length_m"]),
                        expected_stand.length_m,
                        abs_tol=1.0e-12,
                    )
                    for row in rows
                )
            )
        exported_stand_lengths = {
            stand_id: float(rows[0]["stand_length_m"])
            for stand_id, rows in stand_rows.items()
        }
        for event in result.ground_truth_events:
            if event.stand_id is None or event.stand_length_m is None:
                continue
            self.assertAlmostEqual(
                event.stand_length_m,
                exported_stand_lengths[event.stand_id],
                places=12,
            )
        tally_hash = sha256(tally_bytes).hexdigest()
        self.assertEqual(metadata["pipe_tally_file"], "pipe_tally.csv")
        self.assertEqual(metadata["pipe_tally_sha256"], tally_hash)
        self.assertEqual(metadata["pipe_tally_source"], "generated")
        self.assertEqual(
            metadata["provenance"]["pipe_tally"]["artifact_sha256"],
            tally_hash,
        )
        self.assertIn(
            "not a measured field tally",
            metadata["provenance"]["pipe_tally"]["measurement_claim"],
        )
        self.assertEqual(
            replay_tally_bytes,
            tally_bytes,
        )
        self.assertAlmostEqual(
            float(tally_rows[-1]["cumulative_pipe_length_m"]),
            sum(joint.joint_length_m for joint in result.context.pipe_joints),
            places=12,
        )

    def test_malformed_or_unsatisfiable_supplied_physical_tally_rejects(self) -> None:
        document = json.loads(
            bundled_data_path(
                "examples/substantial_trip_100m_drilling_example.json"
            ).read_text(encoding="utf-8")
        )
        document["pipe_joints"] = []
        with self.assertRaisesRegex(ValueError, "nonempty"):
            scenario_from_mapping(document)

        joints = []
        for number in range(1, 75):
            joints.append(
                {
                    "joint_id": f"P-{number:04d}",
                    "joint_number": number,
                    "joint_length_m": 10.0,
                    "top_md_m": (number - 1) * 10.0,
                    "bottom_md_m": number * 10.0,
                    "planned_survey": number in {1, 2},
                }
            )
        document["pipe_joints"] = joints
        with self.assertRaisesRegex(ValueError, "survey requests"):
            scenario_from_mapping(document)

        for malformed_name, malformed_value, message in (
            ("joint_id", None, "joint_id"),
            ("joint_id", 123, "joint_id"),
            ("joint_number", True, "joint_number"),
            ("joint_number", 1.0, "joint_number"),
        ):
            with self.subTest(field=malformed_name, value=malformed_value):
                malformed = json.loads(
                    bundled_data_path(
                        "examples/substantial_trip_100m_drilling_example.json"
                    ).read_text(encoding="utf-8")
                )
                valid_joints = []
                for number in range(1, 75):
                    valid_joints.append(
                        {
                            "joint_id": f"P-{number:04d}",
                            "joint_number": number,
                            "joint_length_m": 10.0,
                            "planned_survey": number % 3 == 0,
                        }
                    )
                valid_joints[0][malformed_name] = malformed_value
                malformed["pipe_joints"] = valid_joints
                with self.assertRaisesRegex(ValueError, message):
                    scenario_from_mapping(malformed)

    def test_all_shipped_equipment_profiles_share_bha_geometry_with_inventory(self) -> None:
        for name in (
            "substantial_trip_100m_drilling_example.json",
            "forge_56_32_full_operation_reference.json",
            "forge_78b_32_full_operation_reference.json",
            "forge_16a_build_hold_reference.json",
        ):
            with self.subTest(example=name):
                scenario = _example(name)
                coordinator = run_scenario(
                    scenario,
                    allow_prepositioned_fixture=scenario.is_prepositioned_fixture,
                )
                physical_bha_m = sum(
                    component.length_m
                    for component in coordinator.string_assembly.components_from_bit
                    if component.is_bha_weight
                )
                self.assertAlmostEqual(
                    coordinator.rig.inventory.bha_length_m,
                    physical_bha_m,
                    places=12,
                )

    @pytest.mark.release
    def test_survey_component_windows_retain_their_configured_boundaries(self) -> None:
        scenario = _example("substantial_trip_100m_drilling_example.json")
        result = run_scenario(scenario).run_until_terminal()
        self.assertTrue(result.survey_events)
        for survey in result.survey_events:
            settle_s = (
                survey.tool_window_start_time - survey.connection_idle_start_time
            ).total_seconds()
            tool_s = (
                survey.tool_window_end_time - survey.tool_window_start_time
            ).total_seconds()
            acquisition_s = (
                survey.survey_end_time - survey.survey_start_time
            ).total_seconds()
            self.assertEqual(settle_s, scenario.procedure_profile.survey_settle_duration_s)
            self.assertEqual(tool_s, scenario.procedure_profile.survey_tool_window_duration_s)
            self.assertEqual(
                acquisition_s,
                scenario.procedure_profile.survey_duration_s
                - scenario.procedure_profile.survey_settle_duration_s
                - scenario.procedure_profile.survey_tool_window_duration_s,
            )


class DirectionalAndTransportClosureTests(unittest.TestCase):
    def test_slide_penetration_waits_for_physical_rotary_stop(self) -> None:
        coordinator = run_scenario(_compact_directional_full_operation())
        prior = coordinator.physical_state
        saw_rotate = False
        saw_slide = False
        while not coordinator.rig.state.terminal:
            step = coordinator.step()
            current = step.physical_state
            mode = step.applied_control_intent.drilling_mode.value
            drilled_m = current.hole_depth_m - prior.hole_depth_m
            if mode == "MOTOR_ROTATE":
                saw_rotate = True
            if mode == "SLIDE":
                saw_slide = True
                if prior.actual_surface_rpm > 0.1:
                    self.assertEqual(drilled_m, 0.0)
                if drilled_m > 0.0:
                    self.assertLessEqual(prior.actual_surface_rpm, 0.1)
            prior = current
        self.assertTrue(saw_rotate)
        self.assertTrue(saw_slide)
        self.assertGreater(coordinator.physical_state.actual_inclination_rad, 0.0)
        coordinator.rig.assert_valid(coordinator.physical_state)

    @pytest.mark.release
    def test_high_angle_full_operation_commits_off_bottom_torque_drag(self) -> None:
        scenario = _compact_high_angle_full_operation()
        coordinator = run_scenario(scenario)
        moving_up = []
        moving_down = []
        while not coordinator.rig.state.terminal:
            state = coordinator.step().physical_state
            if state.on_bottom or not state.torque_drag_applied:
                continue
            if state.string_feed_velocity_m_per_s < -1.0e-5:
                moving_up.append(state)
            elif state.string_feed_velocity_m_per_s > 1.0e-5:
                moving_down.append(state)
        self.assertTrue(moving_up)
        self.assertTrue(moving_down)
        self.assertTrue(
            any(state.torque_drag_normal_force_n > 0.0 for state in moving_up + moving_down)
        )
        self.assertTrue(
            any(
                abs(state.hookload_n - state.suspended_buoyed_weight_n) > 1.0e-6
                for state in moving_up + moving_down
            )
        )
        self.assertGreaterEqual(
            max(
                state.actual_inclination_rad
                for state in moving_up + moving_down
            ),
            math.radians(60.0),
        )
        self.assertIsNotNone(coordinator.torque_drag_model)
        self.assertIsNotNone(coordinator.actual_trajectory)
        for matched_md_m in (100.0, 300.0, 500.0):
            pickup = min(
                moving_up,
                key=lambda state: abs(state.bit_depth_m - matched_md_m),
            )
            slackoff = min(
                moving_down,
                key=lambda state: abs(state.bit_depth_m - matched_md_m),
            )
            self.assertLessEqual(abs(pickup.bit_depth_m - matched_md_m), 0.6)
            self.assertLessEqual(abs(slackoff.bit_depth_m - matched_md_m), 0.6)
            for state, expected_order in ((pickup, "above"), (slackoff, "below")):
                neutral = coordinator.torque_drag_model.calculate(
                    TorqueDragInput(
                        trajectory=coordinator.actual_trajectory,
                        trajectory_calculator=coordinator.trajectory_calculator,
                        bit_md_m=state.bit_depth_m,
                        string_assembly=coordinator.string_assembly,
                        fluid_config=coordinator.fluid_config,
                        steel_density_kg_per_m3=(
                            coordinator.axial_config.steel_density_kg_per_m3
                        ),
                        nominal_bit_wob_n=0.0,
                        bit_torque_nm=0.0,
                        mode=TorqueDragMode.ROTATING,
                        surface_rpm=0.0,
                    )
                )
                if expected_order == "above":
                    self.assertGreater(state.hookload_n, neutral.surface_hookload_n)
                else:
                    self.assertLess(state.hookload_n, neutral.surface_hookload_n)
        self.assertEqual(coordinator.rig.state.support_mode, "surface")

    @pytest.mark.release
    def test_mud_pulse_transport_stays_physical_and_never_outlives_terminal(self) -> None:
        mud_mapping = json.loads(
            bundled_data_path("examples/mud_pulse_qpsk_reference.json").read_text(
                encoding="utf-8"
            )
        )
        # Extend the compact fixture far enough that actual block/stand
        # geometry forces an intermediate connection before the final survey.
        mud_mapping["run"]["end_md_m"] = 130.0
        mud_mapping["schedule"].update(
            {
                "settle_duration_s": 40,
                "tool_window_duration_s": 60,
                "default_survey_procedure_duration_s": 120,
            }
        )
        scenario = full_operation_from_prepositioned_fixture(
            scenario_from_mapping(mud_mapping)
        )
        coordinator = run_scenario(
            scenario,
            record_privileged_dynamics=True,
        )
        saw_survey_step = False
        while not coordinator.rig.state.terminal:
            action = coordinator.rig.state.current_action
            if action is not None and action.activity == "survey":
                saw_survey_step = True
                self.assertEqual(coordinator.rig.state.support_mode, "slips")
                self.assertTrue(coordinator.rig.state.slips_set)
                self.assertEqual(coordinator.rig.state.slips_actuator_state, "set")
                self.assertLessEqual(
                    abs(coordinator.physical_state.string_feed_velocity_m_per_s),
                    coordinator.procedure_profile.stationary_velocity_tolerance_m_per_s,
                )
                self.assertLessEqual(
                    abs(coordinator.rig.state.block_velocity_m_per_s),
                    coordinator.procedure_profile.stationary_velocity_tolerance_m_per_s,
                )
            coordinator.step()
        result = coordinator.run_until_terminal()
        self.assertTrue(saw_survey_step)
        self.assertGreaterEqual(len(result.telemetry_transmissions), 2)
        terminal_time = result.physical_state.timestamp
        for transmission in result.telemetry_transmissions:
            self.assertEqual(transmission.decode_status, "decoded")
            self.assertIsNotNone(transmission.transmission_start_time)
            self.assertIsNotNone(transmission.decode_time)
            self.assertLessEqual(transmission.decode_time, terminal_time)
            active = [
                row
                for row in result.privileged_dynamics
                if transmission.transmission_start_time
                <= row.timestamp
                <= transmission.decode_time
            ]
            self.assertTrue(active)
            self.assertTrue(all(row.bit_depth_m > 0.0 for row in active))
            self.assertTrue(all(row.circulation_path_connected for row in active))
            self.assertTrue(all(row.flow_rate_m3_per_min > 0.0 for row in active))
            self.assertTrue(all(row.standpipe_pressure_kpa > 0.0 for row in active))
        preparation = [
            row
            for row in result.privileged_dynamics
            if row.activity == "survey"
            and row.activity_phase in {"settle", "tool_window", "acquire"}
        ]
        self.assertTrue(preparation)
        self.assertTrue(all(row.support_mode == "slips" for row in preparation))
        self.assertTrue(all(row.slips_set for row in preparation))
        self.assertTrue(
            all(
                abs(row.block_velocity_m_per_s)
                <= scenario.procedure_profile.stationary_velocity_tolerance_m_per_s
                for row in preparation
            )
        )
        self.assertTrue(all(row.flow_rate_m3_per_min > 0.0 for row in preparation))
        pressure_floor_kpa = (
            coordinator.telemetry_transport.config.pulse_amplitude_kpa
            + coordinator.telemetry_transport.config.pump_harmonic_amplitude_kpa
        )
        self.assertTrue(
            all(row.standpipe_pressure_kpa >= pressure_floor_kpa for row in preparation)
        )
        first_decode = result.telemetry_transmissions[0].decode_time
        self.assertTrue(
            any(
                event.activity == "connection" and event.end_time >= first_decode
                for event in result.ground_truth_events
            )
        )
        event_labels = [
            (event.activity, event.activity_phase)
            for event in result.ground_truth_events
        ]
        for index, label in enumerate(event_labels):
            if label != ("survey", "settle"):
                continue
            self.assertGreater(index, 0)
            self.assertEqual(
                event_labels[index - 1],
                ("connection", "transfer_to_slips"),
            )
        expected_component_durations = {
            "settle": 40.0,
            "tool_window": 60.0,
            "acquire": 120.0,
        }
        for phase, expected_duration_s in expected_component_durations.items():
            events = [
                event
                for event in result.ground_truth_events
                if event.activity == "survey" and event.activity_phase == phase
            ]
            self.assertGreaterEqual(len(events), 2)
            self.assertTrue(
                all(event.duration_s == expected_duration_s for event in events)
            )

    def test_mud_pulse_channel_loss_aborts_inflight_frame(self) -> None:
        scenario = _example("mud_pulse_qpsk_reference.json")
        coordinator = run_scenario(
            scenario,
            allow_prepositioned_fixture=True,
        )
        while coordinator._inflight_telemetry is None:
            coordinator.step()
        coordinator.rig.state.circulation_path_connected = False
        lost = replace(
            coordinator.physical_state,
            flow_rate_m3_per_min=0.0,
            standpipe_pressure_kpa=0.0,
        )
        coordinator._complete_telemetry_if_due(
            lost.timestamp + timedelta(seconds=1),
            physical_state=lost,
        )
        self.assertIsNone(coordinator._inflight_telemetry)
        self.assertEqual(
            coordinator._telemetry_transmissions[-1].decode_status,
            "aborted_physical_channel_loss",
        )


class LifecycleNumericalAndProvenanceTests(unittest.TestCase):
    def test_establish_wob_completes_only_at_a_settled_physical_endpoint(self) -> None:
        coordinator = run_scenario(_compact_directional_full_operation())
        saw_establish = False
        while not coordinator.rig.state.terminal:
            before = coordinator.rig.state.current_action
            coordinator.step()
            after = coordinator.rig.state.current_action
            if before is not None and before.name == "establish_wob":
                saw_establish = True
                if after is not before and (
                    after is None or after.name != "establish_wob"
                ):
                    physical = coordinator.physical_state
                    self.assertTrue(physical.on_bottom)
                    self.assertGreater(physical.weight_on_bit_n, 0.0)
                    self.assertLessEqual(
                        abs(physical.string_feed_velocity_m_per_s),
                        coordinator.rig.procedure.stationary_velocity_tolerance_m_per_s,
                    )
                    self.assertLessEqual(
                        abs(coordinator.rig.state.block_velocity_m_per_s),
                        coordinator.rig.procedure.stationary_velocity_tolerance_m_per_s,
                    )
        self.assertTrue(saw_establish)

    def test_result_is_a_snapshot_and_partial_export_is_explicit(self) -> None:
        coordinator = run_scenario(_compact_directional_full_operation())
        snapshot = coordinator.result()
        snapshot_clock = snapshot.clock.timestamp
        with self.assertRaises(FrozenInstanceError):
            snapshot.rig_state.block_position_m = -123.0
        with self.assertRaises(FrozenInstanceError):
            snapshot.rig_state.terminal = True
        with self.assertRaises(TypeError):
            snapshot.rig_state.inventory.locations["STAND-0001"] = "connected"
        coordinator.step()
        self.assertEqual(snapshot.clock.timestamp, snapshot_clock)
        self.assertNotEqual(snapshot.clock.timestamp, coordinator.clock.timestamp)
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "partial"
            with self.assertRaisesRegex(ValueError, "requires.*terminal"):
                export_run_result(snapshot, destination, include_parquet=False)
            outputs = export_run_result(
                snapshot,
                destination,
                include_parquet=False,
                allow_partial=True,
            )
            metadata = json.loads(outputs["run_metadata_json"].read_text())
        self.assertTrue(metadata["partial"])
        self.assertFalse(metadata["terminal"])
        self.assertEqual(metadata["completion_status"], "partial")
        self.assertIn("last_physical_timestamp", metadata)

    def test_terminal_state_event_and_public_row_agree_at_any_cadence(self) -> None:
        scenario = _compact_directional_full_operation()
        first = run_scenario(
            replace(
                scenario,
                settings=replace(scenario.settings, telemetry_dt_ms=5_000),
            )
        ).run_until_terminal()
        second = run_scenario(
            replace(
                scenario,
                settings=replace(scenario.settings, telemetry_dt_ms=7_000),
            )
        ).run_until_terminal()
        for result in (first, second):
            self.assertEqual(result.rig_state.support_mode, "surface")
            self.assertTrue(result.rig_state.terminal)
            self.assertTrue(result.ground_truth_events[-1].terminal)
            self.assertTrue(result.ideal_observations[-1].terminal)
            self.assertEqual(result.ideal_observations[-1].completion_status, "complete")
            self.assertEqual(result.telemetry_activity[-1], ("terminal", "terminal"))
            self.assertEqual(result.ideal_observations[-1].timestamp, result.physical_state.timestamp)

    def test_public_scenario_rejects_unqualified_physics_timestep_and_profile_typos(self) -> None:
        document = json.loads(
            bundled_data_path(
                "examples/substantial_trip_100m_drilling_example.json"
            ).read_text(encoding="utf-8")
        )
        document["simulation"]["physics_dt_ms"] = 2_000
        document["simulation"]["telemetry_dt_ms"] = 6_000
        with self.assertRaisesRegex(ValueError, "physics_dt_ms=1000"):
            scenario_from_mapping(document)
        document["simulation"]["physics_dt_ms"] = 1_000
        document["simulation"]["telemetry_dt_ms"] = 5_000
        document["rig"]["profile"] = "precision_st120O_v1"
        with self.assertRaisesRegex(ValueError, "Unknown rig profile"):
            scenario_from_mapping(document)

        scenario = _example("substantial_trip_100m_drilling_example.json")
        alternate = replace(
            scenario.settings,
            physics_dt_ms=5_000,
            telemetry_dt_ms=5_000,
        )
        context = build_run_context(
            scenario.run,
            scenario.pipe_joints,
            alternate,
        )
        with self.assertRaisesRegex(ValueError, "physics_dt_ms=1000"):
            SimulationCoordinator(context, alternate)

    def test_assumed_existing_hole_provenance_survives_stepping(self) -> None:
        coordinator = run_scenario(_compact_high_angle_full_operation())
        self.assertEqual(
            coordinator.actual_trajectory.source_id,
            "ASSUMED_PLAN_DERIVED",
        )
        self.assertTrue(
            all(
                station.source_id == "ASSUMED_PLAN_DERIVED"
                for station in coordinator.actual_trajectory.stations
            )
        )
        coordinator.step()
        self.assertEqual(
            coordinator.actual_trajectory.source_id,
            "ASSUMED_PLAN_DERIVED",
        )
        self.assertTrue(
            all(
                station.source_id == "ASSUMED_PLAN_DERIVED"
                for station in coordinator.actual_trajectory.stations
            )
        )

    def test_calibration_ledgers_resolve_active_paths_and_values(self) -> None:
        pairs = (
            ("forge_78b_32_motor_vertical_reference.json", "forge_78b_32_motor_vertical_v1.json"),
            ("forge_58_32_vertical_reference.json", "forge_58_32_vertical_v1.json"),
            ("forge_56_32_vertical_reference.json", "forge_56_32_vertical_v1.json"),
            ("forge_16a_build_hold_reference.json", "forge_16a_build_hold_v1.json"),
            ("forge_16b_directional_reference.json", "forge_16b_directional_v2.json"),
        )
        for scenario_name, ledger_name in pairs:
            with self.subTest(ledger=ledger_name):
                paths = validate_calibration_ledger(
                    _example(scenario_name),
                    bundled_data_path(f"calibration/{ledger_name}"),
                )
                self.assertTrue(paths)

    def test_calibration_ledger_rejects_missing_or_ambiguous_classification(self) -> None:
        scenario = _example("forge_78b_32_motor_vertical_reference.json")
        source = bundled_data_path(
            "calibration/forge_78b_32_motor_vertical_v1.json"
        )
        original = json.loads(source.read_text(encoding="utf-8"))
        mutations = (
            ("source", None, "source/reference"),
            ("provenance_class", None, "provenance_class"),
            ("conditioned_from_target_channel", None, "boolean"),
            ("held_fixed", True, "classified exactly once"),
            ("status", "unknown", "status must be"),
        )
        for field, replacement, message in mutations:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                document = json.loads(json.dumps(original))
                if replacement is None:
                    document["parameters"][0].pop(field)
                else:
                    document["parameters"][0][field] = replacement
                ledger = Path(temporary) / source.name
                ledger.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    validate_calibration_ledger(scenario, ledger)

    @pytest.mark.release
    def test_reference_report_exposes_in_sample_and_identifiability_truth(self) -> None:
        report = run_reference_suite(
            reference_ids=("forge_78b_32_motor_vertical",),
            execution_mode="fast_physics",
        )
        evaluation = report["references"][0]["calibration_evaluation"]
        self.assertEqual(
            evaluation["evaluation_status"],
            "in_sample_calibration_closure",
        )
        self.assertTrue(evaluation["in_sample"])
        self.assertFalse(evaluation["held_out_evaluation_available"])
        self.assertIn("non-identifiable", evaluation["identifiability"])
        classifications = evaluation["parameter_classifications"]
        self.assertTrue(classifications)
        self.assertTrue(
            all(
                sum(
                    item[field]
                    for field in ("fitted", "assumed", "held_fixed")
                )
                == 1
                for item in classifications
            )
        )

    @pytest.mark.release
    def test_export_preserves_synthetic_reference_and_tally_provenance(self) -> None:
        scenario = _example("forge_78b_32_full_operation_reference.json")
        result = run_scenario(scenario).run_until_terminal()
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "export",
                include_parquet=False,
            )
            metadata = json.loads(outputs["run_metadata_json"].read_text())
        provenance = metadata["provenance"]
        self.assertEqual(provenance["scenario_name"], scenario.name)
        self.assertEqual(provenance["canonical_scenario_hash"], scenario.canonical_scenario_hash)
        self.assertIn("synthetic_conditioned", provenance["rig_profile_id"])
        self.assertIn("synthetic_conditioned", provenance["procedure_profile_id"])
        self.assertFalse(provenance["surrounding_operations_are_historical_reconstruction"])
        self.assertEqual(provenance["public_source_license"], "CC-BY-4.0")
        self.assertEqual(provenance["pipe_tally"]["source"], "generated_synthetic")
        self.assertEqual(provenance["pipe_tally"]["seed"], scenario.settings.seed)
        self.assertNotEqual(metadata["distribution"]["installed_version"], "")
        build_identifier = metadata["distribution"]["source_build_identifier"]
        self.assertRegex(
            build_identifier,
            r"^(installed-record|source-tree)-sha256:[0-9a-f]{64}$",
        )

    def test_every_bundled_cc_by_target_maps_to_the_installed_notice(self) -> None:
        target_names = {
            "forge_16a_build_hold_targets.json",
            "forge_16b_directional_targets.json",
            "forge_56_32_vertical_targets.json",
            "forge_58_32_vertical_targets.json",
            "forge_78b_32_motor_vertical_targets.json",
        }
        notice = (
            Path(__file__).resolve().parents[1] / "THIRD_PARTY_DATA.md"
        ).read_text(encoding="utf-8")
        self.assertIn("https://creativecommons.org/licenses/by/4.0/", notice)
        for target_name in target_names:
            with self.subTest(target=target_name):
                target = json.loads(
                    bundled_data_path(f"reference_data/{target_name}").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(target["source_license"], "CC-BY-4.0")
                self.assertIn(target_name, notice)

    def test_named_sensor_streams_are_order_independent(self) -> None:
        ideal = IdealSurfaceValues(
            timestamp=_compact_directional_full_operation().run.start_time,
            bit_depth_m=1.0,
            hole_depth_m=1.0,
            string_feed_position_m=1.0,
            string_feed_velocity_m_per_s=0.0,
            on_bottom=True,
            hookload_n=10.0,
            string_hookload_n=10.0,
            weight_on_bit_n=1.0,
            actual_pump_spm=100.0,
            flow_rate_m3_per_min=2.0,
            standpipe_pressure_kpa=1_000.0,
            differential_pressure_kpa=10.0,
            differential_pressure_baseline_valid=True,
            actual_surface_rpm=50.0,
            surface_torque_nm=500.0,
            rotary_power_w=1_000.0,
            rotary_limit_active=False,
            bit_rpm=50.0,
            bit_torque_nm=400.0,
            rop_m_per_hr=10.0,
            mechanical_specific_energy_pa=1.0,
            drilling_torque_limited=False,
            drilling_model_validity_warning=False,
            drilling_limit_active=False,
            motor_rpm=0.0,
            motor_torque_nm=0.0,
            motor_differential_pressure_kpa=0.0,
            motor_power_w=0.0,
            motor_hydraulic_power_w=0.0,
            motor_internal_loss_w=0.0,
            bit_mechanical_power_w=0.0,
            drivetrain_surface_path_power_w=0.0,
            drivetrain_motor_path_power_w=0.0,
        )
        first = ReferenceSurfaceSensor(
            SurfaceSensorConfig(
                gaussian_noise_std=(("hookload_n", 1.0), ("actual_pump_spm", 1.0))
            )
        ).observe(ideal, seed=7, sample_index=3)
        reordered = ReferenceSurfaceSensor(
            SurfaceSensorConfig(
                gaussian_noise_std=(("actual_pump_spm", 1.0), ("hookload_n", 1.0))
            )
        ).observe(ideal, seed=7, sample_index=3)
        self.assertEqual(first.values["hookload_n"], reordered.values["hookload_n"])
        self.assertEqual(first.values["actual_pump_spm"], reordered.values["actual_pump_spm"])


if __name__ == "__main__":
    unittest.main()
