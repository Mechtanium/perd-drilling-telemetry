"""User scenario/import and deterministic output-boundary tests."""

from __future__ import annotations

import csv
from dataclasses import asdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import pytest
from unittest.mock import patch
import xml.etree.ElementTree as ElementTree


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim import TorqueDragResult
from rig_telemetry_sim.export import (
    _FIELD_SURVEY_COLUMNS,
    _project_field_surface_row,
    _write_csv,
    export_run_result,
    surface_records,
)
from rig_telemetry_sim.scenario import (
    load_scenario,
    run_prepositioned_fixture,
    scenario_from_mapping,
    run_scenario,
)
from rig_telemetry_sim.sensors import ObservedTelemetry
from rig_telemetry_sim.resources import bundled_data_path


class ScenarioAndExportTests(unittest.TestCase):
    _canonical_result_cache = None

    def _scenario_data(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "name": "TEST-ASSUMED short directional scenario",
            "seed": 42,
            "simulation": {
                "physics_dt_ms": 1_000,
                "telemetry_dt_ms": 5_000,
                "max_physics_steps": 4_000,
                "model_version": "test-scenario-v1",
            },
            "well_plan": {
                "source": "imported",
                "angle_unit": "deg",
                "stations": [
                    {"md_m": 0.0, "inclination": 0.0, "azimuth": 90.0},
                    {"md_m": 100.0, "inclination": 0.0, "azimuth": 90.0},
                    {"md_m": 130.0, "inclination": 10.0, "azimuth": 90.0},
                ],
            },
            "run": {
                "well_id": "TEST", "run_id": "RUN-001", "job_number": "TEST",
                "section": "build", "start_time": "2026-01-01T00:00:00",
                "start_md_m": 100.0, "end_md_m": 112.0, "rop_m_hr": 100.0,
                "pipe_length_m": 12.0,
            },
            "schedule": {
                "pickup_bha_duration_s": 0, "laydown_bha_duration_s": 0,
                "settle_duration_s": 0, "tool_window_duration_s": 0,
                "default_survey_procedure_duration_s": 0,
                "survey_off_bottom_m": 1.0,
                "drilling_set_down_distance_command_m": 0.02,
                "drilling_mode": "MOTOR_ROTATE",
                "movement_timeout_s": 1_000, "drilling_timeout_s": 3_000,
            },
            "formation": {
                "name": "TEST-ASSUMED", "intervals": [
                    {"top_md_m": 0.0, "bottom_md_m": 1_000.0, "ucs_pa": 3.0e6, "source_id": "TEST-ASSUMED"}
                ],
            },
            "directional": {
                "enabled": True,
                "assume_existing_hole_follows_plan": True,
            },
            "telemetry": {"method": "em"},
        }

    def _canonical_result(self):
        """Reuse one immutable normal-run snapshot across export projections."""

        result = self.__class__._canonical_result_cache
        if result is None:
            result = run_scenario(
                scenario_from_mapping(self._scenario_data())
            ).run_until_terminal()
            self.__class__._canonical_result_cache = result
        return result

    def test_imported_plan_requires_explicit_units_and_rejects_bad_stations(self) -> None:
        data = self._scenario_data()
        data["well_plan"] = {"source": "imported", "stations": []}
        with self.assertRaisesRegex(ValueError, "angle_unit"):
            scenario_from_mapping(data)

    def test_json_scenario_runs_and_exports_deterministically(self) -> None:
        result = self._canonical_result()
        # Schema-v1 migration now follows the normal surface-to-surface
        # lifecycle, which can include a causal survey at both a connection
        # and the final interval rather than the former prepositioned prefix.
        self.assertGreaterEqual(len(result.survey_measurements), 1)
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "output",
                include_parquet=False,
            )
            self.assertTrue(outputs["surface_csv"].exists())
            self.assertTrue(outputs["surveys_csv"].exists())
            self.assertTrue(outputs["pipe_tally_csv"].exists())
            with outputs["surface_csv"].open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertIn("activity", rows[0])
            self.assertNotEqual(rows[0]["activity"], "unknown")
            self.assertEqual(
                tuple(rows[0]),
                (
                    "timestamp", "activity", "activity_phase", "terminal",
                    "completion_status", "on_bottom",
                    "observation_quality", "hole_depth_m", "bit_depth_m",
                    "block_position_m", "slips_set",
                    "rop_m_per_hr", "wob_n", "hookload_n", "surface_rpm",
                    "surface_torque_nm", "pump_spm", "flow_rate_m3_per_min",
                    "spp_kpa", "difp_kpa",
                ),
            )
            self.assertNotIn("bit_torque_nm", rows[0])
            self.assertTrue(rows[0]["timestamp"].endswith("Z"))
            metadata = json.loads(outputs["run_metadata_json"].read_text(encoding="utf-8"))
            self.assertEqual(metadata["pipe_tally_file"], "pipe_tally.csv")
            self.assertEqual(metadata["pipe_tally_source"], "generated")
            self.assertEqual(
                metadata["pipe_tally_sha256"],
                sha256(outputs["pipe_tally_csv"].read_bytes()).hexdigest(),
            )
            self.assertEqual(metadata["export_profile"], "field_surface_v1")
            self.assertEqual(metadata["physics_timestep_s"], 1.0)
            self.assertEqual(metadata["telemetry_timestep_s"], 5.0)
            self.assertEqual(metadata["physics_cadence_s"], 1.0)
            self.assertEqual(metadata["telemetry_cadence_s"], 5.0)
            self.assertIn("not a native GDR", metadata["semantic_contract"])
            surface_metadata = {
                item["name"]: item
                for item in metadata["files"]["surface_telemetry.csv"]["columns"]
            }
            self.assertEqual(
                surface_metadata["hole_depth_m"]["definition"],
                "Drilled-hole measured depth (MD) from the scenario reference, not TVD.",
            )
            self.assertIn("captured, settled, off-bottom SPP reference", surface_metadata["difp_kpa"]["definition"])
            self.assertEqual(metadata["files"]["surveys.csv"]["profile"], "field_survey_v1")
            # Perfect actual trajectory truth belongs in the separate survey
            # and ground-truth products, not in an ordinary surface export.
            self.assertNotIn("actual_inclination_rad", rows[0])
            self.assertNotIn("motor_torque_nm", rows[0])
            self.assertNotIn("bit_mechanical_power_w", rows[0])
            truth = json.loads(outputs["ground_truth_json"].read_text(encoding="utf-8"))
            self.assertEqual(truth["models"]["telemetry_transport"], "em-bpsk-lumped-skin-depth-v1")
            self.assertIn("actual_trajectory", truth)

    def test_zero_survey_export_retains_the_declared_csv_schema(self) -> None:
        scenario = load_scenario(
            bundled_data_path("examples/calibration_strip_full_operation.json")
        )
        result = run_scenario(scenario).run_until_terminal()
        self.assertEqual(result.survey_measurements, ())
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "output",
                include_parquet=False,
            )
            with outputs["surveys_csv"].open(
                newline="", encoding="utf-8"
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), _FIELD_SURVEY_COLUMNS)
                self.assertEqual(list(reader), [])

            if importlib.util.find_spec("pandas") is not None:
                import pandas

                frame = pandas.read_csv(outputs["surveys_csv"])
                self.assertTrue(frame.empty)
                self.assertEqual(tuple(frame.columns), _FIELD_SURVEY_COLUMNS)

    def test_nonempty_survey_export_uses_the_same_declared_csv_schema(self) -> None:
        result = self._canonical_result()
        self.assertTrue(result.survey_measurements)
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "output",
                include_parquet=False,
            )
            with outputs["surveys_csv"].open(
                newline="", encoding="utf-8"
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), _FIELD_SURVEY_COLUMNS)
                self.assertTrue(list(reader))

    def test_export_identifies_user_supplied_physical_tally(self) -> None:
        data = self._scenario_data()
        data["pipe_joints"] = [
            {
                "joint_id": f"USER-J-{number:04d}",
                "joint_number": number,
                "joint_length_m": 12.0,
                "planned_survey": False,
            }
            for number in range(1, 5)
        ]
        result = run_scenario(scenario_from_mapping(data)).run_until_terminal()
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "output",
                include_parquet=False,
            )
            metadata = json.loads(outputs["run_metadata_json"].read_text())
            with outputs["pipe_tally_csv"].open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(metadata["pipe_tally_source"], "user_supplied")
        self.assertEqual(
            metadata["provenance"]["pipe_tally"]["public_source_kind"],
            "user_supplied",
        )
        self.assertIsNone(
            metadata["provenance"]["pipe_tally"]["deterministic_seed_identity"]
        )
        self.assertIsNone(
            metadata["provenance"]["pipe_tally"]["distribution_model_id"]
        )
        self.assertIsNone(
            metadata["provenance"]["pipe_tally"]["mean_joint_length_m"]
        )
        self.assertIsNotNone(
            metadata["provenance"]["pipe_tally"]["user_supplied_validation_policy"]
        )
        self.assertEqual(
            [row["joint_id"] for row in rows],
            [f"USER-J-{number:04d}" for number in range(1, 5)],
        )

    def test_missing_parquet_engine_fails_before_partial_export(self) -> None:
        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "rig_telemetry_sim.export._ensure_parquet_engine",
                side_effect=RuntimeError("Parquet export requires the project pyarrow dependency"),
            ):
                with self.assertRaisesRegex(RuntimeError, "pyarrow"):
                    export_run_result(
                        result,
                        Path(temporary) / "output",
                        include_parquet=True,
                    )
            self.assertEqual(list(Path(temporary).iterdir()), [])

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow") is not None,
        "requires the declared pyarrow Parquet engine",
    )
    def test_surface_csv_and_parquet_share_the_same_ordered_schema(self) -> None:
        import pandas as pd

        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(result, Path(temporary) / "output")
            csv_frame = pd.read_csv(outputs["surface_csv"])
            parquet_frame = pd.read_parquet(outputs["surface_parquet"])
        self.assertEqual(list(csv_frame.columns), list(parquet_frame.columns))
        for field, decimals in {
            "hole_depth_m": 3,
            "bit_depth_m": 3,
            "block_position_m": 3,
            "rop_m_per_hr": 3,
            "wob_n": 1,
            "hookload_n": 1,
            "surface_rpm": 2,
            "surface_torque_nm": 1,
            "pump_spm": 2,
            "flow_rate_m3_per_min": 3,
            "spp_kpa": 1,
            "difp_kpa": 1,
        }.items():
            pd.testing.assert_series_equal(
                csv_frame[field],
                parquet_frame[field].round(decimals),
                check_names=False,
                check_dtype=False,
            )
        for field in ("timestamp", "activity", "activity_phase", "on_bottom", "observation_quality", "slips_set"):
            pd.testing.assert_series_equal(
                csv_frame[field], parquet_frame[field], check_names=False, check_dtype=False
            )

    def test_field_projection_zeros_numerical_dust_but_preserves_small_signal(self) -> None:
        row = _project_field_surface_row(
            {
                "timestamp": "not-used",
                "spp_kpa": 1.0e-14,
                "flow_rate_m3_per_min": -1.0e-14,
                "surface_rpm": 1.0e-8,
                "pump_spm": -1.0e-8,
                "wob_n": 5.0e-4,
                "surface_torque_nm": -5.0e-3,
                "rop_m_per_hr": 1.0e-7,
                "difp_kpa": -1.0e-8,
                "hookload_n": 0.01,
            }
        )
        for field in (
            "spp_kpa", "flow_rate_m3_per_min", "surface_rpm", "pump_spm",
            "wob_n", "surface_torque_nm", "rop_m_per_hr", "difp_kpa",
        ):
            self.assertEqual(row[field], 0.0)
        self.assertEqual(row["hookload_n"], 0.01)

    def test_field_projection_makes_invalid_difp_numeric_zero(self) -> None:
        """DIFP validity is privileged truth; public EDR is never blank."""

        row = _project_field_surface_row({"timestamp": "not-used", "difp_kpa": None})
        self.assertEqual(row["difp_kpa"], 0.0)

    def test_public_csv_has_no_blank_difp_cells(self) -> None:
        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "output",
                include_parquet=False,
            )
            with outputs["surface_csv"].open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        self.assertTrue(all(row["difp_kpa"] not in {"", None} for row in rows))
        self.assertTrue(all(float(row["difp_kpa"]) == float(row["difp_kpa"]) for row in rows))

    def test_field_csv_uses_engineering_precision_not_scientific_dust(self) -> None:
        record = {
            "timestamp": "2026-01-01T00:00:00Z",
            "activity": "test",
            "activity_phase": "test",
            "terminal": False,
            "completion_status": "in_progress",
            "on_bottom": False,
            "observation_quality": "ideal",
            "hole_depth_m": 1.234567,
            "bit_depth_m": 1.234567,
            "block_position_m": 0.0,
            "slips_set": False,
            "rop_m_per_hr": 0.0,
            "wob_n": 0.0,
            "hookload_n": 100.04,
            "surface_rpm": 0.0,
            "surface_torque_nm": 0.0,
            "pump_spm": 0.0,
            "flow_rate_m3_per_min": 0.0,
            "spp_kpa": 0.0,
            "difp_kpa": 0.0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "surface.csv"
            _write_csv(path, [record])
            text = path.read_text(encoding="utf-8")
        self.assertNotIn("e-", text.lower())
        self.assertIn("1.235", text)
        self.assertIn("100.0", text)

    def test_opt_in_witsml_1411_export_uses_only_field_facing_rows(self) -> None:
        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            outputs = export_run_result(
                result,
                Path(temporary) / "output",
                include_parquet=False,
                include_witsml1411=True,
            )
            witsml_directory = outputs["witsml1411_directory"]
            self.assertEqual(witsml_directory.name, "witsml_1411")
            self.assertTrue((witsml_directory / "well.xml").exists())
            self.assertTrue((witsml_directory / "received_surveys.xml").exists())
            self.assertEqual(
                outputs["witsml1411_surface_log"],
                witsml_directory / "surface_log.xml",
            )
            namespace = {"w": "http://www.witsml.org/schemas/1series"}
            log = ElementTree.parse(outputs["witsml1411_surface_log"]).getroot()
            self.assertEqual(log.attrib["version"], "1.4.1.1")
            mnemonics = log.find(".//w:mnemonicList", namespace)
            self.assertIsNotNone(mnemonics)
            self.assertEqual(
                mnemonics.text,
                "TIME,ACTIVITY,ACT_PHASE,ON_BOTTOM,OBS_QUAL,HOLE_MD,BIT_MD,BLKPOS,SLIPS,ROP,"
                "WOB,HKLD,SRPM,STORQ,SPM,FLOWIN,SPP,DIFP",
            )
            data_rows = log.findall(".//w:logData/w:data", namespace)
            self.assertEqual(len(data_rows), len(result.ideal_observations))
            self.assertNotIn("actual_trajectory", outputs["witsml1411_surface_log"].read_text())
            self.assertNotIn("motor_torque_nm", outputs["witsml1411_surface_log"].read_text())
            metadata = json.loads(outputs["run_metadata_json"].read_text(encoding="utf-8"))
            self.assertIn("witsml_1411/", metadata["files"])
            manifest = json.loads((witsml_directory / "manifest.json").read_text())
            self.assertEqual(manifest["surface_log"]["source_profile"], "field_surface_v1")
            self.assertIn("ETP streaming", manifest["not_implemented"])

    def test_witsml_1411_requires_the_field_surface_profile(self) -> None:
        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "field-facing"):
                export_run_result(
                    result,
                    Path(temporary) / "output",
                    include_parquet=False,
                    export_profile="canonical_si_v1",
                    include_witsml1411=True,
                )

    def test_custom_sensor_cannot_forge_or_extend_the_surface_schema(self) -> None:
        class IdentitySensor:
            model_id = "TEST-ASSUMED-identity-sensor"

            def observe(self, ideal, *, seed, sample_index):
                values = asdict(ideal)
                # A malformed/custom sensor must not be able to relabel
                # trajectory truth as an ordinary surface observation.
                values["actual_inclination_rad"] = 1.234
                values["actual_tvd_m"] = 999.0
                return ObservedTelemetry(
                    timestamp=ideal.timestamp,
                    values=values,
                    quality="observed",
                    model_id=self.model_id,
                )

        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            run_scenario(
                scenario_from_mapping(self._scenario_data()),
                surface_sensor_model=IdentitySensor(),
            ).run_until_terminal()

    def test_scenario_rejects_unknown_keys_and_requires_a_known_schema(self) -> None:
        data = self._scenario_data()
        data["telemtry"] = {"method": "em"}
        with self.assertRaisesRegex(ValueError, "Unknown scenario setting"):
            scenario_from_mapping(data)
        data = self._scenario_data()
        data["schema_version"] = 99
        with self.assertRaisesRegex(ValueError, "schema_version"):
            scenario_from_mapping(data)
        data = self._scenario_data()
        data["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "scenario.rig"):
            scenario_from_mapping(data)
        data = self._scenario_data()
        data["simulation"] = None
        with self.assertRaisesRegex(ValueError, "SimulationSettings configuration"):
            scenario_from_mapping(data)

    def test_scenario_rejects_unimplemented_or_incompatible_drive_capabilities(self) -> None:
        data = self._scenario_data()
        data["schedule"] = {**data["schedule"], "drilling_mode": "RSS"}
        with self.assertRaisesRegex(ValueError, "RSS"):
            scenario_from_mapping(data)
        data = self._scenario_data()
        data["drivetrain"] = {"pdm_enabled": False}
        with self.assertRaisesRegex(ValueError, "require drivetrain.pdm_enabled"):
            scenario_from_mapping(data)
        data = self._scenario_data()
        data["directional"] = {"enabled": True, "drive": "surface_rotary"}
        data["drivetrain"] = {"pdm_enabled": True}
        with self.assertRaisesRegex(ValueError, "surface_rotary"):
            scenario_from_mapping(data)

    def test_hydraulic_metadata_reports_the_selected_pressure_model(self) -> None:
        data = self._scenario_data()
        data["hydraulics"] = {"pressure_model": "decomposed"}
        result = run_scenario(scenario_from_mapping(data)).run_until_terminal()
        self.assertEqual(dict(result.model_metadata)["hydraulics"], "decomposed-pressure-budget-v1")

    def test_export_refuses_to_mix_with_an_existing_output_set(self) -> None:
        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "output"
            destination.mkdir()
            marker = destination / "preexisting.txt"
            marker.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                export_run_result(result, destination, include_parquet=False)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_export_failure_never_promotes_a_partial_output_set(self) -> None:
        result = self._canonical_result()
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "output"
            with patch(
                "rig_telemetry_sim.export._write_json",
                side_effect=OSError("simulated write failure"),
            ):
                with self.assertRaisesRegex(OSError, "simulated write failure"):
                    export_run_result(result, destination, include_parquet=False)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_unsteered_vertical_scenario_advances_spatial_trajectory(self) -> None:
        data = self._scenario_data()
        data["directional"] = {
            "enabled": False,
            "assume_existing_hole_follows_plan": True,
        }
        data["telemetry"] = {"method": "none"}
        data["schedule"] = {**data["schedule"], "drilling_mode": "ROTARY"}
        data["well_plan"] = {
            "source": "imported",
            "angle_unit": "deg",
            "stations": [
                {"md_m": 0.0, "inclination": 0.0, "azimuth": 0.0},
                {"md_m": 100.0, "inclination": 0.0, "azimuth": 0.0},
                {"md_m": 130.0, "inclination": 0.0, "azimuth": 0.0},
            ],
        }
        result = run_scenario(scenario_from_mapping(data)).run_until_terminal()
        self.assertAlmostEqual(result.physical_state.actual_tvd_m, 112.0, places=8)
        self.assertAlmostEqual(result.physical_state.actual_northing_m, 0.0, places=10)
        self.assertAlmostEqual(result.physical_state.actual_easting_m, 0.0, places=10)

    def test_scenario_composition_accepts_a_custom_torque_drag_model(self) -> None:
        class CustomTorqueDrag:
            model_id = "TEST-ASSUMED-scenario-custom-torque-drag"

            def __init__(self) -> None:
                self.calls = 0

            def calculate(self, inputs):
                self.calls += 1
                return TorqueDragResult(
                    surface_hookload_n=inputs.nominal_bit_wob_n,
                    actual_bit_wob_n=inputs.nominal_bit_wob_n,
                    surface_reflected_torque_nm=0.0,
                    total_normal_force_n=0.0,
                    axial_friction_force_n=0.0,
                    rotational_friction_torque_nm=0.0,
                    segment_count=0,
                )

        model = CustomTorqueDrag()
        result = run_scenario(
            scenario_from_mapping(self._scenario_data()),
            torque_drag_model=model,
        ).run_until_terminal()
        self.assertGreater(model.calls, 0)
        self.assertIn(("torque_drag", model.model_id), result.model_metadata)

    def test_horizontal_reference_rejects_unsupported_surface_compression(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/horizontal_lateral_reference.json"))
        coordinator = run_prepositioned_fixture(scenario)
        with self.assertRaisesRegex(RuntimeError, "surface_compression_unsupported"):
            coordinator.run_until_terminal()

    def test_mud_pulse_reference_defers_static_survey_until_circulation(self) -> None:
        scenario = load_scenario(bundled_data_path("examples/mud_pulse_qpsk_reference.json"))
        result = run_prepositioned_fixture(scenario).run_until_terminal()
        self.assertEqual(len(result.survey_measurements), 1)
        self.assertEqual(len(result.telemetry_transmissions), 1)
        transmission = result.telemetry_transmissions[0]
        self.assertEqual(transmission.method, "MUD_PULSE_QPSK")
        self.assertEqual(transmission.decode_status, "decoded")
        self.assertEqual(
            transmission.decoded_survey.md_m,
            result.survey_measurements[0].md_m,
        )
        # The channel duration is operational time, not merely metadata on an
        # immediately available decode. Final-survey circulation is retained
        # into the trip-out boundary; it is not spuriously ramped up and down.
        self.assertIsNotNone(transmission.transmission_start_time)
        self.assertIsNotNone(transmission.decode_time)
        self.assertGreater(
            transmission.decode_time,
            transmission.transmission_start_time,
        )
        survey = next(
            event
            for event in result.ground_truth_events
            if event.activity == "survey" and event.activity_phase == "acquire"
        )
        self.assertGreaterEqual(
            transmission.transmission_start_time,
            survey.end_time,
        )

    @pytest.mark.release
    def test_multiple_em_survey_frames_are_serialized_on_the_operational_clock(self) -> None:
        data = self._scenario_data()
        data["run"] = {**data["run"], "end_md_m": 124.0}
        result = run_scenario(scenario_from_mapping(data)).run_until_terminal()
        transmissions = result.telemetry_transmissions
        # The surface-to-surface schema-v1 migration may add a causally due
        # final survey; retain the transport assertion without encoding the
        # old downhole-prefix event count.
        self.assertGreaterEqual(len(transmissions), 2)
        self.assertTrue(all(item.decode_status == "decoded" for item in transmissions))
        for earlier, later in zip(transmissions, transmissions[1:]):
            self.assertIsNotNone(earlier.decode_time)
            self.assertIsNotNone(later.transmission_start_time)
            self.assertGreaterEqual(later.transmission_start_time, earlier.decode_time)


if __name__ == "__main__":
    unittest.main()
