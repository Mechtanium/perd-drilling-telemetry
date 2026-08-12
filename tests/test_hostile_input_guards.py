"""Focused hostile-input regressions for public numeric/model boundaries.

These cases intentionally exercise values that Python otherwise treats as
ordinary numbers (notably ``bool``) and extension outputs that could otherwise
become plausible-looking exported truth.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import sys
import unittest

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    HydraulicConfig,
    PDMConfig,
    RotaryDriveConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import PipeJoint, PhysicalState, RunPlan
from rig_telemetry_sim.mwd import (
    IdealMWDSurvey,
    validate_survey_measurement,
)
from rig_telemetry_sim.physics.pdm import advance_pdm
from rig_telemetry_sim.physics.rotary import available_drive_torque_nm
from rig_telemetry_sim.physics.torque_drag import validate_torque_drag_result
from rig_telemetry_sim.scenario import scenario_from_mapping
from rig_telemetry_sim.sensors import ObservedTelemetry, validate_observed_telemetry
from rig_telemetry_sim.telemetry_transport import (
    EMTelemetryConfig,
    EMTelemetryTransport,
    MudPulseQPSKConfig,
    MudPulseQPSKTelemetryTransport,
    TelemetryCodec,
    TelemetryFrame,
    TelemetryTransmission,
    TelemetryTransmissionContext,
    validate_telemetry_transmission,
)
from rig_telemetry_sim.trajectory import (
    DirectionalStation,
    GeneratedWellPlanConfig,
    MinimumCurvatureTrajectory,
    Trajectory,
    TrajectoryStation,
    validate_trajectory_station,
    wrap_azimuth_rad,
)
from rig_telemetry_sim.simulation import SimulationCoordinator, build_run_context


class HostileInputGuardTests(unittest.TestCase):
    def _station(self):
        return MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation.from_degrees(
                    md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0
                ),
                DirectionalStation.from_degrees(
                    md_m=100.0, inclination_deg=20.0, azimuth_deg=45.0
                ),
            )
        ).stations[-1]

    def test_boolean_nan_and_infinity_are_not_accepted_as_public_numbers(self) -> None:
        pdm = PDMConfig("test", 0.1, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0)
        for factory in (
            lambda: SimulationSettings(seed=True),
            lambda: SimulationSettings(seed=-1),
            lambda: HydraulicConfig(pump_displacement_m3_per_stroke=True),
            lambda: HydraulicConfig(max_pump_spm=math.inf),
            lambda: GeneratedWellPlanConfig(kickoff_md_m=math.nan),
            lambda: DirectionalStation.from_degrees(
                md_m=True, inclination_deg=0.0, azimuth_deg=0.0
            ),
            lambda: wrap_azimuth_rad(True),
            lambda: advance_pdm(
                flow_rate_m3_per_min=True,
                torque_requirement_nm=0.0,
                config=pdm,
                enabled=True,
            ),
            lambda: available_drive_torque_nm(True, RotaryDriveConfig()),
        ):
            with self.assertRaises(ValueError):
                factory()

    def test_minimum_curvature_near_reversal_is_bounded_and_exact_reversal_rejected(self) -> None:
        near_reversal = MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation(0.0, math.pi / 2.0, 0.0),
                DirectionalStation(1.0, math.pi / 2.0, math.pi - 1.0e-6),
            )
        ).stations[-1]
        displacement_m = math.hypot(
            near_reversal.northing_m,
            near_reversal.easting_m,
            near_reversal.tvd_m,
        )
        self.assertTrue(math.isfinite(displacement_m))
        self.assertLessEqual(displacement_m, 1.0 + 1.0e-12)
        with self.assertRaisesRegex(ValueError, "180-degree"):
            MinimumCurvatureTrajectory().calculate(
                (
                    DirectionalStation(0.0, math.pi / 2.0, 0.0),
                    DirectionalStation(1.0, math.pi / 2.0, math.pi),
                )
            )

    def test_custom_trajectory_results_preserve_md_and_spatial_bounds(self) -> None:
        valid = TrajectoryStation(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        impossible = TrajectoryStation(1.0, 0.0, 0.0, 2.0, 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "spatial displacement"):
            Trajectory("invalid", (valid, impossible), "custom", "TEST")
        with self.assertRaisesRegex(ValueError, "wrong MD"):
            validate_trajectory_station(
                TrajectoryStation(2.0, 0.0, 0.0, 2.0, 0.0, 0.0),
                boundary="custom.interpolate",
                expected_md_m=1.0,
            )

    def test_scenario_mapping_rejects_boolean_and_nonfinite_json_numbers(self) -> None:
        data = {
            "schema_version": 1,
            "seed": 1,
            "well_plan": {
                "source": "imported",
                "angle_unit": "deg",
                "stations": [
                    {"md_m": 0.0, "inclination": 0.0, "azimuth": 0.0},
                    {"md_m": 10.0, "inclination": 0.0, "azimuth": 0.0},
                ],
            },
            "run": {
                "well_id": "T", "run_id": "R", "job_number": "J", "section": "build",
                "start_time": "2026-01-01T00:00:00", "start_md_m": 0.0,
                "end_md_m": 10.0, "rop_m_hr": 10.0, "pipe_length_m": 10.0,
            },
        }
        invalid_seed = dict(data, seed=True)
        with self.assertRaisesRegex(ValueError, "seed"):
            scenario_from_mapping(invalid_seed)
        invalid_station = {**data, "well_plan": {**data["well_plan"], "stations": [
            {"md_m": 0.0, "inclination": 0.0, "azimuth": 0.0},
            {"md_m": math.nan, "inclination": 0.0, "azimuth": 0.0},
        ]}}
        with self.assertRaisesRegex(ValueError, "well_plan.stations"):
            scenario_from_mapping(invalid_station)
        with self.assertRaisesRegex(ValueError, "scenario.name"):
            scenario_from_mapping({**data, "name": True})
        with self.assertRaisesRegex(ValueError, "scenario.name"):
            scenario_from_mapping({**data, "name": None})
        with self.assertRaisesRegex(ValueError, "run.well_id"):
            scenario_from_mapping({**data, "run": {**data["run"], "well_id": 7}})
        with self.assertRaisesRegex(ValueError, "telemetry.method"):
            scenario_from_mapping({**data, "telemetry": {"method": True}})

    def test_extension_results_cannot_silently_relabel_truth(self) -> None:
        station = self._station()
        measurement = IdealMWDSurvey().measure(
            survey_id="S-1",
            timestamp=datetime(2026, 1, 1),
            actual_station=station,
            toolface_rad=0.0,
            toolface_reference="gravity",
            planned_md_m=station.md_m,
        )
        with self.assertRaisesRegex(ValueError, "bit-colocated"):
            validate_survey_measurement(
                replace(measurement, md_m=station.md_m + 1.0),
                survey_id="S-1",
                timestamp=measurement.timestamp,
                actual_station=station,
            )
        with self.assertRaisesRegex(ValueError, "TorqueAndDragModel"):
            validate_torque_drag_result(object())
        frame = TelemetryCodec.survey_frame(measurement, sequence=1)
        with self.assertRaisesRegex(ValueError, "TelemetryTransport"):
            validate_telemetry_transmission(object(), frame=frame)
        forged_success = TelemetryTransmission(
            method="custom",
            sequence=frame.sequence,
            transmit_duration_s=0.0,
            propagation_delay_s=0.0,
            received_amplitude=0.0,
            noise_rms=0.0,
            snr_linear=0.0,
            decode_status="decoded",
            decoded_frame=TelemetryFrame(
                sequence=frame.sequence,
                message_type=frame.message_type,
                payload=b"forged",
            ),
            waveform_sample_rate_hz=1.0,
            waveform_samples=0,
        )
        with self.assertRaisesRegex(ValueError, "recover the transmitted frame"):
            validate_telemetry_transmission(forged_success, frame=frame)
        with self.assertRaisesRegex(ValueError, "SurfaceSensorModel"):
            validate_observed_telemetry(object(), timestamp=measurement.timestamp)

    def test_telemetry_rejects_aliasing_unphysical_mud_and_excessive_allocation(self) -> None:
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            EMTelemetryConfig(carrier_frequency_hz=8.0, bit_rate_bps=2.0, samples_per_bit=8)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            MudPulseQPSKConfig(carrier_frequency_hz=2.0, symbol_rate_baud=0.5, samples_per_symbol=8)
        frame = TelemetryFrame(sequence=1, message_type=1, payload=b"payload")
        with self.assertRaisesRegex(ValueError, "positive circulating"):
            MudPulseQPSKTelemetryTransport().transmit(
                frame,
                TelemetryTransmissionContext(depth_m=100.0, seed=1, standpipe_pressure_kpa=0.0),
            )
        oversized = TelemetryFrame(sequence=2, message_type=1, payload=b"x" * 65_535)
        with self.assertRaisesRegex(ValueError, "waveform would require"):
            EMTelemetryTransport().transmit(
                oversized,
                TelemetryTransmissionContext(depth_m=100.0, seed=1),
            )

    def test_zero_signal_paths_fail_the_frame_check_without_synthesizing_truth(self) -> None:
        station = self._station()
        measurement = IdealMWDSurvey().measure(
            survey_id="S-2",
            timestamp=datetime(2026, 1, 1),
            actual_station=station,
            toolface_rad=0.0,
            toolface_reference="gravity",
            planned_md_m=station.md_m,
        )
        frame = TelemetryCodec.survey_frame(measurement, sequence=2)
        em = EMTelemetryTransport(
            EMTelemetryConfig(transmitter_amplitude_v=0.0, receiver_noise_rms_v=0.0)
        ).transmit(frame, TelemetryTransmissionContext(depth_m=100.0, seed=2))
        mud_context = TelemetryTransmissionContext(
            depth_m=100.0, seed=2, standpipe_pressure_kpa=1_000.0
        )
        mud = MudPulseQPSKTelemetryTransport(
            MudPulseQPSKConfig(
                pulse_amplitude_kpa=0.0,
                pressure_noise_rms_kpa=0.0,
                pump_harmonic_amplitude_kpa=0.0,
            )
        ).transmit(frame, mud_context)
        for transmission in (em, mud):
            self.assertEqual(transmission.decode_status, "frame_check_failed")
            self.assertIsNone(transmission.decoded_frame)
            self.assertEqual(transmission.snr_linear, 0.0)
        self.assertEqual(mud_context.standpipe_pressure_kpa, 1_000.0)

    def test_observed_snapshot_rejects_numpy_nan_and_cannot_be_mutated_by_caller(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            ObservedTelemetry(
                timestamp=datetime(2026, 1, 1),
                values={"spp_kpa": np.float32("nan")},
                quality="observed",
                model_id="test",
            )
        source = {"spp_kpa": 1.0}
        observed = ObservedTelemetry(
            timestamp=datetime(2026, 1, 1),
            values=source,
            quality="observed",
            model_id="test",
        )
        source["spp_kpa"] = 99.0
        self.assertEqual(observed.values["spp_kpa"], 1.0)
        with self.assertRaises(TypeError):
            observed.values["spp_kpa"] = 2.0  # type: ignore[index]

    def test_caller_supplied_initial_state_is_validated_before_result_or_export(self) -> None:
        start = datetime(2026, 1, 1)
        run = RunPlan("W", "R", "J", "build", start, 0.0, 1.0, 10.0, 1.0)
        joint = PipeJoint("W", "R", "J", "build", 1, 1.0, 0.0, 1.0, False)
        settings = SimulationSettings(max_physics_steps=10)
        context = build_run_context(run, (joint,), settings)
        bad_state = PhysicalState(
            timestamp=start,
            bit_depth_m=0.0,
            hole_depth_m=0.0,
            on_bottom=True,
            available_drive_torque_nm=RotaryDriveConfig().maximum_continuous_torque_nm,
            actual_pump_spm=math.nan,
        )
        with self.assertRaisesRegex(ValueError, "actual_pump_spm"):
            SimulationCoordinator(
                context,
                settings,
                initial_state=bad_state,
            )


if __name__ == "__main__":
    unittest.main()
