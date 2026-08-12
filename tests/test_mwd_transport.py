"""MWD truth/measurement and physical telemetry transport validation."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.mwd import IdealMWDSurvey
from rig_telemetry_sim.telemetry_transport import (
    EMTelemetryConfig,
    EMTelemetryTransport,
    MudPulseQPSKConfig,
    MudPulseQPSKTelemetryTransport,
    TelemetryCodec,
    TelemetryTransmissionContext,
)
from rig_telemetry_sim.telemetry_transport import _qpsk_decide, _qpsk_map
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


class MWDMeasurementTests(unittest.TestCase):
    def test_ideal_survey_consumes_actual_station_not_planned_orientation(self) -> None:
        actual = MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=100.0, inclination_deg=20.0, azimuth_deg=45.0),
            )
        ).stations[-1]
        measurement = IdealMWDSurvey().measure(
            survey_id="S-001",
            timestamp=datetime(2026, 1, 1),
            actual_station=actual,
            toolface_rad=0.2,
            toolface_reference="gravity",
            planned_md_m=101.0,
        )
        self.assertEqual(measurement.md_m, 100.0)
        self.assertEqual(measurement.inclination_rad, actual.inclination_rad)
        self.assertEqual(measurement.quality, "ideal")
        self.assertNotEqual(measurement.planned_md_m, measurement.md_m)


class TelemetryTransportTests(unittest.TestCase):
    def setUp(self) -> None:
        station = MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=100.0, inclination_deg=20.0, azimuth_deg=45.0),
            )
        ).stations[-1]
        measurement = IdealMWDSurvey().measure(
            survey_id="S-001",
            timestamp=datetime(2026, 1, 1),
            actual_station=station,
            toolface_rad=0.2,
            toolface_reference="gravity",
            planned_md_m=100.0,
        )
        self.frame = TelemetryCodec.survey_frame(measurement, sequence=7)

    def test_frame_crc_prevents_direct_payload_acceptance(self) -> None:
        encoded = bytearray(TelemetryCodec.encode_frame(self.frame))
        encoded[12] ^= 0x01
        self.assertIsNone(TelemetryCodec.decode_frame(bytes(encoded)))

    def test_em_waveform_decodes_nominal_frame_and_depth_changes_signal(self) -> None:
        transport = EMTelemetryTransport()
        shallow = transport.transmit(self.frame, TelemetryTransmissionContext(depth_m=100.0, seed=42))
        deep = transport.transmit(self.frame, TelemetryTransmissionContext(depth_m=3_000.0, seed=42))
        self.assertEqual(shallow.decode_status, "decoded")
        self.assertEqual(shallow.decoded_survey.md_m, 100.0)
        self.assertLess(deep.received_amplitude, shallow.received_amplitude)
        self.assertGreater(shallow.waveform_samples, 0)
        self.assertEqual(shallow, transport.transmit(self.frame, TelemetryTransmissionContext(depth_m=100.0, seed=42)))

    def test_em_decode_failure_emerges_from_low_snr_waveform(self) -> None:
        transmission = EMTelemetryTransport(
            EMTelemetryConfig(transmitter_amplitude_v=1.0e-6, receiver_noise_rms_v=10.0)
        ).transmit(self.frame, TelemetryTransmissionContext(depth_m=4_000.0, seed=9))
        self.assertEqual(transmission.decode_status, "frame_check_failed")
        self.assertIsNone(transmission.decoded_frame)

    def test_mud_pulse_qpsk_decodes_through_pressure_waveform_without_mutating_spp(self) -> None:
        context = TelemetryTransmissionContext(depth_m=1_000.0, seed=42, standpipe_pressure_kpa=12_000.0)
        transmission = MudPulseQPSKTelemetryTransport().transmit(self.frame, context)
        self.assertEqual(transmission.decode_status, "decoded")
        self.assertAlmostEqual(transmission.decoded_survey.azimuth_rad, 0.7853981633974483)
        self.assertEqual(context.standpipe_pressure_kpa, 12_000.0)
        self.assertGreater(transmission.propagation_delay_s, 0.0)
        self.assertGreater(transmission.transmit_duration_s, 0.0)

    def test_mud_pulse_qpsk_low_snr_fails_frame_check(self) -> None:
        transmission = MudPulseQPSKTelemetryTransport(
            MudPulseQPSKConfig(pulse_amplitude_kpa=0.001, pressure_noise_rms_kpa=100.0)
        ).transmit(self.frame, TelemetryTransmissionContext(depth_m=5_000.0, seed=3, standpipe_pressure_kpa=10_000.0))
        self.assertEqual(transmission.decode_status, "frame_check_failed")

    def test_qpsk_gray_mapping_and_noiseless_decision_round_trip(self) -> None:
        import numpy as np

        bits = np.asarray([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.uint8)
        in_phase, quadrature = _qpsk_map(bits)
        magnitude = 1.0 / math.sqrt(2.0)
        self.assertEqual(
            list(zip(in_phase.tolist(), quadrature.tolist())),
            [(magnitude, magnitude), (-magnitude, magnitude), (-magnitude, -magnitude), (magnitude, -magnitude)],
        )
        self.assertEqual(_qpsk_decide(in_phase, quadrature).tolist(), bits.tolist())

    def test_successful_transports_recover_the_measured_survey_payload(self) -> None:
        expected = TelemetryCodec.decode_survey(self.frame)
        for transport, context in (
            (EMTelemetryTransport(), TelemetryTransmissionContext(depth_m=100.0, seed=42)),
            (MudPulseQPSKTelemetryTransport(), TelemetryTransmissionContext(depth_m=1_000.0, seed=42, standpipe_pressure_kpa=12_000.0)),
        ):
            transmission = transport.transmit(self.frame, context)
            self.assertEqual(transmission.decode_status, "decoded")
            self.assertEqual(transmission.decoded_survey, expected)


if __name__ == "__main__":
    unittest.main()
