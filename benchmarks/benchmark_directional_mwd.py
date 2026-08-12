"""Standalone deterministic cost probes for directional/MWD additions.

The normal plant benchmark remains the fixed-step drilling throughput measure.
This script reports independent trajectory, torque-and-drag, EM, and mud-QPSK
costs so temporary transmit waveform work is never mistaken for every-step
drilling cost.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import FluidConfig
from rig_telemetry_sim.mwd import IdealMWDSurvey
from rig_telemetry_sim.physics.torque_drag import SoftStringTorqueAndDrag, TorqueDragInput, TorqueDragMode
from rig_telemetry_sim.reference_configs import sourced_vertical_reference_assembly
from rig_telemetry_sim.telemetry_transport import (
    EMTelemetryTransport,
    MudPulseQPSKTelemetryTransport,
    TelemetryCodec,
    TelemetryTransmissionContext,
)
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


def main() -> int:
    model = MinimumCurvatureTrajectory()
    stations = tuple(
        DirectionalStation.from_degrees(
            md_m=float(index * 5),
            inclination_deg=min(90.0, index * 0.09),
            azimuth_deg=90.0,
        )
        for index in range(1001)
    )
    start = time.perf_counter()
    trajectory = model.calculate(stations, name="benchmark")
    trajectory_s = time.perf_counter() - start
    inputs = TorqueDragInput(
        trajectory=trajectory,
        trajectory_calculator=model,
        bit_md_m=4_000.0,
        string_assembly=sourced_vertical_reference_assembly(),
        fluid_config=FluidConfig(),
        nominal_bit_wob_n=50_000.0,
        bit_torque_nm=2_000.0,
        mode=TorqueDragMode.ROTATING,
    )
    start = time.perf_counter()
    for _ in range(20):
        torque_drag = SoftStringTorqueAndDrag().calculate(inputs)
    torque_drag_s = (time.perf_counter() - start) / 20.0
    measurement = IdealMWDSurvey().measure(
        survey_id="benchmark",
        timestamp=datetime(2026, 1, 1),
        actual_station=trajectory.stations[-1],
        toolface_rad=0.0,
        toolface_reference="gravity",
        planned_md_m=trajectory.end_md_m,
    )
    frame = TelemetryCodec.survey_frame(measurement, 0)
    context = TelemetryTransmissionContext(4_000.0, seed=42, standpipe_pressure_kpa=10_000.0)
    start = time.perf_counter()
    em = EMTelemetryTransport().transmit(frame, context)
    em_s = time.perf_counter() - start
    start = time.perf_counter()
    mud = MudPulseQPSKTelemetryTransport().transmit(frame, context)
    mud_s = time.perf_counter() - start
    print(json.dumps({
        "trajectory_stations": len(trajectory.stations),
        "trajectory_build_s": trajectory_s,
        "torque_drag_mean_s": torque_drag_s,
        "torque_drag_segments": torque_drag.segment_count,
        "em_transmit_s": em_s,
        "em_waveform_samples": em.waveform_samples,
        "mud_qpsk_transmit_s": mud_s,
        "mud_qpsk_waveform_samples": mud.waveform_samples,
        "em_status": em.decode_status,
        "mud_status": mud.decode_status,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
