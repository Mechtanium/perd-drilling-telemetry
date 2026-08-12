"""Observed telemetry is a deterministic transform and cannot mutate truth."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.models import IdealSurfaceValues
from rig_telemetry_sim.sensors import ReferenceSurfaceSensor, SurfaceSensorConfig


class SurfaceSensorTests(unittest.TestCase):
    def _ideal(self) -> IdealSurfaceValues:
        return IdealSurfaceValues(
            timestamp=datetime(2026, 1, 1), bit_depth_m=1.0, hole_depth_m=1.0,
            string_feed_position_m=1.0, string_feed_velocity_m_per_s=0.0, on_bottom=True,
            hookload_n=10.0, string_hookload_n=10.0, weight_on_bit_n=2.0, actual_pump_spm=120.0,
            flow_rate_m3_per_min=1.0, standpipe_pressure_kpa=5_000.0,
            differential_pressure_kpa=0.0, differential_pressure_baseline_valid=True,
            actual_surface_rpm=70.0, surface_torque_nm=1_000.0, rotary_power_w=1.0,
            rotary_limit_active=False, bit_rpm=70.0, bit_torque_nm=1_000.0,
            rop_m_per_hr=10.0, mechanical_specific_energy_pa=1.0,
            drilling_torque_limited=False, drilling_model_validity_warning=False,
            drilling_limit_active=False,
        )

    def test_observation_is_deterministic_and_preserves_ideal_truth(self) -> None:
        ideal = self._ideal()
        model = ReferenceSurfaceSensor(
            SurfaceSensorConfig(
                gaussian_noise_std=(("standpipe_pressure_kpa", 10.0),),
                quantization_step=(("actual_surface_rpm", 0.5),),
            )
        )
        first = model.observe(ideal, seed=42, sample_index=1)
        second = model.observe(ideal, seed=42, sample_index=1)
        self.assertEqual(first, second)
        self.assertEqual(ideal.standpipe_pressure_kpa, 5_000.0)
        self.assertNotEqual(first.values["standpipe_pressure_kpa"], ideal.standpipe_pressure_kpa)
        self.assertEqual(first.values["actual_surface_rpm"], 70.0)
        self.assertFalse(hasattr(first.values, "__setitem__"))


if __name__ == "__main__":
    unittest.main()
