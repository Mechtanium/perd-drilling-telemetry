from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import SimulationSettings
from rig_telemetry_sim.simulation import SimulationClock


class SimulationSettingsTests(unittest.TestCase):
    def test_validates_positive_intervals_and_integral_cadence_ratio(self) -> None:
        settings = SimulationSettings(physics_dt_ms=500, telemetry_dt_ms=2_000)
        self.assertEqual(settings.physics_dt_s, 0.5)
        self.assertEqual(settings.telemetry_dt_s, 2.0)
        self.assertEqual(settings.telemetry_steps, 4)

        for values, message in (
            ({"physics_dt_ms": 0}, "physics_dt_ms"),
            ({"telemetry_dt_ms": 0}, "telemetry_dt_ms"),
            (
                {"physics_dt_ms": 1_000, "telemetry_dt_ms": 1_500},
                "integer multiple",
            ),
            ({"max_physics_steps": 0}, "max_physics_steps"),
        ):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, message):
                    SimulationSettings(**values)


class SimulationClockTests(unittest.TestCase):
    def test_physics_steps_and_telemetry_cadence_are_exact(self) -> None:
        start = datetime(2026, 5, 1, 6, 0, 0)
        clock = SimulationClock(start, physics_dt_ms=500, telemetry_dt_ms=2_000)
        due_times = []
        for _ in range(20):
            clock = clock.advance()
            if clock.telemetry_due:
                due_times.append(clock.timestamp)

        self.assertEqual(clock.physics_step_index, 20)
        self.assertEqual(clock.elapsed_ms, 10_000)
        self.assertEqual(clock.timestamp, start + timedelta(seconds=10))
        self.assertEqual(
            due_times,
            [start + timedelta(seconds=seconds) for seconds in (2, 4, 6, 8, 10)],
        )
        self.assertEqual(clock.telemetry_step_index, 5)

    def test_cadence_does_not_drift_over_many_steps(self) -> None:
        start = datetime(2026, 5, 1, 6, 0, 0)
        clock = SimulationClock(start, physics_dt_ms=250, telemetry_dt_ms=1_000)
        due_count = 0
        for _ in range(10_000):
            clock = clock.advance()
            due_count += int(clock.telemetry_due)

        self.assertEqual(clock.elapsed_ms, 2_500_000)
        self.assertEqual(clock.timestamp, start + timedelta(seconds=2_500))
        self.assertEqual(due_count, 2_500)
        self.assertEqual(clock.telemetry_step_index, 2_500)


if __name__ == "__main__":
    unittest.main()
