from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = REPOSITORY_ROOT / "benchmarks" / "benchmark_physics.py"


class BenchmarkSmokeTests(unittest.TestCase):
    def _load_benchmark_module(self):
        specification = importlib.util.spec_from_file_location(
            "benchmark_physics_smoke",
            BENCHMARK_PATH,
        )
        self.assertIsNotNone(specification)
        assert specification is not None
        module = importlib.util.module_from_spec(specification)
        assert specification.loader is not None
        specification.loader.exec_module(module)
        return module

    def test_operational_benchmark_reaches_its_documented_terminal_case(self) -> None:
        """Exercise benchmark wiring without asserting environment timing."""

        module = self._load_benchmark_module()

        result = module.run_operational_sequence(
            profile=False,
            trace_allocations=False,
        )

        self.assertEqual(result["case"], "operational_sequence")
        self.assertTrue(result["terminal"])
        self.assertEqual(result["final_hole_depth_m"], 20.2)
        # A rig-first run emits individual machinery/action completions rather
        # than a coarse scheduler activity per high-level phase.
        self.assertGreater(result["procedure_events"], 17)
        self.assertGreaterEqual(result["survey_events"], 1)
        self.assertEqual(result["telemetry_samples"], result["physics_steps"])

    def test_raw_kernel_benchmark_executes_its_current_plant_contract(self) -> None:
        module = self._load_benchmark_module()
        result = module.run_case(
            "smoke",
            duration_s=2.0,
            physics_dt_ms=1_000,
            telemetry_dt_ms=1_000,
            interval_count=1,
            string_component_count=0,
            profile=False,
            trace_allocations=False,
            progress_steps=0,
        )
        self.assertEqual(result["physics_steps"], 2)
        self.assertEqual(result["telemetry_samples"], 2)


if __name__ == "__main__":
    unittest.main()
