"""Public CLI behavior for routine user-facing failures."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.cli import main
from rig_telemetry_sim.resources import bundled_data_path


class CLITests(unittest.TestCase):
    def test_missing_scenario_is_a_clean_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    main(["generate", str(Path(temporary) / "missing.json"), "--no-parquet"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("No such file", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_declared_runtime_export_failure_is_a_clean_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            scenario = str(bundled_data_path("examples/vertical_reference.json"))
            stderr = io.StringIO()
            with patch(
                "rig_telemetry_sim.cli.export_run_result",
                side_effect=RuntimeError("Parquet export requires the project pyarrow dependency"),
            ), contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    main([
                        "generate", str(scenario), "--allow-prepositioned-fixture",
                        "--output", str(Path(temporary) / "out"),
                    ])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("pyarrow", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_reference_quick_steps_require_quick_mode(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                main(["references", "validate", "--quick-steps", "10"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--quick-steps requires --quick", stderr.getvalue())

    def test_examples_list_separates_generated_operations_from_fixtures(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(["examples", "list"]), 0)
        listing = json.loads(stdout.getvalue())
        self.assertIn(
            "substantial_trip_100m_drilling_example.json",
            listing["surface_to_surface_operations"],
        )
        self.assertIn(
            "build_and_hold_motor_full_operation.json",
            listing["surface_to_surface_operations"],
        )
        self.assertIn(
            "forge_78b_32_motor_vertical_reference.json",
            listing["developer_prepositioned_fixtures"],
        )


if __name__ == "__main__":
    unittest.main()
