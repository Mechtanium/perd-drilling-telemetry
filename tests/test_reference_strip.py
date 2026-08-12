"""Reference-strip calibration stays causal and transparent."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.reference_strip import (
    CalibrationParameter,
    ReferenceStrip,
    calibrate_dynamic_response_parameter,
    calibrate_scalar_parameter,
)


class ReferenceStripTests(unittest.TestCase):
    def test_scalar_fit_reports_owned_parameter_bounds_and_residuals(self) -> None:
        strip = ReferenceStrip(
            source_id="public-demo-strip",
            source_kind="MEASURED_STRIP",
            start_md_m=100.0,
            end_md_m=110.0,
            channels={"rop_m_per_hr": (12.0, 12.0)},
            channel_units={"rop_m_per_hr": "m/h"},
            provenance="Public demonstration evidence.",
            license_citation="CC BY 4.0",
        )
        parameter = CalibrationParameter(
            name="formation.specific_energy_multiplier",
            owner="CALIBRATED_PROXY",
            initial_value=1.0,
            lower_bound=0.5,
            upper_bound=2.0,
        )
        report = calibrate_scalar_parameter(
            strip,
            parameter,
            lambda value: {"rop_m_per_hr": (value * 8.0,)},
            evaluations=7,
        )
        self.assertEqual(report.final_value, 1.5)
        self.assertGreater(report.objective_initial, report.objective_final)
        self.assertEqual(report.objective_components["rop_m_per_hr"], 0.0)
        self.assertIn("CALIBRATED_PROXY", report.warnings[1])

    def test_dynamic_trajectory_fit_reports_explicit_dynamic_provenance(self) -> None:
        strip = ReferenceStrip(
            source_id="public-transition-demo",
            source_kind="MEASURED_STRIP",
            start_md_m=100.0,
            end_md_m=101.0,
            channels={"pump_spm": (10.0, 20.0, 30.0)},
            channel_units={"pump_spm": "SPM"},
            provenance="Public demonstration evidence.",
        )
        parameter = CalibrationParameter(
            name="pumps.spool_acceleration",
            owner="EQUIPMENT",
            initial_value=10.0,
            lower_bound=5.0,
            upper_bound=20.0,
            subsystem="pumps",
            units="SPM/s2",
            provenance="CALIBRATED",
            parameter_kind="dynamic",
        )
        report = calibrate_dynamic_response_parameter(
            strip,
            parameter,
            lambda value: {"pump_spm": (value, value * 2.0, value * 3.0)},
        )
        self.assertEqual(report.final_value, 10.0)
        self.assertEqual(report.parameter.subsystem, "pumps")
        self.assertEqual(report.parameter.provenance, "CALIBRATED")
        self.assertIn("Dynamic and stochastic", report.warnings[-1])


if __name__ == "__main__":
    unittest.main()
