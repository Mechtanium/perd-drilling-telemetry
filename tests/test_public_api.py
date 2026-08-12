"""The intentional package-root v0.1 API is exact, not additive."""

from __future__ import annotations

import builtins
import importlib.abc
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock
import warnings


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

import rig_telemetry_sim as rts


EXPECTED_PUBLIC_API = (
    "ControlIntent", "AxialMechanicsConfig", "BitConfig", "DrillingMode",
    "DrillStringAssembly", "FormationInterval", "FormationProfile", "FluidConfig",
    "GroundTruthEvent", "HydraulicConfig", "IdealSurfaceValues",
    "OperationalScheduleConfig", "PDMConfig", "ProcedureProfile", "PipeJoint",
    "PhysicalState", "RotaryDriveConfig", "RunContext", "RunPlan",
    "RigInitialization", "RigProfile", "RigStateSnapshot", "StringComponent",
    "SimulationClock", "SimulationCoordinator", "SimulationResult",
    "SimulationSettings", "SimulationStep", "SurfaceRotaryBitCouplingConfig",
    "SurveyEvent", "SurveyMeasurement", "SurveyModel", "TubularInventorySnapshot",
    "IdealMWDSurvey", "DirectionalStation", "TrajectoryStation", "Trajectory",
    "TrajectoryCalculator", "MinimumCurvatureTrajectory", "WellPlan",
    "GeneratedWellPlanConfig", "generate_well_plan", "TorqueAndDragModel",
    "TorqueDragConfig", "TorqueDragInput", "TorqueDragMode", "TorqueDragResult",
    "SoftStringTorqueAndDrag", "SteeringModel", "SteeringConfig",
    "BentMotorSteering", "DirectionalController", "DirectionalControllerConfig",
    "DirectionalDecision", "RuleBasedDirectionalController", "SteeringInput",
    "SteeringUpdate", "TelemetryCodec", "TelemetryFrame", "TelemetryTransport",
    "TelemetryTransmission", "TelemetryTransmissionContext", "SurveyPacket",
    "EMTelemetryConfig", "EMTelemetryTransport", "MudPulseQPSKConfig",
    "MudPulseQPSKTelemetryTransport", "SurfaceSensorModel", "SurfaceSensorConfig",
    "ReferenceSurfaceSensor", "ObservedTelemetry", "build_generated_run_context",
    "build_run_context", "generate_physical_pipe_tally", "generic_8p5in_pdc_bit",
    "generic_medium_strength_formation_profile", "sourced_baker_hughes_d075_5095c_pdm",
    "sourced_vertical_reference_assembly", "sourced_nov_tds_10sh_rotary_drive",
    "procedure_profile", "rig_profile", "SCENARIO_SCHEMA_VERSION", "Scenario",
    "load_scenario", "scenario_from_mapping", "run_scenario", "export_run_result",
    "FIELD_SURFACE_PROFILE", "FIELD_SURVEY_PROFILE", "CANONICAL_SI_PROFILE",
    "OUTPUT_SCHEMA_VERSION", "field_surface_records", "surface_records",
    "survey_records", "bundled_example_names",
)


class PublicAPITests(unittest.TestCase):
    def test_root_manifest_is_exact_and_resolvable(self) -> None:
        self.assertEqual(tuple(rts.__all__), EXPECTED_PUBLIC_API)
        self.assertEqual(len(set(rts.__all__)), len(rts.__all__))
        for name in EXPECTED_PUBLIC_API:
            with self.subTest(name=name):
                self.assertTrue(hasattr(rts, name))

    def test_retired_authorities_are_not_root_public(self) -> None:
        for name in (
            "OperationalScheduler", "PlanningConfig", "RunGenerationConfig",
            "ScheduledActivity", "SchedulerMilestone", "SchedulerObservation",
            "SchedulerState", "RigProcedureExecutor", "RigState", "Stand",
            "TubularInventory", "TubularJoint", "generate_pipe_tally_for_run",
            "generate_run_plans_and_pipe_tally",
        ):
            with self.subTest(name=name):
                self.assertNotIn(name, rts.__all__)
                self.assertFalse(hasattr(rts, name))

    def test_developer_fixture_helpers_live_in_explicit_specialist_module(self) -> None:
        from rig_telemetry_sim.scenario import (
            full_operation_from_prepositioned_fixture,
            run_prepositioned_fixture,
        )

        self.assertTrue(callable(full_operation_from_prepositioned_fixture))
        self.assertTrue(callable(run_prepositioned_fixture))
        self.assertNotIn("run_prepositioned_fixture", rts.__all__)

    def test_resources_module_supports_python_310_traversable_location(self) -> None:
        """Exercise the import path used before importlib.resources.abc existed."""

        module_path = REPOSITORY_ROOT / "src" / "rig_telemetry_sim" / "resources.py"
        spec = importlib.util.spec_from_file_location(
            "python310_resources_compatibility_probe",
            module_path,
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        real_import = builtins.__import__

        def import_without_resources_abc(
            name,
            globals=None,
            locals=None,
            fromlist=(),
            level=0,
        ):
            if name == "importlib.resources.abc":
                raise ImportError("simulated Python 3.10 importlib layout")
            return real_import(name, globals, locals, fromlist, level)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with mock.patch(
                "builtins.__import__",
                side_effect=import_without_resources_abc,
            ):
                spec.loader.exec_module(module)

        self.assertIs(module.Traversable, importlib.abc.Traversable)


if __name__ == "__main__":
    unittest.main()
