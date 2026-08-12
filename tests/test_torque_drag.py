"""Mechanism and adversarial tests for the soft-string torque-and-drag seam."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import FluidConfig
from rig_telemetry_sim.models import DrillStringAssembly, StringComponent
import rig_telemetry_sim.physics.torque_drag as torque_drag_module
from rig_telemetry_sim.physics.torque_drag import (
    SoftStringTorqueAndDrag,
    TorqueDragConfig,
    TorqueDragInput,
    TorqueDragMode,
)
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


class SoftStringTorqueAndDragTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assembly = DrillStringAssembly(
            name="TEST-ASSUMED uniform string",
            components_from_bit=(
                StringComponent(
                    name="TEST-ASSUMED tubular",
                    component_type="drill_collar",
                    length_m=1_000.0,
                    air_linear_weight_n_per_m=1_000.0,
                    outer_diameter_m=0.20,
                    inner_diameter_m=0.10,
                    is_bha_weight=True,
                    source_id="TEST-ASSUMED",
                ),
            ),
        )
        self.model = MinimumCurvatureTrajectory()
        self.fluid = FluidConfig(density_kg_per_m3=1_570.0)  # BF = 0.8 exactly

    def test_torque_drag_discretization_requires_positive_segment_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "maximum_segment_length_m"):
            TorqueDragConfig(maximum_segment_length_m=0.0)

    def test_geometry_cache_is_one_exact_boundary_and_forces_always_reintegrate(self) -> None:
        model = SoftStringTorqueAndDrag(TorqueDragConfig(axial_friction_factor=0.2))
        owner = object()
        base = replace(
            self._inputs(inclination_deg=65.0, mode=TorqueDragMode.ROTATING),
            surface_rpm=60.0,
            geometry_owner_token=owner,
            trajectory_geometry_revision=7,
            trajectory_prefix_revision=0,
            tubular_topology_revision=3,
        )
        with patch(
            "rig_telemetry_sim.physics.torque_drag._compile_trajectory_segment",
            wraps=torque_drag_module._compile_trajectory_segment,
        ) as build_geometry:
            rotating = model.calculate(base)
            pickup = model.calculate(
                replace(
                    base,
                    nominal_bit_wob_n=0.0,
                    bit_torque_nm=0.0,
                    mode=TorqueDragMode.PICKUP,
                )
            )
            self.assertEqual(build_geometry.call_count, 1)
            self.assertNotEqual(rotating.surface_hookload_n, pickup.surface_hookload_n)
            self.assertEqual(model.geometry_cache_stats, (1, 1))

            model.calculate(replace(base, trajectory_geometry_revision=8))
            self.assertEqual(build_geometry.call_count, 1)
            model.calculate(
                replace(
                    base,
                    trajectory_geometry_revision=8,
                    trajectory_prefix_revision=1,
                )
            )
            self.assertEqual(build_geometry.call_count, 2)
            model.calculate(
                replace(
                    base,
                    trajectory_geometry_revision=8,
                    trajectory_prefix_revision=1,
                    tubular_topology_revision=4,
                )
            )
            self.assertEqual(build_geometry.call_count, 3)
            model.calculate(
                replace(
                    base,
                    trajectory_geometry_revision=8,
                    trajectory_prefix_revision=1,
                    tubular_topology_revision=4,
                    bit_md_m=99.0,
                )
            )
            self.assertEqual(build_geometry.call_count, 4)
        self.assertEqual(model.geometry_cache_stats, (1, 5))
        self.assertEqual(model.compiled_geometry_stats, (1, 4))

    def test_geometry_cache_rejects_unowned_or_custom_calculator_geometry(self) -> None:
        class CustomMinimumCurvature(MinimumCurvatureTrajectory):
            pass

        model = SoftStringTorqueAndDrag()
        base = self._inputs(inclination_deg=65.0, mode=TorqueDragMode.ROTATING)
        with self.assertRaisesRegex(ValueError, "supplied together"):
            replace(base, geometry_owner_token=object())

        custom = CustomMinimumCurvature()
        custom_trajectory = custom.calculate(
            (
                DirectionalStation.from_degrees(
                    md_m=0.0,
                    inclination_deg=65.0,
                    azimuth_deg=0.0,
                ),
                DirectionalStation.from_degrees(
                    md_m=100.0,
                    inclination_deg=65.0,
                    azimuth_deg=0.0,
                ),
            )
        )
        custom_input = replace(
            base,
            trajectory=custom_trajectory,
            trajectory_calculator=custom,
            geometry_owner_token=object(),
            trajectory_geometry_revision=1,
            trajectory_prefix_revision=1,
            tubular_topology_revision=1,
        )
        model.calculate(custom_input)
        model.calculate(custom_input)
        self.assertEqual(model.geometry_cache_stats, (0, 2))

    def test_compiled_historical_prefix_matches_cold_geometry_as_live_endpoint_moves(self) -> None:
        owner = object()
        cached_model = SoftStringTorqueAndDrag(
            TorqueDragConfig(axial_friction_factor=0.2)
        )
        cold_model = SoftStringTorqueAndDrag(
            TorqueDragConfig(axial_friction_factor=0.2)
        )
        for revision, end_md_m, end_inclination_deg in (
            (1, 100.0, 66.0),
            (2, 101.0, 66.1),
        ):
            trajectory = self.model.calculate(
                (
                    DirectionalStation.from_degrees(
                        md_m=0.0,
                        inclination_deg=65.0,
                        azimuth_deg=5.0,
                    ),
                    DirectionalStation.from_degrees(
                        md_m=90.0,
                        inclination_deg=65.5,
                        azimuth_deg=5.5,
                    ),
                    DirectionalStation.from_degrees(
                        md_m=end_md_m,
                        inclination_deg=end_inclination_deg,
                        azimuth_deg=6.0,
                    ),
                ),
                name="TEST-ASSUMED moving live endpoint",
            )
            cold = TorqueDragInput(
                trajectory=trajectory,
                trajectory_calculator=self.model,
                bit_md_m=end_md_m,
                string_assembly=self.assembly,
                fluid_config=self.fluid,
                nominal_bit_wob_n=20_000.0,
                bit_torque_nm=1_000.0,
                mode=TorqueDragMode.ROTATING,
                surface_rpm=60.0,
            )
            expected = cold_model.calculate(cold)
            actual = cached_model.calculate(
                replace(
                    cold,
                    geometry_owner_token=owner,
                    trajectory_geometry_revision=revision,
                    trajectory_prefix_revision=0,
                    tubular_topology_revision=0,
                )
            )
            self.assertEqual(actual, expected)
        reused, rebuilt = cached_model.compiled_geometry_stats
        self.assertGreaterEqual(reused, 1)
        self.assertGreaterEqual(rebuilt, 3)

    def _inputs(self, *, inclination_deg: float, mode: TorqueDragMode, wob_n: float = 20_000.0, torque_nm: float = 1_000.0):
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=inclination_deg, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=100.0, inclination_deg=inclination_deg, azimuth_deg=0.0),
            ),
            name="TEST-ASSUMED path",
        )
        return TorqueDragInput(
            trajectory=trajectory,
            trajectory_calculator=self.model,
            bit_md_m=100.0,
            string_assembly=self.assembly,
            fluid_config=self.fluid,
            nominal_bit_wob_n=wob_n,
            bit_torque_nm=torque_nm,
            mode=mode,
        )

    def test_vertical_frictionless_limit_recovers_phase5_force_balance(self) -> None:
        result = SoftStringTorqueAndDrag(TorqueDragConfig(axial_friction_factor=0.3)).calculate(
            self._inputs(inclination_deg=0.0, mode=TorqueDragMode.ROTATING)
        )
        # 100 m × 1,000 N/m × 0.8 buoyancy - 20 kN bit WOB.
        self.assertAlmostEqual(result.surface_hookload_n, 60_000.0, places=8)
        self.assertAlmostEqual(result.actual_bit_wob_n, 20_000.0, places=8)
        self.assertAlmostEqual(result.total_normal_force_n, 0.0, places=10)
        self.assertAlmostEqual(result.axial_friction_force_n, 0.0, places=10)
        self.assertAlmostEqual(result.surface_reflected_torque_nm, 1_000.0, places=10)

    def test_buoyancy_uses_the_explicit_axial_material_density(self) -> None:
        baseline = self._inputs(inclination_deg=0.0, mode=TorqueDragMode.ROTATING)
        changed_density = replace(baseline, steel_density_kg_per_m3=8_000.0)
        result = SoftStringTorqueAndDrag().calculate(changed_density)
        # 100 m × 1,000 N/m × (1 - 1570 / 8000) - 20 kN bit WOB.
        self.assertAlmostEqual(result.surface_hookload_n, 60_375.0, places=8)

    def test_string_component_boundaries_are_physical_integration_boundaries(self) -> None:
        assembly = DrillStringAssembly(
            name="TEST-ASSUMED two-weight string",
            components_from_bit=(
                StringComponent(
                    name="TEST-ASSUMED lower",
                    component_type="drill_collar",
                    length_m=40.0,
                    air_linear_weight_n_per_m=1_000.0,
                    outer_diameter_m=0.20,
                    inner_diameter_m=0.10,
                    is_bha_weight=True,
                    source_id="TEST-ASSUMED",
                ),
                StringComponent(
                    name="TEST-ASSUMED upper",
                    component_type="drill_pipe",
                    length_m=60.0,
                    air_linear_weight_n_per_m=2_000.0,
                    outer_diameter_m=0.15,
                    inner_diameter_m=0.10,
                    is_bha_weight=False,
                    source_id="TEST-ASSUMED",
                ),
            ),
        )
        inputs = self._inputs(inclination_deg=0.0, mode=TorqueDragMode.ROTATING, wob_n=10_000.0)
        result = SoftStringTorqueAndDrag(
            TorqueDragConfig(axial_friction_factor=0.0, maximum_segment_length_m=100.0)
        ).calculate(replace(inputs, string_assembly=assembly))
        # 0.8 buoyancy × (40 m × 1 kN/m + 60 m × 2 kN/m) - 10 kN WOB.
        self.assertAlmostEqual(result.surface_hookload_n, 118_000.0, places=8)
        self.assertEqual(result.segment_count, 2)

    def test_pickup_and_slackoff_use_opposite_axial_friction_signs(self) -> None:
        model = SoftStringTorqueAndDrag(TorqueDragConfig(axial_friction_factor=0.1))
        pickup = model.calculate(self._inputs(inclination_deg=60.0, mode=TorqueDragMode.PICKUP))
        slackoff = model.calculate(self._inputs(inclination_deg=60.0, mode=TorqueDragMode.SLACKOFF))
        rotating = model.calculate(self._inputs(inclination_deg=60.0, mode=TorqueDragMode.ROTATING))
        self.assertGreater(pickup.surface_hookload_n, rotating.surface_hookload_n)
        self.assertLess(slackoff.actual_bit_wob_n, 20_000.0)
        self.assertGreater(slackoff.total_normal_force_n, 0.0)

    def test_rotational_friction_adds_to_surface_reflected_torque_only_when_rotating(self) -> None:
        model = SoftStringTorqueAndDrag(TorqueDragConfig(axial_friction_factor=0.2))
        rotary = model.calculate(
            replace(
                self._inputs(
                    inclination_deg=75.0,
                    mode=TorqueDragMode.ROTATING,
                    torque_nm=1_000.0,
                ),
                surface_rpm=60.0,
            )
        )
        slide = model.calculate(self._inputs(inclination_deg=75.0, mode=TorqueDragMode.SLIDING, torque_nm=1_000.0))
        self.assertGreater(rotary.rotational_friction_torque_nm, 0.0)
        self.assertGreater(rotary.surface_reflected_torque_nm, 1_000.0)
        self.assertEqual(slide.surface_reflected_torque_nm, 0.0)

    def test_rotational_contact_reaction_opposes_the_declared_rotation_direction(self) -> None:
        """The T&D contact result is signed even though rotary demand is a magnitude."""

        model = SoftStringTorqueAndDrag(TorqueDragConfig(axial_friction_factor=0.2))
        forward = model.calculate(
            replace(
                self._inputs(inclination_deg=75.0, mode=TorqueDragMode.ROTATING),
                surface_rpm=70.0,
            )
        )
        reverse = model.calculate(
            replace(
                self._inputs(inclination_deg=75.0, mode=TorqueDragMode.ROTATING),
                surface_rpm=-70.0,
            )
        )
        stopped = model.calculate(
            replace(
                self._inputs(inclination_deg=75.0, mode=TorqueDragMode.ROTATING),
                surface_rpm=0.0,
            )
        )
        self.assertGreater(forward.rotational_friction_torque_nm, 0.0)
        self.assertAlmostEqual(
            forward.rotational_reaction_torque_nm,
            -forward.rotational_friction_torque_nm,
            places=10,
        )
        self.assertAlmostEqual(
            reverse.rotational_reaction_torque_nm,
            forward.rotational_friction_torque_nm,
            places=10,
        )
        self.assertEqual(stopped.rotational_friction_torque_nm, 0.0)
        self.assertEqual(stopped.rotational_reaction_torque_nm, 0.0)

    def test_curvature_creates_normal_load_without_gravity_normal_component(self) -> None:
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=100.0, inclination_deg=30.0, azimuth_deg=0.0),
            )
        )
        result = SoftStringTorqueAndDrag(TorqueDragConfig(axial_friction_factor=0.1)).calculate(
            TorqueDragInput(
                trajectory=trajectory,
                trajectory_calculator=self.model,
                bit_md_m=100.0,
                string_assembly=self.assembly,
                fluid_config=self.fluid,
                nominal_bit_wob_n=10_000.0,
                bit_torque_nm=0.0,
                mode=TorqueDragMode.ROTATING,
                surface_rpm=60.0,
            )
        )
        self.assertGreater(result.total_normal_force_n, 0.0)
        self.assertGreater(result.rotational_friction_torque_nm, 0.0)

    def test_curvature_normal_uses_each_resampled_piece_dogleg(self) -> None:
        # Negligible tubular weight isolates the tension × dogleg contact term.
        # A 30° dogleg over 120 m has the same integrated curvature contact
        # whether the soft-string path is one 120 m piece or four 30 m pieces.
        assembly = DrillStringAssembly(
            name="TEST-ASSUMED negligible-weight curvature string",
            components_from_bit=(
                StringComponent(
                    name="TEST-ASSUMED negligible tubular",
                    component_type="drill_collar",
                    length_m=120.0,
                    air_linear_weight_n_per_m=1.0e-9,
                    outer_diameter_m=0.20,
                    inner_diameter_m=0.10,
                    is_bha_weight=True,
                    source_id="TEST-ASSUMED",
                ),
            ),
        )
        trajectory = self.model.calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=120.0, inclination_deg=30.0, azimuth_deg=0.0),
            )
        )
        inputs = TorqueDragInput(
            trajectory=trajectory,
            trajectory_calculator=self.model,
            bit_md_m=120.0,
            string_assembly=assembly,
            fluid_config=self.fluid,
            nominal_bit_wob_n=100_000.0,
            bit_torque_nm=0.0,
            mode=TorqueDragMode.ROTATING,
        )
        whole = SoftStringTorqueAndDrag(
            TorqueDragConfig(axial_friction_factor=0.0, maximum_segment_length_m=120.0)
        ).calculate(inputs)
        subdivided = SoftStringTorqueAndDrag(
            TorqueDragConfig(axial_friction_factor=0.0, maximum_segment_length_m=30.0)
        ).calculate(inputs)
        expected = 100_000.0 * math.radians(30.0)
        self.assertAlmostEqual(whole.total_normal_force_n, expected, places=5)
        self.assertAlmostEqual(subdivided.total_normal_force_n, expected, places=5)

    def test_surface_compression_is_reported_as_outside_tension_only_validity(self) -> None:
        result = SoftStringTorqueAndDrag().calculate(
            self._inputs(
                inclination_deg=90.0,
                mode=TorqueDragMode.ROTATING,
                wob_n=20_000.0,
            )
        )
        self.assertEqual(result.surface_hookload_n, 0.0)
        self.assertFalse(result.valid)
        self.assertEqual(result.limit_reason, "surface_compression_unsupported")


if __name__ == "__main__":
    unittest.main()
