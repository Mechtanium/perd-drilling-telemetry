from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import AxialMechanicsConfig, FluidConfig
from rig_telemetry_sim.models import ControlIntent, DrillStringAssembly, PhysicalState
from rig_telemetry_sim.physics.hoisting import (
    advance_hoisting,
    buoyancy_factor,
    surface_hookload_n,
    suspended_string_properties,
    validate_axial_state,
)
from rig_telemetry_sim.reference_configs import sourced_vertical_reference_assembly
from rig_telemetry_sim.telemetry import project_ideal_surface_values
from rig_telemetry_sim.units import (
    FOOT_TO_M,
    INCH_TO_M,
    LBF_TO_N,
    feet_to_metres,
    inches_to_metres,
    pounds_force_per_foot_to_newtons_per_metre,
)


def _state(*, hole_depth_m: float, string_feed_position_m: float) -> PhysicalState:
    """Construct a prior plant state; hoisting recomputes its axial facts."""

    return PhysicalState(
        timestamp=datetime(2026, 8, 7, 12, 0, 0),
        bit_depth_m=min(string_feed_position_m, hole_depth_m),
        hole_depth_m=hole_depth_m,
        string_feed_position_m=string_feed_position_m,
        bit_bottom_clearance_m=max(hole_depth_m - string_feed_position_m, 0.0),
        on_bottom=string_feed_position_m >= hole_depth_m,
    )


def _intent(
    *,
    mode: str,
    target_m: float | None = None,
    set_down_m: float = 0.0,
) -> ControlIntent:
    return ControlIntent(
        circulation_enabled=False,
        pump_speed_command_spm=0.0,
        rotary_speed_command_rpm=0.0,
        hoist_mode=mode,  # type: ignore[arg-type]
        hoist_target_depth_m=target_m,
        set_down_enabled=set_down_m > 0.0,
        connection_state="none",
        set_down_distance_command_m=set_down_m,
    )


def _state_after_hoisting(state: PhysicalState, update) -> PhysicalState:
    """Carry an axial update forward without introducing a second plant model."""

    return replace(
        state,
        string_feed_position_m=update.string_feed_position_m,
        string_feed_velocity_m_per_s=update.string_feed_velocity_m_per_s,
        bit_depth_m=update.bit_depth_m,
        bit_bottom_clearance_m=update.bit_bottom_clearance_m,
        on_bottom=update.on_bottom,
        suspended_buoyed_weight_n=update.suspended_buoyed_weight_n,
        available_bha_buoyed_weight_n=update.available_bha_buoyed_weight_n,
        axial_stiffness_n_per_m=update.axial_stiffness_n_per_m,
        axial_compression_m=update.axial_compression_m,
        hookload_n=update.hookload_n,
        weight_on_bit_n=update.weight_on_bit_n,
        hoist_limit_active=update.hoist_limit_active,
    )


class UnitAndReferenceAssemblyTests(unittest.TestCase):
    def test_field_to_si_conversions_are_explicit_and_exact(self) -> None:
        self.assertEqual(INCH_TO_M, 0.0254)
        self.assertEqual(FOOT_TO_M, 0.3048)
        self.assertEqual(inches_to_metres(6.75), 0.17145)
        self.assertEqual(feet_to_metres(31.5), 9.6012)
        self.assertAlmostEqual(LBF_TO_N, 4.4482216152605, places=13)
        self.assertAlmostEqual(
            pounds_force_per_foot_to_newtons_per_metre(100.53),
            1_467.1250622773557,
            places=9,
        )

    def test_named_reference_assembly_uses_documented_oem_quantities(self) -> None:
        assembly = sourced_vertical_reference_assembly()
        collars, drill_pipe = assembly.components_from_bit
        self.assertEqual(assembly.name, "sourced-5in-s135-dp-plus-6p75in-spiral-dc-v1")
        self.assertEqual(collars.source_id, "OEM-QRT-DC-675-2813")
        self.assertEqual(drill_pipe.source_id, "OEM-TSC-DP-5IN-S135-PTECH51")
        self.assertAlmostEqual(collars.length_m, 8.0 * 31.5 * FOOT_TO_M, places=12)
        self.assertAlmostEqual(collars.outer_diameter_m, 6.75 * INCH_TO_M, places=12)
        self.assertAlmostEqual(collars.inner_diameter_m, 2.813 * INCH_TO_M, places=12)
        self.assertAlmostEqual(
            collars.air_linear_weight_n_per_m,
            pounds_force_per_foot_to_newtons_per_metre(100.53),
            places=12,
        )
        self.assertAlmostEqual(drill_pipe.outer_diameter_m, 5.0 * INCH_TO_M, places=12)
        self.assertAlmostEqual(drill_pipe.inner_diameter_m, 4.276 * INCH_TO_M, places=12)
        self.assertAlmostEqual(
            drill_pipe.air_linear_weight_n_per_m,
            pounds_force_per_foot_to_newtons_per_metre(23.57),
            places=12,
        )
        self.assertEqual(
            assembly.component_bottoms_m,
            (collars.length_m, collars.length_m + drill_pipe.length_m),
        )
        self.assertEqual(assembly.prefix_air_weight_n[0], 0.0)
        self.assertGreater(assembly.prefix_air_weight_n[-1], 0.0)

    def test_prefix_cache_is_excluded_from_equality_and_preserves_boundary_mechanics(self) -> None:
        assembly = sourced_vertical_reference_assembly()
        equivalent = DrillStringAssembly(
            name=assembly.name,
            components_from_bit=assembly.components_from_bit,
        )
        self.assertEqual(assembly, equivalent)
        fluid = FluidConfig(density_kg_per_m3=1_200.0)
        axial = AxialMechanicsConfig(max_surface_string_position_m=1_000.0)
        collar_end_m = assembly.components_from_bit[0].length_m
        for depth_m in (collar_end_m - 1.0e-8, collar_end_m, collar_end_m + 1.0e-8):
            with self.subTest(depth_m=depth_m):
                first = suspended_string_properties(
                    assembly,
                    suspended_length_m=depth_m,
                    fluid_config=fluid,
                    axial_config=axial,
                )
                second = suspended_string_properties(
                    equivalent,
                    suspended_length_m=depth_m,
                    fluid_config=fluid,
                    axial_config=axial,
                )
                self.assertEqual(first, second)


class VerticalAxialMechanismTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assembly = sourced_vertical_reference_assembly()
        self.fluid = FluidConfig(density_kg_per_m3=1_200.0)
        self.fast_axial = AxialMechanicsConfig(
            max_hoist_speed_m_per_s=1_000.0,
            max_surface_string_position_m=1_000.0,
        )

    def _advance(
        self,
        state: PhysicalState,
        intent: ControlIntent,
        *,
        dt_ms: int = 1_000,
        fluid: FluidConfig | None = None,
        config: AxialMechanicsConfig | None = None,
        assembly: DrillStringAssembly | None = None,
    ):
        return advance_hoisting(
            state,
            intent,
            assembly or self.assembly,
            fluid or self.fluid,
            config or self.fast_axial,
            dt_ms=dt_ms,
        )

    def test_buoyancy_factor_and_suspended_weight_follow_density(self) -> None:
        shallow_fluid = FluidConfig(density_kg_per_m3=1_000.0)
        dense_fluid = FluidConfig(density_kg_per_m3=1_500.0)
        props_shallow = suspended_string_properties(
            self.assembly,
            suspended_length_m=200.0,
            fluid_config=shallow_fluid,
            axial_config=self.fast_axial,
        )
        props_dense = suspended_string_properties(
            self.assembly,
            suspended_length_m=200.0,
            fluid_config=dense_fluid,
            axial_config=self.fast_axial,
        )
        self.assertAlmostEqual(buoyancy_factor(1_200.0, 7_850.0), 1.0 - 1_200.0 / 7_850.0)
        self.assertEqual(props_shallow.air_weight_n, props_dense.air_weight_n)
        self.assertLess(props_dense.buoyed_weight_n, props_shallow.buoyed_weight_n)
        self.assertGreater(props_dense.buoyed_weight_n, 0.0)
        shallow_hookload = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=200.0),
            _intent(mode="hold"),
            fluid=shallow_fluid,
        )
        dense_hookload = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=200.0),
            _intent(mode="hold"),
            fluid=dense_fluid,
        )
        self.assertLess(dense_hookload.hookload_n, shallow_hookload.hookload_n)

    def test_off_bottom_wob_is_zero_and_hookload_grows_with_depth(self) -> None:
        at_100 = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=100.0),
            _intent(mode="hold"),
        )
        at_200 = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=200.0),
            _intent(mode="hold"),
        )
        self.assertFalse(at_100.on_bottom)
        self.assertEqual(at_100.weight_on_bit_n, 0.0)
        self.assertAlmostEqual(at_100.hookload_n, at_100.suspended_buoyed_weight_n)
        self.assertGreater(at_200.suspended_buoyed_weight_n, at_100.suspended_buoyed_weight_n)
        self.assertGreater(at_200.hookload_n, at_100.hookload_n)

    def test_heavier_component_increases_hanging_hookload(self) -> None:
        collars, drill_pipe = self.assembly.components_from_bit
        heavier = DrillStringAssembly(
            name="heavier-reference",
            components_from_bit=(
                collars,
                replace(
                    drill_pipe,
                    air_linear_weight_n_per_m=2.0 * drill_pipe.air_linear_weight_n_per_m,
                    source_id="ASSUMED-HEAVIER-TEST",
                ),
            ),
        )
        light = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=200.0),
            _intent(mode="hold"),
        )
        heavy = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=200.0),
            _intent(mode="hold"),
            assembly=heavier,
        )
        self.assertGreater(heavy.hookload_n, light.hookload_n)

    def test_partial_suspension_consumes_components_from_bit_to_surface(self) -> None:
        """Collars are consumed first, then drill pipe, with no boundary jump."""

        collars, drill_pipe = self.assembly.components_from_bit
        collar_length_m = collars.length_m
        epsilon_m = 1.0e-6
        buoyancy = buoyancy_factor(
            self.fluid.density_kg_per_m3,
            self.fast_axial.steel_density_kg_per_m3,
        )

        partial_collars = suspended_string_properties(
            self.assembly,
            suspended_length_m=0.5 * collar_length_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        at_collar_boundary = suspended_string_properties(
            self.assembly,
            suspended_length_m=collar_length_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        just_below_boundary = suspended_string_properties(
            self.assembly,
            suspended_length_m=collar_length_m - epsilon_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        just_above_boundary = suspended_string_properties(
            self.assembly,
            suspended_length_m=collar_length_m + epsilon_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        partial_drill_pipe_depth_m = collar_length_m + 100.0
        partial_drill_pipe = suspended_string_properties(
            self.assembly,
            suspended_length_m=partial_drill_pipe_depth_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        deep_drill_pipe_depth_m = collar_length_m + 1_000.0
        deep_drill_pipe = suspended_string_properties(
            self.assembly,
            suspended_length_m=deep_drill_pipe_depth_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )

        self.assertAlmostEqual(
            partial_collars.air_weight_n,
            0.5 * collar_length_m * collars.air_linear_weight_n_per_m,
            places=8,
        )
        self.assertAlmostEqual(
            partial_collars.bha_buoyed_weight_n,
            partial_collars.air_weight_n * buoyancy,
            places=8,
        )
        self.assertAlmostEqual(
            at_collar_boundary.air_weight_n,
            collar_length_m * collars.air_linear_weight_n_per_m,
            places=8,
        )
        self.assertAlmostEqual(
            at_collar_boundary.bha_buoyed_weight_n,
            at_collar_boundary.buoyed_weight_n,
            places=8,
        )
        self.assertAlmostEqual(
            just_above_boundary.air_weight_n - at_collar_boundary.air_weight_n,
            epsilon_m * drill_pipe.air_linear_weight_n_per_m,
            places=8,
        )
        self.assertAlmostEqual(
            just_above_boundary.buoyed_weight_n - at_collar_boundary.buoyed_weight_n,
            epsilon_m * drill_pipe.air_linear_weight_n_per_m * buoyancy,
            places=8,
        )
        self.assertAlmostEqual(
            at_collar_boundary.air_weight_n - just_below_boundary.air_weight_n,
            epsilon_m * collars.air_linear_weight_n_per_m,
            places=8,
        )
        self.assertAlmostEqual(
            at_collar_boundary.buoyed_weight_n - just_below_boundary.buoyed_weight_n,
            epsilon_m * collars.air_linear_weight_n_per_m * buoyancy,
            places=8,
        )
        self.assertAlmostEqual(
            1.0 / just_above_boundary.axial_stiffness_n_per_m
            - 1.0 / at_collar_boundary.axial_stiffness_n_per_m,
            epsilon_m
            / (self.fast_axial.steel_youngs_modulus_pa * drill_pipe.axial_area_m2),
            delta=1.0e-18,
        )
        self.assertAlmostEqual(
            1.0 / at_collar_boundary.axial_stiffness_n_per_m
            - 1.0 / just_below_boundary.axial_stiffness_n_per_m,
            epsilon_m
            / (self.fast_axial.steel_youngs_modulus_pa * collars.axial_area_m2),
            delta=1.0e-18,
        )
        self.assertAlmostEqual(
            partial_drill_pipe.air_weight_n,
            collar_length_m * collars.air_linear_weight_n_per_m
            + 100.0 * drill_pipe.air_linear_weight_n_per_m,
            places=8,
        )
        self.assertAlmostEqual(
            partial_drill_pipe.bha_buoyed_weight_n,
            at_collar_boundary.bha_buoyed_weight_n,
            places=8,
        )
        self.assertGreater(deep_drill_pipe.buoyed_weight_n, partial_drill_pipe.buoyed_weight_n)

        # Off-bottom hookload is exactly the buoyed represented string force;
        # this also checks that no component is skipped or counted twice in
        # the plant-facing result.
        hookloads_n: dict[str, float] = {}
        for label, depth_m, properties in (
            ("partial_collars", 0.5 * collar_length_m, partial_collars),
            ("just_below", collar_length_m - epsilon_m, just_below_boundary),
            ("at_boundary", collar_length_m, at_collar_boundary),
            ("just_above", collar_length_m + epsilon_m, just_above_boundary),
            ("partial_drill_pipe", partial_drill_pipe_depth_m, partial_drill_pipe),
            ("deep_drill_pipe", deep_drill_pipe_depth_m, deep_drill_pipe),
        ):
            update = self._advance(
                _state(hole_depth_m=depth_m + 10.0, string_feed_position_m=depth_m),
                _intent(mode="hold"),
                config=replace(
                    self.fast_axial,
                    max_surface_string_position_m=10_000.0,
                ),
            )
            self.assertFalse(update.on_bottom)
            self.assertAlmostEqual(update.hookload_n, properties.buoyed_weight_n, places=8)
            self.assertEqual(update.weight_on_bit_n, 0.0)
            hookloads_n[label] = update.hookload_n
        self.assertAlmostEqual(
            hookloads_n["at_boundary"] - hookloads_n["just_below"],
            epsilon_m * collars.air_linear_weight_n_per_m * buoyancy,
            places=8,
        )
        self.assertAlmostEqual(
            hookloads_n["just_above"] - hookloads_n["at_boundary"],
            epsilon_m * drill_pipe.air_linear_weight_n_per_m * buoyancy,
            places=8,
        )

    def test_tag_bottom_then_set_down_transfers_load_with_force_balance(self) -> None:
        hole_depth_m = 200.0
        tagged = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m - 0.1),
            _intent(mode="move_to_depth", target_m=hole_depth_m),
        )
        self.assertTrue(tagged.on_bottom)
        self.assertEqual(tagged.weight_on_bit_n, 0.0)

        loaded = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=0.01),
        )
        self.assertTrue(loaded.on_bottom)
        self.assertGreater(loaded.weight_on_bit_n, 0.0)
        self.assertLess(loaded.hookload_n, loaded.suspended_buoyed_weight_n)
        self.assertAlmostEqual(
            loaded.hookload_n + loaded.weight_on_bit_n,
            loaded.suspended_buoyed_weight_n,
            places=8,
        )
        self.assertAlmostEqual(
            loaded.weight_on_bit_n,
            loaded.axial_stiffness_n_per_m * loaded.axial_compression_m,
            places=8,
        )

    def test_near_bottom_off_bottom_position_is_not_snapped_to_contact(self) -> None:
        near_bottom = self._advance(
            _state(hole_depth_m=100.0, string_feed_position_m=99.9995),
            _intent(mode="hold"),
            config=AxialMechanicsConfig(
                max_hoist_speed_m_per_s=1_000.0,
                max_surface_string_position_m=1_000.0,
                axial_state_tolerance_m=0.001,
            ),
        )
        self.assertFalse(near_bottom.on_bottom)
        self.assertEqual(near_bottom.bit_depth_m, 99.9995)
        self.assertAlmostEqual(near_bottom.bit_bottom_clearance_m, 0.0005, places=12)
        self.assertEqual(near_bottom.weight_on_bit_n, 0.0)

    def test_contradictory_axial_state_is_rejected_at_the_plant_boundary(self) -> None:
        with self.assertRaisesRegex(ValueError, "bit_depth_m cannot exceed"):
            validate_axial_state(
                replace(
                    _state(hole_depth_m=100.0, string_feed_position_m=100.0),
                    bit_depth_m=101.0,
                ),
                self.fast_axial,
            )
        with self.assertRaisesRegex(ValueError, "off-bottom contact facts"):
            validate_axial_state(
                replace(
                    _state(hole_depth_m=100.0, string_feed_position_m=99.0),
                    weight_on_bit_n=1.0,
                ),
                self.fast_axial,
            )
        hole_depth_m = 200.0
        at_limit = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=10.0),
        )
        impossible_excess_feed = replace(
            _state_after_hoisting(
                _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
                at_limit,
            ),
            string_feed_position_m=at_limit.string_feed_position_m + 0.1,
        )
        with self.assertRaisesRegex(ValueError, "axial compression contradicts"):
            validate_axial_state(impossible_excess_feed, self.fast_axial)

    def test_set_down_is_a_commanded_displacement_not_a_scheduler_wob_target(self) -> None:
        state = _state(hole_depth_m=200.0, string_feed_position_m=200.0)
        disabled = ControlIntent(
            circulation_enabled=False,
            pump_speed_command_spm=0.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="maintain_on_bottom",
            hoist_target_depth_m=None,
            set_down_enabled=False,
            connection_state="none",
            set_down_distance_command_m=0.02,
        )
        unloaded = self._advance(state, disabled)
        loaded = self._advance(state, _intent(mode="maintain_on_bottom", set_down_m=0.02))
        self.assertEqual(unloaded.weight_on_bit_n, 0.0)
        self.assertGreater(loaded.weight_on_bit_n, 0.0)
        self.assertNotEqual(loaded.weight_on_bit_n, 0.02)

    def test_reference_assembly_stiffness_is_independently_derived_from_geometry(self) -> None:
        """A 200 m analytical compliance check, not a fitted telemetry trace."""

        collars, drill_pipe = self.assembly.components_from_bit
        depth_m = 200.0
        expected_air_weight_n = (
            collars.length_m * collars.air_linear_weight_n_per_m
            + (depth_m - collars.length_m) * drill_pipe.air_linear_weight_n_per_m
        )
        expected_buoyed_weight_n = expected_air_weight_n * buoyancy_factor(
            self.fluid.density_kg_per_m3,
            self.fast_axial.steel_density_kg_per_m3,
        )
        # Do not reuse StringComponent.axial_area_m2 here. This independently
        # derives the source-geometry areas and checks L / (E A) in m/N.
        collar_area_m2 = math.pi / 4.0 * (
            inches_to_metres(6.750) ** 2 - inches_to_metres(2.813) ** 2
        )
        drill_pipe_area_m2 = math.pi / 4.0 * (
            inches_to_metres(5.000) ** 2 - inches_to_metres(4.276) ** 2
        )
        expected_compliance_m_per_n = (
            collars.length_m
            / (self.fast_axial.steel_youngs_modulus_pa * collar_area_m2)
            + (depth_m - collars.length_m)
            / (self.fast_axial.steel_youngs_modulus_pa * drill_pipe_area_m2)
        )
        properties = suspended_string_properties(
            self.assembly,
            suspended_length_m=depth_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        self.assertAlmostEqual(properties.air_weight_n, expected_air_weight_n, places=8)
        self.assertAlmostEqual(properties.buoyed_weight_n, expected_buoyed_weight_n, places=8)
        self.assertAlmostEqual(
            properties.axial_stiffness_n_per_m,
            1.0 / expected_compliance_m_per_n,
            places=8,
        )
        self.assertAlmostEqual(properties.axial_stiffness_n_per_m, 4.897e6, delta=5_000.0)

    def test_pickup_removes_wob_and_restores_buoyed_hanging_load(self) -> None:
        hole_depth_m = 200.0
        loaded = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=0.01),
        )
        picked_up = self._advance(
            _state_after_hoisting(_state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m), loaded),
            _intent(mode="move_to_depth", target_m=hole_depth_m - 1.0),
        )
        self.assertFalse(picked_up.on_bottom)
        self.assertEqual(picked_up.weight_on_bit_n, 0.0)
        self.assertAlmostEqual(picked_up.hookload_n, picked_up.suspended_buoyed_weight_n)

    def test_source_backed_vertical_20_klbf_force_transfer_relation(self) -> None:
        """LIT-SLB-DRILL-COLLAR: vertical delta hookload equals modeled WOB."""

        hole_depth_m = 200.0
        properties = suspended_string_properties(
            self.assembly,
            suspended_length_m=hole_depth_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        expected_wob_n = 20_000.0 * LBF_TO_N
        self.assertLess(expected_wob_n, properties.bha_buoyed_weight_n)
        validation_config = replace(self.fast_axial, axial_state_tolerance_m=1.0e-6)
        off_bottom = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="move_to_depth", target_m=hole_depth_m - 1.0e-5),
            config=validation_config,
        )
        on_bottom = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(
                mode="maintain_on_bottom",
                set_down_m=expected_wob_n / properties.axial_stiffness_n_per_m,
            ),
            config=validation_config,
        )
        self.assertAlmostEqual(on_bottom.weight_on_bit_n, expected_wob_n, places=5)
        self.assertAlmostEqual(
            off_bottom.hookload_n - on_bottom.hookload_n,
            expected_wob_n,
            places=2,
        )

    def test_bha_neutral_point_limit_caps_wob_without_negative_hookload(self) -> None:
        hole_depth_m = 200.0
        limited = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=10.0),
        )
        self.assertTrue(limited.hoist_limit_active)
        self.assertAlmostEqual(
            limited.weight_on_bit_n,
            limited.available_bha_buoyed_weight_n,
            places=5,
        )
        self.assertGreaterEqual(limited.hookload_n, 0.0)
        self.assertAlmostEqual(
            limited.hookload_n + limited.weight_on_bit_n,
            limited.suspended_buoyed_weight_n,
            places=5,
        )

    def test_shallow_neutral_point_roundoff_remains_nonnegative(self) -> None:
        # At shallow depth, large axial stiffness makes the neutral-point
        # set-down fractions of a millimetre. Recomputed float values must not
        # turn the exact physical limit into a negative hookload.
        update = self._advance(
            _state(hole_depth_m=20.0, string_feed_position_m=20.0),
            _intent(mode="maintain_on_bottom", set_down_m=0.01),
        )
        self.assertGreaterEqual(update.hookload_n, 0.0)
        self.assertLessEqual(
            update.weight_on_bit_n,
            update.available_bha_buoyed_weight_n,
        )

    def test_wob_limit_saturates_feed_and_compression_then_recovers(self) -> None:
        """No excess feed/compression is retained past the neutral point."""

        hole_depth_m = 200.0
        properties = suspended_string_properties(
            self.assembly,
            suspended_length_m=hole_depth_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        limit_set_down_m = (
            properties.bha_buoyed_weight_n / properties.axial_stiffness_n_per_m
        )
        initial = _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m)

        below = self._advance(
            initial,
            _intent(mode="maintain_on_bottom", set_down_m=0.999 * limit_set_down_m),
        )
        at_limit = self._advance(
            initial,
            _intent(mode="maintain_on_bottom", set_down_m=limit_set_down_m),
        )
        beyond_limit = self._advance(
            initial,
            _intent(mode="maintain_on_bottom", set_down_m=2.0 * limit_set_down_m),
        )

        self.assertLess(below.weight_on_bit_n, below.available_bha_buoyed_weight_n)
        self.assertAlmostEqual(
            below.axial_compression_m,
            0.999 * limit_set_down_m,
            places=12,
        )
        self.assertAlmostEqual(
            at_limit.weight_on_bit_n,
            at_limit.available_bha_buoyed_weight_n,
            places=6,
        )
        self.assertAlmostEqual(at_limit.axial_compression_m, limit_set_down_m, places=12)
        self.assertAlmostEqual(
            beyond_limit.string_feed_position_m,
            hole_depth_m + limit_set_down_m,
            places=12,
        )
        self.assertAlmostEqual(
            beyond_limit.axial_compression_m,
            limit_set_down_m,
            places=12,
        )
        self.assertAlmostEqual(
            beyond_limit.weight_on_bit_n,
            beyond_limit.available_bha_buoyed_weight_n,
            places=6,
        )
        self.assertTrue(beyond_limit.hoist_limit_active)
        self.assertAlmostEqual(
            beyond_limit.hookload_n + beyond_limit.weight_on_bit_n,
            beyond_limit.suspended_buoyed_weight_n,
            places=8,
        )

        recovered = self._advance(
            _state_after_hoisting(initial, beyond_limit),
            _intent(mode="maintain_on_bottom", set_down_m=0.5 * limit_set_down_m),
        )
        self.assertAlmostEqual(
            recovered.axial_compression_m,
            0.5 * limit_set_down_m,
            places=12,
        )
        self.assertAlmostEqual(
            recovered.weight_on_bit_n,
            0.5 * recovered.available_bha_buoyed_weight_n,
            places=6,
        )
        self.assertFalse(recovered.hoist_limit_active)

    def test_force_balance_holds_through_contact_set_down_limit_and_pickup(self) -> None:
        hole_depth_m = 200.0
        properties = suspended_string_properties(
            self.assembly,
            suspended_length_m=hole_depth_m,
            fluid_config=self.fluid,
            axial_config=self.fast_axial,
        )
        limit_set_down_m = (
            properties.bha_buoyed_weight_n / properties.axial_stiffness_n_per_m
        )
        off_bottom = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m - 1.0),
            _intent(mode="hold"),
        )
        tag_bottom = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m - 0.1),
            _intent(mode="move_to_depth", target_m=hole_depth_m),
        )
        moderate = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=0.25 * limit_set_down_m),
        )
        near_limit = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=0.999 * limit_set_down_m),
        )
        at_limit = self._advance(
            _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m),
            _intent(mode="maintain_on_bottom", set_down_m=limit_set_down_m),
        )
        pickup = self._advance(
            _state_after_hoisting(_state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m), at_limit),
            _intent(mode="move_to_depth", target_m=hole_depth_m - 1.0),
        )

        for state in (off_bottom, tag_bottom, moderate, near_limit, at_limit, pickup):
            self.assertAlmostEqual(
                state.hookload_n + state.weight_on_bit_n,
                state.suspended_buoyed_weight_n,
                places=8,
            )
            self.assertLessEqual(
                state.weight_on_bit_n,
                state.available_bha_buoyed_weight_n + 1.0e-8,
            )
        for off_bottom_state in (off_bottom, pickup):
            self.assertFalse(off_bottom_state.on_bottom)
            self.assertEqual(off_bottom_state.weight_on_bit_n, 0.0)
            self.assertAlmostEqual(
                off_bottom_state.hookload_n,
                off_bottom_state.suspended_buoyed_weight_n,
                places=8,
            )

    def test_geometric_contact_transition_and_pickup_preserve_depth_history(self) -> None:
        hole_depth_m = 100.0
        above_prior = _state(
            hole_depth_m=hole_depth_m,
            string_feed_position_m=hole_depth_m - 1.0e-6,
        )
        just_above = self._advance(
            above_prior,
            _intent(mode="hold"),
        )
        contact_prior = _state(hole_depth_m=hole_depth_m, string_feed_position_m=hole_depth_m)
        exact_contact = self._advance(
            contact_prior,
            _intent(mode="hold"),
        )
        contact_state = _state_after_hoisting(contact_prior, exact_contact)
        attempted_below_bottom = self._advance(
            contact_state,
            _intent(mode="maintain_on_bottom", set_down_m=0.01),
        )
        compressed_state = _state_after_hoisting(contact_state, attempted_below_bottom)
        pickup = self._advance(
            compressed_state,
            _intent(mode="move_to_depth", target_m=hole_depth_m - 1.0),
        )

        self.assertFalse(just_above.on_bottom)
        self.assertEqual(just_above.weight_on_bit_n, 0.0)
        self.assertTrue(exact_contact.on_bottom)
        self.assertEqual(exact_contact.weight_on_bit_n, 0.0)
        self.assertTrue(attempted_below_bottom.on_bottom)
        self.assertEqual(attempted_below_bottom.bit_depth_m, hole_depth_m)
        self.assertGreater(attempted_below_bottom.weight_on_bit_n, 0.0)
        self.assertFalse(pickup.on_bottom)
        self.assertEqual(pickup.weight_on_bit_n, 0.0)
        for update, prior in (
            (just_above, above_prior),
            (exact_contact, contact_prior),
            (attempted_below_bottom, contact_state),
            (pickup, compressed_state),
        ):
            physical_state = _state_after_hoisting(prior, update)
            self.assertLessEqual(physical_state.bit_depth_m, hole_depth_m)
            self.assertEqual(physical_state.hole_depth_m, hole_depth_m)

    def test_ideal_hookload_is_the_unmodified_modeled_string_contribution(self) -> None:
        update = self._advance(
            _state(hole_depth_m=300.0, string_feed_position_m=200.0),
            _intent(mode="hold"),
        )
        projected = project_ideal_surface_values(
            _state_after_hoisting(
                _state(hole_depth_m=300.0, string_feed_position_m=200.0),
                update,
            )
        )
        self.assertAlmostEqual(projected.hookload_n, update.hookload_n, places=12)
        self.assertAlmostEqual(
            projected.hookload_n,
            update.suspended_buoyed_weight_n,
            places=12,
        )

    def test_surface_hookload_adds_explicit_rig_assembly_without_changing_string_balance(self) -> None:
        axial = AxialMechanicsConfig(surface_suspended_assembly_mass_kg=20_000.0)
        string_hookload_n = 500_000.0
        self.assertAlmostEqual(
            surface_hookload_n(string_hookload_n, axial),
            696_133.0,
            places=8,
        )
        self.assertEqual(string_hookload_n, 500_000.0)
        self.assertEqual(
            surface_hookload_n(string_hookload_n, AxialMechanicsConfig()),
            string_hookload_n,
        )

    def test_position_limits_and_hookload_capacity_are_enforced(self) -> None:
        bounded = self._advance(
            _state(hole_depth_m=200.0, string_feed_position_m=0.0),
            _intent(mode="move_to_depth", target_m=10_000.0),
            config=AxialMechanicsConfig(
                max_hoist_speed_m_per_s=20_000.0,
                max_surface_string_position_m=199.0,
            ),
        )
        self.assertEqual(bounded.string_feed_position_m, 199.0)
        self.assertTrue(bounded.hoist_limit_active)
        with self.assertRaisesRegex(ValueError, "hookload"):
            self._advance(
                _state(hole_depth_m=200.0, string_feed_position_m=199.0),
                _intent(mode="hold"),
                config=AxialMechanicsConfig(
                    max_hoist_speed_m_per_s=1_000.0,
                    max_hookload_n=1.0,
                    max_surface_string_position_m=1_000.0,
                ),
            )

    def test_rate_integration_is_bounded_and_partition_consistent(self) -> None:
        config = AxialMechanicsConfig(
            max_hoist_speed_m_per_s=1.0,
            max_surface_string_position_m=100.0,
        )
        state = _state(hole_depth_m=10.0, string_feed_position_m=0.0)
        intent = _intent(mode="move_to_depth", target_m=7.0)
        one_second = self._advance(state, intent, config=config, dt_ms=1_000)
        first_half = self._advance(state, intent, config=config, dt_ms=500)
        second_half = self._advance(
            _state_after_hoisting(state, first_half),
            intent,
            config=config,
            dt_ms=500,
        )
        self.assertEqual(one_second.string_feed_position_m, 1.0)
        self.assertEqual(second_half.string_feed_position_m, one_second.string_feed_position_m)
        self.assertEqual(second_half.bit_depth_m, one_second.bit_depth_m)
        self.assertEqual(second_half.hookload_n, one_second.hookload_n)

    def test_invalid_axial_inputs_fail_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "Fluid density"):
            buoyancy_factor(8_000.0, 7_850.0)
        with self.assertRaisesRegex(ValueError, "assembly length"):
            suspended_string_properties(
                self.assembly,
                suspended_length_m=self.assembly.available_length_m + 1.0,
                fluid_config=self.fluid,
                axial_config=self.fast_axial,
            )
        with self.assertRaisesRegex(ValueError, "positive"):
            AxialMechanicsConfig(max_hoist_speed_m_per_s=0.0)


if __name__ == "__main__":
    unittest.main()
