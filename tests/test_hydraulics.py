from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
import inspect
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    AxialMechanicsConfig,
    FluidConfig,
    HydraulicConfig,
    OperationalScheduleConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import (
    ControlIntent,
    DifferentialPressureBaseline,
    PipeJoint,
    RunPlan,
)
from rig_telemetry_sim.plant import (
    advance_plant,
    initial_physical_state,
)
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context
from rig_telemetry_sim.telemetry import project_ideal_surface_values
from rig_telemetry_sim.physics.hydraulics import decomposed_pressure_budget_kpa


def _plan(*, run_id: str = "RUN-401", start_md_m: float = 10.0) -> RunPlan:
    return RunPlan(
        well_id="HYD-01H",
        run_id=run_id,
        job_number="J-00401",
        section="build",
        start_time=datetime(2026, 6, 1, 6, 0, 0),
        start_md_m=start_md_m,
        end_md_m=start_md_m + 10.0,
        rop_m_hr=20.0,
        pipe_length_m=10.0,
    )


def _joints(plan: RunPlan, count: int = 1) -> tuple[PipeJoint, ...]:
    joint_length_m = (plan.end_md_m - plan.start_md_m) / count
    return tuple(
        PipeJoint(
            well_id=plan.well_id,
            run_id=plan.run_id,
            job_number=plan.job_number,
            section=plan.section,
            joint_number=index + 1,
            joint_length_m=joint_length_m,
            top_md_m=plan.start_md_m + index * joint_length_m,
            bottom_md_m=plan.start_md_m + (index + 1) * joint_length_m,
            planned_survey=True,
        )
        for index in range(count)
    )


def _settings() -> SimulationSettings:
    return SimulationSettings(
        physics_dt_ms=1_000,
        telemetry_dt_ms=5_000,
        seed=401,
    )


def _circulating_intent(command_spm: float = 120.0) -> ControlIntent:
    return ControlIntent(
        circulation_enabled=True,
        pump_speed_command_spm=command_spm,
        rotary_speed_command_rpm=0.0,
        hoist_mode="hold",
        hoist_target_depth_m=None,
        set_down_enabled=False,
        connection_state="none",
    )


def _stopped_intent() -> ControlIntent:
    return ControlIntent(
        circulation_enabled=False,
        pump_speed_command_spm=0.0,
        rotary_speed_command_rpm=0.0,
        hoist_mode="hold",
        hoist_target_depth_m=None,
        set_down_enabled=False,
        connection_state="connection",
    )


class HydraulicConfigTests(unittest.TestCase):
    def test_rejects_invalid_consumed_parameters(self) -> None:
        for values, message in (
            ({"pump_displacement_m3_per_stroke": 0.0}, "displacement"),
            ({"volumetric_efficiency": 1.1}, "efficiency"),
            ({"max_pump_spm": 0.0}, "max_pump_spm"),
            ({"pump_ramp_rate_spm_per_s": -1.0}, "ramp_rate"),
            ({"hydraulic_stability_duration_ms": -1}, "stability"),
            ({"baseline_operating_point_spm_tolerance": -0.1}, "operating_point"),
        ):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, message):
                    HydraulicConfig(**values)


class DecomposedHydraulicBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fluid = FluidConfig(
            density_kg_per_m3=1_050.0,
            apparent_viscosity_pa_s=0.004,
        )
        self.config = HydraulicConfig(
            pressure_model="decomposed",
            surface_piping_resistance_kpa_per_m3_min_squared=30.0,
            string_inner_diameter_m=0.1086,
            string_friction_factor=0.021,
            bha_resistance_kpa_per_m3_min_squared=12.0,
            effective_bit_nozzle_area_m2=0.00050,
            bit_nozzle_discharge_coefficient=0.95,
            annulus_hole_diameter_m=0.22225,
            annulus_pipe_outer_diameter_m=0.127,
            annulus_friction_factor=0.030,
        )

    def _budget(self, **changes):
        config = replace(self.config, **changes)
        return decomposed_pressure_budget_kpa(
            flow_rate_m3_per_min=2.0,
            active_length_m=2_000.0,
            fluid_config=self.fluid,
            hydraulic_config=config,
            motor_differential_pressure_kpa=850.0,
            additional_loaded_pressure_loss_kpa=125.0,
        )

    def test_components_sum_to_total_and_motor_is_counted_once(self) -> None:
        budget = self._budget()
        self.assertAlmostEqual(
            budget.total_kpa,
            budget.surface_kpa
            + budget.string_kpa
            + budget.bha_kpa
            + budget.motor_kpa
            + budget.bit_kpa
            + budget.annulus_kpa
            + budget.additional_kpa,
        )
        self.assertEqual(budget.motor_kpa, 850.0)

    def test_zero_flow_has_zero_gauge_frictional_pressure(self) -> None:
        budget = decomposed_pressure_budget_kpa(
            flow_rate_m3_per_min=0.0,
            active_length_m=2_000.0,
            fluid_config=self.fluid,
            hydraulic_config=self.config,
            motor_differential_pressure_kpa=850.0,
            additional_loaded_pressure_loss_kpa=125.0,
        )
        self.assertEqual(budget.total_kpa, 0.0)

    def test_physical_geometry_and_flow_monotonicities(self) -> None:
        baseline = self._budget()
        deep = decomposed_pressure_budget_kpa(
            flow_rate_m3_per_min=2.0,
            active_length_m=2_500.0,
            fluid_config=self.fluid,
            hydraulic_config=self.config,
        )
        narrow_string = self._budget(string_inner_diameter_m=0.095)
        tight_annulus = self._budget(annulus_pipe_outer_diameter_m=0.150)
        high_flow = decomposed_pressure_budget_kpa(
            flow_rate_m3_per_min=2.4,
            active_length_m=2_000.0,
            fluid_config=self.fluid,
            hydraulic_config=self.config,
        )
        self.assertGreater(deep.string_kpa, baseline.string_kpa)
        self.assertGreater(deep.annulus_kpa, baseline.annulus_kpa)
        self.assertGreater(narrow_string.string_kpa, baseline.string_kpa)
        self.assertGreater(tight_annulus.annulus_kpa, baseline.annulus_kpa)
        self.assertGreater(high_flow.total_kpa, baseline.total_kpa - 975.0)


class PumpAndHydraulicModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = _plan()
        self.settings = _settings()
        self.context = build_generated_run_context(self.plan, self.settings)
        self.config = HydraulicConfig(
            pump_displacement_m3_per_stroke=0.01,
            volumetric_efficiency=0.9,
            max_pump_spm=100.0,
            pump_ramp_rate_spm_per_s=25.0,
            lumped_resistance_kpa_per_m3_min_squared=1_000.0,
            hydraulic_stability_duration_ms=2_000,
        )
        self.axial_config = AxialMechanicsConfig(max_hoist_speed_m_per_s=10.0)

    def _advance(
        self,
        state,
        intent: ControlIntent,
        *,
        loaded_loss_kpa: float | None = None,
    ):
        return advance_plant(
            state,
            intent,
            self.context,
            dt_ms=1_000,
            hydraulic_config=self.config,
            axial_config=self.axial_config,
            additional_loaded_pressure_loss_kpa=loaded_loss_kpa,
        )

    def test_command_drives_limited_pump_speed_flow_and_pressure(self) -> None:
        state = initial_physical_state(self.context)
        command = _circulating_intent(200.0)

        first = self._advance(state, command)
        self.assertEqual(first.actual_pump_spm, 25.0)
        self.assertEqual(first.flow_rate_m3_per_min, 0.225)
        self.assertEqual(first.standpipe_pressure_kpa, 50.625)

        for _ in range(4):
            first = self._advance(first, command)
        self.assertEqual(first.actual_pump_spm, self.config.max_pump_spm)
        self.assertEqual(first.flow_rate_m3_per_min, 0.9)
        self.assertEqual(first.standpipe_pressure_kpa, 810.0)

        stopped = first
        for _ in range(4):
            stopped = self._advance(stopped, _stopped_intent())
        self.assertEqual(stopped.actual_pump_spm, 0.0)
        self.assertEqual(stopped.flow_rate_m3_per_min, 0.0)
        self.assertEqual(stopped.standpipe_pressure_kpa, 0.0)
        self.assertGreaterEqual(stopped.flow_rate_m3_per_min, 0.0)
        self.assertGreaterEqual(stopped.standpipe_pressure_kpa, 0.0)

    def test_resistance_and_loaded_loss_increase_spp_at_fixed_flow(self) -> None:
        state = replace(initial_physical_state(self.context), actual_pump_spm=100.0)
        low = self._advance(state, _circulating_intent(100.0), loaded_loss_kpa=0.0)
        high_resistance = advance_plant(
            state,
            _circulating_intent(100.0),
            self.context,
            dt_ms=1_000,
            hydraulic_config=replace(
                self.config,
                lumped_resistance_kpa_per_m3_min_squared=2_000.0,
            ),
            axial_config=self.axial_config,
            additional_loaded_pressure_loss_kpa=0.0,
        )
        loaded = self._advance(state, _circulating_intent(100.0), loaded_loss_kpa=300.0)

        self.assertEqual(low.flow_rate_m3_per_min, high_resistance.flow_rate_m3_per_min)
        self.assertGreater(high_resistance.standpipe_pressure_kpa, low.standpipe_pressure_kpa)
        self.assertGreater(loaded.standpipe_pressure_kpa, low.standpipe_pressure_kpa)
        self.assertEqual(
            loaded.standpipe_pressure_kpa - low.standpipe_pressure_kpa,
            300.0,
        )

    def test_default_aggregate_pump_and_loss_magnitude_is_documented(self) -> None:
        config = HydraulicConfig()
        state = initial_physical_state(self.context)
        command = _circulating_intent(120.0)
        for _ in range(4):
            state = advance_plant(
                state,
                command,
                self.context,
                dt_ms=1_000,
                hydraulic_config=config,
                axial_config=self.axial_config,
            )
        self.assertEqual(state.actual_pump_spm, 120.0)
        self.assertAlmostEqual(state.flow_rate_m3_per_min, 1.368, places=12)
        self.assertAlmostEqual(state.standpipe_pressure_kpa, 9_357.12, places=9)

    def test_response_is_deterministic_and_time_partition_consistent(self) -> None:
        initial = initial_physical_state(self.context)
        command = _circulating_intent(100.0)
        first = initial
        replay = initial
        for _ in range(4):
            first = self._advance(first, command)
            replay = self._advance(replay, command)
        self.assertEqual(first, replay)

        half_step = initial
        for _ in range(8):
            half_step = advance_plant(
                half_step,
                command,
                self.context,
                dt_ms=500,
                hydraulic_config=self.config,
                axial_config=self.axial_config,
            )
        self.assertEqual(half_step.actual_pump_spm, first.actual_pump_spm)
        self.assertEqual(half_step.flow_rate_m3_per_min, first.flow_rate_m3_per_min)
        self.assertEqual(half_step.standpipe_pressure_kpa, first.standpipe_pressure_kpa)


class DifferentialPressureBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = _plan(start_md_m=10.0)
        self.settings = _settings()
        self.context = build_generated_run_context(self.plan, self.settings)
        self.zero_intent = ControlIntent(
            circulation_enabled=True,
            pump_speed_command_spm=120.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="move_to_depth",
            hoist_target_depth_m=9.0,
            set_down_enabled=False,
            connection_state="none",
            baseline_interval_id=1,
        )
        self.drilling_intent = replace(
            self.zero_intent,
            rotary_speed_command_rpm=70.0,
            baseline_interval_id=None,
        )
        self.rezero_intent = replace(self.zero_intent, baseline_interval_id=2)
        self.config = HydraulicConfig(
            pump_ramp_rate_spm_per_s=120.0,
            hydraulic_stability_duration_ms=3_000,
        )
        self.axial_config = AxialMechanicsConfig(max_hoist_speed_m_per_s=10.0)

    def test_difp_zero_capture_has_only_explicit_physical_intent_authority(self) -> None:
        self.assertNotIn("scheduled_activity", inspect.signature(advance_plant).parameters)
        eligible = replace(
            self.zero_intent,
            baseline_interval_id=1,
        )
        state = initial_physical_state(self.context)
        for _ in range(4):
            state = advance_plant(
                state,
                eligible,
                self.context,
                dt_ms=1_000,
                hydraulic_config=self.config,
                axial_config=self.axial_config,
            )
        self.assertTrue(state.differential_pressure_baseline.valid)
        self.assertEqual(
            state.differential_pressure_baseline.drilling_interval_joint_number,
            1,
        )

        no_capture_request = replace(eligible, baseline_interval_id=None)
        state = initial_physical_state(self.context)
        for _ in range(8):
            state = advance_plant(
                state,
                no_capture_request,
                self.context,
                dt_ms=1_000,
                hydraulic_config=self.config,
                axial_config=self.axial_config,
            )
        self.assertFalse(state.differential_pressure_baseline.valid)

    def _advance(
        self,
        state,
        intent: ControlIntent,
        *,
        loaded_loss_kpa: float | None = None,
        hydraulic_config: HydraulicConfig | None = None,
    ):
        return advance_plant(
            state,
            intent,
            self.context,
            dt_ms=1_000,
            hydraulic_config=hydraulic_config or self.config,
            axial_config=self.axial_config,
            additional_loaded_pressure_loss_kpa=loaded_loss_kpa,
        )

    def test_phase5_hoist_contact_is_the_actual_difp_capture_source(self) -> None:
        """No manual on/off-bottom fields: the axial plant controls zeroing."""

        fast_config = replace(self.config, hydraulic_stability_duration_ms=0)
        state = initial_physical_state(self.context)
        state = self._advance(
            state,
            self.zero_intent,
            hydraulic_config=fast_config,
        )
        self.assertFalse(state.on_bottom)
        self.assertTrue(state.differential_pressure_baseline.valid)

        to_bottom = ControlIntent(
            circulation_enabled=True,
            pump_speed_command_spm=120.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="maintain_on_bottom",
            hoist_target_depth_m=None,
            set_down_enabled=False,
            connection_state="none",
        )
        on_bottom = self._advance(
            replace(
                state,
                differential_pressure_baseline=DifferentialPressureBaseline(),
            ),
            to_bottom,
            hydraulic_config=fast_config,
        )
        self.assertTrue(on_bottom.on_bottom)
        self.assertFalse(on_bottom.differential_pressure_baseline.valid)

        work_up = replace(
            to_bottom,
            hoist_mode="move_to_depth",
            hoist_target_depth_m=9.0,
            baseline_interval_id=1,
        )
        off_bottom = self._advance(
            on_bottom,
            work_up,
            hydraulic_config=fast_config,
        )
        self.assertFalse(off_bottom.on_bottom)
        self.assertGreaterEqual(off_bottom.bit_bottom_clearance_m, 1.0)
        self.assertTrue(off_bottom.differential_pressure_baseline.valid)

    def _captured_initial_baseline(self):
        state = initial_physical_state(self.context)
        for _ in range(4):
            state = self._advance(state, self.zero_intent)
        self.assertTrue(state.differential_pressure_baseline.valid)
        return state

    def test_capture_waits_for_pump_stability_and_requires_off_bottom_unloaded_flow(self) -> None:
        state = initial_physical_state(self.context)
        first = self._advance(state, self.zero_intent)
        second = self._advance(first, self.zero_intent)
        third = self._advance(second, self.zero_intent)
        self.assertFalse(first.differential_pressure_baseline.valid)
        self.assertFalse(second.differential_pressure_baseline.valid)
        self.assertFalse(third.differential_pressure_baseline.valid)
        self.assertEqual(third.hydraulic_stable_elapsed_ms, 2_000)

        captured = self._advance(third, self.zero_intent)
        baseline = captured.differential_pressure_baseline
        self.assertTrue(baseline.valid)
        self.assertEqual(baseline.standpipe_pressure_kpa, captured.standpipe_pressure_kpa)
        self.assertEqual(
            baseline.comparable_standpipe_pressure_kpa,
            captured.standpipe_pressure_kpa,
        )
        self.assertEqual(baseline.pump_spm, captured.actual_pump_spm)
        self.assertEqual(
            baseline.nominal_pump_target_spm,
            self.zero_intent.pump_speed_command_spm,
        )
        self.assertEqual(baseline.flow_rate_m3_per_min, captured.flow_rate_m3_per_min)
        self.assertEqual(baseline.bit_depth_m, captured.bit_depth_m)
        self.assertEqual(baseline.drilling_interval_joint_number, 1)
        projected = project_ideal_surface_values(captured)
        self.assertTrue(projected.differential_pressure_baseline_valid)
        self.assertEqual(projected.differential_pressure_kpa, 0.0)

        off_pumps = replace(
            initial_physical_state(self.context),
            string_feed_position_m=9.0,
            bit_depth_m=9.0,
            bit_bottom_clearance_m=1.0,
            on_bottom=False,
        )
        for _ in range(5):
            off_pumps = self._advance(off_pumps, _stopped_intent())
        self.assertFalse(off_pumps.differential_pressure_baseline.valid)

        on_bottom = replace(
            initial_physical_state(self.context),
            string_feed_position_m=10.0,
            bit_depth_m=10.0,
            bit_bottom_clearance_m=0.0,
            on_bottom=True,
        )
        hold_circulation = _circulating_intent()
        for _ in range(5):
            on_bottom = self._advance(on_bottom, hold_circulation)
        self.assertFalse(on_bottom.differential_pressure_baseline.valid)

        loaded = replace(
            initial_physical_state(self.context),
            string_feed_position_m=9.0,
            bit_depth_m=9.0,
            bit_bottom_clearance_m=1.0,
            on_bottom=False,
        )
        for _ in range(5):
            loaded = self._advance(
                loaded,
                self.zero_intent,
                loaded_loss_kpa=250.0,
            )
        self.assertFalse(loaded.differential_pressure_baseline.valid)

    def test_difp_capture_waits_for_comparable_pressure_to_settle(self) -> None:
        """A target-speed pump is insufficient while the comparable zero evolves."""

        config = replace(
            self.config,
            difp_baseline_settle_duration_ms=3_000,
            difp_baseline_spp_rate_tolerance_kpa_per_s=5.0,
        )
        intent = replace(self.zero_intent, hydraulic_settle_tau_s=4.0)
        state = initial_physical_state(self.context)
        first_settled_index: int | None = None
        for index in range(30):
            state = self._advance(
                state,
                intent,
                hydraulic_config=config,
            )
            pressure_settled = (
                abs(state.standpipe_pressure_rate_kpa_per_s)
                <= config.difp_baseline_spp_rate_tolerance_kpa_per_s
            )
            if not pressure_settled:
                self.assertFalse(state.differential_pressure_baseline.valid)
            elif first_settled_index is None:
                first_settled_index = index
            if state.differential_pressure_baseline.valid:
                break

        self.assertIsNotNone(first_settled_index)
        self.assertTrue(state.differential_pressure_baseline.valid)
        # A full comparable-circulation dwell follows the first settled
        # pressure boundary; baseline capture is never an early pump-speed
        # side effect.
        self.assertGreaterEqual(
            index - first_settled_index + 1,
            config.effective_difp_baseline_settle_duration_ms // 1_000,
        )
        self.assertEqual(project_ideal_surface_values(state).differential_pressure_kpa, 0.0)

    def test_difp_capture_has_no_surface_to_bit_rotation_assumption(self) -> None:
        # Phase 6 may rotate the surface drive while the physical zero remains
        # an off-bottom hydraulic condition. This test intentionally asserts
        # nothing about bit RPM, which Phase 6 does not model.
        rotating_surface_intent = replace(
            self.zero_intent,
            rotary_speed_command_rpm=70.0,
        )
        state = initial_physical_state(self.context)
        for _ in range(4):
            state = self._advance(
                state,
                rotating_surface_intent,
            )
        self.assertGreater(state.actual_surface_rpm, 0.0)
        self.assertTrue(state.differential_pressure_baseline.valid)
        self.assertEqual(project_ideal_surface_values(state).differential_pressure_kpa, 0.0)

    def test_baseline_tracks_current_flow_and_difp_tracks_the_loaded_pressure_seam(self) -> None:
        captured = self._captured_initial_baseline()
        loaded = self._advance(
            captured,
            self.drilling_intent,
            loaded_loss_kpa=400.0,
        )
        self.assertEqual(
            loaded.differential_pressure_baseline.standpipe_pressure_kpa,
            captured.differential_pressure_baseline.standpipe_pressure_kpa,
        )
        loaded_projection = project_ideal_surface_values(loaded)
        self.assertEqual(loaded_projection.differential_pressure_kpa, 400.0)

        unloaded = self._advance(
            loaded,
            self.drilling_intent,
            loaded_loss_kpa=0.0,
        )
        self.assertEqual(project_ideal_surface_values(unloaded).differential_pressure_kpa, 0.0)

    def test_public_operator_zero_retains_small_flow_change_and_privileged_baseline_tracks_it(self) -> None:
        """Public DIFP retains real pump/flow variation around its captured zero."""

        high_capacity = replace(self.config, max_pump_spm=180.0)
        state = initial_physical_state(self.context)
        for _ in range(6):
            state = self._advance(
                state,
                self.zero_intent,
                hydraulic_config=high_capacity,
            )
        self.assertTrue(state.differential_pressure_baseline.valid)
        changed = replace(self.drilling_intent, pump_speed_command_spm=120.5)
        changed_state = self._advance(
            state,
            changed,
            hydraulic_config=high_capacity,
        )
        self.assertTrue(changed_state.differential_pressure_baseline.valid)
        self.assertNotEqual(
            changed_state.flow_rate_m3_per_min,
            state.flow_rate_m3_per_min,
        )
        public_difp = project_ideal_surface_values(changed_state).differential_pressure_kpa
        self.assertIsNotNone(public_difp)
        assert public_difp is not None
        self.assertNotEqual(public_difp, 0.0)
        self.assertAlmostEqual(
            public_difp,
            changed_state.standpipe_pressure_kpa
            - state.differential_pressure_baseline.standpipe_pressure_kpa,
            places=9,
        )
        comparable = changed_state.differential_pressure_baseline.comparable_standpipe_pressure_kpa
        self.assertIsNotNone(comparable)
        assert comparable is not None
        self.assertAlmostEqual(
            changed_state.standpipe_pressure_kpa - comparable,
            0.0,
            places=9,
        )

    def test_material_pump_change_invalidates_difp_but_small_variation_does_not(self) -> None:
        captured = self._captured_initial_baseline()
        small_change = replace(
            self.drilling_intent,
            pump_speed_command_spm=120.5,
        )
        small_variation = self._advance(captured, small_change)
        self.assertTrue(small_variation.differential_pressure_baseline.valid)

        material_change = replace(
            self.drilling_intent,
            pump_speed_command_spm=150.0,
        )
        invalidated = self._advance(small_variation, material_change)
        baseline = invalidated.differential_pressure_baseline
        self.assertFalse(baseline.valid)
        self.assertEqual(
            baseline.invalidation_reason,
            "pump_speed_operating_point_changed",
        )
        self.assertIsNotNone(baseline.invalidated_at)
        self.assertIsNone(project_ideal_surface_values(invalidated).differential_pressure_kpa)

    def test_drilling_never_recaptures_invalid_baseline(self) -> None:
        captured = self._captured_initial_baseline()
        invalid = replace(
            captured,
            differential_pressure_baseline=replace(
                captured.differential_pressure_baseline,
                valid=False,
                invalidation_reason="test",
            ),
        )
        still_invalid = self._advance(invalid, self.drilling_intent)
        self.assertFalse(still_invalid.differential_pressure_baseline.valid)
        self.assertIsNone(project_ideal_surface_values(still_invalid).differential_pressure_kpa)

    def test_rezero_capture_still_rejects_on_bottom_and_loaded_state(self) -> None:
        captured = self._captured_initial_baseline()
        rezero = replace(
            self.zero_intent,
            hoist_mode="hold",
            hoist_target_depth_m=None,
        )
        invalid = replace(
            captured,
            string_feed_position_m=captured.hole_depth_m,
            bit_depth_m=captured.hole_depth_m,
            bit_bottom_clearance_m=0.0,
            on_bottom=True,
            differential_pressure_baseline=replace(
                captured.differential_pressure_baseline,
                valid=False,
            ),
        )
        for _ in range(4):
            invalid = self._advance(invalid, rezero)
        self.assertFalse(invalid.differential_pressure_baseline.valid)

        loaded = replace(
            invalid,
            string_feed_position_m=invalid.hole_depth_m - 1.0,
            bit_depth_m=invalid.hole_depth_m - 1.0,
            bit_bottom_clearance_m=1.0,
            on_bottom=False,
        )
        for _ in range(4):
            loaded = self._advance(
                loaded,
                rezero,
                loaded_loss_kpa=250.0,
            )
        self.assertFalse(loaded.differential_pressure_baseline.valid)

    def test_semantic_interval_change_does_not_invalidate_a_physical_zero(self) -> None:
        captured = self._captured_initial_baseline()
        # An interval label has no plant input. The same physical command
        # therefore preserves the frozen operator zero.
        continued = self._advance(captured, self.drilling_intent)
        self.assertTrue(continued.differential_pressure_baseline.valid)
        self.assertIsNotNone(project_ideal_surface_values(continued).differential_pressure_kpa)

    def test_connection_hydraulic_opening_invalidates_old_baseline_and_next_interval_requires_new_one(self) -> None:
        captured = self._captured_initial_baseline()
        # With no physical change, an arbitrary procedure transition cannot
        # alter the public pressure observation.
        preserved = self._advance(captured, self.drilling_intent)
        self.assertTrue(preserved.differential_pressure_baseline.valid)
        self.assertIsNotNone(project_ideal_surface_values(preserved).differential_pressure_kpa)

        opened = self._advance(
            captured,
            replace(self.drilling_intent, circulation_path_connected=False),
        )
        self.assertFalse(opened.differential_pressure_baseline.valid)
        self.assertEqual(
            opened.differential_pressure_baseline.invalidation_reason,
            "circulation_path_open",
        )
        self.assertIsNone(project_ideal_surface_values(opened).differential_pressure_kpa)

        reestablished = opened
        for _ in range(4):
            reestablished = self._advance(reestablished, self.rezero_intent)
        self.assertTrue(reestablished.differential_pressure_baseline.valid)
        self.assertEqual(
            reestablished.differential_pressure_baseline.drilling_interval_joint_number,
            2,
        )

class HydraulicSimulationIntegrationTests(unittest.TestCase):
    def test_baseline_capture_occurs_at_a_physics_boundary_before_telemetry_due(self) -> None:
        plan = _plan(start_md_m=2.0)
        settings = _settings()
        context = build_generated_run_context(plan, settings)
        simulation = SimulationCoordinator(
            context,
            settings,
            OperationalScheduleConfig(pickup_bha_duration_s=0),
            hydraulic_config=HydraulicConfig(
                pump_ramp_rate_spm_per_s=120.0,
                hydraulic_stability_duration_ms=3_000,
            ),
            developer_prepositioned_fixture=True,
        )

        steps = [simulation.step() for _ in range(4)]
        capture_step = steps[-1]
        self.assertTrue(capture_step.physical_state.differential_pressure_baseline.valid)
        self.assertEqual(
            capture_step.physical_state.differential_pressure_baseline.captured_at,
            plan.start_time + timedelta(seconds=4),
        )
        self.assertFalse(capture_step.clock.telemetry_due)
        self.assertIsNone(capture_step.ideal_observation)
        self.assertEqual(simulation.rig.current_activity.activity, "drilling")

        due = simulation.step()
        self.assertTrue(due.clock.telemetry_due)
        self.assertIsNotNone(due.ideal_observation)
        assert due.ideal_observation is not None
        self.assertTrue(due.ideal_observation.differential_pressure_baseline_valid)

if __name__ == "__main__":
    unittest.main()
