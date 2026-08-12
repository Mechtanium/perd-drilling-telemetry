from __future__ import annotations

from datetime import datetime
from pathlib import Path
import math
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from dataclasses import replace

from rig_telemetry_sim.config import (
    RotaryDriveConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import ControlIntent, PipeJoint, RunPlan
from rig_telemetry_sim.physics.rotary import (
    advance_rotary,
    available_drive_torque_nm,
)
from rig_telemetry_sim.plant import advance_plant, initial_physical_state
from rig_telemetry_sim.physics.drilling import BitRotationInput
from rig_telemetry_sim.reference_configs import sourced_nov_tds_10sh_rotary_drive
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context
from rig_telemetry_sim.telemetry import project_ideal_surface_values
from rig_telemetry_sim.units import (
    foot_pounds_force_to_newton_metres,
    mechanical_horsepower_to_watts,
    radians_per_second_to_rpm,
    rpm_to_radians_per_second,
)


def _intent(rpm: float) -> ControlIntent:
    return ControlIntent(
        circulation_enabled=False,
        pump_speed_command_spm=0.0,
        rotary_speed_command_rpm=rpm,
        hoist_mode="hold",
        hoist_target_depth_m=None,
        set_down_enabled=False,
        connection_state="none",
    )


def _plan() -> RunPlan:
    return RunPlan(
        well_id="ROT-01H",
        run_id="RUN-601",
        job_number="J-00601",
        section="build",
        start_time=datetime(2026, 8, 7, 6, 0, 0),
        start_md_m=10.0,
        end_md_m=20.0,
        rop_m_hr=20.0,
        pipe_length_m=10.0,
    )


def _context(settings: SimulationSettings | None = None):
    plan = _plan()
    joint = PipeJoint(
        well_id=plan.well_id,
        run_id=plan.run_id,
        job_number=plan.job_number,
        section=plan.section,
        joint_number=1,
        joint_length_m=10.0,
        top_md_m=10.0,
        bottom_md_m=20.0,
        planned_survey=True,
    )
    return build_generated_run_context(
        plan,
        settings or SimulationSettings(physics_dt_ms=1_000, telemetry_dt_ms=5_000),
    )


def _settle(
    rpm: float,
    *,
    reaction_torque_nm: float = 0.0,
    config: RotaryDriveConfig | None = None,
    steps: int = 40,
    dt_ms: int = 1_000,
):
    drive = config or RotaryDriveConfig()
    actual = 0.0
    update = None
    for _ in range(steps):
        update = advance_rotary(
            actual,
            _intent(rpm),
            drive,
            external_reaction_torque_nm=reaction_torque_nm,
            dt_ms=dt_ms,
        )
        actual = update.actual_surface_rpm
    assert update is not None
    return update


class RotaryReferenceAndUnitTests(unittest.TestCase):
    def test_source_backed_reference_drive_converts_independent_oem_values(self) -> None:
        # OEM NOV publications give 22,288 ft·lbf continuous drilling torque,
        # 182 output RPM, and 85 RPM at maximum continuous torque. Expected
        # SI values are independently calculated from exact field conversions,
        # not copied from config. The separate 400 hp motor rating is tested as
        # a conversion but is deliberately not asserted as surface output power.
        reference = sourced_nov_tds_10sh_rotary_drive()
        expected_torque = 22_288.0 * 0.3048 * 4.448_221_615_260_5
        expected_power = expected_torque * (2.0 * math.pi * 85.0 / 60.0)
        self.assertAlmostEqual(reference.maximum_surface_rpm, 182.0)
        self.assertAlmostEqual(reference.maximum_continuous_torque_nm, expected_torque)
        self.assertAlmostEqual(reference.maximum_continuous_power_w, expected_power)
        self.assertAlmostEqual(
            available_drive_torque_nm(rpm_to_radians_per_second(85.0), reference),
            expected_torque,
        )
        self.assertAlmostEqual(
            foot_pounds_force_to_newton_metres(1.0),
            1.355_817_948_412_05,
        )
        self.assertAlmostEqual(
            mechanical_horsepower_to_watts(1.0),
            745.699_871_582_627_5,
        )
        self.assertAlmostEqual(rpm_to_radians_per_second(60.0), 2.0 * math.pi)
        self.assertAlmostEqual(radians_per_second_to_rpm(2.0 * math.pi), 60.0)

    def test_rotary_config_rejects_invalid_consumed_parameters(self) -> None:
        for values, message in (
            ({"maximum_surface_rpm": 0.0}, "maximum_surface_rpm"),
            ({"maximum_continuous_torque_nm": -1.0}, "torque"),
            ({"maximum_continuous_power_w": math.inf}, "power"),
            ({"effective_rotary_inertia_kg_m2": 0.0}, "inertia"),
        ):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, message):
                    RotaryDriveConfig(**values)


class RotaryMechanismTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = sourced_nov_tds_10sh_rotary_drive()

    def test_finite_unloaded_spin_up_settles_without_no_load_steady_torque(self) -> None:
        first = advance_rotary(
            0.0,
            _intent(70.0),
            self.config,
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
        )
        self.assertGreater(first.actual_surface_rpm, 0.0)
        self.assertLess(first.actual_surface_rpm, 70.0)
        self.assertGreater(first.surface_torque_nm, 0.0)
        self.assertLessEqual(abs(first.rotary_power_w), self.config.maximum_continuous_power_w)

        steady = _settle(70.0, config=self.config)
        self.assertEqual(steady.actual_surface_rpm, 70.0)
        self.assertAlmostEqual(steady.surface_torque_nm, 0.0)
        self.assertAlmostEqual(steady.rotary_power_w, 0.0)
        self.assertFalse(steady.rotary_limit_active)

    def test_zero_command_active_braking_is_finite_and_never_reverses(self) -> None:
        spinning = _settle(70.0, config=self.config)
        next_update = advance_rotary(
            spinning.actual_surface_rpm,
            _intent(0.0),
            self.config,
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
        )
        self.assertGreaterEqual(next_update.actual_surface_rpm, 0.0)
        self.assertLess(next_update.actual_surface_rpm, spinning.actual_surface_rpm)
        self.assertLess(next_update.surface_torque_nm, 0.0)
        stopped = next_update
        for _ in range(10):
            stopped = advance_rotary(
                stopped.actual_surface_rpm,
                _intent(0.0),
                self.config,
                external_reaction_torque_nm=0.0,
                dt_ms=1_000,
            )
        self.assertEqual(stopped.actual_surface_rpm, 0.0)
        self.assertEqual(stopped.surface_torque_nm, 0.0)
        stopped_with_reaction = advance_rotary(
            0.0,
            _intent(0.0),
            self.config,
            external_reaction_torque_nm=10_000.0,
            dt_ms=1_000,
        )
        self.assertEqual(stopped_with_reaction.actual_surface_rpm, 0.0)
        self.assertEqual(stopped_with_reaction.surface_torque_nm, 0.0)

    def test_target_reach_reports_post_step_steady_torque_not_prior_braking(self) -> None:
        rpm = 70.0
        reached = None
        for _ in range(5):
            reached = advance_rotary(
                rpm,
                _intent(20.0),
                self.config,
                external_reaction_torque_nm=0.0,
                dt_ms=1_000,
            )
            rpm = reached.actual_surface_rpm
            if rpm == 20.0:
                break
        assert reached is not None
        self.assertEqual(reached.actual_surface_rpm, 20.0)
        self.assertEqual(reached.surface_torque_nm, 0.0)
        self.assertEqual(reached.rotary_power_w, 0.0)

        direct = advance_rotary(
            70.0,
            _intent(50.0),
            self.config,
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
        )
        self.assertEqual(direct.actual_surface_rpm, 50.0)
        self.assertEqual(direct.surface_torque_nm, 0.0)
        self.assertEqual(direct.rotary_power_w, 0.0)

    def test_rpm_torque_and_power_envelopes_are_all_enforced(self) -> None:
        capped = _settle(500.0, config=self.config)
        self.assertEqual(capped.actual_surface_rpm, self.config.maximum_surface_rpm)
        self.assertTrue(capped.rotary_limit_active)

        omega = rpm_to_radians_per_second(self.config.maximum_surface_rpm)
        available = available_drive_torque_nm(omega, self.config)
        self.assertLess(available, self.config.maximum_continuous_torque_nm)
        self.assertAlmostEqual(
            available,
            self.config.maximum_continuous_power_w / omega,
        )
        self.assertAlmostEqual(
            available * omega,
            self.config.maximum_continuous_power_w,
        )
        self.assertEqual(
            available_drive_torque_nm(0.0, self.config),
            self.config.maximum_continuous_torque_nm,
        )

    def test_torque_power_crossover_is_continuous_and_bounded(self) -> None:
        crossover_omega = (
            self.config.maximum_continuous_power_w
            / self.config.maximum_continuous_torque_nm
        )
        below = available_drive_torque_nm(crossover_omega * (1.0 - 1.0e-9), self.config)
        at = available_drive_torque_nm(crossover_omega, self.config)
        above = available_drive_torque_nm(crossover_omega * (1.0 + 1.0e-9), self.config)

        self.assertAlmostEqual(at, self.config.maximum_continuous_torque_nm)
        self.assertAlmostEqual(below, at, places=4)
        self.assertAlmostEqual(above, at, places=4)
        for omega, torque in (
            (crossover_omega * (1.0 - 1.0e-9), below),
            (crossover_omega, at),
            (crossover_omega * (1.0 + 1.0e-9), above),
        ):
            with self.subTest(omega=omega):
                self.assertLessEqual(torque, self.config.maximum_continuous_torque_nm)
                self.assertLessEqual(
                    torque * omega,
                    self.config.maximum_continuous_power_w + 1.0e-6,
                )

        # With a forward speed command, the bounded torque produces no
        # artificial acceleration spike at the continuous-envelope crossover.
        def observed_acceleration(rpm: float) -> float:
            before = rpm_to_radians_per_second(rpm)
            after = advance_rotary(
                rpm,
                _intent(self.config.maximum_surface_rpm),
                self.config,
                external_reaction_torque_nm=0.0,
                dt_ms=1,
            )
            return (
                rpm_to_radians_per_second(after.actual_surface_rpm) - before
            ) / 0.001

        crossover_rpm = radians_per_second_to_rpm(crossover_omega)
        below_acceleration = observed_acceleration(crossover_rpm * (1.0 - 1.0e-6))
        above_acceleration = observed_acceleration(crossover_rpm * (1.0 + 1.0e-6))
        self.assertAlmostEqual(below_acceleration, above_acceleration, places=4)

    def test_zero_and_low_speed_envelope_is_finite(self) -> None:
        exactly_zero = available_drive_torque_nm(0.0, self.config)
        tiny_positive = available_drive_torque_nm(
            rpm_to_radians_per_second(1.0e-3),
            self.config,
        )
        self.assertEqual(exactly_zero, self.config.maximum_continuous_torque_nm)
        self.assertTrue(math.isfinite(tiny_positive))
        self.assertLessEqual(tiny_positive, self.config.maximum_continuous_torque_nm)

    def test_loaded_torque_tracks_reaction_until_envelope_then_speed_drops(self) -> None:
        moderate = _settle(70.0, reaction_torque_nm=10_000.0, config=self.config)
        self.assertEqual(moderate.actual_surface_rpm, 70.0)
        self.assertAlmostEqual(moderate.surface_torque_nm, 10_000.0)
        self.assertAlmostEqual(
            moderate.rotary_power_w,
            10_000.0 * rpm_to_radians_per_second(70.0),
        )

        overloaded = advance_rotary(
            70.0,
            _intent(70.0),
            self.config,
            external_reaction_torque_nm=(
                self.config.maximum_continuous_torque_nm + 5_000.0
            ),
            dt_ms=1_000,
        )
        self.assertLess(overloaded.actual_surface_rpm, 70.0)
        self.assertAlmostEqual(
            overloaded.surface_torque_nm,
            overloaded.available_drive_torque_nm,
        )
        self.assertTrue(overloaded.rotary_limit_active)
        self.assertLessEqual(
            abs(overloaded.rotary_power_w), self.config.maximum_continuous_power_w
        )

    def test_load_power_limit_caps_sustainable_speed_without_combining_oem_maxima(self) -> None:
        load_nm = 20_000.0
        expected_limit_rpm = radians_per_second_to_rpm(
            self.config.maximum_continuous_power_w / load_nm
        )
        settled = _settle(
            self.config.maximum_surface_rpm,
            reaction_torque_nm=load_nm,
            config=self.config,
            steps=200,
        )
        self.assertAlmostEqual(settled.actual_surface_rpm, expected_limit_rpm, places=3)
        self.assertAlmostEqual(settled.surface_torque_nm, load_nm, places=5)
        self.assertAlmostEqual(
            settled.rotary_power_w,
            self.config.maximum_continuous_power_w,
            places=5,
        )
        self.assertTrue(settled.rotary_limit_active)

    def test_timestep_partition_is_comparable_and_exactly_deterministic(self) -> None:
        slow = RotaryDriveConfig(effective_rotary_inertia_kg_m2=100_000.0)
        one_second_rpm = 0.0
        for _ in range(5):
            one_second = advance_rotary(
                one_second_rpm,
                _intent(70.0),
                slow,
                external_reaction_torque_nm=5_000.0,
                dt_ms=1_000,
            )
            one_second_rpm = one_second.actual_surface_rpm
        half_second_rpm = 0.0
        for _ in range(10):
            half_second = advance_rotary(
                half_second_rpm,
                _intent(70.0),
                slow,
                external_reaction_torque_nm=5_000.0,
                dt_ms=500,
            )
            half_second_rpm = half_second.actual_surface_rpm
        self.assertAlmostEqual(one_second_rpm, half_second_rpm, places=6)
        replay = advance_rotary(
            0.0,
            _intent(70.0),
            slow,
            external_reaction_torque_nm=5_000.0,
            dt_ms=1_000,
        )
        self.assertEqual(
            replay,
            advance_rotary(
                0.0,
                _intent(70.0),
                slow,
                external_reaction_torque_nm=5_000.0,
                dt_ms=1_000,
            ),
        )

    def test_assumed_inertia_has_bounded_monotonic_response_sensitivity(self) -> None:
        # The effective inertia is deliberately ASSUMED. This check establishes
        # only the expected qualitative response: lower inertia reaches a
        # finite command more quickly, while all variants honor the envelope.
        low = RotaryDriveConfig(effective_rotary_inertia_kg_m2=1_000.0)
        nominal = RotaryDriveConfig(effective_rotary_inertia_kg_m2=10_000.0)
        high = RotaryDriveConfig(effective_rotary_inertia_kg_m2=100_000.0)
        updates = tuple(
            advance_rotary(
                0.0,
                _intent(70.0),
                drive,
                external_reaction_torque_nm=0.0,
                dt_ms=500,
            )
            for drive in (low, nominal, high)
        )
        self.assertEqual(updates[0].actual_surface_rpm, 70.0)
        self.assertGreater(
            updates[0].actual_surface_rpm,
            updates[1].actual_surface_rpm,
        )
        self.assertGreater(
            updates[1].actual_surface_rpm,
            updates[2].actual_surface_rpm,
        )
        for update, drive in zip(updates, (low, nominal, high), strict=True):
            with self.subTest(inertia=drive.effective_rotary_inertia_kg_m2):
                self.assertGreaterEqual(update.actual_surface_rpm, 0.0)
                self.assertLessEqual(update.actual_surface_rpm, 70.0)
                self.assertLessEqual(
                    abs(update.rotary_power_w),
                    drive.maximum_continuous_power_w + 1.0e-6,
                )

    def test_high_speed_loaded_spin_down_is_partition_consistent(self) -> None:
        # Regression for a former one-step target controller whose requested
        # acceleration was proportional to 1/dt. This case stays below all
        # configured limits but crosses the output-power region.
        config = RotaryDriveConfig(
            maximum_surface_rpm=362.356_165_754_285_03,
            maximum_continuous_torque_nm=11_885.136_221_919_329,
            maximum_continuous_power_w=92_191.819_938_592_15,
            effective_rotary_inertia_kg_m2=1_956.109_820_373_763_8,
        )
        current_rpm = 335.380_682_912_0562
        command = _intent(68.043_929_018_741_58)
        reaction_nm = 658.237_319_609_8081
        one_second = current_rpm
        for _ in range(10):
            one_second = advance_rotary(
                one_second,
                command,
                config,
                external_reaction_torque_nm=reaction_nm,
                dt_ms=1_000,
            ).actual_surface_rpm
        tenth_second = current_rpm
        for _ in range(100):
            tenth_second = advance_rotary(
                tenth_second,
                command,
                config,
                external_reaction_torque_nm=reaction_nm,
                dt_ms=100,
            ).actual_surface_rpm
        self.assertAlmostEqual(one_second, tenth_second, places=10)

    def test_positive_only_overload_stall_reports_transmitted_torque_not_demand(self) -> None:
        demand_nm = self.config.maximum_continuous_torque_nm + 5_000.0
        rpm = 70.0
        stalled = None
        for _ in range(20):
            stalled = advance_rotary(
                rpm,
                _intent(70.0),
                self.config,
                external_reaction_torque_nm=demand_nm,
                dt_ms=1_000,
            )
            rpm = stalled.actual_surface_rpm
            if rpm == 0.0:
                break
        assert stalled is not None
        self.assertEqual(stalled.actual_surface_rpm, 0.0)
        self.assertAlmostEqual(
            stalled.surface_torque_nm,
            self.config.maximum_continuous_torque_nm,
        )
        self.assertLess(stalled.surface_torque_nm, demand_nm)
        self.assertEqual(stalled.rotary_power_w, 0.0)
        self.assertTrue(stalled.rotary_limit_active)

        restarted = advance_rotary(
            stalled.actual_surface_rpm,
            _intent(70.0),
            self.config,
            external_reaction_torque_nm=0.0,
            dt_ms=1_000,
        )
        self.assertGreater(restarted.actual_surface_rpm, 0.0)
        self.assertGreater(restarted.surface_torque_nm, 0.0)

    def test_rejects_reverse_command_and_negative_reaction_seam(self) -> None:
        with self.assertRaisesRegex(ValueError, "reverse"):
            advance_rotary(
                0.0,
                _intent(-1.0),
                self.config,
                external_reaction_torque_nm=0.0,
                dt_ms=1_000,
            )
        with self.assertRaisesRegex(ValueError, "reaction"):
            advance_rotary(
                0.0,
                _intent(70.0),
                self.config,
                external_reaction_torque_nm=-1.0,
                dt_ms=1_000,
            )


class RotaryPlantIntegrationTests(unittest.TestCase):
    def test_plant_owns_rotary_state_and_ideal_projection_is_pure(self) -> None:
        context = _context()
        rotary = sourced_nov_tds_10sh_rotary_drive()
        initial = initial_physical_state(context, rotary)
        advanced = advance_plant(
            initial,
            _intent(70.0),
            context,
            dt_ms=1_000,
            rotary_config=rotary,
            external_reaction_torque_nm=5_000.0,
        )
        self.assertEqual(initial.actual_surface_rpm, 0.0)
        self.assertGreater(advanced.actual_surface_rpm, 0.0)
        self.assertEqual(advanced.external_reaction_torque_nm, 5_000.0)
        projected = project_ideal_surface_values(advanced)
        self.assertEqual(projected.actual_surface_rpm, advanced.actual_surface_rpm)
        self.assertEqual(projected.surface_torque_nm, advanced.surface_torque_nm)
        self.assertEqual(projected.rotary_power_w, advanced.rotary_power_w)
        self.assertEqual(initial, initial_physical_state(context, rotary))

    def test_invalid_rotary_state_is_rejected_at_plant_boundary(self) -> None:
        context = _context()
        initial = initial_physical_state(context)
        with self.assertRaisesRegex(ValueError, "RPM limit"):
            advance_plant(
                replace(initial, actual_surface_rpm=500.0),
                _intent(0.0),
                context,
                dt_ms=1_000,
            )
        with self.assertRaisesRegex(ValueError, "surface torque"):
            advance_plant(
                replace(
                    initial,
                    surface_torque_nm=40_000.0,
                    rotary_power_w=0.0,
                ),
                _intent(0.0),
                context,
                dt_ms=1_000,
            )

    def test_telemetry_cadence_does_not_affect_rotary_physics(self) -> None:
        common = dict(physics_dt_ms=1_000, max_physics_steps=20)
        fast = SimulationSettings(telemetry_dt_ms=1_000, **common)
        slow = SimulationSettings(telemetry_dt_ms=5_000, **common)
        coordinator_fast = SimulationCoordinator(
            _context(fast), fast, developer_prepositioned_fixture=True
        )
        coordinator_slow = SimulationCoordinator(
            _context(slow), slow, developer_prepositioned_fixture=True
        )
        for _ in range(5):
            fast_step = coordinator_fast.step()
            slow_step = coordinator_slow.step()
            self.assertEqual(fast_step.physical_state, slow_step.physical_state)
        self.assertGreater(
            len(coordinator_fast.ideal_observations),
            len(coordinator_slow.ideal_observations),
        )


class RotaryDirectionalBoundaryTests(unittest.TestCase):
    """Guard the Phase 6 surface contract after Phase 7 adds bit-side state."""

    def test_zero_surface_rpm_is_valid_without_a_bit_motion_claim(self) -> None:
        context = _context()
        initial = initial_physical_state(context)
        stopped_surface = advance_plant(
            initial,
            _intent(0.0),
            context,
            dt_ms=1_000,
            external_reaction_torque_nm=5_000.0,
            bit_rotation_override=BitRotationInput(
                bit_rpm=120.0,
                available_bit_torque_nm=1_000.0,
            ),
        )
        self.assertEqual(stopped_surface.actual_surface_rpm, 0.0)
        self.assertEqual(stopped_surface.surface_torque_nm, 0.0)
        self.assertEqual(stopped_surface.rotary_power_w, 0.0)
        self.assertEqual(stopped_surface.external_reaction_torque_nm, 5_000.0)
        # A bit-side input remains independent from a stopped surface drive;
        # Phase 8 will replace this Phase 7 test seam with a PDM calculation.
        self.assertEqual(stopped_surface.bit_rpm, 120.0)
        self.assertEqual(stopped_surface.bit_torque_nm, 0.0)
        self.assertEqual(stopped_surface.motor_rpm, 0.0)
        self.assertEqual(stopped_surface.motor_torque_nm, 0.0)

    def test_generic_downstream_demand_requires_no_bit_or_formation_import(self) -> None:
        context = _context()
        state = advance_plant(
            initial_physical_state(context),
            _intent(70.0),
            context,
            dt_ms=1_000,
            external_reaction_torque_nm=5_000.0,
        )
        self.assertEqual(state.external_reaction_torque_nm, 5_000.0)
        self.assertGreater(state.actual_surface_rpm, 0.0)
        self.assertLessEqual(
            abs(state.surface_torque_nm),
            state.available_drive_torque_nm,
        )

    def test_phase6_rotation_does_not_mutate_axial_state(self) -> None:
        context = _context()
        initial = initial_physical_state(context)
        stationary = advance_plant(
            initial,
            _intent(0.0),
            context,
            dt_ms=1_000,
        )
        rotating = advance_plant(
            initial,
            _intent(70.0),
            context,
            dt_ms=1_000,
        )
        axial_fields = (
            "bit_depth_m",
            "hole_depth_m",
            "string_feed_position_m",
            "string_feed_velocity_m_per_s",
            "bit_bottom_clearance_m",
            "on_bottom",
            "suspended_buoyed_weight_n",
            "available_bha_buoyed_weight_n",
            "axial_stiffness_n_per_m",
            "axial_compression_m",
            "hookload_n",
            "weight_on_bit_n",
            "hoist_limit_active",
        )
        self.assertEqual(
            tuple(getattr(stationary, field) for field in axial_fields),
            tuple(getattr(rotating, field) for field in axial_fields),
        )


if __name__ == "__main__":
    unittest.main()
