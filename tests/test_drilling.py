from __future__ import annotations

from datetime import datetime
from pathlib import Path
import math
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    BitConfig,
    HydraulicConfig,
    OperationalScheduleConfig,
    RotaryDriveConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import (
    ControlIntent,
    FormationInterval,
    FormationProfile,
    PipeJoint,
    RunPlan,
)
from rig_telemetry_sim.physics.drilling import (
    BitRotationInput,
    advance_drilling,
    bit_area_m2,
    bit_torque_demand_nm,
    evaluate_bit_rock,
    formation_at_depth,
    required_rotary_specific_energy_pa,
    teale_mse_pa,
)
from rig_telemetry_sim.physics.pdm import advance_pdm
from rig_telemetry_sim.physics.rotary import advance_rotary
from rig_telemetry_sim.plant import advance_plant, initial_physical_state
from rig_telemetry_sim.reference_configs import sourced_baker_hughes_d075_5095c_pdm
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context
from rig_telemetry_sim.units import rpm_to_radians_per_second


def _bit(**changes: object) -> BitConfig:
    return BitConfig(**changes)


def _profile() -> FormationProfile:
    return FormationProfile(
        name="phase7-test-profile",
        intervals=(
            FormationInterval(
                name="medium",
                top_md_m=0.0,
                bottom_md_m=5.0,
                unconfined_compressive_strength_pa=50.0e6,
                source_id="TEST-ASSUMED",
            ),
            FormationInterval(
                name="strong",
                top_md_m=5.0,
                bottom_md_m=20.0,
                unconfined_compressive_strength_pa=100.0e6,
                torque_multiplier=1.25,
                source_id="TEST-ASSUMED",
            ),
        ),
    )


def _rotation(rpm: float = 70.0, torque_nm: float = 10_000.0) -> BitRotationInput:
    return BitRotationInput(bit_rpm=rpm, available_bit_torque_nm=torque_nm)


def _evaluate(
    *,
    wob_n: float = 50_000.0,
    flow_m3_min: float = 1.2,
    rotation: BitRotationInput | None = None,
    formation: FormationInterval | None = None,
):
    return evaluate_bit_rock(
        bit=_bit(),
        formation=formation or _profile().intervals[0],
        weight_on_bit_n=wob_n,
        flow_rate_m3_per_min=flow_m3_min,
        rotation=rotation or _rotation(),
        drilling_active=True,
        on_bottom=True,
    )


class FormationProfileTests(unittest.TestCase):
    def test_profile_is_contiguous_and_resolves_exact_boundaries_downward(self) -> None:
        profile = _profile()
        self.assertEqual(profile.interval_tops_md_m, (0.0, 5.0))
        self.assertEqual(
            profile,
            FormationProfile(name=profile.name, intervals=profile.intervals),
        )
        self.assertEqual(formation_at_depth(profile, 4.999).name, "medium")
        self.assertEqual(formation_at_depth(profile, 5.0).name, "strong")
        self.assertEqual(formation_at_depth(profile, 20.0).name, "strong")
        with self.assertRaisesRegex(ValueError, "outside"):
            formation_at_depth(profile, 20.001)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            FormationProfile(
                name="gap",
                intervals=(
                    FormationInterval("a", 0.0, 1.0, 1.0e6),
                    FormationInterval("b", 1.1, 2.0, 1.0e6),
                ),
            )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            FormationProfile(
                name="subnanometre-gap",
                intervals=(
                    FormationInterval("a", 0.0, 1.0, 1.0e6),
                    FormationInterval("b", 1.0 + 1.0e-12, 2.0, 1.0e6),
                ),
            )


class BitRockMechanismTests(unittest.TestCase):
    def test_zero_wob_zero_rotation_and_off_bottom_do_not_drill(self) -> None:
        zero_wob = _evaluate(wob_n=0.0)
        self.assertEqual(zero_wob.rop_m_per_hr, 0.0)
        self.assertEqual(zero_wob.bit_torque_nm, 0.0)

        zero_rpm = _evaluate(rotation=_rotation(0.0))
        self.assertEqual(zero_rpm.rop_m_per_hr, 0.0)
        self.assertEqual(zero_rpm.bit_torque_nm, 0.0)

        off_bottom = evaluate_bit_rock(
            bit=_bit(),
            formation=_profile().intervals[0],
            weight_on_bit_n=50_000.0,
            flow_rate_m3_per_min=1.2,
            rotation=_rotation(),
            drilling_active=True,
            on_bottom=False,
        )
        self.assertEqual(off_bottom.rop_m_per_hr, 0.0)
        self.assertEqual(off_bottom.bit_torque_demand_nm, 0.0)

    def test_wob_rpm_and_formation_causally_change_response(self) -> None:
        low_wob = _evaluate(wob_n=25_000.0)
        high_wob = _evaluate(wob_n=75_000.0)
        self.assertGreater(high_wob.rop_m_per_hr, low_wob.rop_m_per_hr)
        self.assertGreater(high_wob.bit_torque_demand_nm, low_wob.bit_torque_demand_nm)

        low_rpm = _evaluate(rotation=_rotation(35.0))
        high_rpm = _evaluate(rotation=_rotation(140.0))
        self.assertGreater(high_rpm.rop_m_per_hr, low_rpm.rop_m_per_hr)
        self.assertEqual(high_rpm.bit_torque_demand_nm, low_rpm.bit_torque_demand_nm)

        stronger = _evaluate(formation=_profile().intervals[1])
        medium = _evaluate(formation=_profile().intervals[0])
        self.assertLess(stronger.rop_m_per_hr, medium.rop_m_per_hr)
        self.assertGreater(stronger.bit_torque_demand_nm, medium.bit_torque_demand_nm)

    def test_mse_is_dimensionally_energy_consistent_and_torque_bounded(self) -> None:
        evaluation = _evaluate()
        self.assertIsNotNone(evaluation.mechanical_specific_energy_pa)
        assert evaluation.mechanical_specific_energy_pa is not None
        bit = _bit()
        area_m2 = math.pi * (bit.diameter_m / 2.0) ** 2
        rop_m_per_s = evaluation.rop_m_per_hr / 3_600.0
        expected_mse_pa = 50_000.0 / area_m2 + (
            evaluation.bit_torque_nm
            * rpm_to_radians_per_second(evaluation.bit_rpm)
            / (area_m2 * rop_m_per_s)
        )
        self.assertAlmostEqual(evaluation.mechanical_specific_energy_pa, expected_mse_pa)
        self.assertGreater(evaluation.mechanical_specific_energy_pa, 50.0e6)

        constrained = _evaluate(rotation=_rotation(70.0, 100.0))
        self.assertTrue(constrained.torque_limited)
        self.assertEqual(constrained.bit_torque_nm, 100.0)
        self.assertLess(constrained.rop_m_per_hr, evaluation.rop_m_per_hr)

    def test_teale_mse_independent_analytical_si_case(self) -> None:
        # Independent hand calculation: 10,000 / 0.05 = 0.2 MPa and
        # (2,000 * 10) / (0.05 * 0.02) = 20 MPa, for 20.2 MPa total.
        self.assertEqual(
            teale_mse_pa(
                bit_area_m2=0.05,
                weight_on_bit_n=10_000.0,
                bit_torque_nm=2_000.0,
                angular_velocity_rad_s=10.0,
                rop_m_per_s=0.02,
            ),
            20.2e6,
        )
        with self.assertRaisesRegex(ValueError, "rop_m_per_s"):
            teale_mse_pa(
                bit_area_m2=0.05,
                weight_on_bit_n=10_000.0,
                bit_torque_nm=2_000.0,
                angular_velocity_rad_s=10.0,
                rop_m_per_s=0.0,
            )

    def test_low_flow_degrades_then_prevents_reference_rotary_cutting(self) -> None:
        full = _evaluate(flow_m3_min=1.0)
        reduced = _evaluate(flow_m3_min=0.75)
        stopped = _evaluate(flow_m3_min=0.49)
        self.assertLess(reduced.rop_m_per_hr, full.rop_m_per_hr)
        self.assertEqual(stopped.rop_m_per_hr, 0.0)
        self.assertTrue(stopped.model_validity_warning)

    def test_outside_calibrated_wob_or_rpm_range_warns_without_silent_clipping(self) -> None:
        low_wob = _evaluate(wob_n=14_999.0)
        low_rpm = _evaluate(rotation=_rotation(29.9))
        self.assertGreater(low_wob.rop_m_per_hr, 0.0)
        self.assertGreater(low_wob.bit_torque_demand_nm, 0.0)
        self.assertTrue(low_wob.model_validity_warning)
        self.assertGreater(low_rpm.rop_m_per_hr, 0.0)
        self.assertGreater(low_rpm.bit_torque_demand_nm, 0.0)
        self.assertTrue(low_rpm.model_validity_warning)

    def test_high_rate_soft_formation_cases_have_no_universal_rop_clip(self) -> None:
        bit = _bit()
        # Construct the bit input from actual model envelopes rather than
        # assigning ROP or granting an arbitrary bit-side torque. A 50 RPM
        # steady surface path plus the 200 RPM PDM path at 1.0 m³/min
        # gives the selected ideal MOTOR_ROTATE 250 RPM composition.
        reference_pdm = sourced_baker_hughes_d075_5095c_pdm()
        reference_formation = FormationInterval("soft-reference", 0.0, 10.0, 2.0e6)
        torque_requirement_nm = bit_torque_demand_nm(
            bit=bit,
            formation=reference_formation,
            weight_on_bit_n=15_000.0,
            flow_rate_m3_per_min=1.0,
            drilling_active=True,
            on_bottom=True,
        )
        surface = advance_rotary(
            current_surface_rpm=50.0,
            control_intent=ControlIntent(
                circulation_enabled=True,
                pump_speed_command_spm=87.71929824561404,
                rotary_speed_command_rpm=50.0,
                hoist_mode="maintain_on_bottom",
                hoist_target_depth_m=None,
                set_down_enabled=True,
                connection_state="none",
            ),
            config=RotaryDriveConfig(),
            external_reaction_torque_nm=torque_requirement_nm,
            dt_ms=1_000,
        )
        motor = advance_pdm(
            flow_rate_m3_per_min=1.0,
            torque_requirement_nm=torque_requirement_nm,
            config=reference_pdm,
            enabled=True,
        )
        rotation = BitRotationInput(
            bit_rpm=surface.actual_surface_rpm + motor.motor_rpm,
            available_bit_torque_nm=min(
                surface.available_drive_torque_nm,
                motor.motor_torque_nm,
            ),
        )
        self.assertAlmostEqual(rotation.bit_rpm, 250.0, places=10)
        self.assertAlmostEqual(rotation.available_bit_torque_nm, torque_requirement_nm)
        cases = (
            (10.0e6, 100.0, 120.0),
            (3.0e6, 300.0, 400.0),
            (2.0e6, 500.0, 600.0),
        )
        for ucs_pa, lower_rop, upper_rop in cases:
            with self.subTest(ucs_pa=ucs_pa):
                evaluation = evaluate_bit_rock(
                    bit=bit,
                    formation=FormationInterval(
                        f"soft-{ucs_pa}", 0.0, 10.0, ucs_pa, source_id="TEST-ASSUMED"
                    ),
                    weight_on_bit_n=15_000.0,
                    flow_rate_m3_per_min=1.0,
                    rotation=rotation,
                    drilling_active=True,
                    on_bottom=True,
                )
                self.assertGreater(evaluation.rop_m_per_hr, lower_rop)
                self.assertLess(evaluation.rop_m_per_hr, upper_rop)
                self.assertGreater(evaluation.bit_torque_nm, 0.0)
                self.assertFalse(evaluation.model_validity_warning)
                bit_power_w = evaluation.bit_torque_nm * rpm_to_radians_per_second(
                    evaluation.bit_rpm
                )
                self.assertLessEqual(
                    bit_power_w,
                    surface.rotary_power_w + motor.motor_power_w + 1.0e-6,
                )

    def test_ucs_rotary_energy_closure_has_declared_weak_and_strong_behavior(self) -> None:
        bit = _bit()
        with self.assertRaisesRegex(ValueError, "validity range"):
            evaluate_bit_rock(
                bit=bit,
                formation=FormationInterval("too-weak", 0.0, 10.0, 0.999e6),
                weight_on_bit_n=15_000.0,
                flow_rate_m3_per_min=1.0,
                rotation=_rotation(250.0),
                drilling_active=True,
                on_bottom=True,
            )
        strong = FormationInterval("strong", 0.0, 10.0, 150.0e6)
        stronger = FormationInterval("stronger", 0.0, 10.0, 250.0e6)
        first = _evaluate(formation=strong)
        second = _evaluate(formation=stronger)
        self.assertGreater(first.rop_m_per_hr, second.rop_m_per_hr)
        self.assertGreater(
            required_rotary_specific_energy_pa(
                bit=bit, formation=stronger, hydraulic_factor=1.0
            ),
            required_rotary_specific_energy_pa(
                bit=bit, formation=strong, hydraulic_factor=1.0
            ),
        )

    def test_overdemand_is_torque_limited_not_unbounded(self) -> None:
        overloaded_bit = _bit(torque_wob_radius_factor=10.0)
        evaluation = evaluate_bit_rock(
            bit=overloaded_bit,
            formation=_profile().intervals[0],
            weight_on_bit_n=150_000.0,
            flow_rate_m3_per_min=1.2,
            rotation=_rotation(70.0, torque_nm=10_000.0),
            drilling_active=True,
            on_bottom=True,
        )
        self.assertGreater(evaluation.bit_torque_demand_nm, 10_000.0)
        self.assertLessEqual(evaluation.bit_torque_nm, 10_000.0)
        self.assertTrue(evaluation.torque_limited)
        self.assertGreaterEqual(evaluation.rop_m_per_hr, 0.0)


class DrillingIntegrationTests(unittest.TestCase):
    def test_rotary_bit_torque_and_power_are_limited_by_surface_drive(self) -> None:
        plan = RunPlan(
            well_id="ROTARY-POWER-01H",
            run_id="RUN-703",
            job_number="J-00703",
            section="build",
            start_time=datetime(2026, 8, 7, 6, 0, 0),
            start_md_m=100.0,
            end_md_m=105.0,
            rop_m_hr=20.0,
            pipe_length_m=5.0,
        )
        joint = PipeJoint(
            plan.well_id,
            plan.run_id,
            plan.job_number,
            plan.section,
            1,
            5.0,
            100.0,
            105.0,
            True,
        )
        settings = SimulationSettings(
            physics_dt_ms=1_000,
            telemetry_dt_ms=5_000,
            max_physics_steps=500,
        )
        coordinator = SimulationCoordinator(
            build_generated_run_context(plan, settings),
            settings,
            OperationalScheduleConfig(
                pickup_bha_duration_s=0,
                drilling_set_down_distance_command_m=0.01,
            ),
            hydraulic_config=HydraulicConfig(
                pump_ramp_rate_spm_per_s=180.0,
                hydraulic_stability_duration_ms=0,
            ),
            developer_prepositioned_fixture=True,
        )
        drilling_states = []
        for _ in range(500):
            state = coordinator.step().physical_state
            if state.rop_m_per_hr > 0.0:
                drilling_states.append(state)
                if len(drilling_states) == 3:
                    break
        self.assertEqual(len(drilling_states), 3)
        state = drilling_states[-1]
        bit_power_w = state.bit_torque_nm * rpm_to_radians_per_second(state.bit_rpm)
        self.assertAlmostEqual(
            state.surface_reflected_bit_torque_nm,
            state.bit_torque_nm,
            places=7,
        )
        self.assertLessEqual(state.bit_torque_nm, state.available_drive_torque_nm)
        self.assertLessEqual(bit_power_w, max(state.rotary_power_w, 0.0) + 1.0e-6)

    def test_high_rop_step_segments_many_formation_boundaries_and_joint_endpoint(self) -> None:
        profile = FormationProfile(
            name="closely-spaced-soft-profile",
            intervals=tuple(
                FormationInterval(
                    name=f"soft-{index:02d}",
                    top_md_m=index * 0.01,
                    bottom_md_m=(index + 1) * 0.01,
                    unconfined_compressive_strength_pa=2.0e6,
                    source_id="TEST-ASSUMED",
                )
                for index in range(20)
            ),
        )
        update = advance_drilling(
            bit=_bit(),
            formation_profile=profile,
            current_hole_depth_m=0.0,
            joint_target_depth_m=0.13,
            weight_on_bit_n=15_000.0,
            flow_rate_m3_per_min=1.0,
            rotation=_rotation(250.0, torque_nm=10_000.0),
            drilling_active=True,
            on_bottom=True,
            dt_ms=1_000,
        )
        # ~0.148 m is available in a second at this physically generated
        # high-rate operating point, but the exact joint endpoint wins.
        self.assertEqual(update.hole_depth_m, 0.13)
        self.assertEqual(update.drilled_distance_m, 0.13)
        # The final material segment is soft-12; exact boundary lookup moves
        # ownership to soft-13 on the next penetration evaluation.
        self.assertEqual(update.active_formation_name, "soft-12")
        # The endpoint clips integrated footage, not the instantaneous
        # bit-rock rate.  Reporting distance / the original full second here
        # would fabricate a low ROP sample immediately before a connection.
        expected = evaluate_bit_rock(
            bit=_bit(),
            formation=profile.intervals[12],
            weight_on_bit_n=15_000.0,
            flow_rate_m3_per_min=1.0,
            rotation=_rotation(250.0, torque_nm=10_000.0),
            drilling_active=True,
            on_bottom=True,
        )
        self.assertAlmostEqual(update.rop_m_per_hr, expected.rop_m_per_hr)

    def test_high_rop_step_crosses_formation_and_joint_boundary_without_skip(self) -> None:
        profile = FormationProfile(
            name="joint-and-formation-boundary",
            intervals=(
                FormationInterval("first", 0.0, 0.05, 2.0e6),
                FormationInterval("second", 0.05, 0.10, 3.0e6),
                FormationInterval("third", 0.10, 0.20, 2.0e6),
            ),
        )
        update = advance_drilling(
            bit=_bit(),
            formation_profile=profile,
            current_hole_depth_m=0.0,
            joint_target_depth_m=0.12,
            weight_on_bit_n=15_000.0,
            flow_rate_m3_per_min=1.0,
            rotation=_rotation(250.0, torque_nm=10_000.0),
            drilling_active=True,
            on_bottom=True,
            dt_ms=1_000,
        )
        self.assertEqual(update.hole_depth_m, 0.12)
        self.assertEqual(update.active_formation_name, "third")

    def test_joint_endpoint_is_clamped_without_overshoot(self) -> None:
        update = advance_drilling(
            bit=_bit(),
            formation_profile=_profile(),
            current_hole_depth_m=4.99,
            joint_target_depth_m=5.01,
            weight_on_bit_n=50_000.0,
            flow_rate_m3_per_min=1.2,
            rotation=_rotation(),
            drilling_active=True,
            on_bottom=True,
            dt_ms=60_000,
        )
        self.assertEqual(update.hole_depth_m, 5.01)
        self.assertAlmostEqual(update.drilled_distance_m, 0.02)
        self.assertEqual(update.active_formation_name, "strong")

    def test_formation_boundary_is_segmented_and_time_partition_stable(self) -> None:
        kwargs = dict(
            bit=_bit(),
            formation_profile=_profile(),
            weight_on_bit_n=50_000.0,
            flow_rate_m3_per_min=1.2,
            rotation=_rotation(),
            drilling_active=True,
            on_bottom=True,
        )
        single = advance_drilling(
            **kwargs,
            current_hole_depth_m=4.95,
            joint_target_depth_m=8.0,
            dt_ms=60_000,
        )
        self.assertGreater(single.hole_depth_m, 5.0)
        self.assertEqual(single.active_formation_name, "strong")

        first = advance_drilling(
            **kwargs,
            current_hole_depth_m=1.0,
            joint_target_depth_m=4.0,
            dt_ms=10_000,
        )
        second = advance_drilling(
            **kwargs,
            current_hole_depth_m=1.0,
            joint_target_depth_m=4.0,
            dt_ms=5_000,
        )
        third = advance_drilling(
            **kwargs,
            current_hole_depth_m=second.hole_depth_m,
            joint_target_depth_m=4.0,
            dt_ms=5_000,
        )
        self.assertAlmostEqual(first.hole_depth_m, third.hole_depth_m, places=12)

    def test_inactive_or_off_bottom_step_cannot_grow_hole(self) -> None:
        kwargs = dict(
            bit=_bit(),
            formation_profile=_profile(),
            current_hole_depth_m=2.0,
            joint_target_depth_m=3.0,
            weight_on_bit_n=50_000.0,
            flow_rate_m3_per_min=1.2,
            rotation=_rotation(),
            dt_ms=60_000,
        )
        self.assertEqual(
            advance_drilling(**kwargs, drilling_active=False, on_bottom=True).hole_depth_m,
            2.0,
        )
        self.assertEqual(
            advance_drilling(**kwargs, drilling_active=True, on_bottom=False).hole_depth_m,
            2.0,
        )

    def test_drilling_update_replays_exactly(self) -> None:
        kwargs = dict(
            bit=_bit(),
            formation_profile=_profile(),
            current_hole_depth_m=2.0,
            joint_target_depth_m=3.0,
            weight_on_bit_n=50_000.0,
            flow_rate_m3_per_min=1.2,
            rotation=_rotation(),
            drilling_active=True,
            on_bottom=True,
            dt_ms=10_000,
        )
        self.assertEqual(advance_drilling(**kwargs), advance_drilling(**kwargs))

    def test_plant_grows_hole_only_while_active_and_bottom_held(self) -> None:
        plan = RunPlan(
            well_id="DRILL-01H",
            run_id="RUN-701",
            job_number="J-00701",
            section="build",
            start_time=datetime(2026, 8, 7, 6, 0, 0),
            start_md_m=100.0,
            end_md_m=100.2,
            rop_m_hr=20.0,
            pipe_length_m=0.2,
        )
        joint = PipeJoint(
            well_id=plan.well_id,
            run_id=plan.run_id,
            job_number=plan.job_number,
            section=plan.section,
            joint_number=1,
            joint_length_m=0.2,
            top_md_m=100.0,
            bottom_md_m=100.2,
            planned_survey=True,
        )
        settings = SimulationSettings(
            physics_dt_ms=1_000,
            telemetry_dt_ms=5_000,
            max_physics_steps=500,
        )
        context = build_generated_run_context(plan, settings)
        coordinator = SimulationCoordinator(
            context,
            settings,
            OperationalScheduleConfig(
                pickup_bha_duration_s=0,
                drilling_set_down_distance_command_m=0.01,
            ),
            hydraulic_config=HydraulicConfig(
                pump_ramp_rate_spm_per_s=180.0,
                hydraulic_stability_duration_ms=0,
            ),
            developer_prepositioned_fixture=True,
        )
        drilling_event = None
        maximum_observed_rop_m_per_hr = 0.0
        while drilling_event is None:
            step = coordinator.step()
            maximum_observed_rop_m_per_hr = max(
                maximum_observed_rop_m_per_hr,
                step.physical_state.rop_m_per_hr,
            )
            if (
                step.procedure_event is not None
                and step.procedure_event.activity == "drilling"
                and step.procedure_event.activity_phase == "drill_ahead"
            ):
                drilling_event = step.procedure_event
        self.assertEqual(coordinator.physical_state.hole_depth_m, joint.bottom_md_m)
        self.assertEqual(coordinator.physical_state.bit_depth_m, joint.bottom_md_m)
        self.assertGreater(maximum_observed_rop_m_per_hr, 0.0)
        self.assertEqual(drilling_event.drilling_interval_id, 1)
        self.assertIsNotNone(drilling_event.joint_number)

    def test_explicit_bit_side_input_is_not_a_surface_rpm_invariant(self) -> None:
        plan = RunPlan(
            well_id="DRILL-02H",
            run_id="RUN-702",
            job_number="J-00702",
            section="build",
            start_time=datetime(2026, 8, 7, 6, 0, 0),
            start_md_m=10.0,
            end_md_m=11.0,
            rop_m_hr=20.0,
            pipe_length_m=1.0,
        )
        joint = PipeJoint(
            plan.well_id,
            plan.run_id,
            plan.job_number,
            plan.section,
            1,
            1.0,
            10.0,
            11.0,
            True,
        )
        context = build_generated_run_context(plan, SimulationSettings())
        state = initial_physical_state(context)
        stopped_surface = advance_plant(
            state,
            control_intent=SimulationCoordinator(
                context,
                SimulationSettings(),
            ).rig.current_intent,
            context=context,
            dt_ms=1_000,
            bit_rotation_override=BitRotationInput(120.0, 1_000.0),
        )
        self.assertEqual(stopped_surface.bit_rpm, 120.0)


if __name__ == "__main__":
    unittest.main()
