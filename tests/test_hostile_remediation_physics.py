from __future__ import annotations

from dataclasses import replace
import math
import unittest
import pytest

from rig_telemetry_sim import load_scenario, run_scenario
from rig_telemetry_sim.scenario import run_prepositioned_fixture
from rig_telemetry_sim.config import AxialMechanicsConfig
from rig_telemetry_sim.models import ControlIntent, DrillingMode
from rig_telemetry_sim.plant import advance_plant
from rig_telemetry_sim.physics.hoisting import advance_feed_motion
from rig_telemetry_sim.physics.hydraulics import _darcy_loss_kpa
from rig_telemetry_sim.resources import bundled_data_path


def _example(name: str):
    return load_scenario(bundled_data_path(f"examples/{name}"))


def _bounded_hold_intent() -> ControlIntent:
    return ControlIntent(
        circulation_enabled=False,
        pump_speed_command_spm=0.0,
        rotary_speed_command_rpm=0.0,
        hoist_mode="hold",
        hoist_target_depth_m=None,
        set_down_enabled=False,
        connection_state="none",
        maximum_string_feed_speed_m_per_s=2.0,
        maximum_string_feed_acceleration_m_per_s2=0.1,
        maximum_string_feed_braking_m_per_s2=0.1,
    )


class HostileRemediationPhysicsTests(unittest.TestCase):
    def test_hold_braking_preserves_bounded_velocity_and_stopping_distance(self) -> None:
        axial = AxialMechanicsConfig(max_hoist_speed_m_per_s=2.0)
        for dt_ms in (100, 1_000):
            for velocity in (-1.0, 1.0):
                with self.subTest(dt_ms=dt_ms, velocity=velocity):
                    position, next_velocity = advance_feed_motion(
                        current_position_m=10.0,
                        current_velocity_m_per_s=velocity,
                        target_position_m=10.0,
                        axial_config=axial,
                        control_intent=_bounded_hold_intent(),
                        dt_ms=dt_ms,
                    )
                    maximum_delta = 0.1 * dt_ms / 1_000.0
                    self.assertLessEqual(
                        abs(next_velocity - velocity),
                        maximum_delta + 1.0e-12,
                    )
                    self.assertEqual(math.copysign(1.0, position - 10.0), velocity)
                    self.assertGreater(abs(position - 10.0), 0.0)

    @pytest.mark.release
    def test_forge78_pdm_shutdown_follows_actual_flow_and_energy_closes(self) -> None:
        result = run_scenario(
            _example("forge_78b_32_full_operation_reference.json"),
            record_privileged_dynamics=True,
        ).run_until_terminal()
        rows = result.privileged_dynamics
        decaying_motor_rows = [
            row
            for row in rows
            if row.pump_spm_rate_per_s < 0.0
            and row.flow_rate_m3_per_min >= 0.5
            and row.circulation_path_connected
        ]
        self.assertTrue(decaying_motor_rows)
        self.assertTrue(all(row.motor_rpm > 0.0 for row in decaying_motor_rows))

        for row in rows:
            if not row.circulation_path_connected:
                continue
            component_pressure_kpa = (
                row.hydraulic_surface_loss_kpa
                + row.hydraulic_string_loss_kpa
                + row.hydraulic_bha_loss_kpa
                + row.hydraulic_motor_loss_kpa
                + row.hydraulic_bit_loss_kpa
                + row.hydraulic_annulus_loss_kpa
                + row.hydraulic_additional_loss_kpa
            )
            self.assertAlmostEqual(
                row.standpipe_pressure_kpa,
                component_pressure_kpa,
                places=7,
            )
            flow_m3_per_s = row.flow_rate_m3_per_min / 60.0
            pump_power_w = row.standpipe_pressure_kpa * 1_000.0 * flow_m3_per_s
            nonmotor_power_w = (
                component_pressure_kpa - row.hydraulic_motor_loss_kpa
            ) * 1_000.0 * flow_m3_per_s
            motor_hydraulic_power_w = (
                row.hydraulic_motor_loss_kpa * 1_000.0 * flow_m3_per_s
            )
            self.assertAlmostEqual(
                motor_hydraulic_power_w,
                row.motor_hydraulic_power_w,
                places=6,
            )
            self.assertAlmostEqual(
                row.motor_hydraulic_power_w,
                row.motor_power_w + row.motor_internal_loss_w,
                places=6,
            )
            self.assertAlmostEqual(
                pump_power_w,
                nonmotor_power_w + motor_hydraulic_power_w,
                places=5,
            )
            self.assertAlmostEqual(row.hydraulic_pump_power_w, pump_power_w, places=5)
            self.assertEqual(row.hydraulic_storage_power_w, 0.0)
            self.assertAlmostEqual(
                row.hydraulic_nonmotor_loss_power_w,
                nonmotor_power_w,
                places=5,
            )
            self.assertAlmostEqual(row.hydraulic_energy_residual_w, 0.0, places=5)

    def test_rotary_bit_and_contact_drag_share_the_drive_envelope(self) -> None:
        scenario = _example("forge_16b_directional_reference.json")
        scenario = replace(
            scenario,
            bit=replace(scenario.bit, torque_wob_radius_factor=10.0),
        )
        coordinator = run_prepositioned_fixture(
            scenario,
            record_privileged_dynamics=True,
        )
        states = []
        for _ in range(40):
            states.append(coordinator.step().physical_state)
        loaded = [state for state in states if state.bit_torque_nm > 0.0]
        self.assertTrue(loaded)
        self.assertTrue(
            any(state.torque_drag_rotational_friction_torque_nm > 0.0 for state in loaded)
        )
        for state in states:
            self.assertLessEqual(
                abs(state.surface_torque_nm),
                state.available_drive_torque_nm + 1.0e-8,
            )
            self.assertLessEqual(
                abs(state.rotary_power_w),
                coordinator.rotary_config.maximum_continuous_power_w + 1.0e-6,
            )

    def test_loaded_rotary_acceleration_reserves_inertia_bit_and_drag(self) -> None:
        for power_cap_w in (268_980.0200206778, 50_000.0):
            with self.subTest(power_cap_w=power_cap_w):
                scenario = _example("forge_16b_directional_reference.json")
                scenario = replace(
                    scenario,
                    bit=replace(scenario.bit, torque_wob_radius_factor=10.0),
                    rotary=replace(
                        scenario.rotary,
                        maximum_continuous_power_w=power_cap_w,
                    ),
                )
                coordinator = run_prepositioned_fixture(scenario)
                for _ in range(100):
                    coordinator.step()
                    action = coordinator.rig.current_activity
                    if (
                        action is not None
                        and action.phase == "drill_ahead"
                        and coordinator.physical_state.weight_on_bit_n > 1.0
                    ):
                        break
                else:
                    self.fail("fixture did not establish WOB")
                state = replace(
                    coordinator.physical_state,
                    actual_surface_rpm=0.0,
                    surface_rpm_rate_per_s=0.0,
                    surface_torque_nm=0.0,
                    rotary_inertial_torque_nm=0.0,
                    rotary_staged_load_adjustment_torque_nm=0.0,
                    rotary_applied_reaction_torque_nm=0.0,
                    external_reaction_torque_nm=0.0,
                    available_drive_torque_nm=(
                        coordinator.rotary_config.maximum_continuous_torque_nm
                    ),
                    rotary_power_w=0.0,
                    bit_rpm=0.0,
                    bit_torque_nm=0.0,
                    surface_reflected_bit_torque_nm=0.0,
                    bit_mechanical_power_w=0.0,
                    drivetrain_surface_path_power_w=0.0,
                    drivetrain_motor_path_power_w=0.0,
                    torque_drag_rotational_friction_torque_nm=0.0,
                    torque_drag_rotational_reaction_torque_nm=0.0,
                )
                intent = replace(
                    coordinator.rig.current_intent_for(state),
                    drilling_enabled=True,
                    drilling_target_depth_m=min(
                        state.hole_depth_m + 1.0,
                        scenario.run.end_md_m,
                    ),
                    drilling_mode=DrillingMode.ROTARY,
                    rotary_speed_command_rpm=60.0,
                    hoist_mode="maintain_on_bottom",
                    set_down_enabled=True,
                )
                advanced = advance_plant(
                    state,
                    intent,
                    coordinator.context,
                    dt_ms=1_000,
                    hydraulic_config=coordinator.hydraulic_config,
                    fluid_config=coordinator.fluid_config,
                    axial_config=coordinator.axial_config,
                    rotary_config=coordinator.rotary_config,
                    string_assembly=coordinator.string_assembly,
                    bit_config=coordinator.bit_config,
                    formation_profile=coordinator.formation_profile,
                    surface_rotary_bit_coupling=(
                        coordinator.surface_rotary_bit_coupling
                    ),
                    pdm_config=coordinator.pdm_config,
                    actual_trajectory=coordinator.actual_trajectory,
                    trajectory_calculator=coordinator.trajectory_calculator,
                    torque_drag_model=coordinator.torque_drag_model,
                    steering_model=coordinator.steering_model,
                )
                combined_torque_nm = (
                    max(advanced.rotary_inertial_torque_nm, 0.0)
                    + advanced.external_reaction_torque_nm
                )
                omega_rad_s = advanced.actual_surface_rpm * 2.0 * math.pi / 60.0
                self.assertGreater(
                    advanced.hole_depth_m,
                    state.hole_depth_m,
                )
                self.assertLessEqual(
                    combined_torque_nm,
                    advanced.available_drive_torque_nm + 1.0e-8,
                )
                self.assertAlmostEqual(
                    advanced.surface_torque_nm,
                    combined_torque_nm,
                    places=8,
                )
                self.assertLessEqual(
                    combined_torque_nm * omega_rad_s,
                    power_cap_w + 1.0e-6,
                )
                self.assertAlmostEqual(
                    advanced.rotary_power_w,
                    combined_torque_nm * omega_rad_s,
                    places=6,
                )

    @pytest.mark.release
    def test_current_rotary_reaction_matches_final_bit_and_contact_drag(self) -> None:
        coordinator = run_scenario(
            _example("substantial_trip_100m_drilling_example.json")
        )
        checked = 0
        combined_motion = 0
        while not coordinator.rig.state.terminal:
            state = coordinator.step().physical_state
            if not state.torque_drag_applied:
                continue
            expected_reaction_nm = (
                state.surface_reflected_bit_torque_nm
                + state.torque_drag_rotational_friction_torque_nm
            )
            self.assertAlmostEqual(
                state.external_reaction_torque_nm,
                expected_reaction_nm,
                places=8,
            )
            checked += 1
            if (
                abs(state.string_feed_velocity_m_per_s) > 1.0e-9
                and state.actual_surface_rpm > 1.0e-9
                and state.torque_drag_rotational_friction_torque_nm > 0.0
            ):
                combined_motion += 1
        self.assertGreater(checked, 0)
        self.assertGreater(combined_motion, 0)

    def test_gross_hook_limit_includes_rig_side_suspended_assembly(self) -> None:
        scenario = _example("forge_78b_32_full_operation_reference.json")
        scenario = replace(
            scenario,
            axial=replace(scenario.axial, max_hookload_n=100_000.0),
            rig_profile=replace(
                scenario.rig_profile,
                maximum_hookload_n=100_000.0,
            ),
        )
        with self.assertRaisesRegex(ValueError, "rig-side suspended assembly"):
            run_scenario(scenario)

    def test_darcy_transition_is_continuous_and_monotonic(self) -> None:
        losses = [
            _darcy_loss_kpa(
                density_kg_per_m3=1_050.0,
                apparent_viscosity_pa_s=0.15,
                flow_m3_per_s=flow,
                area_m2=0.01,
                hydraulic_diameter_m=0.1,
                length_m=1_000.0,
                effective_turbulent_friction_factor=0.021,
            )
            for flow in (0.030, 0.031, 0.032, 0.033, 0.034, 0.035)
        ]
        self.assertTrue(all(b >= a for a, b in zip(losses, losses[1:])))

if __name__ == "__main__":
    unittest.main()
