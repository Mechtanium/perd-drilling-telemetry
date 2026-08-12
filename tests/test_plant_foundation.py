from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    AxialMechanicsConfig,
    DrillingMode,
    SimulationSettings,
)
from rig_telemetry_sim.models import (
    ControlIntent,
    RunPlan,
)
from rig_telemetry_sim.physics.drilling import BitRotationInput
from rig_telemetry_sim.physics.pdm import torque_per_differential_pressure_nm_per_kpa
from rig_telemetry_sim.physics.torque_drag import TorqueDragResult
from rig_telemetry_sim.plant import (
    advance_plant,
    initial_physical_state,
)
from rig_telemetry_sim.reference_configs import sourced_baker_hughes_d075_5095c_pdm
from rig_telemetry_sim.simulation import build_generated_run_context
from rig_telemetry_sim.telemetry import project_ideal_surface_values
from rig_telemetry_sim.trajectory import DirectionalStation, MinimumCurvatureTrajectory


def _plan() -> RunPlan:
    return RunPlan(
        well_id="PLANT-01H",
        run_id="RUN-301",
        job_number="J-00301",
        section="build",
        start_time=datetime(2026, 5, 1, 6, 0, 0),
        start_md_m=2.0,
        end_md_m=12.0,
        rop_m_hr=20.0,
        pipe_length_m=10.0,
    )


class PlantFoundationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = SimulationSettings(
            physics_dt_ms=1_000,
            telemetry_dt_ms=5_000,
        )
        self.context = build_generated_run_context(_plan(), self.settings)
        self.axial_config = AxialMechanicsConfig(max_hoist_speed_m_per_s=1.0)

    def test_plant_owns_bounded_position_and_pump_actuator_state(self) -> None:
        initial = initial_physical_state(self.context)
        intent = ControlIntent(
            circulation_enabled=True,
            pump_speed_command_spm=120.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="move_to_depth",
            hoist_target_depth_m=1.0,
            set_down_enabled=False,
            connection_state="none",
        )

        first = advance_plant(
            initial,
            intent,
            self.context,
            dt_ms=1_000,
            axial_config=self.axial_config,
        )
        replay = advance_plant(
            initial,
            intent,
            self.context,
            dt_ms=1_000,
            axial_config=self.axial_config,
        )
        self.assertEqual(first, replay)
        self.assertEqual(initial.bit_depth_m, 0.0)
        self.assertEqual(first.bit_depth_m, 1.0)
        self.assertEqual(first.hole_depth_m, _plan().start_md_m)
        self.assertEqual(first.actual_pump_spm, 30.0)
        self.assertGreater(first.flow_rate_m3_per_min, 0.0)

        second = advance_plant(
            first,
            replace(intent, hoist_target_depth_m=1.0),
            self.context,
            dt_ms=1_000,
            axial_config=self.axial_config,
        )
        self.assertEqual(second.bit_depth_m, _plan().start_md_m - 1.0)
        self.assertEqual(second.hole_depth_m, _plan().start_md_m)

    def test_drilling_intent_does_not_create_placeholder_depth_growth(self) -> None:
        state = initial_physical_state(self.context)
        drilling_intent = ControlIntent(
            circulation_enabled=True,
            pump_speed_command_spm=120.0,
            rotary_speed_command_rpm=70.0,
            hoist_mode="maintain_on_bottom",
            hoist_target_depth_m=12.0,
            set_down_enabled=True,
            connection_state="none",
        )
        next_state = advance_plant(
            state,
            drilling_intent,
            self.context,
            dt_ms=1_000,
            axial_config=self.axial_config,
        )
        self.assertGreater(next_state.bit_depth_m, state.bit_depth_m)
        self.assertLessEqual(next_state.bit_depth_m, state.hole_depth_m)
        self.assertEqual(next_state.hole_depth_m, state.hole_depth_m)
        self.assertGreater(next_state.actual_pump_spm, 0.0)
        self.assertGreater(next_state.flow_rate_m3_per_min, 0.0)

    def test_ideal_projection_is_pure_and_sparse(self) -> None:
        state = initial_physical_state(self.context)
        projected = project_ideal_surface_values(state)
        self.assertEqual(projected.timestamp, state.timestamp)
        self.assertEqual(projected.bit_depth_m, state.bit_depth_m)
        self.assertEqual(projected.hole_depth_m, state.hole_depth_m)
        self.assertEqual(state, initial_physical_state(self.context))
        self.assertEqual(
            set(projected.__dataclass_fields__),
            {
                "timestamp",
                "terminal",
                "completion_status",
                "bit_depth_m",
                "hole_depth_m",
                "string_feed_position_m",
                "string_feed_velocity_m_per_s",
                "on_bottom",
                "hookload_n",
                "string_hookload_n",
                "weight_on_bit_n",
                "actual_pump_spm",
                "flow_rate_m3_per_min",
                "standpipe_pressure_kpa",
                "differential_pressure_kpa",
                "differential_pressure_baseline_valid",
                "actual_surface_rpm",
                "surface_torque_nm",
                "rotary_power_w",
                "rotary_limit_active",
                "bit_rpm",
                "bit_torque_nm",
                "rop_m_per_hr",
                "mechanical_specific_energy_pa",
                "drilling_torque_limited",
                "drilling_model_validity_warning",
                "drilling_limit_active",
                # Reference diagnostics remain generated physical truth; they
                # add no observed input or mutating path to the projection.
                "motor_rpm",
                "motor_torque_nm",
                "motor_differential_pressure_kpa",
                "motor_power_w",
                "motor_hydraulic_power_w",
                "motor_internal_loss_w",
                "bit_mechanical_power_w",
                "drivetrain_surface_path_power_w",
                "drivetrain_motor_path_power_w",
            },
        )
        self.assertIsNone(projected.differential_pressure_kpa)
        self.assertFalse(projected.differential_pressure_baseline_valid)

    def test_torque_drag_is_solved_once_from_the_post_candidate_nominal_wob(self) -> None:
        """One coherent T&D result supplies the committed drilling interval."""

        intent = ControlIntent(
            circulation_enabled=False,
            pump_speed_command_spm=0.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="maintain_on_bottom",
            hoist_target_depth_m=12.0,
            set_down_enabled=True,
            set_down_distance_command_m=0.000001,
            connection_state="none",
            drilling_mode=DrillingMode.ROTARY,
        )
        state = initial_physical_state(self.context)
        # Establish on-bottom compression without any torque-and-drag model.
        for _ in range(20):
            state = advance_plant(
                state, intent, self.context, dt_ms=1_000,
                axial_config=self.axial_config,
                bit_rotation_override=BitRotationInput(0.0, 0.0),
            )
        self.assertTrue(state.on_bottom)
        self.assertGreater(state.weight_on_bit_n, 0.0)

        class HalvingTorqueDrag:
            model_id = "TEST-ASSUMED-halving-torque-drag"

            def __init__(self) -> None:
                self.nominal_wobs: list[float] = []

            def calculate(self, inputs):
                self.nominal_wobs.append(inputs.nominal_bit_wob_n)
                return TorqueDragResult(
                    surface_hookload_n=1.0,
                    actual_bit_wob_n=0.5 * inputs.nominal_bit_wob_n,
                    surface_reflected_torque_nm=0.0,
                    total_normal_force_n=0.0,
                    axial_friction_force_n=0.0,
                    rotational_friction_torque_nm=0.0,
                    segment_count=1,
                )

        trajectory = MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=12.0, inclination_deg=0.0, azimuth_deg=0.0),
            )
        )
        model = HalvingTorqueDrag()
        next_state = advance_plant(
            state, intent, self.context, dt_ms=1_000,
            axial_config=self.axial_config,
            actual_trajectory=trajectory,
            torque_drag_model=model,
            bit_rotation_override=BitRotationInput(0.0, 0.0),
        )
        self.assertEqual(len(model.nominal_wobs), 1)
        self.assertAlmostEqual(next_state.weight_on_bit_n, 0.5 * model.nominal_wobs[0], places=10)

    def test_torque_dependent_torque_drag_cannot_commit_rop_with_zero_final_wob(self) -> None:
        """The post-candidate T&D WOB is the WOB used by bit-rock."""

        intent = ControlIntent(
            circulation_enabled=True,
            pump_speed_command_spm=120.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="maintain_on_bottom",
            hoist_target_depth_m=12.0,
            set_down_enabled=True,
            connection_state="none",
            drilling_mode=DrillingMode.ROTARY,
        )
        state = initial_physical_state(self.context)
        for _ in range(20):
            state = advance_plant(
                state, intent, self.context, dt_ms=1_000,
                axial_config=self.axial_config,
                bit_rotation_override=BitRotationInput(0.0, 0.0),
            )

        class TorqueDependentTorqueDrag:
            model_id = "TEST-ASSUMED-torque-dependent-torque-drag"

            def calculate(self, inputs):
                wob = 0.0 if inputs.bit_torque_nm > 0.0 else inputs.nominal_bit_wob_n
                return TorqueDragResult(
                    surface_hookload_n=1.0, actual_bit_wob_n=wob,
                    surface_reflected_torque_nm=0.0, total_normal_force_n=0.0,
                    axial_friction_force_n=0.0, rotational_friction_torque_nm=0.0,
                    segment_count=1,
                )

        trajectory = MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation.from_degrees(md_m=0.0, inclination_deg=0.0, azimuth_deg=0.0),
                DirectionalStation.from_degrees(md_m=12.0, inclination_deg=0.0, azimuth_deg=0.0),
            )
        )
        next_state = advance_plant(
            state, intent, self.context, dt_ms=1_000,
            axial_config=self.axial_config,
            actual_trajectory=trajectory,
            torque_drag_model=TorqueDependentTorqueDrag(),
            bit_rotation_override=BitRotationInput(120.0, 10_000.0),
        )
        self.assertEqual(next_state.weight_on_bit_n, 0.0)
        self.assertEqual(next_state.rop_m_per_hr, 0.0)

    def test_final_torque_drag_wob_recloses_motor_pressure_and_power(self) -> None:
        """T&D-limited motor drilling commits one motor/bit/hydraulic point."""

        class HalvingTorqueDrag:
            model_id = "TEST-ASSUMED-halving-torque-drag"

            def calculate(self, inputs):
                return TorqueDragResult(
                    surface_hookload_n=1.0,
                    actual_bit_wob_n=0.5 * inputs.nominal_bit_wob_n,
                    surface_reflected_torque_nm=0.0,
                    total_normal_force_n=1.0,
                    axial_friction_force_n=1.0,
                    rotational_friction_torque_nm=1.0,
                    segment_count=1,
                )

        trajectory = MinimumCurvatureTrajectory().calculate(
            (
                DirectionalStation.from_degrees(
                    md_m=0.0, inclination_deg=20.0, azimuth_deg=0.0
                ),
                DirectionalStation.from_degrees(
                    md_m=100.0, inclination_deg=20.0, azimuth_deg=0.0
                ),
            )
        )
        pdm = sourced_baker_hughes_d075_5095c_pdm()
        for mode in (DrillingMode.SLIDE, DrillingMode.MOTOR_ROTATE):
            with self.subTest(mode=mode):
                intent = ControlIntent(
                    circulation_enabled=True,
                    pump_speed_command_spm=120.0,
                    rotary_speed_command_rpm=(
                        0.0 if mode == DrillingMode.SLIDE else 60.0
                    ),
                    hoist_mode="maintain_on_bottom",
                    hoist_target_depth_m=12.0,
                    set_down_enabled=True,
                    set_down_distance_command_m=0.000001,
                    connection_state="none",
                    drilling_mode=mode,
                )
                state = initial_physical_state(self.context)
                for _ in range(20):
                    state = advance_plant(
                        state,
                        intent,
                        self.context,
                        dt_ms=1_000,
                        axial_config=self.axial_config,
                        pdm_config=pdm,
                    )
                state = advance_plant(
                    state,
                    intent,
                    self.context,
                    dt_ms=1_000,
                    axial_config=self.axial_config,
                    pdm_config=pdm,
                    actual_trajectory=trajectory,
                    torque_drag_model=HalvingTorqueDrag(),
                )
                self.assertTrue(state.torque_drag_applied)
                self.assertFalse(state.motor_stalled)
                self.assertAlmostEqual(
                    state.motor_torque_nm * pdm.motor_to_bit_torque_efficiency,
                    state.bit_torque_nm,
                    places=10,
                )
                self.assertAlmostEqual(
                    state.motor_differential_pressure_kpa,
                    state.motor_torque_nm
                    / torque_per_differential_pressure_nm_per_kpa(pdm),
                    places=10,
                )
                self.assertAlmostEqual(
                    state.delta_p_motor_kpa,
                    state.motor_differential_pressure_kpa,
                    places=10,
                )
                self.assertAlmostEqual(
                    state.drivetrain_motor_path_power_w,
                    state.motor_power_w
                    * pdm.motor_to_bit_torque_efficiency
                    * pdm.motor_to_bit_speed_ratio,
                    places=8,
                )


if __name__ == "__main__":
    unittest.main()
