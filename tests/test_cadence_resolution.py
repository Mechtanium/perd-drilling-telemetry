"""Regression coverage for independent physics and observation cadences."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (  # noqa: E402
    HydraulicConfig,
    OperationalScheduleConfig,
    SimulationSettings,
)
from rig_telemetry_sim.dynamics import advance_ou_disturbance  # noqa: E402
from rig_telemetry_sim.models import ControlIntent, PipeJoint, RunPlan  # noqa: E402
from rig_telemetry_sim.physics.hydraulics import (  # noqa: E402
    advance_pressure_toward_target,
    advance_pump_dynamics,
)
from rig_telemetry_sim.rig import (  # noqa: E402
    RigInitialization,
    procedure_profile,
    rig_profile,
)
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context  # noqa: E402


def _intent(*, pump_spm: float = 0.0) -> ControlIntent:
    return ControlIntent(
        circulation_enabled=pump_spm > 0.0,
        pump_speed_command_spm=pump_spm,
        rotary_speed_command_rpm=0.0,
        hoist_mode="hold",
        hoist_target_depth_m=None,
        set_down_enabled=False,
        connection_state="connection",
        pump_acceleration_spm_per_s2=12.0,
        pump_braking_spm_per_s2=15.0,
        pump_speed_rate_limit_spm_per_s=180.0,
    )


def _coordinator(
    settings: SimulationSettings,
    *,
    record_privileged_dynamics: bool = False,
) -> SimulationCoordinator:
    plan = RunPlan(
        well_id="CADENCE-TEST",
        run_id="CADENCE-TEST-001",
        job_number="TEST",
        section="vertical",
        start_time=datetime(2026, 1, 1),
        start_md_m=10.0,
        end_md_m=11.0,
        rop_m_hr=60.0,
        pipe_length_m=10.0,
    )
    context = build_generated_run_context(plan, settings)
    schedule = OperationalScheduleConfig(pickup_bha_duration_s=0)
    return SimulationCoordinator(
        context,
        settings,
        schedule,
        hydraulic_config=HydraulicConfig(pump_ramp_rate_spm_per_s=180.0),
        rig_profile_config=rig_profile("precision_st1200_v1", nominal_joint_length_m=10.0),
        procedure_profile_config=procedure_profile("cadence-test", schedule),
        rig_initialization=RigInitialization(
            mode="prepositioned_interval",
            prehistory_omitted=True,
            initial_bit_depth_m=9.0,
            initial_connected_length_m=40.0,
            initial_deployed_length_m=9.0,
            initial_block_position_m=20.0,
        ),
        record_privileged_dynamics=record_privileged_dynamics,
    )


class CadenceResolutionTests(unittest.TestCase):
    def test_product_defaults_are_one_second_physics_and_five_second_edr(self) -> None:
        settings = SimulationSettings()
        self.assertEqual(settings.physics_dt_s, 1.0)
        self.assertEqual(settings.telemetry_dt_s, 5.0)

    def test_changing_export_cadence_does_not_change_physics(self) -> None:
        common = dict(physics_dt_ms=1_000, max_physics_steps=100, seed=814)
        five_second = _coordinator(
            SimulationSettings(telemetry_dt_ms=5_000, **common)
        )
        ten_second = _coordinator(
            SimulationSettings(telemetry_dt_ms=10_000, **common)
        )
        for _ in range(20):
            self.assertEqual(
                five_second.step().physical_state,
                ten_second.step().physical_state,
            )
        self.assertEqual(five_second.clock.physics_step_index, 20)
        self.assertEqual(ten_second.clock.physics_step_index, 20)
        self.assertEqual(len(five_second.ideal_observations), 4)
        self.assertEqual(len(ten_second.ideal_observations), 2)

    def test_privileged_trace_resolves_pump_intermediate_states_each_second(self) -> None:
        coordinator = _coordinator(
            SimulationSettings(physics_dt_ms=1_000, telemetry_dt_ms=5_000, seed=915),
            record_privileged_dynamics=True,
        )
        for _ in range(12):
            coordinator.step()
        result = coordinator.result()
        self.assertEqual(len(result.privileged_dynamics), 12)
        self.assertEqual(len(result.ideal_observations), 2)
        speeds = [sample.actual_pump_spm for sample in result.privileged_dynamics]
        target = coordinator.procedure_profile.pump_speed_command_spm
        self.assertGreater(speeds[0], 0.0)
        self.assertLess(speeds[0], target)
        self.assertGreater(speeds[1], speeds[0])
        dynamics = coordinator.rig.profile.machinery_dynamics
        assert dynamics is not None
        self.assertLessEqual(
            max(speeds),
            target + dynamics.pump_operating_target_max_deviation_spm + 1.0e-9,
        )

    def test_dynamic_and_exponential_laws_keep_physical_units_across_dt(self) -> None:
        # The exponential response helper used by explicitly reduced-order
        # transient states is exact for a constant target, so all supported
        # partitions of ten seconds produce the same result.
        pressure_by_dt: dict[int, float] = {}
        pump_by_dt: dict[int, float] = {}
        for dt_ms in (1_000, 2_000, 5_000):
            pressure = 0.0
            spm = 0.0
            rate = 0.0
            for _ in range(10_000 // dt_ms):
                pressure = advance_pressure_toward_target(
                    pressure, 1_000.0, response_tau_s=3.0, dt_ms=dt_ms
                )
                update = advance_pump_dynamics(
                    spm,
                    rate,
                    _intent(pump_spm=120.0),
                    HydraulicConfig(max_pump_spm=180.0),
                    dt_ms=dt_ms,
                )
                spm, rate = update.actual_spm, update.spm_rate_per_s
            pressure_by_dt[dt_ms] = pressure
            pump_by_dt[dt_ms] = spm
        for value in pressure_by_dt.values():
            self.assertAlmostEqual(value, 964.3260066527477, places=12)
        for value in pump_by_dt.values():
            self.assertAlmostEqual(value, 120.0, places=9)

    def test_ou_stationary_scale_is_dt_consistent_at_one_two_and_five_seconds(self) -> None:
        stationary_second_moment: dict[int, float] = {}
        for dt_s in (1, 2, 5):
            value = 0.0
            samples = []
            for step in range(3_000):
                value = advance_ou_disturbance(
                    previous=value,
                    sigma=0.5,
                    correlation_time_s=8.0,
                    dt_s=float(dt_s),
                    seed=123,
                    subsystem="pump-dt-test",
                    maneuver_id=f"dt-{dt_s}",
                    step_index=step,
                )
                if step >= 500:
                    samples.append(value * value)
            stationary_second_moment[dt_s] = sum(samples) / len(samples)
        for value in stationary_second_moment.values():
            self.assertGreater(value, 0.15)
            self.assertLess(value, 0.35)
        self.assertLess(
            max(stationary_second_moment.values()) - min(stationary_second_moment.values()),
            0.10,
        )


if __name__ == "__main__":
    unittest.main()
