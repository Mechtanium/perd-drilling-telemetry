from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (
    HydraulicConfig,
    OperationalScheduleConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import PipeJoint, RunPlan
from rig_telemetry_sim.simulation import SimulationCoordinator, build_generated_run_context


def _plan(start_md_m: float = 7.0) -> RunPlan:
    return RunPlan(
        well_id="SIM-01H",
        run_id="RUN-302",
        job_number="J-00302",
        section="build",
        start_time=datetime(2026, 5, 1, 6, 0, 0),
        start_md_m=start_md_m,
        end_md_m=start_md_m + 10.0,
        rop_m_hr=20.0,
        pipe_length_m=10.0,
    )


def _joint(plan: RunPlan) -> PipeJoint:
    return PipeJoint(
        well_id=plan.well_id,
        run_id=plan.run_id,
        job_number=plan.job_number,
        section=plan.section,
        joint_number=1,
        joint_length_m=10.0,
        top_md_m=plan.start_md_m,
        bottom_md_m=plan.end_md_m,
        planned_survey=True,
    )


def _coordinator(
    *,
    start_md_m: float = 7.0,
    max_physics_steps: int = 20,
    physics_dt_ms: int = 1_000,
    telemetry_dt_ms: int = 5_000,
) -> SimulationCoordinator:
    settings = SimulationSettings(
        physics_dt_ms=physics_dt_ms,
        telemetry_dt_ms=telemetry_dt_ms,
        max_physics_steps=max_physics_steps,
        seed=303,
    )
    plan = _plan(start_md_m)
    context = build_generated_run_context(plan, settings)
    return SimulationCoordinator(
        context,
        settings,
        OperationalScheduleConfig(pickup_bha_duration_s=0),
        hydraulic_config=HydraulicConfig(
            pump_ramp_rate_spm_per_s=120.0,
            hydraulic_stability_duration_ms=0,
        ),
        developer_prepositioned_fixture=True,
    )


class SimulationFoundationTests(unittest.TestCase):
    def test_direct_step_enforces_the_public_physics_step_bound(self) -> None:
        simulation = _coordinator(max_physics_steps=1)
        simulation.step()
        with self.assertRaisesRegex(RuntimeError, "within 1 physics steps"):
            simulation.step()

    def test_direct_coordinator_defaults_to_surface_start_not_downhole_fixture(self) -> None:
        settings = SimulationSettings(
            physics_dt_ms=1_000,
            telemetry_dt_ms=5_000,
            max_physics_steps=100,
        )
        plan = _plan(start_md_m=75.0)
        simulation = SimulationCoordinator(
            build_generated_run_context(plan, settings),
            settings,
            OperationalScheduleConfig(pickup_bha_duration_s=1),
        )

        initial = simulation.physical_state
        self.assertEqual(simulation.rig.initialization.mode, "full_operation")
        self.assertFalse(simulation.rig.initialization.prehistory_omitted)
        self.assertEqual(initial.bit_depth_m, 0.0)
        self.assertEqual(simulation.rig.state.deployed_length_m, 0.0)
        self.assertFalse(simulation.rig.inventory.bha_connected)
        self.assertEqual(simulation.rig.current_activity.name, "pickup_bha")

        step = simulation.step()
        self.assertIsNotNone(step.procedure_event)
        assert step.procedure_event is not None
        self.assertEqual(step.procedure_event.activity, "pickup_bha")

    def test_initial_rig_action_resolves_on_a_physics_boundary(self) -> None:
        simulation = _coordinator()
        self.assertEqual(len(simulation.rig.events), 0)
        self.assertEqual(simulation.rig.current_activity.phase, "pumps_up")
        step = simulation.step()
        self.assertIsNotNone(step.procedure_event)
        assert step.procedure_event is not None
        self.assertEqual((step.procedure_event.activity, step.procedure_event.activity_phase), ("drilling", "pumps_up"))
        self.assertEqual(step.procedure_event.start_time, _plan().start_time)
        self.assertEqual(step.procedure_event.end_time, _plan().start_time + timedelta(seconds=1))

    def test_transition_occurs_on_non_telemetry_physics_boundary(self) -> None:
        simulation = _coordinator(start_md_m=7.0, telemetry_dt_ms=6_000)
        # The generic drilling path now holds a physically settled comparable
        # off-bottom circulation state before tagging bottom.  This preserves
        # the DIFP zero across tag/WOB rather than capturing it from a pump
        # ramp or an activity label transition.
        steps = [simulation.step() for _ in range(10)]
        transition = steps[-1]

        self.assertEqual(transition.clock.timestamp, _plan().start_time + timedelta(seconds=10))
        self.assertEqual(transition.physical_state.bit_depth_m, 7.0)
        self.assertEqual(transition.physical_state.hole_depth_m, 7.0)
        self.assertIsNotNone(transition.procedure_event)
        assert transition.procedure_event is not None
        self.assertEqual(
            (transition.procedure_event.activity, transition.procedure_event.activity_phase),
            ("drilling", "tag_bottom"),
        )
        self.assertIsNone(transition.ideal_observation)
        self.assertFalse(transition.clock.telemetry_due)
        self.assertEqual(simulation.rig.current_activity.name, "establish_wob")
        self.assertEqual(
            [observation.timestamp for observation in simulation.ideal_observations],
            [_plan().start_time + timedelta(seconds=6)],
        )

    def test_subsecond_physics_steps_use_the_scheduler_millisecond_boundary(self) -> None:
        simulation = _coordinator(
            start_md_m=2.0,
            physics_dt_ms=500,
            telemetry_dt_ms=2_000,
        )
        first = simulation.step()
        second = simulation.step()

        self.assertIsNone(first.procedure_event)
        self.assertEqual(first.physical_state.bit_depth_m, 1.0)
        self.assertIsNotNone(second.procedure_event)
        assert second.procedure_event is not None
        self.assertEqual(second.procedure_event.duration_s, 1.0)
        self.assertEqual(second.clock.timestamp, _plan().start_time + timedelta(seconds=1))
        self.assertFalse(second.clock.telemetry_due)

    def test_end_of_step_state_and_event_ordering_are_explicit(self) -> None:
        simulation = _coordinator(start_md_m=1.0)
        step = simulation.step()

        self.assertEqual(step.applied_control_intent.hoist_mode, "hold")
        self.assertIsNone(step.applied_control_intent.hoist_target_depth_m)
        self.assertEqual(step.physical_state.timestamp, _plan().start_time + timedelta(seconds=1))
        self.assertEqual(step.clock.timestamp, step.physical_state.timestamp)
        self.assertEqual(step.physical_state.bit_depth_m, 0.0)
        self.assertIsNotNone(step.procedure_event)
        assert step.procedure_event is not None
        self.assertEqual(step.procedure_event.end_time, step.physical_state.timestamp)
        self.assertEqual(step.procedure_event.activity_phase, "pumps_up")
        self.assertEqual(simulation.rig.current_activity.phase, "rotary_up")
        self.assertIsNone(step.ideal_observation)

    def test_replay_and_truth_are_independent_of_ideal_observations(self) -> None:
        first = _coordinator()
        replay = _coordinator()
        first_steps = [first.step() for _ in range(7)]
        replay_steps = [replay.step() for _ in range(7)]

        self.assertEqual(first_steps, replay_steps)
        self.assertEqual(first.result(), replay.result())
        self.assertEqual(len(first.result().ground_truth_events), 3)
        self.assertEqual(len(first.result().ideal_observations), 1)
        ideal_fields = set(first.result().ideal_observations[0].__dataclass_fields__)
        self.assertNotIn("activity", ideal_fields)
        self.assertNotIn("event_id", ideal_fields)

    def test_nonterminal_operation_fails_at_the_explicit_safety_bound(self) -> None:
        simulation = _coordinator(start_md_m=1.0, max_physics_steps=2)
        with self.assertRaisesRegex(RuntimeError, "did not reach terminal"):
            simulation.run_until_terminal()
        self.assertEqual(simulation.clock.physics_step_index, 2)
        self.assertEqual(simulation.rig.current_activity.activity, "drilling")


if __name__ == "__main__":
    unittest.main()
