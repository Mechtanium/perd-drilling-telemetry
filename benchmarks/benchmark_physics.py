#!/usr/bin/env python3
"""Reproducible single-run performance characterization for the physics plant.

The harness intentionally benchmarks a steady, on-bottom MOTOR_ROTATE state:
the pump, vertical axial model, surface drive, PDM, bit-rock model, formation
lookup, and optional ideal projection all execute on every configured physics
step.  The drilling target equals the current hole depth so a long benchmark
does not depend on a fictitious drill-pipe inventory or accumulate an
unbounded event/sample history.  It is a kernel benchmark, not an operational
forecast or a replacement for scheduler/end-to-end tests.

No third-party profiling package is required.  Results are JSON records so a
before/after comparison can be retained outside normal test execution.
"""

from __future__ import annotations

import argparse
import cProfile
from datetime import datetime
import gc
import json
from pathlib import Path
import resource
import sys
import time
import tracemalloc
from typing import Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from rig_telemetry_sim.config import (  # noqa: E402
    DrillingMode,
    HydraulicConfig,
    OperationalScheduleConfig,
    SimulationSettings,
)
from rig_telemetry_sim.models import (  # noqa: E402
    ControlIntent,
    FormationInterval,
    FormationProfile,
    DrillStringAssembly,
    PipeJoint,
    RunPlan,
    StringComponent,
)
from rig_telemetry_sim.plant import advance_plant, initial_physical_state  # noqa: E402
from rig_telemetry_sim.reference_configs import (  # noqa: E402
    sourced_baker_hughes_d075_5095c_pdm,
    sourced_vertical_reference_assembly,
)
from rig_telemetry_sim.simulation import (  # noqa: E402
    SimulationCoordinator,
    build_generated_run_context,
)
from rig_telemetry_sim.telemetry import project_ideal_surface_values  # noqa: E402


CASES = {
    "short": (3_600.0, 1_000, 60_000),
    "daily": (86_400.0, 1_000, 60_000),
    "weekly": (604_800.0, 1_000, 60_000),
    "long": (2_592_000.0, 1_000, 60_000),
    "high_resolution": (3_600.0, 500, 10_000),
    "telemetry_heavy": (3_600.0, 1_000, 1_000),
    "physics_heavy": (3_600.0, 1_000, 60_000),
}


def run_operational_sequence(*, profile: bool, trace_allocations: bool) -> dict[str, object]:
    """Measure a short scheduler-to-terminal coupled operational sequence.

    This deliberately complements, rather than replaces, the steady kernel
    workload. It retains the normal scheduler/event and ideal-sample histories
    and therefore exercises initial baseline capture, two drilling joints,
    connection/survey/pump transitions, re-entry to bottom, trip-out, and
    terminal handling. It is intentionally short and is not an estimate of
    complete-well memory usage.
    """

    plan = RunPlan(
        well_id="BENCHMARK-OPS",
        run_id="BENCHMARK-OPS-01",
        job_number="BENCHMARK-OPS",
        section="build",
        start_time=datetime(2026, 8, 7, 0, 0, 0),
        start_md_m=20.0,
        end_md_m=20.2,
        rop_m_hr=20.0,
        pipe_length_m=0.1,
    )
    joints = tuple(
        PipeJoint(
            well_id=plan.well_id,
            run_id=plan.run_id,
            job_number=plan.job_number,
            section=plan.section,
            joint_number=index + 1,
            joint_length_m=0.1,
            top_md_m=20.0 + index * 0.1,
            bottom_md_m=20.0 + (index + 1) * 0.1,
            planned_survey=True,
        )
        for index in range(2)
    )
    settings = SimulationSettings(
        physics_dt_ms=1_000,
        telemetry_dt_ms=1_000,
        max_physics_steps=10_000,
    )
    context = build_generated_run_context(plan, settings)
    coordinator = SimulationCoordinator(
        context,
        settings,
        OperationalScheduleConfig(
            pickup_bha_duration_s=0,
            laydown_bha_duration_s=0,
            settle_duration_s=0,
            tool_window_duration_s=0,
            default_survey_procedure_duration_s=0,
            drilling_set_down_distance_command_m=0.01,
            drilling_mode=DrillingMode.MOTOR_ROTATE,
        ),
        hydraulic_config=HydraulicConfig(
            pump_ramp_rate_spm_per_s=180.0,
            hydraulic_stability_duration_ms=0,
        ),
        pdm_config=sourced_baker_hughes_d075_5095c_pdm(),
        # This is a short isolated throughput benchmark, not a generated
        # production operation. Name the downhole setup explicitly so the
        # coordinator's normal API default remains surface-to-surface.
        developer_prepositioned_fixture=True,
    )
    gc.collect()
    rss_before_mb = _current_rss_mb()
    allocation_before_bytes = allocation_after_bytes = allocation_peak_bytes = None
    if trace_allocations:
        tracemalloc.start()
        allocation_before_bytes, _ = tracemalloc.get_traced_memory()
    profiler = cProfile.Profile() if profile else None
    if profiler is not None:
        profiler.enable()
    started = time.perf_counter()
    result = coordinator.run_until_terminal()
    elapsed_s = time.perf_counter() - started
    if profiler is not None:
        profiler.disable()
    if trace_allocations:
        allocation_after_bytes, allocation_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    rss_after_mb = _current_rss_mb()
    output: dict[str, object] = {
        "case": "operational_sequence",
        "physics_dt_ms": settings.physics_dt_ms,
        "telemetry_dt_ms": settings.telemetry_dt_ms,
        "physics_steps": result.clock.physics_step_index,
        "simulated_seconds": result.clock.elapsed_ms / 1_000.0,
        "procedure_events": len(result.ground_truth_events),
        "survey_events": len(result.survey_events),
        "telemetry_samples": len(result.ideal_observations),
        "wall_seconds": round(elapsed_s, 9),
        "physics_steps_per_second": round(
            result.clock.physics_step_index / elapsed_s, 3
        ),
        "current_rss_before_mb": None if rss_before_mb is None else round(rss_before_mb, 3),
        "current_rss_after_mb": None if rss_after_mb is None else round(rss_after_mb, 3),
        "process_max_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1_024.0, 3
        ),
        "final_hole_depth_m": result.physical_state.hole_depth_m,
        "terminal": result.rig_state is not None and result.rig_state.terminal,
    }
    if trace_allocations:
        assert allocation_before_bytes is not None
        assert allocation_after_bytes is not None
        assert allocation_peak_bytes is not None
        output["tracemalloc_peak_mb"] = round(allocation_peak_bytes / 1_000_000.0, 3)
        output["tracemalloc_growth_mb"] = round(
            (allocation_after_bytes - allocation_before_bytes) / 1_000_000.0, 3
        )
    if profiler is not None:
        output["profile_self_seconds"] = _profile_breakdown(profiler)
    return output


def _formation_profile(interval_count: int) -> FormationProfile:
    if interval_count <= 0:
        raise ValueError("interval_count must be positive")
    interval_length_m = 100_000.0 / interval_count
    intervals = tuple(
        FormationInterval(
            name=f"benchmark-{index:04d}",
            top_md_m=index * interval_length_m,
            bottom_md_m=(index + 1) * interval_length_m,
            # Deliberately constant to isolate lookup cost from a physics
            # response change; this is a synthetic benchmark fixture.
            unconfined_compressive_strength_pa=50.0e6,
            source_id="BENCHMARK-ASSUMED",
        )
        for index in range(interval_count)
    )
    return FormationProfile("benchmark-constant-ucs", intervals)


def _string_assembly(
    component_count: int,
    represented_length_m: float,
) -> DrillStringAssembly:
    if component_count == 0:
        return sourced_vertical_reference_assembly()
    if component_count <= 0:
        raise ValueError("component_count must be non-negative")
    return DrillStringAssembly(
        name=f"benchmark-{component_count}-component-string",
        components_from_bit=tuple(
            StringComponent(
                name=f"benchmark-component-{index:04d}",
                component_type="drill_collar" if index == 0 else "drill_pipe",
                length_m=represented_length_m / component_count,
                air_linear_weight_n_per_m=1_000.0,
                outer_diameter_m=0.17145,
                inner_diameter_m=0.0508,
                is_bha_weight=index == 0,
                source_id="BENCHMARK-ASSUMED",
            )
            for index in range(component_count)
        ),
    )


def _benchmark_operating_point(interval_count: int, string_component_count: int):
    start_depth_m = float(max(100, string_component_count))
    assembly = _string_assembly(string_component_count, start_depth_m)
    plan = RunPlan(
        well_id="BENCHMARK",
        run_id="BENCHMARK-01",
        job_number="BENCHMARK",
        section="build",
        start_time=datetime(2026, 8, 7, 0, 0, 0),
        start_md_m=start_depth_m,
        end_md_m=start_depth_m + 1.0,
        rop_m_hr=20.0,
        pipe_length_m=1.0,
    )
    joint = PipeJoint(
        well_id=plan.well_id,
        run_id=plan.run_id,
        job_number=plan.job_number,
        section=plan.section,
        joint_number=1,
        joint_length_m=1.0,
        top_md_m=start_depth_m,
        bottom_md_m=start_depth_m + 1.0,
        planned_survey=False,
    )
    settings = SimulationSettings(physics_dt_ms=1_000, telemetry_dt_ms=1_000)
    context = build_generated_run_context(plan, settings)
    hydraulic = HydraulicConfig(
        pump_ramp_rate_spm_per_s=1_000.0,
        hydraulic_stability_duration_ms=0,
    )
    pdm = sourced_baker_hughes_d075_5095c_pdm()
    formations = _formation_profile(interval_count)
    state = initial_physical_state(context)
    run_in = ControlIntent(
        circulation_enabled=True,
        pump_speed_command_spm=120.0,
        rotary_speed_command_rpm=70.0,
        hoist_mode="move_to_depth",
        hoist_target_depth_m=start_depth_m,
        set_down_enabled=False,
        connection_state="none",
        drilling_mode=DrillingMode.MOTOR_ROTATE,
    )
    # Warm up to the physical bottom using real actuator/axial updates.  This
    # does not contribute to measured duration.
    for _ in range(int(start_depth_m)):
        state = advance_plant(
            state,
            run_in,
            context,
            dt_ms=1_000,
            hydraulic_config=hydraulic,
            string_assembly=assembly,
            formation_profile=formations,
            pdm_config=pdm,
        )
    drill_intent = ControlIntent(
        circulation_enabled=True,
        pump_speed_command_spm=120.0,
        rotary_speed_command_rpm=70.0,
        hoist_mode="maintain_on_bottom",
        hoist_target_depth_m=start_depth_m,
        set_down_enabled=True,
        connection_state="none",
        # The normal/reference workload drills with a meaningful WOB.  A
        # synthetic many-component string instead uses a tiny set-down so the
        # scan probe does not become a fictitious first-BHA WOB-capacity test.
        set_down_distance_command_m=(
            0.01 if string_component_count == 0 else 1.0e-6
        ),
        drilling_mode=DrillingMode.MOTOR_ROTATE,
    )
    # Establish controlled WOB and the post-start surface/PDM state before
    # timing, while holding the target at the current hole depth.
    for _ in range(5):
        state = advance_plant(
            state,
            drill_intent,
            context,
            dt_ms=1_000,
            hydraulic_config=hydraulic,
            string_assembly=assembly,
            formation_profile=formations,
            pdm_config=pdm,
        )
    return (
        state,
        drill_intent,
        context,
        hydraulic,
        formations,
        pdm,
        assembly,
    )


def _profile_breakdown(profile: cProfile.Profile) -> dict[str, float]:
    stats = profile.getstats()
    buckets = {
        "plant": 0.0,
        "hydraulics": 0.0,
        "hoisting": 0.0,
        "rotary": 0.0,
        "pdm": 0.0,
        "drilling": 0.0,
        "telemetry": 0.0,
    }
    for entry in stats:
        code = entry.code
        filename = code.co_filename if hasattr(code, "co_filename") else ""
        for subsystem in buckets:
            if filename.endswith(f"/{subsystem}.py"):
                buckets[subsystem] += entry.inlinetime
    return {name: round(value, 9) for name, value in buckets.items()}


def _current_rss_mb() -> float | None:
    """Return Linux current resident memory when procfs is available."""

    statm = Path("/proc/self/statm")
    if not statm.exists():
        return None
    try:
        resident_pages = int(statm.read_text(encoding="utf-8").split()[1])
    except (IndexError, OSError, ValueError):
        return None
    return resident_pages * 4_096 / 1_000_000.0


def run_case(
    name: str,
    *,
    duration_s: float,
    physics_dt_ms: int,
    telemetry_dt_ms: int,
    interval_count: int,
    string_component_count: int,
    profile: bool,
    trace_allocations: bool,
    progress_steps: int,
) -> dict[str, object]:
    (
        state,
        intent,
        context,
        hydraulic,
        formations,
        pdm,
        assembly,
    ) = _benchmark_operating_point(interval_count, string_component_count)
    steps = int(duration_s * 1_000 / physics_dt_ms)
    if steps <= 0 or steps * physics_dt_ms != int(duration_s * 1_000):
        raise ValueError("duration must be an exact multiple of physics_dt_ms")
    telemetry_every_steps = telemetry_dt_ms // physics_dt_ms
    if telemetry_every_steps <= 0 or telemetry_dt_ms % physics_dt_ms:
        raise ValueError("telemetry_dt_ms must be an integer multiple of physics_dt_ms")

    gc.collect()
    rss_before_mb = _current_rss_mb()
    allocation_before_bytes = allocation_after_bytes = allocation_peak_bytes = None
    if trace_allocations:
        # Allocation tracing materially slows Python code, so it is opt-in and
        # reported separately from uninstrumented throughput.
        tracemalloc.start()
        allocation_before_bytes, _ = tracemalloc.get_traced_memory()
    profiler = cProfile.Profile() if profile else None
    if profiler is not None:
        profiler.enable()
    observations = 0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        state = advance_plant(
            state,
            intent,
            context,
            dt_ms=physics_dt_ms,
            hydraulic_config=hydraulic,
            string_assembly=assembly,
            formation_profile=formations,
            pdm_config=pdm,
        )
        if step % telemetry_every_steps == 0:
            project_ideal_surface_values(state)
            observations += 1
        if progress_steps and step % progress_steps == 0:
            print(
                json.dumps(
                    {"case": name, "progress_physics_steps": step},
                    sort_keys=True,
                ),
                flush=True,
            )
    elapsed_s = time.perf_counter() - started
    if profiler is not None:
        profiler.disable()
    if trace_allocations:
        allocation_after_bytes, allocation_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    rss_after_mb = _current_rss_mb()

    result: dict[str, object] = {
        "case": name,
        "simulated_seconds": duration_s,
        "physics_dt_ms": physics_dt_ms,
        "telemetry_dt_ms": telemetry_dt_ms,
        "formation_intervals": interval_count,
        "string_components": (
            len(assembly.components_from_bit)
            if string_component_count == 0
            else string_component_count
        ),
        "physics_steps": steps,
        "telemetry_samples": observations,
        "wall_seconds": round(elapsed_s, 9),
        "physics_steps_per_second": round(steps / elapsed_s, 3),
        "simulated_seconds_per_wall_second": round(duration_s / elapsed_s, 3),
        "real_time_factor": round(duration_s / elapsed_s, 3),
        "telemetry_samples_per_second": round(observations / elapsed_s, 3),
        "current_rss_before_mb": None if rss_before_mb is None else round(rss_before_mb, 3),
        "current_rss_after_mb": None if rss_after_mb is None else round(rss_after_mb, 3),
        "current_rss_growth_mb": (
            None
            if rss_before_mb is None or rss_after_mb is None
            else round(rss_after_mb - rss_before_mb, 3)
        ),
        # Linux reports ru_maxrss in KiB.  This process-wide maximum is
        # supplemental to tracemalloc rather than a resettable per-case value.
        "process_max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1_024.0, 3),
        "final_state": {
            "hole_depth_m": state.hole_depth_m,
            "wob_n": round(state.weight_on_bit_n, 6),
            "bit_rpm": round(state.bit_rpm, 6),
            "motor_differential_pressure_kpa": round(
                state.motor_differential_pressure_kpa, 6
            ),
        },
    }
    if trace_allocations:
        assert allocation_before_bytes is not None
        assert allocation_after_bytes is not None
        assert allocation_peak_bytes is not None
        result["tracemalloc_peak_mb"] = round(
            allocation_peak_bytes / 1_000_000.0, 3
        )
        result["tracemalloc_growth_mb"] = round(
            (allocation_after_bytes - allocation_before_bytes) / 1_000_000.0, 3
        )
    if profiler is not None:
        result["profile_self_seconds"] = _profile_breakdown(profiler)
    return result


def _requested_cases(names: Iterable[str], include_long: bool) -> tuple[str, ...]:
    selected = tuple(names)
    if selected:
        return selected
    defaults = (
        "short",
        "daily",
        "weekly",
        "high_resolution",
        "telemetry_heavy",
        "physics_heavy",
    )
    return defaults + (("long",) if include_long else ())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=tuple(CASES))
    parser.add_argument(
        "--include-long",
        action="store_true",
        help="add the 30 simulated-day case to the default suite",
    )
    parser.add_argument(
        "--operational",
        action="store_true",
        help="also run the short multi-activity rig-procedure-to-terminal benchmark",
    )
    parser.add_argument(
        "--formation-intervals",
        type=int,
        default=1,
        help="constant-UCS profile interval count for lookup scaling",
    )
    parser.add_argument(
        "--string-components",
        type=int,
        default=0,
        help="synthetic 1 m components for axial scan scaling; 0 uses reference assembly",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="collect cProfile self-time buckets for each selected case",
    )
    parser.add_argument(
        "--trace-allocations",
        action="store_true",
        help="measure Python allocation growth; this instruments and slows the run",
    )
    parser.add_argument(
        "--progress-steps",
        type=int,
        default=0,
        help="emit a progress JSON record every N physics steps (long runs)",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        help="override one selected case duration for bounded benchmark chunks",
    )
    args = parser.parse_args()
    selected_cases = _requested_cases(args.case or (), args.include_long)
    if args.duration_s is not None and len(selected_cases) != 1:
        parser.error("--duration-s requires exactly one --case")
    for case_name in selected_cases:
        duration_s, physics_dt_ms, telemetry_dt_ms = CASES[case_name]
        if args.duration_s is not None:
            duration_s = args.duration_s
        print(
            json.dumps(
                run_case(
                    case_name,
                    duration_s=duration_s,
                    physics_dt_ms=physics_dt_ms,
                    telemetry_dt_ms=telemetry_dt_ms,
                    interval_count=args.formation_intervals,
                    string_component_count=args.string_components,
                    profile=args.profile,
                    trace_allocations=args.trace_allocations,
                    progress_steps=args.progress_steps,
                ),
                sort_keys=True,
            )
        )
    if args.operational:
        print(
            json.dumps(
                run_operational_sequence(
                    profile=args.profile,
                    trace_allocations=args.trace_allocations,
                ),
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
