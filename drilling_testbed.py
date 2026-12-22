"""A test bed of synthetic rig telemetry for drilling automation, built on the Drilling Telemetry Simulator.

This module is the method behind the PERD workflow and imports without PERD. It wraps the deterministic ``rig_telemetry_sim`` package of SyntheticFunk, which lives unchanged in ``src/rig_telemetry_sim``, and adds five things for the workflow.

- Scenarios come in as the name of a bundled operation or as JSON text in the scenario format of the original, with an optional new seed.
- A simulation runs step by step, so its progress can be streamed while the rig trips in, drills, makes connections, surveys and trips out.
- A finished run is packed as a ZIP archive of the export files of the original, or as the surface telemetry in CSV text.
- A reference check runs one of four Utah FORGE reference cases and compares the simulated channels with the compact field targets, beside a simple benchmark, the mean of the field medians of the other FORGE wells.
- Telemetry from any source, given row by row, is summarised and compared with the targets of a FORGE reference.

The simulator holds no drilling controller. It is a test bed that generates telemetry for the testing of rig state classifiers, anomaly detectors and other automation, and its field comparisons are in-sample calibration closure, not held-out validation.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable, Iterator, Sequence

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rig_telemetry_sim import (  # noqa: E402
    export_run_result,
    field_surface_records,
    run_scenario,
    scenario_from_mapping,
)
from rig_telemetry_sim.field_reference import (  # noqa: E402
    compare_ideal_surface_to_field_target,
    compare_trajectory_to_survey,
    load_field_channel_targets,
    load_field_comparison_selection,
    load_survey_comparison_targets,
)
from rig_telemetry_sim.resources import bundled_data_path  # noqa: E402

#: Normal surface-to-surface operations bundled with the original, with a label and the measured run time on one laptop core.
EXAMPLES: dict[str, tuple[str, float]] = {
    "precision_st1200_rig_first_example.json": ("Vertical rotary operation, 60 m of new hole below 300 m of existing hole", 2.0),
    "substantial_trip_rig_first_example.json": ("Deep trip to 600 m and 10 m of rotary drilling", 4.0),
    "substantial_trip_100m_drilling_example.json": ("Deep trip, 100 m of rotary drilling with connections, work pipe and surveys", 9.0),
    "build_and_hold_motor_full_operation.json": ("Motor build and hold to about 20 degrees over 150 m, with slides, EM surveys and a tangent", 18.0),
    "calibration_strip_full_operation.json": ("Short synthetic calibration strip of 30 m as a full operation", 1.5),
    "forge_78b_32_full_operation_reference.json": ("Utah FORGE 78B-32 motor interval inside a synthetic full operation", 3.5),
}

DEFAULT_EXAMPLE = "precision_st1200_rig_first_example.json"


@dataclass(frozen=True)
class Reference:
    """One Utah FORGE reference case that the workflow can run."""

    reference_id: str
    well: str
    scenario: str
    target: str
    full_operation: bool
    seconds: float
    note: str


#: The FORGE reference cases offered by the workflow. FORGE 16A is left out, because its run takes more than seven minutes.
REFERENCES: dict[str, Reference] = {
    r.reference_id: r
    for r in (
        Reference(
            "forge_78b_32_motor_vertical",
            "Utah FORGE 78B-32",
            "examples/forge_78b_32_full_operation_reference.json",
            "reference_data/forge_78b_32_motor_vertical_targets.json",
            True,
            4.0,
            "Shallow vertical motor-assisted interval, run as a full surface-to-surface operation.",
        ),
        Reference(
            "forge_56_32_vertical",
            "Utah FORGE 56-32",
            "examples/forge_56_32_full_operation_reference.json",
            "reference_data/forge_56_32_vertical_targets.json",
            True,
            60.0,
            "Vertical hard-rock interval near 2,070 m, run as a full surface-to-surface operation.",
        ),
        Reference(
            "forge_58_32_vertical",
            "Utah FORGE 58-32",
            "examples/forge_58_32_vertical_reference.json",
            "reference_data/forge_58_32_vertical_targets.json",
            False,
            14.0,
            "Vertical hydraulics interval near 1,990 m, run as the prepositioned fixture, since its full operation stops on an inventory check in the original code. The target has no WOB, so ROP and hookload are not calibrated.",
        ),
        Reference(
            "forge_16b_directional",
            "Utah FORGE 16B(78)-32",
            "examples/forge_16b_directional_reference.json",
            "reference_data/forge_16b_directional_targets.json",
            False,
            75.0,
            "High-angle directional hold, run as the prepositioned fixture and compared with the survey only.",
        ),
    )
}

#: All five compact FORGE targets, the pool of the cross-well benchmark.
BENCHMARK_TARGETS: dict[str, str] = {
    "forge_16a_build_hold": "reference_data/forge_16a_build_hold_targets.json",
    "forge_16b_directional": "reference_data/forge_16b_directional_targets.json",
    "forge_56_32_vertical": "reference_data/forge_56_32_vertical_targets.json",
    "forge_58_32_vertical": "reference_data/forge_58_32_vertical_targets.json",
    "forge_78b_32_motor_vertical": "reference_data/forge_78b_32_motor_vertical_targets.json",
}

#: Largest number of one-second physics steps one run may take, about two minutes on one core.
MAX_STEPS = 200_000

#: Fields of a streamed sample, in order after the kind and the time.
SAMPLE_FIELDS = (
    "time_s",
    "activity",
    "hole_depth_m",
    "bit_depth_m",
    "rop_m_per_hr",
    "wob_kn",
    "hookload_kn",
    "surface_rpm",
    "surface_torque_knm",
    "flow_m3_per_min",
    "spp_kpa",
    "difp_kpa",
)

#: Channels of rows given to :func:`compare_rows`, in order.
COMPARE_CHANNELS = ("hole_depth_m", "rop_m_per_hr", "wob_n", "hookload_n", "surface_rpm", "flow_m3_per_min")

TEST_BED_NOTE = "The simulator holds no drilling controller. It generates synthetic telemetry as a test bed for automation, and its FORGE comparisons are in-sample calibration closure, not held-out validation."


# --------------------------------------------------------------------- scenarios
def list_examples() -> list[dict[str, Any]]:
    """The bundled normal operations, with label, seed and measured run time."""
    rows = []
    for name, (label, seconds) in EXAMPLES.items():
        data = json.loads(bundled_data_path(f"examples/{name}").read_text(encoding="utf-8"))
        rows.append(
            {
                "name": name,
                "label": label,
                "seed": data.get("seed"),
                "start_md_m": data["run"].get("start_md_m"),
                "end_md_m": data["run"].get("end_md_m"),
                "expected_seconds": seconds,
            }
        )
    return rows


def example_json(name: str = DEFAULT_EXAMPLE) -> str:
    """The JSON text of one bundled operation, a starting point for a scenario of one's own."""
    _check_example(name)
    return bundled_data_path(f"examples/{name}").read_text(encoding="utf-8")


def _check_example(name: str) -> None:
    if name not in EXAMPLES:
        raise ValueError(f"example must be one of {', '.join(EXAMPLES)}, not {name!r}.")


def scenario_mapping(example: str = DEFAULT_EXAMPLE, scenario_json: str = "", seed: int = 0) -> dict[str, Any]:
    """The scenario as a mapping, from JSON text when given and from a bundled example otherwise.

    A positive ``seed`` replaces the seed of the scenario. Zero keeps it.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**31 - 1:
        raise ValueError(f"seed must be an integer from 0 to {2**31 - 1}, not {seed!r}. Use 0 to keep the seed of the scenario.")
    if scenario_json.strip():
        try:
            mapping = json.loads(scenario_json)
        except json.JSONDecodeError as error:
            raise ValueError(f"scenario_json is not valid JSON ({error}). Start from the text of a bundled example.") from None
        if not isinstance(mapping, dict):
            raise ValueError("scenario_json must be one JSON object in the scenario format of SCENARIO_FORMAT.md.")
    else:
        mapping = json.loads(example_json(example))
    if seed:
        mapping = {**mapping, "seed": seed}
    return mapping


def build_scenario(mapping: dict[str, Any]):
    """A validated scenario of the original, refusing developer fixtures and runs that are too long."""
    try:
        scenario = scenario_from_mapping(mapping)
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"The scenario is not valid. {error}") from None
    if scenario.is_prepositioned_fixture:
        raise ValueError("The scenario is a developer fixture that starts downhole. Use a full_operation scenario that starts at surface.")
    if scenario.settings.max_physics_steps > MAX_STEPS:
        scenario = _with_step_guard(mapping, MAX_STEPS)
    return scenario


def _with_step_guard(mapping: dict[str, Any], steps: int):
    simulation = dict(mapping.get("simulation", {}))
    simulation["max_physics_steps"] = steps
    return scenario_from_mapping({**mapping, "simulation": simulation})


# -------------------------------------------------------------------- simulation
SEED_ADVICE = "The original simulator stopped on an internal consistency check ({error}). Some seeds sample a pipe tally that does not fit the stand and block geometry of the rig. Choose another seed, or 0 for the seed of the scenario."


def _step(coordinator: Any) -> Any:
    try:
        return coordinator.step()
    except RuntimeError as error:
        raise ValueError(SEED_ADVICE.format(error=error)) from None


def _finish(coordinator: Any) -> Any:
    try:
        return coordinator.run_until_terminal()
    except RuntimeError as error:
        raise ValueError(SEED_ADVICE.format(error=error)) from None


def _sample(step_index: int, activity: str, obs: Any) -> tuple:
    difp = obs.differential_pressure_kpa
    return (
        float(step_index),
        activity,
        float(obs.hole_depth_m),
        float(obs.bit_depth_m),
        float(obs.rop_m_per_hr),
        float(obs.weight_on_bit_n) / 1000.0,
        float(obs.hookload_n) / 1000.0,
        float(obs.actual_surface_rpm),
        float(obs.surface_torque_nm) / 1000.0,
        float(obs.flow_rate_m3_per_min),
        float(obs.standpipe_pressure_kpa),
        float(difp) if difp is not None else 0.0,
    )


def iter_simulation(
    scenario: Any,
    sample_every_s: float = 60.0,
    *,
    allow_fixture: bool = False,
    stop: Callable[[], bool] | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run a scenario to its terminal state and yield its progress.

    The items are ``("sample", row)`` with the fields of :data:`SAMPLE_FIELDS`, one per ``sample_every_s`` of rig time and one at the end, then ``("result", SimulationResult)``.
    """
    if not (math.isfinite(sample_every_s) and 1.0 <= sample_every_s <= 3600.0):
        raise ValueError(f"sample_every_s must lie between 1 and 3600 seconds, not {sample_every_s}.")
    coordinator = run_scenario(scenario, allow_prepositioned_fixture=allow_fixture)
    every = int(round(sample_every_s))
    last_obs = None
    last_yield = -every
    activity = "start"
    while not coordinator.rig.state.terminal:
        if stop is not None and stop():
            return
        if coordinator.clock.physics_step_index >= coordinator.settings.max_physics_steps:
            raise ValueError(
                f"The operation did not finish within {coordinator.settings.max_physics_steps} one-second steps. Shorten the interval or raise simulation.max_physics_steps up to {MAX_STEPS}."
            )
        current = coordinator.rig.current_activity
        if current is not None:
            activity = current.activity
        step = _step(coordinator)
        if step.ideal_observation is not None:
            last_obs = step.ideal_observation
            index = coordinator.clock.physics_step_index
            if index - last_yield >= every:
                last_yield = index
                yield "sample", _sample(index, activity, last_obs)
    result = _finish(coordinator)
    if last_obs is not None:
        yield "sample", _sample(coordinator.clock.physics_step_index, "terminal", last_obs)
    yield "result", result


def run(scenario: Any, *, allow_fixture: bool = False):
    """Run a scenario to its terminal state and return the result of the original."""
    for kind, value in iter_simulation(scenario, 3600.0, allow_fixture=allow_fixture):
        if kind == "result":
            return value
    raise RuntimeError("The simulation stopped without a result.")


def run_summary(result: Any, seconds: float) -> dict[str, Any]:
    """Headline numbers of a finished run."""
    state = result.physical_state
    return {
        "physics_steps": int(result.clock.physics_step_index),
        "rig_hours": result.clock.physics_step_index / 3600.0,
        "final_hole_depth_m": float(state.hole_depth_m),
        "events": len(result.ground_truth_events),
        "surveys": len(result.survey_measurements),
        "telemetry_rows": len(result.ideal_observations),
        "completion_status": str(state.completion_status),
        "wall_seconds": seconds,
    }


def surface_csv(result: Any) -> str:
    """The public surface telemetry of a run as CSV text, in the ``field_surface_v1`` columns of the original."""
    records = field_surface_records(result)
    buffer = io.StringIO()
    if records:
        writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return buffer.getvalue()


def export_zip(result: Any, *, parquet: bool = False, witsml: bool = False) -> bytes:
    """All export files of a finished run, packed as a ZIP archive."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "run"
        export_run_result(result, out, include_parquet=parquet, include_witsml1411=witsml)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out).as_posix())
        return buffer.getvalue()


# -------------------------------------------------------------------- references
def _check_reference(reference_id: str) -> Reference:
    if reference_id not in REFERENCES:
        raise ValueError(f"reference must be one of {', '.join(REFERENCES)}, not {reference_id!r}.")
    return REFERENCES[reference_id]


def reference_scenario(reference_id: str, seed: int = 0):
    """The scenario of one FORGE reference case, with a new seed when ``seed`` is positive."""
    ref = _check_reference(reference_id)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**31 - 1:
        raise ValueError(f"seed must be an integer from 0 to {2**31 - 1}, not {seed!r}.")
    mapping = json.loads(bundled_data_path(ref.scenario).read_text(encoding="utf-8"))
    if seed:
        mapping["seed"] = seed
    return scenario_from_mapping(mapping)


def field_medians() -> dict[str, dict[str, float]]:
    """The field medians of the five compact FORGE targets, by well and channel."""
    return {
        well: {t.channel: float(t.median) for t in load_field_channel_targets(bundled_data_path(path))}
        for well, path in BENCHMARK_TARGETS.items()
    }


def cross_well_benchmark(reference_id: str, channel: str) -> float | None:
    """The mean of the field medians of ``channel`` in the other FORGE wells, or None when no other well has it.

    It stands for a generic value that needs no calibration to the well, the simplest sensible estimate of a channel.
    """
    values = [m[channel] for well, m in field_medians().items() if well != reference_id and channel in m]
    return sum(values) / len(values) if values else None


def compare_reference(reference_id: str, result: Any) -> dict[str, Any]:
    """Compare a finished reference run with its compact field target and with the cross-well benchmark."""
    ref = _check_reference(reference_id)
    target = bundled_data_path(ref.target)
    channels = []
    targets = load_field_channel_targets(target)
    if targets:
        comparisons = compare_ideal_surface_to_field_target(
            result.ideal_observations, targets, selection=load_field_comparison_selection(target)
        )
        for c in comparisons:
            if c.channel == "bit_depth_m":
                continue
            # Depth depends on the well and has no sensible cross-well benchmark.
            bench = None if c.channel == "hole_depth_m" else cross_well_benchmark(reference_id, c.channel)
            sim = c.simulated_median
            channels.append(
                {
                    "channel": c.channel,
                    "unit": c.unit,
                    "field_median": c.field.median,
                    "field_p05": c.field.p05,
                    "field_p95": c.field.p95,
                    "simulated_median": sim,
                    "simulated_p05": c.simulated_p05,
                    "simulated_p95": c.simulated_p95,
                    "simulated_count": c.simulated_count,
                    "benchmark": bench,
                    "simulator_error_percent": None if sim is None else _percent(sim, c.field.median),
                    "benchmark_error_percent": None if bench is None else _percent(bench, c.field.median),
                    "spread_ratio": _spread_ratio(c),
                }
            )
    trajectory = {}
    if result.actual_trajectory is not None:
        try:
            comparison = compare_trajectory_to_survey(result.actual_trajectory, load_survey_comparison_targets(target))
        except ValueError:
            comparison = None
        if comparison is not None:
            for name in ("inclination_deg", "azimuth_deg", "tvd_m", "northing_m", "easting_m"):
                summary = getattr(comparison, name)
                trajectory[name] = {
                    "median_absolute_error": summary.median_absolute_error,
                    "md_weighted_rmse": summary.md_weighted_rmse,
                    "maximum_absolute_error": summary.maximum_absolute_error,
                }
    return {
        "reference": reference_id,
        "well": ref.well,
        "mode": "full_operation" if ref.full_operation else "prepositioned_fixture",
        "physics_steps": int(result.clock.physics_step_index),
        "evaluation": "in_sample_calibration_closure",
        "note": ref.note,
        "channels": channels,
        "trajectory": trajectory,
    }


def _percent(value: float, reference: float) -> float:
    return 100.0 * (value - reference) / abs(reference) if reference else float("nan")


def _spread_ratio(c: Any) -> float | None:
    """Width of the simulated p05 to p95 range over the width of the field range, 1 for a matching spread."""
    if c.simulated_p05 is None or c.simulated_p95 is None:
        return None
    field = c.field.p95 - c.field.p05
    return (c.simulated_p95 - c.simulated_p05) / field if field > 0 else None


def iter_reference(reference_id: str, seed: int = 0, stop: Callable[[], bool] | None = None) -> Iterator[tuple[str, Any]]:
    """Run one FORGE reference case and yield ``("sample", row)`` items, then ``("comparison", dict)``."""
    ref = _check_reference(reference_id)
    scenario = reference_scenario(reference_id, seed)
    result = None
    for kind, value in iter_simulation(scenario, 600.0, allow_fixture=not ref.full_operation, stop=stop):
        if kind == "result":
            result = value
        else:
            yield kind, value
    if result is not None:
        yield "comparison", compare_reference(reference_id, result)


def seed_study(reference_id: str, seeds: Sequence[int] = (1, 2, 3)) -> dict[str, Any]:
    """Run one reference case under several seeds and report the range of the simulated medians."""
    if len(seeds) < 1:
        raise ValueError("seeds must hold at least one seed.")
    per_seed = []
    for seed in seeds:
        report = compare_reference(reference_id, run(reference_scenario(reference_id, seed), allow_fixture=not REFERENCES[reference_id].full_operation))
        per_seed.append({c["channel"]: c["simulated_median"] for c in report["channels"]})
    ranges = {}
    for channel in per_seed[0]:
        values = [p[channel] for p in per_seed if p.get(channel) is not None]
        if values:
            ranges[channel] = {"minimum": min(values), "maximum": max(values)}
    return {"reference": reference_id, "seeds": list(seeds), "ranges": ranges}


# ------------------------------------------------------------- own telemetry rows
def compare_rows(rows: Iterable[Sequence[float]], reference_id: str = "forge_78b_32_motor_vertical") -> dict[str, Any]:
    """Compare rows of surface telemetry with the field target of a FORGE reference.

    The rows hold the channels of :data:`COMPARE_CHANNELS` in SI units, in order. Only rows whose hole depth lies in the selected interval of the target and whose ROP and WOB are positive count as on bottom and enter the comparison. A NaN marks a missing value.
    """
    ref = _check_reference(reference_id)
    target = bundled_data_path(ref.target)
    selection = load_field_comparison_selection(target)
    low = selection.minimum_hole_depth_m if selection.minimum_hole_depth_m is not None else -math.inf
    high = selection.maximum_hole_depth_m if selection.maximum_hole_depth_m is not None else math.inf
    columns: dict[str, list[float]] = {name: [] for name in COMPARE_CHANNELS}
    total = used = 0
    for row in rows:
        total += 1
        if len(row) != len(COMPARE_CHANNELS):
            raise ValueError(f"Row {total} has {len(row)} values. Rows need {len(COMPARE_CHANNELS)} values, {', '.join(COMPARE_CHANNELS)}.")
        values = [float(v) for v in row]
        depth, rop, wob = values[0], values[1], values[2]
        if not (math.isfinite(depth) and low <= depth <= high):
            continue
        if math.isfinite(rop) and rop <= 0.0 or math.isfinite(wob) and wob <= 0.0:
            continue
        used += 1
        for name, value in zip(COMPARE_CHANNELS, values):
            if math.isfinite(value):
                columns[name].append(value)
    if total == 0:
        raise ValueError("No rows arrived. Send rows of hole depth, ROP, WOB, hookload, surface RPM and flow.")
    targets = {t.channel: t for t in load_field_channel_targets(target)}
    channels = []
    for name in COMPARE_CHANNELS:
        values = sorted(columns[name])
        if name not in targets or not values:
            continue
        t = targets[name]
        channels.append(
            {
                "channel": name,
                "count": len(values),
                "median": median(values),
                "p05": _quantile(values, 0.05),
                "p95": _quantile(values, 0.95),
                "field_median": t.median,
                "field_p05": t.p05,
                "field_p95": t.p95,
                "error_percent": _percent(median(values), t.median),
            }
        )
    return {
        "reference": reference_id,
        "interval_m": [None if math.isinf(low) else low, None if math.isinf(high) else high],
        "rows": total,
        "rows_used": used,
        "channels": channels,
    }


def _quantile(values: Sequence[float], q: float) -> float:
    if len(values) == 1:
        return values[0]
    position = q * (len(values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def rows_from_result(result: Any) -> list[tuple[float, ...]]:
    """Rows of :data:`COMPARE_CHANNELS` from the on-bottom telemetry of a run, for :func:`compare_rows`."""
    return [
        (o.hole_depth_m, o.rop_m_per_hr, o.weight_on_bit_n, o.hookload_n, o.actual_surface_rpm, o.flow_rate_m3_per_min)
        for o in result.ideal_observations
        if o.on_bottom
    ]


# ------------------------------------------------------------------- lock step
class Stepper:
    """A running operation advanced on request, for algorithms that read telemetry in lock step."""

    def __init__(self, scenario: Any) -> None:
        self.coordinator = run_scenario(scenario)
        self.activity = "start"
        self.last = None

    @property
    def terminal(self) -> bool:
        return bool(self.coordinator.rig.state.terminal)

    def advance(self, seconds: int) -> tuple:
        """Advance up to ``seconds`` of rig time and return the latest sample and the terminal flag."""
        if not isinstance(seconds, int) or isinstance(seconds, bool) or not 1 <= seconds <= 3600:
            raise ValueError(f"seconds must be an integer from 1 to 3600, not {seconds!r}.")
        c = self.coordinator
        for _ in range(seconds):
            if self.terminal:
                break
            if c.clock.physics_step_index >= min(c.settings.max_physics_steps, MAX_STEPS):
                raise ValueError(f"The operation passed {MAX_STEPS} steps without finishing.")
            current = c.rig.current_activity
            if current is not None:
                self.activity = current.activity
            step = _step(c)
            if step.ideal_observation is not None:
                self.last = step.ideal_observation
        if self.terminal:
            self.activity = "terminal"
        if self.last is None:
            return (float(c.clock.physics_step_index), self.activity) + (0.0,) * 10 + (self.terminal,)
        return _sample(c.clock.physics_step_index, self.activity, self.last) + (self.terminal,)


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    """The value of ``fn()`` and the wall time it took, in seconds."""
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start
