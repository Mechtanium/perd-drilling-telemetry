"""Drilling Telemetry Simulator as a PERD workflow, a test bed of synthetic rig telemetry for drilling automation.

The operations serve the deterministic simulator of SyntheticFunk through the module ``drilling_testbed``. ``simulate`` runs a surface-to-surface operation and streams its telemetry. ``generate_dataset`` and ``surface_telemetry_csv`` return the export files of a run. ``check_reference`` runs a Utah FORGE reference case and compares it with the field targets and a cross-well benchmark. ``compare_telemetry`` compares telemetry rows from any source with a FORGE target. ``step_rig`` advances an operation in lock step with an algorithm under test.

The simulator holds no drilling controller, and its FORGE comparisons are in-sample calibration closure, not held-out validation.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowStreamInput, WorkflowStreamOutput, workflow

DEFAULT_EXAMPLE = "precision_st1200_rig_first_example.json"
DEFAULT_REFERENCE = "forge_78b_32_motor_vertical"


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()
    failure: list[BaseException] = []

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        except BaseException as error:  # handed to the caller below
            failure.append(error)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task
        if failure:
            raise failure[0]
    finally:
        cancelled.set()


def _scenario(example: str, scenario_json: str, seed: int):
    import drilling_testbed as t

    if not scenario_json.strip():
        t._check_example(example)
    return t.build_scenario(t.scenario_mapping(example, scenario_json, seed))


def _num(value: Any) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else 0.0


# ---------------------------------------------------------------------- scenarios
@workflow.unary
def list_examples() -> str:
    """List the bundled surface-to-surface operations as JSON text.

    The list holds the file name, a label, the seed, the start and end depth of the drilled interval in metres, and the measured run time in seconds.
    """
    import drilling_testbed as t

    return json.dumps(t.list_examples())


@workflow.unary
def example_scenario(example: str = DEFAULT_EXAMPLE) -> str:
    """Return the JSON text of one bundled operation, a starting point for a scenario of one's own."""
    import drilling_testbed as t

    return t.example_json(example)


def _simulate_rows(example: str, scenario_json: str, seed: int, sample_every_s: float, stop: threading.Event) -> Iterator[tuple]:
    import drilling_testbed as t

    scenario = _scenario(example, scenario_json, seed)
    start = time.perf_counter()
    for kind, value in t.iter_simulation(scenario, sample_every_s, stop=stop.is_set):
        if kind == "sample":
            yield ("sample",) + value
        else:
            summary = t.run_summary(value, time.perf_counter() - start)
            yield ("summary", float(summary["physics_steps"]), json.dumps(summary)) + (0.0,) * 10


@workflow.output_stream
async def simulate(
    example: str = DEFAULT_EXAMPLE,
    scenario_json: str = "",
    seed: int = 0,
    sample_every_s: float = 60.0,
) -> WorkflowStreamOutput[str, float, str, float, float, float, float, float, float, float, float, float, float]:
    """Run one surface-to-surface rig operation and stream its telemetry.

    ``scenario_json`` is a scenario in the format of SCENARIO_FORMAT.md. Empty, it stands for the bundled operation named by ``example`` (see ``list_examples``). A positive ``seed`` replaces the seed of the scenario, and 0 keeps it.

    The answers are rows of 13 fields, and field 0 names their kind.

    - ``("sample", rig time s, activity, hole depth m, bit depth m, ROP m/h, WOB kN, hookload kN, surface RPM, surface torque kN m, flow m3/min, SPP kPa, DIFP kPa)``, one per ``sample_every_s`` of rig time and one at the end
    - ``("summary", physics steps, JSON text of the run summary, 0, ...)`` once at the end
    """
    stop = threading.Event()
    try:
        async for row in _from_thread(_simulate_rows(example, scenario_json, seed, sample_every_s, stop)):
            yield row
    finally:
        stop.set()


def _run(example: str, scenario_json: str, seed: int):
    import drilling_testbed as t

    return t.run(_scenario(example, scenario_json, seed))


@workflow.unary
async def generate_dataset(
    example: str = DEFAULT_EXAMPLE,
    scenario_json: str = "",
    seed: int = 0,
    parquet: bool = False,
    witsml: bool = False,
) -> bytes:
    """Run one operation and return all its export files as a ZIP archive.

    The archive holds the surface telemetry CSV, the surveys, the events, the pipe tally, the ground truth and the run metadata of the original, plus Parquet and static WITSML 1.4.1.1 files on request. ``example``, ``scenario_json`` and ``seed`` are those of ``simulate``.
    """
    import drilling_testbed as t

    def work() -> bytes:
        return t.export_zip(_run(example, scenario_json, seed), parquet=parquet, witsml=witsml)

    return await asyncio.to_thread(work)


@workflow.unary
async def surface_telemetry_csv(
    example: str = DEFAULT_EXAMPLE,
    scenario_json: str = "",
    seed: int = 0,
) -> str:
    """Run one operation and return its public surface telemetry as CSV text, in the ``field_surface_v1`` columns of the original."""
    import drilling_testbed as t

    return await asyncio.to_thread(lambda: t.surface_csv(_run(example, scenario_json, seed)))


# --------------------------------------------------------------------- references
def _reference_rows(reference: str, seed: int, stop: threading.Event) -> Iterator[tuple]:
    import drilling_testbed as t

    ref = t._check_reference(reference)
    start = time.perf_counter()
    for kind, value in t.iter_reference(reference, seed, stop=stop.is_set):
        if kind == "sample":
            yield ("progress", value[1], value[0], value[2], value[4], 0.0, 0.0, 0.0, 0.0, 0.0)
            continue
        info = {k: value[k] for k in ("reference", "well", "mode", "physics_steps", "evaluation", "note")}
        info["wall_seconds"] = time.perf_counter() - start
        info["expected_seconds"] = ref.seconds
        yield ("info", json.dumps(info), float(value["physics_steps"]), info["wall_seconds"], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for c in value["channels"]:
            yield (
                "channel",
                c["channel"],
                _num(c["field_median"]),
                _num(c["simulated_median"]),
                _num(c["benchmark"]),
                _num(c["simulator_error_percent"]),
                _num(c["benchmark_error_percent"]),
                _num(c["field_p05"]),
                _num(c["field_p95"]),
                _num(c["spread_ratio"]),
            )
        for name, m in value["trajectory"].items():
            yield ("trajectory", name, _num(m["median_absolute_error"]), _num(m["md_weighted_rmse"]), _num(m["maximum_absolute_error"]), 0.0, 0.0, 0.0, 0.0, 0.0)


@workflow.output_stream
async def check_reference(
    reference: str = DEFAULT_REFERENCE,
    seed: int = 0,
) -> WorkflowStreamOutput[str, str, float, float, float, float, float, float, float, float]:
    """Run one Utah FORGE reference case and compare it with the compact field target.

    ``reference`` is one of ``forge_78b_32_motor_vertical`` (about 4 s), ``forge_58_32_vertical`` (about 15 s), ``forge_56_32_vertical`` (about 60 s) and ``forge_16b_directional`` (about 75 s). A positive ``seed`` replaces the seed of the case.

    The benchmark is the mean of the field medians of the same channel in the other FORGE wells. The comparison is in-sample calibration closure, since the field targets chose the effective parameters of the case.

    The answers are rows of 10 fields, and field 0 names their kind.

    - ``("progress", activity, rig time s, hole depth m, ROP m/h, 0, ...)`` while the case runs
    - ``("info", JSON text, physics steps, wall time s, 0, ...)`` once at the end
    - ``("channel", name, field median, simulated median, benchmark, simulator error %, benchmark error %, field p05, field p95, spread ratio)``, where the spread ratio is the width of the simulated p05 to p95 range over that of the field, and 0 stands for a missing value
    - ``("trajectory", quantity, median absolute error, MD-weighted RMSE, maximum absolute error, 0, ...)`` for a directional case
    """
    stop = threading.Event()
    try:
        async for row in _from_thread(_reference_rows(reference, seed, stop)):
            yield row
    finally:
        stop.set()


@workflow.input_stream
async def compare_telemetry(
    rows: WorkflowStreamInput[float, float, float, float, float, float],
    reference: str = DEFAULT_REFERENCE,
) -> str:
    """Compare rows of surface telemetry from any source with the field target of a FORGE reference.

    The rows are ``(hole depth m, ROP m/h, WOB N, hookload N, surface RPM, flow m3/min)``, with NaN for a missing value. Rows in the selected depth interval of the target with positive ROP and WOB enter the comparison. The answer is JSON text with the median, p05 and p95 of the rows beside those of the field, by channel. At most 1,000,000 rows are read.
    """
    import drilling_testbed as t

    t._check_reference(reference)
    collected: list[tuple[float, ...]] = []
    async for item in rows:
        collected.append(tuple(float(v) for v in item))
        if len(collected) > 1_000_000:
            raise ValueError("More than 1,000,000 rows arrived. Send a decimated series.")
    return json.dumps(await asyncio.to_thread(t.compare_rows, collected, reference))


@workflow.bi_di
async def step_rig(
    commands: WorkflowStreamInput[int],
    example: str = DEFAULT_EXAMPLE,
    scenario_json: str = "",
    seed: int = 0,
) -> WorkflowStreamOutput[float, str, float, float, float, float, float, float, float, float, float, float, bool]:
    """Advance one operation in lock step with an algorithm under test.

    Each input item is a number of seconds of rig time, from 1 to 3,600. The answer to each item is the latest sample after the advance, ``(rig time s, activity, hole depth m, bit depth m, ROP m/h, WOB kN, hookload kN, surface RPM, surface torque kN m, flow m3/min, SPP kPa, DIFP kPa, terminal)``. The stream ends after the terminal sample. ``example``, ``scenario_json`` and ``seed`` are those of ``simulate``.

    The rig follows its own procedure, so an algorithm reads the telemetry but does not steer the rig.
    """
    import drilling_testbed as t

    stepper = await asyncio.to_thread(lambda: t.Stepper(_scenario(example, scenario_json, seed)))
    async for item in commands:
        seconds = item[0] if isinstance(item, (tuple, list)) else item
        row = await asyncio.to_thread(stepper.advance, int(seconds))
        yield row
        if stepper.terminal:
            break
