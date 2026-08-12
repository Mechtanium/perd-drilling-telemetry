"""Measure deterministic field-reference simulation throughput.

This development tool runs only installed generative scenarios. It never opens
raw field downloads or compact comparison targets, so it measures coupled
simulation cost rather than data-normalization or plotting overhead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

from rig_telemetry_sim.reference_runner import bundled_reference_entries
from rig_telemetry_sim.resources import bundled_data_path
from rig_telemetry_sim.scenario import load_scenario, run_scenario



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="append", dest="reference_ids")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/rig-telemetry-reference-reports/reference_benchmark.json"),
    )
    args = parser.parse_args()

    selected = set(args.reference_ids or ())
    entries = bundled_reference_entries()
    known = {entry.reference_id for entry in entries}
    unknown = selected - known
    if unknown:
        raise ValueError(f"unknown reference id(s): {', '.join(sorted(unknown))}")
    if selected:
        entries = tuple(entry for entry in entries if entry.reference_id in selected)

    reports = []
    suite_started = perf_counter()
    for entry in entries:
        scenario = load_scenario(bundled_data_path(entry.scenario_path))
        coordinator = run_scenario(
            scenario,
            allow_prepositioned_fixture=scenario.is_prepositioned_fixture,
        )
        started = perf_counter()
        result = coordinator.run_until_terminal()
        elapsed_s = perf_counter() - started
        reports.append(
            {
                "reference_id": entry.reference_id,
                "physics_steps": result.clock.physics_step_index,
                "elapsed_s": elapsed_s,
                "physics_steps_per_s": result.clock.physics_step_index / elapsed_s,
            }
        )
    suite_elapsed_s = perf_counter() - suite_started
    payload = {
        "scope": "generative coupled simulation only; excludes raw-data I/O and comparison",
        "references": reports,
        "suite_elapsed_s": suite_elapsed_s,
        "suite_physics_steps": sum(item["physics_steps"] for item in reports),
        "suite_physics_steps_per_s": (
            sum(item["physics_steps"] for item in reports) / suite_elapsed_s
            if suite_elapsed_s > 0.0
            else 0.0
        ),
        "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for item in reports:
        print(
            f"{item['reference_id']:<28} {item['physics_steps']:>7} steps "
            f"{item['elapsed_s']:>8.3f} s {item['physics_steps_per_s']:>9.1f} steps/s"
        )
    print(
        f"suite {payload['suite_physics_steps']} steps {suite_elapsed_s:.3f} s "
        f"{payload['suite_physics_steps_per_s']:.1f} steps/s "
        f"max_rss_kb={payload['max_rss_kb']}"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
