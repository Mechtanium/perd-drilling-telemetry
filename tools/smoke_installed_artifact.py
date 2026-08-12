#!/usr/bin/env python3
"""Installed-only normal-operation and package-data smoke check."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from importlib.metadata import files
import json
from pathlib import Path

import rig_telemetry_sim as rts
from rig_telemetry_sim.reference_runner import bundled_example_names
from rig_telemetry_sim.resources import bundled_data_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    module_file = Path(rts.__file__).resolve()
    if not any(part in {"site-packages", "dist-packages"} for part in module_file.parts):
        raise AssertionError(f"smoke imported checkout source instead of an installed artifact: {module_file}")

    names = bundled_example_names()
    if not names or len(names) != len(set(names)):
        raise AssertionError("installed example inventory is empty or contains duplicates")
    required_examples = {
        "precision_st1200_rig_first_example.json",
        "build_and_hold_motor_full_operation.json",
    }
    missing_examples = required_examples - set(names)
    if missing_examples:
        raise AssertionError(
            f"installed distribution lacks required public examples: {sorted(missing_examples)}"
        )
    scenarios = {
        name: rts.load_scenario(bundled_data_path(f"examples/{name}"))
        for name in names
    }
    if scenarios["build_and_hold_motor_full_operation.json"].is_prepositioned_fixture:
        raise AssertionError("public build-and-hold example is not a normal operation")
    scenario = scenarios["substantial_trip_100m_drilling_example.json"]
    result = rts.run_scenario(scenario).run_until_terminal()
    outputs = rts.export_run_result(result, args.output, include_parquet=False)
    required = {
        "surface_csv", "surveys_csv", "ground_truth_json", "run_metadata_json",
        "events_json", "pipe_tally_csv",
    }
    if not required.issubset(outputs):
        raise AssertionError(f"missing exported products: {required - set(outputs)}")
    metadata = json.loads(outputs["run_metadata_json"].read_text(encoding="utf-8"))
    tally = outputs["pipe_tally_csv"]
    with tally.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len(rows) != len({row["joint_id"] for row in rows}):
        raise AssertionError("installed run emitted an invalid physical pipe tally")
    if metadata["pipe_tally_sha256"] != sha256(tally.read_bytes()).hexdigest():
        raise AssertionError("pipe tally hash does not close")
    if metadata["pipe_tally_source"] != "generated":
        raise AssertionError("normal installed run did not identify synthetic tally source")
    if result.rig_state is None or not result.rig_state.terminal:
        raise AssertionError("installed normal run did not reach terminal surface state")
    with outputs["surveys_csv"].open(newline="", encoding="utf-8") as handle:
        survey_rows = list(csv.DictReader(handle))
    if not survey_rows:
        raise AssertionError("installed normal run did not emit a survey product")

    installed = {str(item) for item in files("rig-telemetry-sim") or ()}
    for required_notice in ("licenses/LICENSE", "licenses/THIRD_PARTY_DATA.md"):
        if not any(name.endswith(required_notice) for name in installed):
            raise AssertionError(f"installed distribution lacks {required_notice}")
    for retired in ("rig_telemetry_sim/scheduler.py", "rig_telemetry_sim/sampling.py"):
        if retired in installed:
            raise AssertionError(f"installed distribution retains {retired}")
    print(
        json.dumps(
            {
                "examples": len(names),
                "physics_steps": result.clock.physics_step_index,
                "public_rows": len(result.ideal_observations),
                "surveys": len(survey_rows),
                "pipe_joints": len(rows),
                "module_file": str(module_file),
                "terminal": True,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
